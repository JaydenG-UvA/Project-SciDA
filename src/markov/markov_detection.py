"""Scores Markov-generated text with the bigram detector (bigram_score.py) and reports
the detection rate per Markov order n.

Trains the bigram detector on human reviews from the "test" split, and sets the 5%
false-positive threshold on human reviews from the "calibration" split, a set the
detector did not train on. Trains one word-Markov generator per order n on the same
human text, generates several passages per order, and scores each with the same bigram
model. Detection rate per order is the share of generated passages flagged as non-human.

Run:
    python3 src/markov/markov_detection.py            interactive: asks reproducible run or train
    python3 src/markov/markov_detection.py --train     new random seed, no prompt
    python3 src/markov/markov_detection.py --seed 42    a specific seed, no prompt
"""
import argparse
import csv
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # for bigram_score.py, src/

from bigram_score import bigram_score, count_bigrams  # noqa: E402
from markov import ngram_conditional_frequencies, generate, tokenize  # noqa: E402
from evaluation import detection_rates, score_reviews, scores_of, threshold as score_threshold  # noqa: E402
from reviews import AFTER_CHATGPT, load_reviews as load_raw_reviews, split_papers  # noqa: E402
from text_lengths import TARGET_LENGTHS  # noqa: E402

# ============================================================================
# Terminal colour helpers
# ============================================================================

USE_COLOR = sys.stdout.isatty()
RESET = "\033[0m" if USE_COLOR else ""
BOLD = "\033[1m" if USE_COLOR else ""
RED = "\033[31m" if USE_COLOR else ""
GREEN = "\033[32m" if USE_COLOR else ""
YELLOW = "\033[33m" if USE_COLOR else ""
CYAN = "\033[36m" if USE_COLOR else ""


def pass_fail(text, ok):
    return f"{BOLD}{GREEN if ok else RED}{text}{RESET}"


def highlight(text):
    return f"{BOLD}{CYAN}{text}{RESET}"


def note(text):
    return f"{YELLOW}{text}{RESET}"


# ============================================================================
# Configuration
# ============================================================================

DATA_FILE = Path(__file__).parent / ".." / ".." / "data" / "processed" / "peer_reviews_sample.csv"
FIGURES_DIR = Path(__file__).resolve().parent.parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
HISTORY_FILE = RESULTS_DIR / "markov_detection_history.csv"
HISTORY_FIELDS = ["run_timestamp", "seed", "setup", "order", "difficulty", "passages_per_order", "passage_length",
                   "threshold", "detection_rate", "rate_ci_low", "rate_ci_high",
                   "mean_score", "median_score", "stdev", "gap_to_threshold",
                   "permutation_p_value", "significant_at_alpha_05"]

FALSE_POSITIVE_RATE = 0.05  # H0/H1 setup: at most 5% of human reviews may be wrongly flagged
ORDERS = (1, 2, 3, 4)
ORDER_DIFFICULTY = {1: "dumbest", 2: "simple", 3: "smarter", 4: "smartest"}
PASSAGE_LENGTH = 200       # matches one of the project's TARGET_LENGTHS (text_lengths.py)
PASSAGES_PER_ORDER = 300   # how many generated passages to score per order
SEED = 202627

N_BOOTSTRAP = 2000      # resamples for each order's detection-rate confidence interval
N_PERMUTATIONS = 2000   # label shuffles for the lowest-vs-highest order significance test
ALPHA = 0.05            # significance level for the permutation test


# ============================================================================
# Data loading
# ============================================================================

def load_reviews(path=DATA_FILE):
    """{split: [text, ...]} for human reviews only, by split (test / calibration)."""
    by_split = {"test": [], "calibration": []}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["source"] == "human" and row["split"] in by_split:
                by_split[row["split"]].append(row["text"])
    return by_split


def detection_threshold(model, calibration_texts, false_positive_rate=FALSE_POSITIVE_RATE):
    """The score below which a text counts as flagged, set so that exactly
    `false_positive_rate` of the calibration human reviews fall below it."""
    scores = sorted(bigram_score(text, model) for text in calibration_texts
                     if bigram_score(text, model) is not None)
    if not scores:
        raise ValueError("no scorable calibration reviews, nothing to set a threshold from")
    index = max(0, round(false_positive_rate * len(scores)) - 1)
    return scores[index]


SETUPS = ("heldout", "same-text")  # which text the detector and the generator come from
SETUP_LABEL = {"heldout": "heldout", "same-text": "same_text"}  # as written to the CSV

LLMS = ("gpt4o", "claude", "gemini")
LLM_NAMES = {"gpt4o": "GPT-4o", "claude": "Claude Sonnet 3.5", "gemini": "Gemini 1.5 Pro"}
LLM_COLORS = {"gpt4o": "tab:purple", "claude": "tab:brown", "gemini": "tab:green"}
PLACE = "random"  # a stretch from a random place, the notebook's main result


# ============================================================================
# Held-out groups (same division as notebooks/detection_results.ipynb)
# ============================================================================

def build_heldout_groups():
    """Model, threshold and check groups, divided as in detection_results.ipynb.

    The three never overlap, so nothing is tested on text it was built from. Post
    ChatGPT conferences are dropped: a "human" review from those may be LLM written.
    """
    model_reviews = [r for r in load_raw_reviews("calibration") if r["source"] == "human"]
    model = count_bigrams([r["text"] for r in model_reviews])

    before_chatgpt = [r for r in load_raw_reviews("test") if r["conference"] not in AFTER_CHATGPT]
    part_of = split_papers(before_chatgpt, {"threshold": 0.5, "check": 0.5})
    threshold_reviews = [r for r in before_chatgpt
                         if part_of[r["paper"]] == "threshold" and r["source"] == "human"]
    check_reviews = [r for r in before_chatgpt if part_of[r["paper"]] == "check"]
    return model, model_reviews, threshold_reviews, check_reviews


def thresholds_per_length(threshold_scored, lengths=TARGET_LENGTHS):
    """{length: score below which a text counts as flagged}, one per length.

    Separate per length because a short stretch averages fewer word pairs and so
    scatters more widely: one threshold would allow far more than 5 percent false
    alarms at 50 words and far fewer at 400.
    """
    limits = {}
    for length in lengths:
        _, human_scores = scores_of(threshold_scored, "human", PLACE, length)
        limits[length] = score_threshold(human_scores)
    return limits


def markov_scores_by_length(model, training_text, lengths, rng, report=lambda msg: None):
    """{(order, length): [score, ...]} for passages generated to exactly `length` words.

    Generated once and reused for every table and figure below, so the rate quoted at
    one length is always the same number rather than a fresh sample of it.
    """
    scores = {}
    for order in ORDERS:
        label = ORDER_DIFFICULTY.get(order, "")
        start = time.monotonic()
        report(f"order {order} ({label}): generating and scoring {PASSAGES_PER_ORDER} passages "
               f"at {', '.join(str(n) for n in lengths)} words...")
        for length in lengths:
            passages = generate_passages(training_text, order, PASSAGES_PER_ORDER, length, rng)
            scores[order, length] = [s for s in (bigram_score(p, model) for p in passages)
                                      if s is not None]
        report(f"order {order} ({label}): done in {time.monotonic() - start:.1f}s")
    return scores


def rates_from_scores(scores, limits, rng):
    """{(order, length): (rate, (ci_low, ci_high))} from already-generated scores."""
    results = {}
    for (order, length), order_scores in scores.items():
        flags = [s < limits[length] for s in order_scores]
        results[order, length] = (sum(flags) / len(flags), bootstrap_ci(flags, rng))
    return results


# ============================================================================
# Markov generation and scoring
# ============================================================================

def generate_passages(training_text, order, count, length, rng):
    counts = ngram_conditional_frequencies(tokenize(training_text), order)
    return [generate(counts, order, length, rng) for _ in range(count)]


def score_by_order(model, training_text, orders, passages_per_order, length, rng, report=lambda msg: None):
    """{order: [bigram_score, ...]} for the generated passages at each order.
    Calls `report(message)` before and after each order, for terminal progress."""
    scores = {}
    for order in orders:
        label = ORDER_DIFFICULTY.get(order, "")
        start = time.monotonic()
        report(f"order {order} ({label}): generating and scoring {passages_per_order} passages...")
        passages = generate_passages(training_text, order, passages_per_order, length, rng)
        scores[order] = [score for score in (bigram_score(p, model) for p in passages)
                          if score is not None]
        report(f"order {order} ({label}): done in {time.monotonic() - start:.1f}s")
    return scores


def flagged_by_order(scores, threshold):
    """{order: [True/False, ...]} - one flag per passage, True if its score fell
    below the threshold. The detection rate is just the mean of these flags."""
    return {order: [s < threshold for s in order_scores] for order, order_scores in scores.items()}


def detection_rate_by_order(scores, threshold):
    return {order: sum(1 for s in order_scores if s < threshold) / len(order_scores)
            for order, order_scores in scores.items()}


def score_stats_by_order(scores, threshold):
    """mean, median, stdev and the gap to the threshold, per order: the numbers behind
    a detection rate, so a flat or rising rate can be explained rather than just reported."""
    stats = {}
    for order, order_scores in scores.items():
        mean = statistics.fmean(order_scores)
        stats[order] = {
            "mean": mean,
            "median": statistics.median(order_scores),
            "stdev": statistics.stdev(order_scores) if len(order_scores) > 1 else 0.0,
            "gap_to_threshold": mean - threshold,
        }
    return stats


# ============================================================================
# Statistics: confidence interval, significance test, hypothesis check
# ============================================================================

def bootstrap_ci(flags, rng, n_boot=N_BOOTSTRAP, confidence=0.95):
    """95% confidence interval on the detection rate, by resampling the flagged/not-flagged
    passages with replacement. Answers "how much would this rate wobble on another sample
    of the same size", the same logic as the course's null-model shuffle test applied to
    a rate instead of a similarity score."""
    n = len(flags)
    resampled_rates = []
    for _ in range(n_boot):
        resample = [flags[rng.randrange(n)] for _ in range(n)]
        resampled_rates.append(sum(resample) / n)
    resampled_rates.sort()
    tail = (1 - confidence) / 2
    low = resampled_rates[int(tail * n_boot)]
    high = resampled_rates[int((1 - tail) * n_boot) - 1]
    return low, high


def permutation_test_rate_drop(flags_low_order, flags_high_order, rng, n_perm=N_PERMUTATIONS):
    """One-sided permutation test for H1: is the detection rate at the lowest order
    genuinely higher than at the highest order, more than chance relabelling would produce?

    Pools both orders' flags, repeatedly reassigns them at random into two groups of the
    same sizes, and counts how often a random split produces a rate gap at least as large
    as the one actually observed. Same idea as the course's shuffle-and-compare null model
    (Week 4, "is this similarity high? compare it with chance"), applied to a rate gap
    instead of a cosine similarity."""
    n_low, n_high = len(flags_low_order), len(flags_high_order)
    observed_gap = (sum(flags_low_order) / n_low) - (sum(flags_high_order) / n_high)
    pooled = flags_low_order + flags_high_order
    at_least_as_extreme = 0
    for _ in range(n_perm):
        shuffled = pooled[:]
        rng.shuffle(shuffled)
        shuffled_low, shuffled_high = shuffled[:n_low], shuffled[n_low:]
        gap = (sum(shuffled_low) / n_low) - (sum(shuffled_high) / n_high)
        if gap >= observed_gap:
            at_least_as_extreme += 1
    p_value = at_least_as_extreme / n_perm
    return observed_gap, p_value


def check_h1(rates):
    """H1: the detection rate falls as the Markov order n rises. PASS if the rate is
    non-increasing across orders and strictly lower at the highest order than the lowest."""
    ordered = [rates[n] for n in sorted(rates)]
    non_increasing = all(a >= b for a, b in zip(ordered, ordered[1:]))
    strictly_lower_at_top = ordered[-1] < ordered[0]
    return non_increasing and strictly_lower_at_top


# ============================================================================
# History CSV: schema-change safeguard, duplicate-run check, append, read back
# ============================================================================

def quarantine_if_schema_changed(history_path, expected_fields, report=print):
    """If the file exists but its header doesn't match the current column set (because
    the script added or renamed a column since it was written), rename it aside with a
    timestamp instead of letting a mismatched append fail or silently losing old rows.
    Old runs stay on disk, just under a new filename, picked up again by hand if needed."""
    if not history_path.exists():
        return
    with open(history_path, newline="", encoding="utf-8") as f:
        existing_header = next(csv.reader(f), [])
    if existing_header == expected_fields:
        return
    backup_path = history_path.with_name(
        f"{history_path.stem}.schema-changed-{int(time.time())}{history_path.suffix}")
    history_path.rename(backup_path)
    report(note(f"note: history CSV columns changed since the last run; the old file was "
                f"kept, not deleted, at {backup_path.resolve()}"))


def row_fingerprint(seed, rates, stats, threshold):
    """The values that would make a run a pure repeat of a previous one: same seed and
    same resulting numbers. Timestamps always differ, so they are excluded on purpose."""
    return (seed, threshold, tuple(
        (order, round(rates[order], 10), round(stats[order]["mean"], 10))
        for order in sorted(rates)
    ))


def last_run_fingerprint(history_path):
    """The fingerprint of the most recently logged run, or None if there isn't one."""
    if not history_path.exists():
        return None
    with open(history_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    last_timestamp = rows[-1]["run_timestamp"]
    last_rows = [r for r in rows if r["run_timestamp"] == last_timestamp]
    last_rates = {int(r["order"]): float(r["detection_rate"]) for r in last_rows}
    last_means = {int(r["order"]): float(r["mean_score"]) for r in last_rows}
    last_seed = int(last_rows[0]["seed"])
    last_threshold = float(last_rows[0]["threshold"])
    return (last_seed, last_threshold, tuple(
        (order, round(last_rates[order], 10), round(last_means[order], 10))
        for order in sorted(last_rates)
    ))


def log_run(run_timestamp, seed, setup, rates, stats, threshold, cis, permutation_result,
            history_path=HISTORY_FILE, report=print):
    """Append one row per order for this run to the history CSV, unless this run's
    numbers are an exact repeat of the last logged run (same seed, same result) - that
    happens with --seed or the fixed-seed default, and a repeat carries no new
    information, so it is reported but not written as a duplicate row."""
    quarantine_if_schema_changed(history_path, HISTORY_FIELDS)
    if row_fingerprint(seed, rates, stats, threshold) == last_run_fingerprint(history_path):
        report(note("note: identical to the last logged run (same seed, same result) - "
                     "not duplicated in the history CSV."))
        return
    observed_gap, p_value = permutation_result
    is_new_file = not history_path.exists()
    with open(history_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if is_new_file:
            writer.writeheader()
        for order in sorted(rates):
            s = stats[order]
            ci_low, ci_high = cis[order]
            writer.writerow({
                "run_timestamp": run_timestamp,
                "seed": seed,
                "setup": setup,
                "order": order,
                "difficulty": ORDER_DIFFICULTY.get(order, ""),
                "passages_per_order": PASSAGES_PER_ORDER,
                "passage_length": PASSAGE_LENGTH,
                "threshold": threshold,
                "detection_rate": rates[order],
                "rate_ci_low": ci_low,
                "rate_ci_high": ci_high,
                "mean_score": s["mean"],
                "median_score": s["median"],
                "stdev": s["stdev"],
                "gap_to_threshold": s["gap_to_threshold"],
                "permutation_p_value": p_value,
                "significant_at_alpha_05": p_value < ALPHA,
            })


def load_history(history_path=HISTORY_FILE):
    """Every row ever logged, read back from the CSV, each value cast to its real type."""
    if not history_path.exists():
        return []
    with open(history_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["seed"] = int(row["seed"])
        row["order"] = int(row["order"])
        row["passages_per_order"] = int(row["passages_per_order"])
        row["passage_length"] = int(row["passage_length"])
        for key in ("threshold", "detection_rate", "rate_ci_low", "rate_ci_high", "mean_score",
                    "median_score", "stdev", "gap_to_threshold", "permutation_p_value"):
            row[key] = float(row[key])
        row["significant_at_alpha_05"] = row["significant_at_alpha_05"] == "True"
    return rows


# ============================================================================
# Plotting
# ============================================================================

def plot_history(history_rows, out_path, setup=None):
    """Detection rate per order across every run logged so far, one line per order,
    run number on the x-axis, so progress across repeated train-and-test runs is visible."""
    import matplotlib.pyplot as plt

    # one setup per figure: a line across two setups would compare different experiments
    if setup is not None:
        history_rows = [row for row in history_rows if row.get("setup") == setup]
    if not history_rows:
        return

    timestamps = sorted(set(row["run_timestamp"] for row in history_rows))
    run_index = {timestamp: i + 1 for i, timestamp in enumerate(timestamps)}

    by_order = {}
    for row in history_rows:
        by_order.setdefault(row["order"], []).append(row)

    fig, ax = plt.subplots()
    for order in sorted(by_order):
        rows = sorted(by_order[order], key=lambda r: run_index[r["run_timestamp"]])
        xs = [run_index[r["run_timestamp"]] for r in rows]
        ys = [r["detection_rate"] for r in rows]
        label = f"order {order} ({ORDER_DIFFICULTY.get(order, '')})"
        ax.plot(xs, ys, marker="o", label=label)
    ax.axhline(FALSE_POSITIVE_RATE, linestyle="--", color="grey",
               label=f"{FALSE_POSITIVE_RATE:.0%} human false-positive rate")
    ax.set_xlabel("run number")
    ax.set_ylabel("detection rate")
    ax.set_title(f"Markov-Generator detection rate across runs, by order ({setup or 'all setups'})")
    ax.set_xticks(sorted(run_index.values()))
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_detection_by_order(rates, cis, out_path, title, note, references=None, y_top=10):
    """Detection rate per order, as percentages on a y-axis zoomed to 0 to 10 percent.

    Zoomed because every rate measured so far is under 3 percent: on a 0 to 100 axis
    the points sit on the axis line and nothing can be read off them. Title and
    out_path are arguments so one training condition per file can share this code.
    references is {label: (rate, colour)} drawn as dotted horizontal lines, for comparing
    the generators against real LLMs. y_top of None lets the axis fit the data instead.
    """
    import matplotlib.pyplot as plt

    orders = sorted(rates)
    values = [100 * rates[n] for n in orders]

    # errorbar wants distances from the point, not the interval edges themselves
    lower = [values[i] - 100 * cis[n][0] for i, n in enumerate(orders)]
    upper = [100 * cis[n][1] - values[i] for i, n in enumerate(orders)]

    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.errorbar(orders, values, yerr=[lower, upper], fmt="o-", capsize=5,
                label="detection rate with 95% bootstrap CI")

    # offset by the bar length so the label clears the whisker, not the point
    for order, value, up in zip(orders, values, upper):
        ax.annotate(f"{value:.1f}%", xy=(order, value + up), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=10)

    ax.axhline(100 * FALSE_POSITIVE_RATE, linestyle="--", color="tab:red",
               label=f"{FALSE_POSITIVE_RATE:.0%} of humans falsely flagged (threshold)")
    ax.set_xlabel("Markov order n")
    ax.set_ylabel("detection rate (%)")
    ax.set_title(title)
    ax.set_xticks(orders)
    for label, (rate, color) in sorted((references or {}).items(), key=lambda kv: -kv[1][0]):
        ax.axhline(100 * rate, linestyle=":", linewidth=1.6, color=color,
                   label=f"{label} ({100 * rate:.1f}%)")

    if y_top is None:
        ax.set_ylim(bottom=0)
    else:
        ax.set_ylim(0, y_top)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=9,
              frameon=False)

    # conditions printed on the figure so it can be read without the console output
    fig.text(0.5, 0.015, note, ha="center", fontsize=9, color="dimgray")

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.subplots_adjust(right=0.68)
    fig.savefig(out_path)
    plt.close(fig)


def plot_score_by_order(stats, threshold, out_path):
    """Mean bigram score per order against the detection threshold, so a flat or
    rising detection rate can be read against how close the scores sit to the line."""
    import matplotlib.pyplot as plt

    orders = sorted(stats)
    means = [stats[n]["mean"] for n in orders]
    stdevs = [stats[n]["stdev"] for n in orders]
    fig, ax = plt.subplots()
    ax.errorbar(orders, means, yerr=stdevs, marker="o", capsize=4, label="mean generated-passage score")
    ax.axhline(threshold, linestyle="--", color="tab:red", label="detection threshold")
    ax.set_xlabel("Markov order n")
    ax.set_ylabel("bigram score (log-probability per word)")
    ax.set_title("Generated-passage score vs Markov order, against the detection threshold")
    ax.set_xticks(orders)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ============================================================================
# CLI: flags, seed resolution, interactive prompt
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Markov text at orders 1..4 and score it with the bigram detector.")
    parser.add_argument("--setup", choices=SETUPS, default="heldout",
                        help="which text the detector and the generator come from "
                             "(default: heldout, the three non-overlapping groups)")
    parser.add_argument("--seed", type=int, default=None,
                         help=f"fixed seed, for a reproducible run (default without this flag "
                              f"and without --train: the bundled seed, {SEED})")
    parser.add_argument("--train", action="store_true",
                         help="use a new random seed, so this run is an independent trial "
                              "instead of repeating the same one (skips the interactive prompt)")
    return parser.parse_args()


def new_random_seed():
    return random.SystemRandom().randrange(2**32)


def resolve_seed(args):
    """--seed always wins (not a train run: no loop offered afterwards). --train always
    picks a fresh random seed (a train run: loop offered). With neither flag and a real
    terminal attached, ask; with neither flag and no terminal (e.g. piped output, a CI
    run), fall back to the bundled fixed seed rather than block.

    Returns (seed, seed_note, is_train): is_train marks a run that came from --train or
    choosing 't' at the prompt, the only case where "keep training?" gets offered after."""
    if args.seed is not None:
        return args.seed, f"fixed seed {args.seed} (--seed)", False
    if args.train:
        seed = new_random_seed()
        return seed, f"new random seed {seed} (--train)", True
    if sys.stdin.isatty():
        choice = input(
            "Run current script with the fixed seed (reproducible), "
            "or train with a new random seed? [r/t]: "
        ).strip().lower()
        if choice.startswith("t"):
            seed = new_random_seed()
            return seed, f"new random seed {seed} (chose 'train')", True
        return SEED, f"fixed seed {SEED} (chose 'run')", False
    return SEED, f"fixed seed {SEED} (no terminal attached, defaulted to the reproducible run)", False


def keep_training():
    """Ask whether to run another independent training round, only when a real terminal
    is attached (never blocks a piped or scripted run)."""
    if not sys.stdin.isatty():
        return False
    choice = input("Keep training (run another round with a new random seed)? [y/n]: ").strip().lower()
    return choice.startswith("y")


# ============================================================================
# Main: run the pipeline, print the report, log and plot
# ============================================================================

def run_once(seed, seed_note, groups, model, threshold, training_text, setup):
    """One full generate-score-report-log round for a given seed. Returns whether
    H1 passed, for the caller's exit code."""
    print(f"seed for this run: {seed_note}")
    print()
    rng = random.Random(seed)

    print("=== PROGRESS ===")
    # heldout sweeps every length, same-text keeps to the single length it always used
    lengths = sorted(groups["limits"]) if setup == "heldout" else (PASSAGE_LENGTH,)
    sweep_scores = markov_scores_by_length(model, training_text, lengths, rng, report=print)
    scores = {order: sweep_scores[order, PASSAGE_LENGTH] for order in ORDERS}
    print()
    rates = detection_rate_by_order(scores, threshold)
    stats = score_stats_by_order(scores, threshold)
    flags = flagged_by_order(scores, threshold)
    cis = {order: bootstrap_ci(flags[order], rng) for order in sorted(flags)}

    # ---- results table ----
    print("=== RESULTS ===")
    print(f"setup: {highlight(setup)}   detector: {len(groups['model'])} human reviews   "
          f"threshold: {len(groups['threshold'])} human reviews   "
          f"generator: {sum(r['source'] == 'human' for r in groups['check']) or len(groups['model'])} "
          f"human reviews")
    print(f"threshold: {highlight(f'{threshold:.4f}')}   "
          f"passages per order: {PASSAGES_PER_ORDER} x {PASSAGE_LENGTH} words")
    print()
    print(f"{'order':>6} | {'difficulty':>10} | {'detection rate':>14} | {'95% CI':>15} "
          f"| {'mean score':>11} | {'stdev':>7}")
    for n in sorted(rates):
        s = stats[n]
        ci_low, ci_high = cis[n]
        print(f"{n:>6} | {ORDER_DIFFICULTY.get(n, ''):>10} | {highlight(f'{rates[n]:>13.1%}')} "
              f"| {f'[{ci_low:.1%}, {ci_high:.1%}]':>15} "
              f"| {s['mean']:>11.4f} | {s['stdev']:>7.4f}")
    print()

    min_order, max_order = min(rates), max(rates)
    observed_gap, p_value = permutation_test_rate_drop(flags[min_order], flags[max_order], rng)
    significant = p_value < ALPHA

    # ---- significance test ----
    print(f"=== SIGNIFICANCE (order {min_order} vs order {max_order}) ===")
    print(f"gap = {observed_gap:+.1%}   p-value = {highlight(f'{p_value:.4f}')}   "
          f"significant at alpha={ALPHA}: "
          + (pass_fail("YES", True) if significant else pass_fail("NO", False)))
    print()

    # ---- verdict ----
    passed = check_h1(rates)
    print("=== VERDICT ===")
    print("H0: detection rate is the same for every order.  H1: detection rate falls as n rises.")
    print(pass_fail("PASS", True) if passed else pass_fail("FAIL", False))
    print()

    # ---- bottom line ----
    print("=== BOTTOM LINE ===")
    if passed and significant:
        print("Hypothesis held up, and the permutation test says it is unlikely to be chance:")
        print("the higher the order, the less often the Markov-Generator got caught.")
    elif passed and not significant:
        print("The rate fell as order rose, but the permutation test says the drop is")
        print(note("not statistically significant") + " at this sample size: treat as "
              "inconclusive, consider more passages per order.")
    elif not passed and significant:
        print("Hypothesis did NOT hold up, and the permutation test says this reversal is")
        print("unlikely to be chance: higher order is not getting harder to catch here.")
    else:
        print("The rate did not fall monotonically with order, but the permutation test found")
        print(note("the gap is not statistically significant") + ": report this as "
              "inconclusive, not as evidence against H1.")

    # ---- log + plot ----
    run_timestamp = datetime.now(timezone.utc).isoformat()
    log_run(run_timestamp, seed, SETUP_LABEL[setup], rates, stats, threshold, cis,
            (observed_gap, p_value))
    history_rows = load_history()

    run_note = (f"{PASSAGES_PER_ORDER} passages x {PASSAGE_LENGTH} words per order, "
                f"seed {seed}")

    if setup == "same-text":
        rate_plot = FIGURES_DIR / "markov_rq2_before_same_text.png"
        plot_detection_by_order(rates, cis, rate_plot,
                                "RQ2 (before): Markov trained on the same human text as the detector",
                                run_note)
    else:
        rate_plot = FIGURES_DIR / "markov_rq2_after_heldout.png"
        sweep = rates_from_scores(sweep_scores, groups["limits"], rng)

        print()
        print("=== DETECTION RATE BY ORDER AND LENGTH (held-out training text) ===")
        print(f"{'order':>6} | " + " | ".join(f"{length:>16}" for length in lengths))
        for order in ORDERS:
            cells = [f"{sweep[order, length][0]:>5.1%} "
                     f"[{sweep[order, length][1][0]:.1%}, {sweep[order, length][1][1]:.1%}]".rjust(16)
                     for length in lengths]
            print(f"{order:>6} | " + " | ".join(cells))

        print()
        print(f"LLM detection rates at {PASSAGE_LENGTH} words, same check group, place '{PLACE}':")
        for key in LLMS:
            print(f"  {LLM_NAMES[key]:<20} {groups['llm_rates'][key]:>6.1%}")

        references = {LLM_NAMES[key]: (groups["llm_rates"][key], LLM_COLORS[key]) for key in LLMS}
        plot_detection_by_order(rates, cis, rate_plot,
                                "RQ2 (after): Markov trained on human text the detector never saw",
                                run_note, references=references, y_top=None)

    score_plot = FIGURES_DIR / "markov_score_by_order.png"
    plot_score_by_order(stats, threshold, score_plot)
    history_plot = FIGURES_DIR / "markov_detection_history.png"
    plot_history(history_rows, history_plot, SETUP_LABEL[setup])

    print()
    print(f"run logged to {HISTORY_FILE.resolve()} ({len(history_rows)} rows total, "
          f"{len(set(r['run_timestamp'] for r in history_rows))} runs so far)")
    print(f"plots: {rate_plot.name}, {score_plot.name}, {history_plot.name} "
          f"in {FIGURES_DIR.resolve()}")

    return passed


def main():
    args = parse_args()
    by_split = load_reviews()
    if not by_split["test"] or not by_split["calibration"]:
        print(pass_fail("FAIL", False) + ": missing human reviews in the test or calibration "
              "split, nothing to run")
        sys.exit(1)

    if args.setup == "same-text":
        # the original path: detector and generator both from the test-split humans
        model = count_bigrams(by_split["test"])
        threshold = detection_threshold(model, by_split["calibration"])
        training_text = " ".join(by_split["test"])
        groups = {"model": by_split["test"], "threshold": by_split["calibration"],
                  "check": [], "limits": {PASSAGE_LENGTH: threshold}, "llm_rates": {}}
    else:
        # three groups that do not overlap, so nothing is tested on text it was built from
        model, model_reviews, threshold_reviews, check_reviews = build_heldout_groups()
        threshold_scored = score_reviews(threshold_reviews, model)
        limits = thresholds_per_length(threshold_scored)
        threshold = limits[PASSAGE_LENGTH]
        training_text = " ".join(r["text"] for r in check_reviews if r["source"] == "human")

        # the same three LLMs on the same check group, for the reference lines
        check_scored = score_reviews(check_reviews, model)
        llm_rates, _ = detection_rates(threshold_scored, check_scored, LLMS, PLACE, PASSAGE_LENGTH)
        groups = {"model": model_reviews, "threshold": threshold_reviews, "check": check_reviews,
                  "limits": limits, "llm_rates": llm_rates}

    seed, seed_note, is_train = resolve_seed(args)
    passed = run_once(seed, seed_note, groups, model, threshold, training_text, args.setup)

    while is_train and keep_training():
        print()
        print("=" * 60)
        print()
        seed = new_random_seed()
        passed = run_once(seed, f"new random seed {seed} (--train, another round)",
                           groups, model, threshold, training_text, args.setup)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
