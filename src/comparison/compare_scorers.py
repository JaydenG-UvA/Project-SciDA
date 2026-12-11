"""Runs the team's text scorers side by side on the same reviews and plots the results.

Each scorer takes a text and returns one number saying how human-like it looks. The
scorers were written separately and do not share a scale, so this does not force them
onto one metric. It runs each on the same inputs, reports what each produced, and plots
them next to each other so the differences are visible.

A scorer that fails to run is reported with its error rather than skipped silently,
so a missing column is never mistaken for a result.

Run:
    python3 src/comparison/compare_scorers.py
    python3 src/comparison/compare_scorers.py --sample 200   # fewer reviews, faster
"""
import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "markov"))

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

SOURCES = ("human", "gpt4o", "claude", "gemini")


# ============================================================================
# Loading the shared input: the same reviews for every scorer
# ============================================================================

def load_reviews_by_source(sample_per_source=None):
    """{source: [text, ...]} from the processed sample, optionally capped per source
    so every scorer sees the same inputs in the same order."""
    import csv

    data_file = REPO_ROOT / "data" / "processed" / "peer_reviews_sample.csv"
    by_source = {source: [] for source in SOURCES}
    with open(data_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["source"] in by_source:
                by_source[row["source"]].append({"text": row["text"], "split": row["split"]})
    if sample_per_source:
        by_source = {source: texts[:sample_per_source] for source, texts in by_source.items()}
    return by_source


def add_markov_sources(by_source, orders=(1, 4), seed=202627, report=print):
    """Add Markov-generated passages to the inputs as extra "authors", so the scorers
    rate them on the same axis as the human and LLM reviews.

    The Markov generator writes text rather than scoring it, so it cannot be a third
    scorer column. Putting its output in as a source is what makes it comparable: it
    answers the plan's RQ2 question of where the LLMs sit relative to Markov text."""
    import random

    from markov import generate, ngram_conditional_frequencies, tokenize

    human_text = " ".join(r["text"] for r in by_source["human"] if r["split"] == "test")
    if not human_text:
        report("  no human test-split text to train the Markov generator on, skipping")
        return by_source

    count = len(by_source["human"]) or 150
    length = 200
    rng = random.Random(seed)
    tokens = tokenize(human_text)
    for order in orders:
        report(f"  generating {count} Markov passages at order {order}...")
        counts = ngram_conditional_frequencies(tokens, order)
        passages = [generate(counts, order, length, rng) for _ in range(count)]
        by_source[f"markov-n{order}"] = [{"text": p, "split": "generated"} for p in passages]
    return by_source


# ============================================================================
# The scorers, each wrapped so a failure is reported rather than fatal
# ============================================================================

def scorer_bigram(by_source):
    """The bigram detector (src/bigram_score.py): average log-probability per word
    under a bigram model trained on human reviews. Higher (closer to 0) means more
    human-like."""
    from bigram_score import bigram_score, count_bigrams

    human_train = [r["text"] for r in by_source["human"] if r["split"] == "test"]
    if not human_train:
        raise ValueError("no human reviews in the test split to train on")
    model = count_bigrams(human_train)
    return {source: [s for s in (bigram_score(r["text"], model) for r in reviews) if s is not None]
            for source, reviews in by_source.items()}


def scorer_ngram_counting(by_source):
    """Teammate's n-gram transition scorer (src/ngram_counting/ngram_count.py): mean
    transition probability across the text, using pre-built pickled dictionaries.

    Imported function-by-function rather than as a module: that file runs its whole
    pipeline at import time (no __main__ guard) and uses paths relative to its own
    directory, so importing it directly would execute and fail."""
    import pickle
    import re

    def tokenize(text):
        return re.findall(r"[a-z']+", text.lower())

    def ngram_conditional_frequencies(tokens, n):
        counts = {}
        for i in range(len(tokens) - n):
            state = tuple(tokens[i:i + n])
            row = counts.setdefault(state, {})
            row[tokens[i + n]] = row.get(tokens[i + n], 0) + 1
        return counts

    def frequency_to_percent(transitions, state, next_word):
        # Two deviations from the upstream version, both needed to get numbers out of
        # the shipped dictionaries:
        # 1. Upstream indexes transitions[state] directly and raises KeyError on any
        #    state it never saw while training. Unseen states are normal on real test
        #    text, so they score 0 here instead of crashing the comparison.
        # 2. The pickled dictionaries store next-word keys with literal quotes around
        #    them ("'custom'" rather than 'custom'), so the plain word is looked up in
        #    both spellings rather than silently missing every time.
        row = transitions.get(state)
        if not row:
            return 0.0
        count = row.get(next_word, row.get(f"'{next_word}'", 0))
        return count / sum(row.values())

    def score_text(tokens, transitions):
        if len(tokens) < 2:
            return None
        total = sum(frequency_to_percent(transitions, (tokens[i],), tokens[i + 1])
                     for i in range(len(tokens) - 1))
        return total / (len(tokens) - 1)

    dict_path = REPO_ROOT / "src" / "ngram_counting" / "ngram_dictionaries" / "claude_dict.pkl"
    with open(dict_path, "rb") as f:
        transitions = pickle.load(f)

    return {source: [s for s in (score_text(tokenize(r["text"]), transitions) for r in reviews)
                      if s is not None]
            for source, reviews in by_source.items()}


SCORERS = {
    "bigram_score": scorer_bigram,
    "ngram_counting": scorer_ngram_counting,
}


def run_scorers(by_source, report=print):
    """{name: {"scores": {...}} or {"error": "..."}} - every scorer attempted, each
    failure captured with its message so the report can state what did not run."""
    results = {}
    for name, scorer in SCORERS.items():
        report(f"running {name}...")
        try:
            results[name] = {"scores": scorer(by_source)}
            report(f"  {name}: ok")
        except Exception as exc:
            results[name] = {"error": f"{type(exc).__name__}: {exc}",
                              "traceback": traceback.format_exc()}
            report(f"  {name}: FAILED ({type(exc).__name__}: {exc})")
    return results


# ============================================================================
# Reporting and plotting
# ============================================================================

def print_summary(results):
    import statistics

    for name, result in results.items():
        print()
        print(f"--- {name} ---")
        if "error" in result:
            print(f"did not run: {result['error']}")
            continue
        print(f"{'source':>12} | {'n':>5} | {'mean':>10} | {'median':>10} | {'stdev':>9}")
        for source, scores in result["scores"].items():
            if not scores:
                print(f"{source:>12} | {0:>5} | {'-':>10} | {'-':>10} | {'-':>9}")
                continue
            stdev = statistics.stdev(scores) if len(scores) > 1 else 0.0
            print(f"{source:>12} | {len(scores):>5} | {statistics.fmean(scores):>10.4f} "
                  f"| {statistics.median(scores):>10.4f} | {stdev:>9.4f}")


def plot_comparison(results, out_path):
    """One panel per scorer that ran: score distribution per source, so the scorers can
    be read side by side without putting their different scales on one axis."""
    import matplotlib.pyplot as plt

    working = {name: r["scores"] for name, r in results.items() if "scores" in r}
    if not working:
        return None

    fig, axes = plt.subplots(1, len(working), figsize=(8 * len(working), 5), squeeze=False)
    for ax, (name, scores_by_source) in zip(axes[0], working.items()):
        labels = [s for s in scores_by_source if scores_by_source.get(s)]
        data = [scores_by_source[s] for s in labels]
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_title(f"{name}\nscore distribution by author")
        ax.set_ylabel("score")
        ax.set_xlabel("who wrote the text")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=None,
                         help="reviews per source (default: all of them)")
    parser.add_argument("--no-markov", action="store_true",
                         help="skip adding Markov-generated passages as extra sources")
    args = parser.parse_args()

    by_source = load_reviews_by_source(args.sample)
    if not args.no_markov:
        print("=== GENERATING MARKOV TEXT ===")
        by_source = add_markov_sources(by_source)
        print()

    print("=== INPUT ===")
    for source, reviews in by_source.items():
        print(f"{source:>12}: {len(reviews)} texts")
    print()

    print("=== RUNNING SCORERS ===")
    results = run_scorers(by_source)

    print()
    print("=== RESULTS ===")
    print_summary(results)

    plot_path = plot_comparison(results, OUTPUT_DIR / "scorer_comparison.png")
    print()
    if plot_path:
        print(f"plot saved to {plot_path.resolve()}")
    else:
        print("no scorer produced results, nothing to plot")

    failed = [name for name, r in results.items() if "error" in r]
    if failed:
        print(f"scorers that did not run: {', '.join(failed)}")


if __name__ == "__main__":
    main()
