"""Retired: detection rate across Markov order and text length, pre-split design.

Kept for the record, not part of the reported results. It trains the detector and the
Markov generator on the same test-split humans, which markov_detection.py --setup
heldout no longer does, and it sets the threshold from the processed sample rather
than from held-out papers. Its numbers are not comparable to the reported run.

Replaced by: markov_detection.py --setup heldout for the Markov curves, and
notebooks/detection_results.ipynb for the LLM curves by length.

Run:
    python3 src/markov/length_sweep.py
    python3 src/markov/length_sweep.py --passages 500
    python3 src/markov/length_sweep.py --replot
"""
import argparse
import csv
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from bigram_score import bigram_score, count_bigrams  # noqa: E402
from text_lengths import TARGET_LENGTHS, cut_to_length  # noqa: E402
from markov import generate, ngram_conditional_frequencies, tokenize  # noqa: E402
from markov_detection import (  # noqa: E402
    FALSE_POSITIVE_RATE, ORDERS, ORDER_DIFFICULTY, SEED,
    bootstrap_ci, detection_threshold,
)
from sample_size import format_duration  # noqa: E402

FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
SWEEP_FILE = RESULTS_DIR / "markov_length_sweep.csv"
SWEEP_FIELDS = ["run_timestamp", "seed", "passages_per_cell", "group", "order",
                 "length", "n_scored", "detection_rate", "rate_ci_low", "rate_ci_high",
                 "mean_score", "threshold"]

DEFAULT_PASSAGES = 300
LLM_SOURCES = ("gpt4o", "claude", "gemini")

# Cutting to a length drops every review shorter than it, so long targets measure only
# the unusually long reviews: a different population, not the same one measured longer.
# Below this many surviving texts a cell is reported but not trusted or plotted.
MIN_TRUSTED_N = 200


# ============================================================================
# Measuring
# ============================================================================

def load_all_sources(path=None):
    """{source: [text, ...]} for every source in the processed sample, not just human."""
    import csv as csv_module

    from markov_detection import DATA_FILE

    by_source = {}
    with open(path or DATA_FILE, newline="", encoding="utf-8") as f:
        for row in csv_module.DictReader(f):
            by_source.setdefault(row["source"], []).append(row)
    return by_source


def rate_and_ci(texts, model, threshold, rng):
    """(detection rate, (ci_low, ci_high), mean score, n scored) for a list of texts."""
    scores = [s for s in (bigram_score(t, model) for t in texts) if s is not None]
    if not scores:
        return 0.0, (0.0, 0.0), 0.0, 0
    flags = [s < threshold for s in scores]
    rate = sum(flags) / len(flags)
    return rate, bootstrap_ci(flags, rng), sum(scores) / len(scores), len(scores)


def sweep(model, training_text, by_source, lengths, orders, passages, rng, report=print):
    """{(group, order, length): measurement} for every Markov order at every length,
    plus the human and LLM reviews cut to those same lengths.

    The threshold is recomputed per length: a 50-word text and a 400-word text do not
    score on the same scale, so one global cutoff would make short texts look flagged
    for the wrong reason."""
    results = {}
    tokens = tokenize(training_text)
    counts_by_order = {order: ngram_conditional_frequencies(tokens, order) for order in orders}

    total = len(lengths) * (len(orders) + 1 + len(LLM_SOURCES))
    done = 0
    started = time.monotonic()

    for length in lengths:
        calibration_cut = [cut_to_length(r["text"], length)
                            for r in by_source["human"] if r["split"] == "calibration"]
        calibration_cut = [t for t in calibration_cut if t]
        threshold = detection_threshold(model, calibration_cut)

        groups = {f"markov-n{order}": [generate(counts_by_order[order], order, length, rng)
                                         for _ in range(passages)]
                   for order in orders}
        groups["human"] = [t for t in (cut_to_length(r["text"], length)
                                        for r in by_source["human"] if r["split"] == "test") if t]
        for source in LLM_SOURCES:
            groups[source] = [t for t in (cut_to_length(r["text"], length)
                                           for r in by_source.get(source, [])) if t]

        for group, texts in groups.items():
            order = int(group.split("-n")[1]) if group.startswith("markov-n") else None
            rate, ci, mean_score, n_scored = rate_and_ci(texts, model, threshold, rng)
            results[(group, order, length)] = {
                "detection_rate": rate, "rate_ci_low": ci[0], "rate_ci_high": ci[1],
                "mean_score": mean_score, "n_scored": n_scored, "threshold": threshold,
            }
            done += 1
            elapsed = time.monotonic() - started
            report(f"  [{done:>2}/{total}] {done / total:>4.0%}  len {length:>4}  "
                   f"{group:<12} rate {rate:>5.1%}  n={n_scored:<5} "
                   f"({format_duration(elapsed)} elapsed, "
                   f"~{format_duration((elapsed / done) * (total - done))} left)")
    return results


# ============================================================================
# Saving and loading
# ============================================================================

def save_sweep(results, seed, passages, sweep_path=SWEEP_FILE):
    run_timestamp = datetime.now(timezone.utc).isoformat()
    is_new_file = not sweep_path.exists()
    with open(sweep_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SWEEP_FIELDS)
        if is_new_file:
            writer.writeheader()
        for (group, order, length), measurement in sorted(
                results.items(), key=lambda kv: (kv[0][2], kv[0][0])):
            writer.writerow({"run_timestamp": run_timestamp, "seed": seed,
                              "passages_per_cell": passages, "group": group,
                              "order": order if order is not None else "",
                              "length": length, **measurement})
    return run_timestamp


def load_sweep(sweep_path=SWEEP_FILE, run_timestamp=None):
    if not sweep_path.exists():
        return None, None
    with open(sweep_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, None
    if run_timestamp is None:
        run_timestamp = rows[-1]["run_timestamp"]
    rows = [r for r in rows if r["run_timestamp"] == run_timestamp]
    results = {}
    for row in rows:
        order = int(row["order"]) if row["order"] else None
        results[(row["group"], order, int(row["length"]))] = {
            "detection_rate": float(row["detection_rate"]),
            "rate_ci_low": float(row["rate_ci_low"]),
            "rate_ci_high": float(row["rate_ci_high"]),
            "mean_score": float(row["mean_score"]),
            "n_scored": int(row["n_scored"]),
            "threshold": float(row["threshold"]),
        }
    return results, {"run_timestamp": run_timestamp, "seed": int(rows[0]["seed"]),
                      "passages_per_cell": int(rows[0]["passages_per_cell"])}


# ============================================================================
# Plot
# ============================================================================

def plot_sweep(results, out_path):
    """Detection rate against text length, one line per group, with the Markov orders
    and the real writers on the same axes. Log x-axis because the lengths double."""
    import matplotlib.pyplot as plt

    groups = sorted({group for group, _, _ in results},
                     key=lambda g: (not g.startswith("markov"), g))
    lengths = sorted({length for _, _, length in results})

    fig, ax = plt.subplots(figsize=(9, 6))
    for group in groups:
        xs = [l for l in lengths
               if (group, _order_of(group), l) in results
               and results[(group, _order_of(group), l)]["n_scored"] >= MIN_TRUSTED_N]
        if not xs:
            continue
        ys = [results[(group, _order_of(group), x)]["detection_rate"] for x in xs]
        lows = [results[(group, _order_of(group), x)]["rate_ci_low"] for x in xs]
        highs = [results[(group, _order_of(group), x)]["rate_ci_high"] for x in xs]
        style = "-o" if group.startswith("markov") else "--s"
        label = (f"{group} ({ORDER_DIFFICULTY.get(_order_of(group), '')})"
                  if group.startswith("markov") else group)
        line, = ax.plot(xs, ys, style, label=label)
        ax.fill_between(xs, lows, highs, alpha=0.15, color=line.get_color())

    ax.axhline(FALSE_POSITIVE_RATE, linestyle=":", color="grey",
               label=f"{FALSE_POSITIVE_RATE:.0%} false-positive floor")
    # Log scale because the target lengths double, but with the automatic minor ticks
    # ("6 x 10^1" and friends) turned off: the only x values that exist are the five
    # targets, so any other tick is a value the experiment never measured.
    ax.set_xscale("log")
    ax.set_xticks(lengths)
    ax.set_xticklabels([str(l) for l in lengths])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("text length (words)")
    ax.set_ylabel("detection rate")
    ax.set_title("Detection rate by text length and Markov order\n"
                 "solid: Markov-Generator   dashed: real writers")
    # Fit the axis to the data plus headroom rather than forcing 0-100%: every rate
    # here is under 60%, and a full-height axis flattens the Markov lines into the
    # floor where the gap between them and the 5% line cannot be read.
    highest = max(cell["rate_ci_high"] for cell in results.values()
                   if cell["n_scored"] >= MIN_TRUSTED_N)
    ax.set_ylim(-0.02, min(1.0, highest + 0.08))
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _order_of(group):
    return int(group.split("-n")[1]) if group.startswith("markov-n") else None


# ============================================================================
# CLI
# ============================================================================

def main():
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passages", type=int, default=DEFAULT_PASSAGES,
                         help=f"Markov passages per order per length (default {DEFAULT_PASSAGES})")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--replot", action="store_true",
                         help="redraw from the last saved sweep instead of measuring again")
    args = parser.parse_args()

    if args.replot:
        results, settings = load_sweep()
        if results is None:
            print(f"no saved sweep in {SWEEP_FILE}; run without --replot first")
            sys.exit(1)
        print(f"redrawing the sweep from {settings['run_timestamp']} "
              f"(seed {settings['seed']}, {settings['passages_per_cell']} passages per cell)")
    else:
        rng = random.Random(args.seed)
        by_source = load_all_sources()
        human_train = [r["text"] for r in by_source["human"] if r["split"] == "test"]
        model = count_bigrams(human_train)
        training_text = " ".join(human_train)

        print(f"lengths: {', '.join(str(l) for l in TARGET_LENGTHS)}   "
              f"orders: {', '.join(str(o) for o in ORDERS)}   "
              f"passages per cell: {args.passages}")
        print()
        results = sweep(model, training_text, by_source, TARGET_LENGTHS, ORDERS,
                         args.passages, rng)
        save_sweep(results, args.seed, args.passages)

    print()
    lengths = sorted({length for _, _, length in results})
    groups = sorted({group for group, _, _ in results},
                     key=lambda g: (not g.startswith("markov"), g))
    header = f"{'group':>12} | " + " | ".join(f"{l:>13}" for l in lengths)
    print(header)
    print("-" * len(header))
    for group in groups:
        cells = []
        for length in lengths:
            key = (group, _order_of(group), length)
            if key not in results:
                cells.append(f"{'-':>13}")
                continue
            cell = results[key]
            marker = "!" if cell["n_scored"] < MIN_TRUSTED_N else " "
            cells.append(f"{cell['detection_rate']:>6.1%} n={cell['n_scored']:<4}{marker}")
        print(f"{group:>12} | " + " | ".join(cells))

    thin = sorted({(group, length) for (group, _, length), cell in results.items()
                    if cell["n_scored"] < MIN_TRUSTED_N})
    if thin:
        print()
        print(f"! fewer than {MIN_TRUSTED_N} texts survived the cut, so these cells are not")
        print("  comparable with the others: cutting to a length discards every review")
        print("  shorter than it, so a long target measures only the unusually long")
        print("  reviews rather than the same population at a longer cut.")
        for group, length in thin:
            n = results[(group, _order_of(group), length)]["n_scored"]
            print(f"    {group} at {length} words: n={n}")

    out_path = plot_sweep(results, FIGURES_DIR / "markov_length_sweep_oldsetup.png")
    print()
    if not args.replot:
        print(f"sweep saved to {SWEEP_FILE.resolve()} ({len(results)} cells)")
    print(f"plot saved to {out_path.resolve()} (thin cells omitted)")


if __name__ == "__main__":
    main()
