"""How many passages per order the RQ2 test needs.

Draws flagged/not-flagged outcomes from two assumed rates, runs the same permutation
test as markov_detection.py, and counts how often it comes back significant. That
share is the power.

The rates passed in are a choice made before the run. Feeding back rates observed in
an earlier inconclusive run sizes the next run to detect that run's noise.

Run:
    python3 src/markov/sample_size.py grid                 power over gaps x sizes
    python3 src/markov/sample_size.py grid --replot        redraw without simulating
    python3 src/markov/sample_size.py power --rate-low 0.10 --rate-high 0.05 -n 300
    python3 src/markov/sample_size.py needed --rate-low 0.10 --rate-high 0.05
    python3 src/markov/sample_size.py curve --rate-low 0.10 --rate-high 0.05
"""
import argparse
import csv
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from markov_detection import ALPHA, permutation_test_rate_drop  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parent.parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
GRID_FILE = RESULTS_DIR / "markov_sample_size_grid.csv"
GRID_FIELDS = ["run_timestamp", "seed", "trials", "permutations", "alpha",
                "baseline_rate", "gap", "rate_high", "passages_per_order", "power"]

DEFAULT_TRIALS = 300        # simulated experiments per power estimate
DEFAULT_PERMUTATIONS = 500  # permutations inside each simulated experiment
DEFAULT_TARGET_POWER = 0.80
CANDIDATE_SIZES = (100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000)

# Grid baseline: the rate at the lowest order, held fixed while the gap varies. 10% is
# a design choice, twice the project's fixed 5% false-positive rate, i.e. the weakest
# case where the detector beats its own error floor.
GRID_BASELINE_RATE = 0.10
GRID_GAPS = (0.01, 0.02, 0.03, 0.05, 0.075)   # absolute drop from the baseline rate
GRID_SIZES = (100, 200, 300, 500, 1000, 2000)


# ============================================================================
# Simulation
# ============================================================================

def simulate_flags(rate, n, rng):
    """n flagged/not-flagged outcomes drawn from a true detection rate."""
    return [rng.random() < rate for _ in range(n)]


def estimate_power(rate_low, rate_high, n, rng, trials=DEFAULT_TRIALS,
                    n_perm=DEFAULT_PERMUTATIONS, alpha=ALPHA, report=lambda msg: None):
    """Share of simulated experiments where the test comes back significant.

    rate_low is the rate at the lowest Markov order, rate_high at the highest. H1
    expects rate_low > rate_high, so only a gap in that direction counts as detected."""
    detected = 0
    for trial in range(trials):
        flags_low = simulate_flags(rate_low, n, rng)
        flags_high = simulate_flags(rate_high, n, rng)
        _, p_value = permutation_test_rate_drop(flags_low, flags_high, rng, n_perm=n_perm)
        if p_value < alpha:
            detected += 1
    return detected / trials


def find_needed_size(rate_low, rate_high, rng, target_power=DEFAULT_TARGET_POWER,
                      sizes=CANDIDATE_SIZES, trials=DEFAULT_TRIALS, report=print):
    """The smallest candidate size reaching target_power, with the power measured at
    every size tried. Returns (needed_size or None, {size: power})."""
    powers = {}
    for n in sizes:
        report(f"  testing {n} passages per order...")
        power = estimate_power(rate_low, rate_high, n, rng, trials=trials, report=report)
        powers[n] = power
        report(f"    power at n={n}: {power:.0%}")
        if power >= target_power:
            return n, powers
    return None, powers


# ============================================================================
# Plot
# ============================================================================

def format_duration(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, seconds = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def power_grid(baseline_rate, gaps, sizes, rng, trials=DEFAULT_TRIALS,
                n_perm=DEFAULT_PERMUTATIONS, report=print):
    """{(gap, size): power} over every combination, so the conclusion does not rest on
    one guessed effect size.

    The ETA is a flat average of the cells done so far. Larger sizes cost more, so it
    drifts within a row and corrects at each row boundary."""
    grid = {}
    total_cells = len(gaps) * len(sizes)
    done = 0
    started = time.monotonic()

    for gap in gaps:
        rate_high = max(0.0, baseline_rate - gap)
        for size in sizes:
            cell_started = time.monotonic()
            grid[(gap, size)] = estimate_power(baseline_rate, rate_high, size, rng,
                                                trials=trials, n_perm=n_perm)
            done += 1
            elapsed = time.monotonic() - started
            remaining = (elapsed / done) * (total_cells - done)
            report(f"  [{done:>2}/{total_cells}] {done / total_cells:>4.0%}  "
                   f"gap {gap:>5.1%}  n={size:<5} "
                   f"power {grid[(gap, size)]:>4.0%}  "
                   f"({format_duration(time.monotonic() - cell_started)} this cell, "
                   f"{format_duration(elapsed)} elapsed, ~{format_duration(remaining)} left)")
    return grid


def save_grid(grid, baseline_rate, seed, trials, n_perm=DEFAULT_PERMUTATIONS,
               grid_path=GRID_FILE):
    """Append a grid run to the CSV, one row per (gap, size) pair.

    Each row carries the settings that produced it, since a power number means nothing
    without the assumptions behind it. Appends, so earlier runs stay on record."""
    run_timestamp = datetime.now(timezone.utc).isoformat()
    is_new_file = not grid_path.exists()
    with open(grid_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=GRID_FIELDS)
        if is_new_file:
            writer.writeheader()
        for (gap, size), power in sorted(grid.items()):
            writer.writerow({
                "run_timestamp": run_timestamp,
                "seed": seed,
                "trials": trials,
                "permutations": n_perm,
                "alpha": ALPHA,
                "baseline_rate": baseline_rate,
                "gap": gap,
                "rate_high": max(0.0, baseline_rate - gap),
                "passages_per_order": size,
                "power": power,
            })
    return run_timestamp


def load_grid(grid_path=GRID_FILE, run_timestamp=None):
    """A saved grid read back as ({(gap, size): power}, settings), so a figure can be
    redrawn without rerunning the simulation. Defaults to the most recent run."""
    if not grid_path.exists():
        return None, None
    with open(grid_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, None
    if run_timestamp is None:
        run_timestamp = rows[-1]["run_timestamp"]
    rows = [r for r in rows if r["run_timestamp"] == run_timestamp]
    grid = {(float(r["gap"]), int(r["passages_per_order"])): float(r["power"]) for r in rows}
    settings = {
        "run_timestamp": run_timestamp,
        "seed": int(rows[0]["seed"]),
        "trials": int(rows[0]["trials"]),
        "baseline_rate": float(rows[0]["baseline_rate"]),
    }
    return grid, settings


def smallest_detectable_gap(grid, size, target_power):
    """The smallest gap this size can detect at the target power, or None if none of the
    simulated gaps reach it."""
    reaching = [gap for (gap, n), power in grid.items()
                 if n == size and power >= target_power]
    return min(reaching) if reaching else None


def plot_power_grid(grid, baseline_rate, target_power, out_path):
    """Heatmap of power over effect size x sample size, each cell labelled. Answers
    "what could this experiment have detected" rather than asserting one required N."""
    import matplotlib.pyplot as plt

    gaps = sorted({gap for gap, _ in grid})
    sizes = sorted({size for _, size in grid})
    matrix = [[grid[(gap, size)] for size in sizes] for gap in gaps]

    fig, ax = plt.subplots(figsize=(1.3 * len(sizes) + 3, 0.9 * len(gaps) + 3))
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto", origin="lower")
    ax.set_xticks(range(len(sizes)), [str(s) for s in sizes])
    ax.set_yticks(range(len(gaps)), [f"{g:.1%}" for g in gaps])
    ax.set_xlabel("passages per order")
    ax.set_ylabel("gap to detect (drop from the baseline rate)")
    ax.set_title(f"Power to detect a drop from a {baseline_rate:.0%} baseline rate\n"
                 f"cells at or above {target_power:.0%} are adequately powered")
    for row, gap in enumerate(gaps):
        for col, size in enumerate(sizes):
            power = grid[(gap, size)]
            ax.text(col, row, f"{power:.0%}", ha="center", va="center",
                    color="white" if power < 0.6 else "black",
                    fontweight="bold" if power >= target_power else "normal")
    fig.colorbar(image, ax=ax, label="power")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_power_curve(powers, target_power, rate_low, rate_high, out_path):
    import matplotlib.pyplot as plt

    sizes = sorted(powers)
    values = [powers[n] for n in sizes]
    fig, ax = plt.subplots()
    ax.plot(sizes, values, marker="o", label="estimated power")
    ax.axhline(target_power, linestyle="--", color="tab:red",
               label=f"{target_power:.0%} target power")
    ax.set_xlabel("passages per order")
    ax.set_ylabel("power (chance of detecting the gap)")
    ax.set_title(f"How many passages are needed\ntrue rates: {rate_low:.1%} at the lowest "
                 f"order vs {rate_high:.1%} at the highest")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("power", "needed", "curve", "grid"),
                         help="power: power at one size. needed: smallest size reaching the "
                              "target. curve: power at every candidate size, plus a plot. "
                              "grid: power across a range of gaps and sizes, plus a heatmap "
                              "(the sensitivity analysis for the report).")
    parser.add_argument("--rate-low", type=float, default=None,
                         help="assumed true detection rate at the LOWEST Markov order, "
                              "e.g. 0.10 for 10%% (required except in grid mode)")
    parser.add_argument("--rate-high", type=float, default=None,
                         help="assumed true detection rate at the HIGHEST Markov order "
                              "(required except in grid mode)")
    parser.add_argument("--baseline-rate", type=float, default=GRID_BASELINE_RATE,
                         help=f"grid mode: the rate at the lowest order, held fixed while "
                              f"the gap varies (default {GRID_BASELINE_RATE})")
    parser.add_argument("-n", "--passages", type=int, default=300,
                         help="passages per order (power mode only, default 300)")
    parser.add_argument("--target-power", type=float, default=DEFAULT_TARGET_POWER,
                         help=f"target power for needed mode (default {DEFAULT_TARGET_POWER})")
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS,
                         help=f"simulated experiments per estimate (default {DEFAULT_TRIALS}); "
                              "higher is slower but less jumpy")
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS,
                         help=f"permutations inside each simulated experiment (default "
                              f"{DEFAULT_PERMUTATIONS}); each trial only needs a p < alpha "
                              f"decision, so fewer permutations costs little accuracy")
    parser.add_argument("--seed", type=int, default=202627)
    parser.add_argument("--replot", action="store_true",
                         help="grid mode: redraw the figure and table from the last saved "
                              "grid in the CSV instead of simulating again")
    return parser.parse_args()


def run_grid(args, rng):
    if args.replot:
        grid, settings = load_grid()
        if grid is None:
            print(f"no saved grid in {GRID_FILE}; run without --replot first")
            sys.exit(1)
        print(f"redrawing the saved grid from {settings['run_timestamp']} "
              f"(seed {settings['seed']}, {settings['trials']} trials per cell)")
        print()
        baseline_rate = settings["baseline_rate"]
    else:
        baseline_rate = args.baseline_rate
        print(f"baseline rate at the lowest order: {baseline_rate:.0%}")
        print(f"gaps simulated: {', '.join(f'{g:.1%}' for g in GRID_GAPS)}")
        print(f"sizes simulated: {', '.join(str(s) for s in GRID_SIZES)}")
        print(f"alpha: {ALPHA}   simulated experiments per cell: {args.trials}   "
              f"permutations per experiment: {args.permutations}")
        print()
        print("measuring power across the grid...")
        grid = power_grid(baseline_rate, GRID_GAPS, GRID_SIZES, rng, trials=args.trials,
                           n_perm=args.permutations)
        save_grid(grid, baseline_rate, args.seed, args.trials, n_perm=args.permutations)

    gaps = sorted({gap for gap, _ in grid})
    sizes = sorted({size for _, size in grid})

    print()
    header = f"{'gap':>8} | " + " | ".join(f"{s:>6}" for s in sizes)
    print(header)
    print("-" * len(header))
    for gap in gaps:
        cells = " | ".join(f"{grid[(gap, s)]:>5.0%}" for s in sizes)
        print(f"{gap:>7.1%} | {cells}")

    print()
    print(f"smallest gap detectable at {args.target_power:.0%} power, by size:")
    for size in sizes:
        smallest = smallest_detectable_gap(grid, size, args.target_power)
        if smallest is None:
            print(f"  n={size:>5}: none of the simulated gaps "
                  f"(up to {max(gaps):.1%}) reach {args.target_power:.0%} power")
        else:
            print(f"  n={size:>5}: {smallest:.1%} or larger")

    out_path = plot_power_grid(grid, baseline_rate, args.target_power,
                                FIGURES_DIR / "markov_sample_size_grid.png")
    print()
    if not args.replot:
        print(f"grid saved to {GRID_FILE.resolve()} ({len(grid)} cells)")
    print(f"heatmap saved to {out_path.resolve()}")
    print()
    print("Read this as: pick the gap worth detecting, decided before the run, then read")
    print("across to the smallest size whose power is acceptable. Do not pick the gap")
    print("from an earlier result.")


def main():
    # Progress lines are the point of a long run, so they must appear as they happen
    # rather than sitting in a block buffer until the end.
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    rng = random.Random(args.seed)

    if args.mode == "grid":
        run_grid(args, rng)
        return

    if args.rate_low is None or args.rate_high is None:
        print(f"{args.mode} mode needs both --rate-low and --rate-high.")
        print("If you do not have a defensible value for them, use grid mode instead:")
        print("  python3 src/markov/sample_size.py grid")
        sys.exit(1)

    if args.rate_low <= args.rate_high:
        print(f"note: rate-low ({args.rate_low:.1%}) is not above rate-high "
              f"({args.rate_high:.1%}).")
        print("H1 expects the rate to FALL as order rises, so rate-low should be the "
              "larger one.")
        print("Running anyway: power will be near zero, which is itself the answer.")
        print()

    print(f"assumed true rates: {args.rate_low:.1%} at the lowest order, "
          f"{args.rate_high:.1%} at the highest")
    print(f"gap to detect: {args.rate_low - args.rate_high:+.1%}   "
          f"alpha: {ALPHA}   simulated experiments per estimate: {args.trials}")
    print()

    if args.mode == "power":
        print(f"estimating power at {args.passages} passages per order...")
        power = estimate_power(args.rate_low, args.rate_high, args.passages, rng,
                                trials=args.trials, report=print)
        print()
        print(f"power at n={args.passages}: {power:.0%}")
        print(f"meaning: if the true gap really is {args.rate_low - args.rate_high:+.1%}, "
              f"this test would detect it in about {power:.0%} of runs.")
        if power < args.target_power:
            print(f"that is below the {args.target_power:.0%} target: a real effect this "
                  f"size would be missed most of the time.")
        return

    if args.mode == "needed":
        print(f"searching for the smallest size reaching {args.target_power:.0%} power...")
        needed, powers = find_needed_size(args.rate_low, args.rate_high, rng,
                                           target_power=args.target_power, trials=args.trials)
        print()
        if needed:
            print(f"needed: {needed} passages per order to reach "
                  f"{args.target_power:.0%} power.")
        else:
            best = max(powers.values())
            print(f"no candidate size up to {max(CANDIDATE_SIZES)} reached "
                  f"{args.target_power:.0%} power (best was {best:.0%}).")
            print("A gap this small needs more passages than is practical here, or the "
                  "effect is too small to settle with this test.")
        return

    print("measuring power at every candidate size...")
    powers = {}
    for n in CANDIDATE_SIZES:
        print(f"  testing {n} passages per order...")
        powers[n] = estimate_power(args.rate_low, args.rate_high, n, rng, trials=args.trials)
        print(f"    power at n={n}: {powers[n]:.0%}")
    print()
    print(f"{'passages per order':>19} | {'power':>6}")
    for n in sorted(powers):
        print(f"{n:>19} | {powers[n]:>5.0%}")
    out_path = plot_power_curve(powers, args.target_power, args.rate_low, args.rate_high,
                                 FIGURES_DIR / "markov_sample_size_power.png")
    print()
    print(f"plot saved to {out_path.resolve()}")


if __name__ == "__main__":
    main()
