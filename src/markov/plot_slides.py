"""Figures made for the slides, not part of the analysis.

Nothing in the pipeline imports this. Run it to redraw the slide figures:

    python3 src/markov/plot_slides.py
"""
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from sample_size import simulate_flags  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parent.parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

SPREAD_SIZES = (1, 10, 50, 300)
SPREAD_RATE = 0.04
SPREAD_REPEATS = 2000
SPREAD_SEED = 202627
MARKOV_COLOR = "#2A7F8C"
OTHER_COLOR = "#23344D"


def plot_measured_spread(out_path, rate=SPREAD_RATE, sizes=SPREAD_SIZES,
                         repeats=SPREAD_REPEATS, seed=SPREAD_SEED):
    """Range the middle 95% of measured rates fall in, per sample size, at a known true rate."""
    rng = random.Random(seed)
    fig, ax = plt.subplots(figsize=(8, 3.2))

    for position, n in enumerate(sizes):
        measured = sorted(sum(simulate_flags(rate, n, rng)) / n for _ in range(repeats))
        low = 100 * measured[int(0.025 * repeats)]
        high = 100 * measured[int(0.975 * repeats) - 1]

        color = MARKOV_COLOR if n == max(sizes) else OTHER_COLOR
        ax.barh(position, high - low, left=low, height=0.45, color=color)
        ax.annotate(f"{low:.0f}% to {high:.0f}%", xy=(high, position), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=10, fontweight="bold")

    ax.axvline(100 * rate, linestyle="--", linewidth=1.3, color="tab:red")
    ax.set_ylim(-0.6, len(sizes) - 1 + 0.9)
    ax.text(100 * rate + 1.5, len(sizes) - 1 + 0.45, f"true rate {100 * rate:.0f}%",
            fontsize=9, color="tab:red", va="center")

    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([f"{n} text" if n == 1 else f"{n} texts" for n in sizes], fontsize=10)
    ax.set_title("How many texts do we need? Measured rate with 1 to 300 texts "
                 f"(true rate {100 * rate:.0f}%)", fontsize=11)
    ax.set_xlabel("rate you would measure (%)")
    ax.set_xlim(0, 105)
    ax.grid(axis="x", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    fig.text(0.5, 0.02, f"{repeats} simulated experiments per size, true rate "
                        f"{100 * rate:.0f}%. Bars: where 95% of the measurements landed.",
             ha="center", fontsize=8.5, color="dimgray")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    print(plot_measured_spread(FIGURES_DIR / "markov_texts_needed.png"))
