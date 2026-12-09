import os

import matplotlib
matplotlib.use("Agg")    # draw straight to a file, no window
import matplotlib.pyplot as plt

from experiments.run import LENGTHS, LEVELS, METHODS, RESULTS_PATH
from experiments.common import load_rows, select, count_correct, wilson
from experiments.common import METHOD_NAMES, LEVEL_NAMES, condition_name, print_table

FIGURE_DIR = "experiments/figures" # every picture the experiments make goes here
FIGURE_PATH = FIGURE_DIR + "/figure1.png"

# styling for methods
STYLE = {
    "baseline": ("#f47230", "s"),
    "seeds_only": ("#00b894", "^"),
    "score_only": ("#f2a600", "D"),
    "ours": ("#257de0", "o"),
    "exact": ("#666666", "v"),
}


# ---------- FIGURE 1 ----------

def plot_figure1(rows):
    """% correct against query length: one panel per mutation level, one line per method,
    95% Wilson intervals as error bars."""
    figure, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)

    for p in range(len(LEVELS)):
        level = LEVELS[p]
        ax = axes[p]

        for m in range(len(METHODS)):
            method = METHODS[m]
            colour, marker = STYLE[method]
            xs = []
            ys = []
            below = []
            above = []

            for i in range(len(LENGTHS)):
                chosen = select(rows, method, LENGTHS[i], level)
                correct = count_correct(chosen)
                percent = 100 * correct / len(chosen)
                low, high = wilson(correct, len(chosen))
                xs.append(i + (m - 2) * 0.1)    # nudge sideways so lines on top of each other stay visible
                ys.append(percent)
                below.append(percent - low)
                above.append(high - percent)

            ax.errorbar(xs, ys, yerr=[below, above], label=METHOD_NAMES[method],
                        color=colour, marker=marker, markersize=5, linewidth=1.5,
                        markeredgecolor="white", markeredgewidth=0.8, elinewidth=1, capsize=2)

        ax.set_title(LEVEL_NAMES[level].capitalize(), fontsize=10)
        ax.set_xticks(range(len(LENGTHS)))
        ax.set_xticklabels(LENGTHS)
        ax.set_xlabel("Query length")
        ax.set_ylim(30, 101)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Mapped correctly (%)")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    figure.tight_layout()
    os.makedirs(FIGURE_DIR, exist_ok=True)    # make the folder if it isn't there yet
    figure.savefig(FIGURE_PATH, dpi=300)
    print(f"saved {FIGURE_PATH}")


# ---------- THE NUMBERS BEHIND FIGURE 1 ----------

def print_accuracy(rows):
    """Every point of Figure 1: % correct with its 95% interval, all conditions and methods."""
    header = ["Queries"]
    for method in METHODS:
        header.append(METHOD_NAMES[method])

    table = []
    for level in LEVELS:
        for length in LENGTHS:
            row = [condition_name(level, length)]
            for method in METHODS:
                chosen = select(rows, method, length, level)
                correct = count_correct(chosen)
                low, high = wilson(correct, len(chosen))
                row.append(f"{100 * correct / len(chosen):.1f}% ({low:.0f}-{high:.0f})")
            table.append(row)

    print_table("Accuracy: % mapped correctly (95% Wilson interval), the points of Figure 1",
                header, table)


# ---------- MISSES ----------

def print_misses(rows):
    """Each method's misses in each condition, split into wrong place and no hit."""
    header = ["Queries"]
    for method in METHODS:
        header.append(METHOD_NAMES[method])

    table = []
    for level in LEVELS:
        for length in LENGTHS:
            row = [condition_name(level, length)]
            for method in METHODS:
                wrong_place = 0
                no_hit = 0
                for result in select(rows, method, length, level):
                    if result["found"] == "1" and result["correct"] == "0":
                        wrong_place += 1
                    if result["found"] == "0":
                        no_hit += 1
                row.append(f"{wrong_place} / {no_hit}")
            table.append(row)

    print_table("Misses: wrong place / no hit (out of 200 queries each)", header, table)


# ---------- MAIN ----------

def main():
    rows = load_rows(RESULTS_PATH)
    plot_figure1(rows)
    print()
    print_accuracy(rows)
    print()
    print_misses(rows)


if __name__ == "__main__":
    main()
