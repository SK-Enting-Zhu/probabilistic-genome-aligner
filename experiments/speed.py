from experiments.run import LENGTHS, METHODS, RESULTS_PATH, INDEX_STATS_PATH
from experiments.common import load_rows, select, METHOD_NAMES, print_table

INDEX_NAMES = {"best_guess": "Best guess", "probabilistic": "Probabilistic"}


# ---------- TIMES ----------

def mean_ms(rows, method, length):
    """Mean time per query in milliseconds, both mutation levels together."""
    chosen = select(rows, method, length)
    seconds = 0.0
    for row in chosen:
        seconds += float(row["seconds"])

    return 1000 * seconds / len(chosen)


# ---------- SPEED AND INDEX COST ----------

def print_times(rows):
    """Mean time per query, by method and query length."""
    header = ["Method"]
    for length in LENGTHS:
        header.append(str(length))

    table = []
    for method in METHODS:
        row = [METHOD_NAMES[method]]
        for length in LENGTHS:
            row.append(f"{mean_ms(rows, method, length):.1f}")
        table.append(row)

    print_table("Mean time per query (ms) by query length, both mutation levels together",
                header, table)


def print_index_cost(index_rows):
    """Size and build time of each index. The best-guess index has exactly one entry per
    genome position, so dividing by its size gives entries per position."""
    header = ["Index", "Entries", "Entries per position", "Build time (s)"]
    per_position = 0
    for row in index_rows:
        if row["index"] == "best_guess":
            per_position = int(row["entries"])

    table = []
    for row in index_rows:
        entries = int(row["entries"])
        table.append([INDEX_NAMES[row["index"]], f"{entries:,}", f"{entries / per_position:.1f}",
                      f"{float(row['build_seconds']):.1f}"])

    print_table("Index size and build time", header, table)


def print_ratios(rows):
    """How many times faster ours is than exact search, and slower than the baseline."""
    header = ["Ratio"]
    for length in LENGTHS:
        header.append(str(length))

    faster = ["Exact search / Ours"]
    slower = ["Ours / Baseline"]
    for length in LENGTHS:
        ours = mean_ms(rows, "ours", length)
        faster.append(f"{mean_ms(rows, 'exact', length) / ours:.0f}x")
        slower.append(f"{ours / mean_ms(rows, 'baseline', length):.1f}x")

    print_table("Speed ratios by query length", header, [faster, slower])


# ---------- MAIN ----------

def main():
    rows = load_rows(RESULTS_PATH)
    index_rows = load_rows(INDEX_STATS_PATH)
    print_times(rows)
    print()
    print_index_cost(index_rows)
    print()
    print_ratios(rows)


if __name__ == "__main__":
    main()
