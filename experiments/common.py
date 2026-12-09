import csv

from statsmodels.stats.proportion import proportion_confint

SHORT = [30, 50] # query lengths where methods differ

# how each method and mutation level is named in the report
METHOD_NAMES = {
    "baseline": "Baseline",
    "seeds_only": "Seeds only",
    "score_only": "Scores only",
    "ours": "Ours",
    "exact": "Exact search",
}
LEVEL_NAMES = {"none": "no mutations", "few": "with mutations"}


# ---------- READING ----------

def load_rows(path):
    """Every row of a CSV file, as a list of dicts."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    return rows


def select(rows, method, length, level=None):
    """The rows of one method at one query length, for one mutation level (None = both)."""
    chosen = []
    for row in rows:
        if row["method"] == method and int(row["length"]) == length:
            if level is None or row["level"] == level:
                chosen.append(row)

    return chosen


# ---------- COUNTING ----------

def count_correct(rows):
    """How many of these rows are correct."""
    correct = 0
    for row in rows:
        correct += int(row["correct"])

    return correct


def wilson(correct, total):
    """95% Wilson interval for a fraction correct, in percent."""
    low, high = proportion_confint(correct, total, alpha=0.05, method="wilson")

    return 100 * low, 100 * high


# ---------- PAIRING THE QUERIES ----------

def outcomes(rows, method, lengths):
    """1 if the method got the query right, else 0, for every query of these lengths.
    Keyed by (level, length, query_id), so two methods line up query by query."""
    right = {}
    for row in rows:
        if row["method"] == method and int(row["length"]) in lengths:
            right[(row["level"], row["length"], row["query_id"])] = int(row["correct"])

    return right


def pair_counts(right_a, right_b):
    """How many queries only A got right, and how many only B got right."""
    only_a = 0
    only_b = 0
    for key in right_a:
        if right_a[key] == 1 and right_b[key] == 0:
            only_a += 1
        if right_a[key] == 0 and right_b[key] == 1:
            only_b += 1

    return only_a, only_b


def agree_counts(right_a, right_b):
    """How many queries both got right, and how many both got wrong."""
    both_right = 0
    both_wrong = 0
    for key in right_a:
        if right_a[key] == 1 and right_b[key] == 1:
            both_right += 1
        if right_a[key] == 0 and right_b[key] == 0:
            both_wrong += 1

    return both_right, both_wrong


# ---------- PRINTING ----------

def condition_name(level, length):
    """How a condition is named in the report, e.g. '30 letters, with mutations'."""
    return f"{length} letters, {LEVEL_NAMES[level]}"


def print_table(title, header, rows):
    """Print a title, then a Markdown table: copy the table and use Google Docs'
    "Paste from Markdown". Columns are padded so it also reads well in the terminal."""
    widths = []
    for c in range(len(header)):
        width = len(header[c])
        for row in rows:
            width = max(width, len(row[c]))
        widths.append(width)

    print(title)
    print()
    line = "|"
    for c in range(len(header)):
        line += " " + header[c].ljust(widths[c]) + " |"
    print(line)

    line = "|"
    for c in range(len(header)):
        line += "-" * (widths[c] + 2) + "|"
    print(line)

    for row in rows:
        line = "|"
        for c in range(len(row)):
            line += " " + row[c].ljust(widths[c]) + " |"
        print(line)