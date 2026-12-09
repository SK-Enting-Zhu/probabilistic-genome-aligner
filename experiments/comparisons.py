import math

from statsmodels.stats.contingency_tables import mcnemar

from experiments.run import LENGTHS, RESULTS_PATH
from experiments.common import load_rows, outcomes, pair_counts, agree_counts
from experiments.common import SHORT, METHOD_NAMES, print_table

# the four McNemar comparisons, each (A, B, the question it answers)
COMPARISONS = [
    ("baseline", "score_only", "Do the probabilistic scores help on their own?"),
    ("baseline", "seeds_only", "Does the probabilistic index help on its own?"),
    ("seeds_only", "ours", "Do the scores still help once the index is probabilistic?"),
    ("baseline", "ours", "Does the whole method help?"),
]

CUTOFF = 0.05 / len(COMPARISONS) # Bonferroni correction


# ---------- McNEMAR ----------

def print_mcnemar(rows):
    """One 2x2 contingency table per comparison (each method right or wrong on the same
    queries), with McNemar's p-value in its title."""
    total = len(outcomes(rows, "baseline", LENGTHS))
    print(f"Exact McNemar tests over all {total} queries; significant if p < {CUTOFF}")

    for a, b, question in COMPARISONS:
        right_a = outcomes(rows, a, LENGTHS)
        right_b = outcomes(rows, b, LENGTHS)
        only_a, only_b = pair_counts(right_a, right_b)
        both_right, both_wrong = agree_counts(right_a, right_b)

        # McNemar uses only the queries where the two methods disagree (the off-diagonal cells)
        p = mcnemar([[both_right, only_a], [only_b, both_wrong]], exact=True).pvalue
        if p < 0.001:
            p_text = "p < 0.001"
        else:
            p_text = f"p = {p:.3f}"
        if p < CUTOFF:
            significant = "significant"
        else:
            significant = "not significant"

        name_a = METHOD_NAMES[a]
        name_b = METHOD_NAMES[b]
        header = ["", f"{name_b} right", f"{name_b} wrong", "Total"]
        table = [
            [f"{name_a} right", str(both_right), str(only_a), str(both_right + only_a)],
            [f"{name_a} wrong", str(only_b), str(both_wrong), str(only_b + both_wrong)],
            ["Total", str(both_right + only_b), str(only_a + both_wrong), str(total)],
        ]

        print()
        print_table(f"{name_a} vs {name_b}. {question} Exact McNemar {p_text}, {significant}.",
                    header, table)


# ---------- GAIN BY CONFIDENCE ----------

def confidences(rows, lengths):
    """Mean confidence of every query of these lengths, keyed like outcomes()."""
    confidence = {}
    for row in rows:
        if row["method"] == "ours" and int(row["length"]) in lengths:
            confidence[(row["level"], row["length"], row["query_id"])] = float(row["mean_confidence"])

    return confidence


def paired_gain(only_ours, only_baseline, total):
    """Gain of ours over the baseline in percentage points, with its 95% interval.
    The interval is the one for paired data: both methods ran on the same queries."""
    gain = (only_ours - only_baseline) / total
    spread = math.sqrt(only_ours + only_baseline - (only_ours - only_baseline) ** 2 / total) / total

    return 100 * gain, 100 * (gain - 1.96 * spread), 100 * (gain + 1.96 * spread)


def print_confidence(rows):
    """Baseline vs ours on the short queries, split into equal thirds by mean confidence."""
    right_baseline = outcomes(rows, "baseline", SHORT)
    right_ours = outcomes(rows, "ours", SHORT)
    confidence = confidences(rows, SHORT)

    # cut points: a third of the queries have confidence below low_cut, a third at or above high_cut
    values = sorted(confidence.values())
    low_cut = values[len(values) // 3]
    high_cut = values[2 * len(values) // 3]

    # each group is (name, lowest confidence in it, first confidence not in it);
    # 1.01 makes sure the most confident query lands in the top group
    groups = [("Lowest", 0.0, low_cut), ("Middle", low_cut, high_cut), ("Highest", high_cut, 1.01)]

    header = ["Confidence third", "Mean confidence", "Queries", "Baseline", "Ours", "Gain (95% interval)"]

    table = []
    for name, low, high in groups:
        group_baseline = {}
        group_ours = {}
        # actual conf range
        smallest = 1.0
        largest = 0.0
        for key in confidence:
            if low <= confidence[key] < high:
                group_baseline[key] = right_baseline[key]
                group_ours[key] = right_ours[key]
                smallest = min(smallest, confidence[key])
                largest = max(largest, confidence[key])

        total = len(group_ours)
        correct_baseline = sum(group_baseline.values())
        correct_ours = sum(group_ours.values())
        only_ours, only_baseline = pair_counts(group_ours, group_baseline)
        gain, gain_low, gain_high = paired_gain(only_ours, only_baseline, total)

        table.append([name, f"{smallest:.2f}-{largest:.2f}", str(total),
                      f"{100 * correct_baseline / total:.1f}%", f"{100 * correct_ours / total:.1f}%",
                      f"{gain:+.1f} ({gain_low:.1f} to {gain_high:.1f})"])

    print_table(f"Baseline vs Ours on the {len(values)} queries of 30 and 50 letters, "
                f"by mean confidence", header, table)


# ---------- MAIN ----------

def main():
    rows = load_rows(RESULTS_PATH)
    print_mcnemar(rows)
    print()
    print_confidence(rows)


if __name__ == "__main__":
    main()
