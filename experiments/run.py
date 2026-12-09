import csv
import time

from aligner.genome import load_genome
from aligner.scoring import score_table, best_guess_matrix
from aligner.smith_waterman import GAP_OPEN, GAP_EXTEND
from aligner.simulate import make_queries, is_correct
from aligner.search import W, TAU, build_index, search, search_exact

LENGTHS = [30, 50, 100, 200]
LEVELS = ["none", "few"]
N_QUERIES = 200 # per condition
FIRST_SEED = 101 # the 8 conditions use seeds 101, ..., 108
METHODS = ["baseline", "seeds_only", "score_only", "ours", "exact"]
RESULTS_PATH = "experiments/results.csv"
INDEX_STATS_PATH = "experiments/index_stats.csv"
COLUMNS = ["level", "length", "query_id", "method", "found", "correct", "seconds", "mean_confidence"]


# ---------- SETUP (once) ----------

def timed_index(P):
    """Build the index for matrix P and time it. Returns the index and the seconds taken."""
    start = time.perf_counter()
    index = build_index(P, W, TAU)
    
    return index, time.perf_counter() - start


def index_entries(index):
    """Number of (word, position) entries in the index."""
    entries = 0
    for word in index:
        entries += len(index[word])
    
    return entries


def mean_confidence(P, start, end):
    """Average confidence (probability of the most likely base) over positions start..end-1."""
    total = 0.0
    for j in range(start, end):
        total += P[:, j].max()
    
    return total / (end - start)


# ---------- ONE METHOD ON ONE QUERY ----------

def run_method(method, query, S_prob, S_best, index_prob, index_best):
    """The top hit of one method, or None if it reports nothing.
    The four fast versions are the same search with a different index and score table."""
    if method == "exact":
        return search_exact(query, S_prob, GAP_OPEN, GAP_EXTEND)
    
    if method == "baseline":
        hits = search(query, index_best, S_best, GAP_OPEN, GAP_EXTEND)
    
    elif method == "seeds_only":
        hits = search(query, index_prob, S_best, GAP_OPEN, GAP_EXTEND)
    
    elif method == "score_only":
        hits = search(query, index_best, S_prob, GAP_OPEN, GAP_EXTEND)
    
    elif method == "ours":
        hits = search(query, index_prob, S_prob, GAP_OPEN, GAP_EXTEND)
    
    else:
        raise ValueError(f"unknown method '{method}'")
    
    if len(hits) == 0:
        return None
    
    return hits[0]


def make_row(level, length, query_id, method, truth, hit, seconds, confidence):
    """One line of results.csv, in the order of COLUMNS."""
    if hit is None:
        found = 0
        correct = 0

    else:
        found = 1
        if is_correct(hit, truth):
            correct = 1
        else:
            correct = 0

    return [level, length, query_id, method, found, correct, round(seconds, 6), round(confidence, 4)]


# ---------- THE EXPERIMENT ----------

def main():
    print("loading the genome and building both indexes...", flush=True)
    P = load_genome()
    G = best_guess_matrix(P)
    S_prob = score_table(P)
    S_best = score_table(G)
    index_prob, seconds_prob = timed_index(P)
    index_best, seconds_best = timed_index(G)

    with open(INDEX_STATS_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "entries", "build_seconds"])
        writer.writerow(["best_guess", index_entries(index_best), round(seconds_best, 1)])
        writer.writerow(["probabilistic", index_entries(index_prob), round(seconds_prob, 1)])

    # numba compiles on first use: do it now, so no query's time includes it
    warm_up = make_queries(P, 1, 30, "none", seed=0)[0][0]
    for method in METHODS:
        run_method(method, warm_up, S_prob, S_best, index_prob, index_best)

    with open(RESULTS_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        seed = FIRST_SEED
        for level in LEVELS:
            
            for length in LENGTHS:
                started = time.perf_counter()
                correct = {}
                for method in METHODS:
                    correct[method] = 0
                queries = make_queries(P, N_QUERIES, length, level, seed)
            
                for query_id in range(len(queries)):
                    truth = queries[query_id]
                    confidence = mean_confidence(P, truth[1], truth[2])
                    for method in METHODS:
                        start = time.perf_counter()
                        hit = run_method(method, truth[0], S_prob, S_best, index_prob, index_best)
                        seconds = time.perf_counter() - start
                        row = make_row(level, length, query_id, method, truth, hit, seconds, confidence)
                        writer.writerow(row)
                        correct[method] += row[COLUMNS.index("correct")]
            
                line = f"{level}-{length} (seed {seed}, {time.perf_counter() - started:.0f} s):"
            
                for method in METHODS:
                    line += f" {method} {correct[method]}/{len(queries)}"
            
                print(line, flush=True)
                seed += 1
    
    print(f"wrote {RESULTS_PATH} and {INDEX_STATS_PATH}")


if __name__ == "__main__":
    main()