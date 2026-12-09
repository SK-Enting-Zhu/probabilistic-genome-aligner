import numpy as np

from numba import njit
from aligner.genome import BASES

GAP_OPEN = -6.4 # first letter of a gap, bits (blastn default 5)
GAP_EXTEND = -1.8 # each extra letter, bits (blastn 2)


def encode(query):
    """Query string -> array of 0..3 (A, C, G, T), which numba needs."""
    codes = np.zeros(len(query), dtype=np.int64)
    for i in range(len(query)):
        codes[i] = BASES.index(query[i])
    return codes


# ---------- FILL THE TABLES (lecture PDF p25-26, made local as on p34-35) ----------

@njit
def fill_tables(q, S, go, ge):
    """Rows i = query letters, columns j = genome columns of S.
    X:  ends with query letter i aligned to genome column j
    G1: ends with query letter i against a gap
    G2: ends with genome column j against a gap"""
    m = len(q)
    n = S.shape[1]
    X = np.zeros((m + 1, n + 1))               # border 0: an alignment may start anywhere
    G1 = np.full((m + 1, n + 1), -np.inf)      # border -inf: never start with a gap
    G2 = np.full((m + 1, n + 1), -np.inf)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            s = S[q[i - 1], j - 1]
            X[i, j] = max(0.0, X[i - 1, j - 1] + s, G1[i - 1, j - 1] + s, G2[i - 1, j - 1] + s)
            G1[i, j] = max(X[i - 1, j] + go, G1[i - 1, j] + ge, G2[i - 1, j] + go)
            G2[i, j] = max(X[i, j - 1] + go, G1[i, j - 1] + go, G2[i, j - 1] + ge)
    return X, G1, G2


# ---------- SCORE ONLY, ANY LENGTH OF GENOME ----------

@njit
def best_end(q, S, go, ge):
    """Same recurrences as fill_tables, filled one genome column at a time, keeping only
    the previous column (full tables for the whole genome would need about 3 GB).
    Returns the best score and the genome column where that alignment ends (exclusive)."""
    m = len(q)
    n = S.shape[1]
    X_prev = np.zeros(m + 1)
    G1_prev = np.full(m + 1, -np.inf)
    G2_prev = np.full(m + 1, -np.inf)
    X_cur = np.zeros(m + 1)
    G1_cur = np.full(m + 1, -np.inf)
    G2_cur = np.full(m + 1, -np.inf)
    best = 0.0
    best_j = 0
    for j in range(1, n + 1):
        for i in range(1, m + 1):
            s = S[q[i - 1], j - 1]
            X_cur[i] = max(0.0, X_prev[i - 1] + s, G1_prev[i - 1] + s, G2_prev[i - 1] + s)
            G1_cur[i] = max(X_cur[i - 1] + go, G1_cur[i - 1] + ge, G2_cur[i - 1] + go)
            G2_cur[i] = max(X_prev[i] + go, G1_prev[i] + go, G2_prev[i] + ge)
            if X_cur[i] > best:
                best = X_cur[i]
                best_j = j
        # this column becomes the previous one
        for i in range(m + 1):
            X_prev[i] = X_cur[i]
            G1_prev[i] = G1_cur[i]
            G2_prev[i] = G2_cur[i]
    return best, best_j


# ---------- TRACEBACK (lecture PDF p23 and p35) ----------

def genome_letter(S, j):
    """Most likely base at genome column j (the letter with the highest score there)."""
    return BASES[np.argmax(S[:, j])]


def align(query, S, go, ge, start, end):
    """Best local alignment of query inside genome columns start..end-1 of S.
    Returns score, genome start, genome end (exclusive), aligned query, aligned genome."""
    q = encode(query)
    W = S[:, start:end]
    X, G1, G2 = fill_tables(q, W, go, ge)

    # best cell: the highest X anywhere (lecture p34)
    best_i, best_j = 0, 0
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            if X[i, j] > X[best_i, best_j]:
                best_i, best_j = i, j

    # walk back, at each cell checking which option produced its number (lecture p23),
    # until we reach an X cell equal to 0 (lecture p35)
    i, j = best_i, best_j
    a_query = ""
    a_genome = ""
    table = "X"
    while not (table == "X" and X[i, j] == 0):
        if table == "X":                     # query letter i with genome column j
            s = W[q[i - 1], j - 1]
            value = X[i, j]
            a_query = query[i - 1] + a_query
            a_genome = genome_letter(W, j - 1) + a_genome
            i, j = i - 1, j - 1
            if value == X[i, j] + s:
                table = "X"
            elif value == G1[i, j] + s:
                table = "G1"
            else:
                table = "G2"
        elif table == "G1":                  # query letter i against a gap
            value = G1[i, j]
            a_query = query[i - 1] + a_query
            a_genome = "-" + a_genome
            i = i - 1
            if value == X[i, j] + go:
                table = "X"
            elif value == G1[i, j] + ge:
                table = "G1"
            else:
                table = "G2"
        else:                                # genome column j against a gap
            value = G2[i, j]
            a_query = "-" + a_query
            a_genome = genome_letter(W, j - 1) + a_genome
            j = j - 1
            if value == X[i, j] + go:
                table = "X"
            elif value == G2[i, j] + ge:
                table = "G2"
            else:
                table = "G1"

    score = float(X[best_i, best_j])
    return score, start + j, start + best_j, a_query, a_genome