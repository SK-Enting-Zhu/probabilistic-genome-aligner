import math
import numpy as np

T_HUMAN = 0.11 # substitutions per site, modern human vs the ancestor (Blanchette 2004)
BACKGROUND = 0.25 # chance of each letter in a random sequence


# ---------- MUTATION MODEL ----------

def jukes_cantor(t):
    """4 x 4 table: M[q, b] = chance the query has letter q where the ancestor had base b."""
    same = 0.25 + 0.75 * math.exp(-4 * t / 3)
    diff = 0.25 - 0.25 * math.exp(-4 * t / 3)
    M = np.zeros((4, 4))
    for q in range(4):
        for b in range(4):
            if q == b:
                M[q, b] = same
            else:
                M[q, b] = diff
    return M


# ---------- LETTER SCORES ----------

def score_table(P, t=T_HUMAN):
    """4 x L table: S[q, j] = score in bits of query letter q against genome column j."""
    M = jukes_cantor(t)
    L = P.shape[1]
    S = np.zeros((4, L))
    for j in range(L):
        for q in range(4):
            # chance of seeing q here = sum over the 4 bases the ancestor might have had
            prob = 0.0
            for b in range(4):
                prob += P[b, j] * M[q, b]
            S[q, j] = math.log2(prob / BACKGROUND)
    return S


# ---------- BASELINE ----------

def best_guess_matrix(P):
    """Same shape as P, but each column is 1 for its most likely base and 0 elsewhere."""
    L = P.shape[1]
    G = np.zeros((4, L))
    for j in range(L):
        best = np.argmax(P[:, j])
        G[best, j] = 1.0
    return G