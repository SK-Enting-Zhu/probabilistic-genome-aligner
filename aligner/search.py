import math
import numpy as np

from aligner.genome import BASES, reverse_complement
from aligner.smith_waterman import encode, best_end, align

W = 11 # seed length (Alignment lecture PDF p40)
TAU = 0.01 # index every spelling at least this likely (inexact seeds, PDF p49)
X_DROP = 20.0 # ungapped extension stops this many bits below its best (blastn default)
TOP_HSPS = 50 # HSPs given a gapped extension, per strand
MARGIN = 32 # genome positions added on each side of an HSP's window


# ---------- EXACT SEARCH (the optimum our definition asks for) ----------

def search_exact(query, S, go, ge):
    """Best local alignment of the query anywhere in the genome, on either strand.
    Returns (score, start, end, strand, aligned query, aligned genome).
    On the "-" strand, the aligned query is the query's reverse complement."""
    best_hit = None
    for strand in ["+", "-"]:
        if strand == "+":
            seq = query
        else:
            seq = reverse_complement(query)
        
        # score-only pass, whole genome
        score, end = best_end(encode(seq), S, go, ge)        
        if best_hit is None or score > best_hit[0]:
            # traceback in a window of 2 query lengths ending where the best alignment ends
            start = max(0, end - 2 * len(seq))
            score, a_start, a_end, a_query, a_genome = align(seq, S, go, ge, start, end)
            best_hit = (score, a_start, a_end, strand, a_query, a_genome)
    return best_hit


# ---------- INDEX (once per genome) ----------

def spellings(P, i, w, tau):
    """Every w-letter spelling starting at genome position i with probability >= tau,
    plus the best guess. Built one column at a time; a partial spelling below tau is
    dropped early, since adding letters can only lower its probability."""
    partial = [("", 1.0)]
    for j in range(i, i + w):
        longer = []
        for spelling, prob in partial:
            for b in range(4):
                p = prob * P[b, j]
                if p >= tau:
                    longer.append((spelling + BASES[b], p))
        partial = longer
        
    result = []
    for spelling, prob in partial:
        result.append(spelling)
    best = ""
    
    for j in range(i, i + w):
        best += BASES[np.argmax(P[:, j])]
    
    if best not in result:
        result.append(best)
    
    return result


def build_index(P, w, tau):
    """Dictionary: spelling -> list of genome positions where it starts."""
    index = {}
    for i in range(P.shape[1] - w + 1):
        for word in spellings(P, i, w, tau):
            if word not in index:
                index[word] = []
            index[word].append(i)
    return index


# ---------- SEEDS (lecture PDF p42) ----------

def find_seeds(seq, index, w):
    """(query position k, genome position i) of every seed hit, in order of k."""
    seeds = []
    for k in range(len(seq) - w + 1):
        word = seq[k:k + w]
        if word in index:
            for i in index[word]:
                seeds.append((k, i))
    return seeds


# ---------- UNGAPPED EXTENSION (lecture PDF p43-47) ----------

def extend_ungapped(q, S, k, i, w, xdrop):
    """Extend the seed at query position k, genome position i, both ways without gaps.
    Each way stops when the running total falls more than xdrop below its best.
    Returns the HSP's score and the genome position where it ends (exclusive)."""
    m = len(q)
    L = S.shape[1]
    score = 0.0
    # seed
    for t in range(w):
        score += S[q[k + t], i + t]

    # right of the seed
    total = 0.0
    best_right = 0.0
    right = 0
    t = 0
    while k + w + t < m and i + w + t < L:
        total += S[q[k + w + t], i + w + t]
        if total > best_right:
            best_right = total
            right = t + 1
            
        if total < best_right - xdrop:
            break
        t += 1

    # left of the seed
    total = 0.0
    best_left = 0.0
    t = 1
    while k - t >= 0 and i - t >= 0:
        total += S[q[k - t], i - t]
        if total > best_left:
            best_left = total
        
        if total < best_left - xdrop:
            break
        t += 1

    return score + best_left + best_right, i + w + right


def min_hsp(m, L):
    """Score an HSP needs: E-value K * 2mL * 2^-s below 1, with K = 1 (lecture PDF p47).
    2mL because both strands are searched."""
    return math.log2(2 * m * L)


def find_hsps(seq, index, S):
    """Extend every seed of one strand; keep (score, diagonal) of each HSP above min_hsp.
    A seed inside an HSP already found on its diagonal is skipped."""
    q = encode(seq)
    cutoff = min_hsp(len(seq), S.shape[1])
    # diagonal -> where its last HSP ends
    end_on_diagonal = {}
    HSPs = []
    for k, i in find_seeds(seq, index, W):
        d = i - k
        if d in end_on_diagonal and i + W <= end_on_diagonal[d]:
            continue
        score, end = extend_ungapped(q, S, k, i, W, X_DROP)
        end_on_diagonal[d] = end
        if score > cutoff:
            HSPs.append((score, d))
    return HSPs


# ---------- FAST SEARCH (the Blast analog) ----------

def search(query, index, S, go, ge, report=1):
    """Seeds -> ungapped extension -> Smith-Waterman around each kept HSP, both strands.
    Returns the best `report` hits, ranked by score, in the same form as search_exact.
    Returns [] if no HSP passes min_hsp on either strand."""
    L = S.shape[1]
    candidates = []
    for strand in ["+", "-"]:
        if strand == "+":
            seq = query
        else:
            seq = reverse_complement(query)
        q = encode(seq)
        HSPs = find_hsps(seq, index, S)
        # best ungapped score first
        HSPs.sort(reverse=True)
        for hsp_score, d in HSPs[:TOP_HSPS]:
            start = max(0, d - MARGIN)
            end = min(L, d + len(seq) + MARGIN)
            # score only
            score, ignored = best_end(q, S[:, start:end], go, ge)
            candidates.append((score, start, end, strand, seq))
    
    # best score first
    candidates.sort(reverse=True)
    hits = []
    for score, start, end, strand, seq in candidates[:report]:
        score, a_start, a_end, a_query, a_genome = align(seq, S, go, ge, start, end)
        hits.append((score, a_start, a_end, strand, a_query, a_genome))
    
    return hits