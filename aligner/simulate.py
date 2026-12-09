import numpy as np

from aligner.genome import BASES, reverse_complement

SUB_RATE = 0.102 # chance a letter changed since the ancestor (jukes cantor t = 0.11)
INDEL_RATE = 0.014 # chance of a 1-letter indel at each position (t / 8)


# ---------- MUTATIONS ----------

def substitute(seq, rng):
    """Each letter changes with chance SUB_RATE to one of the other three, at random."""
    result = ""
    for letter in seq:
        if rng.random() < SUB_RATE:
            others = BASES.replace(letter, "")
            letter = others[rng.integers(3)]
        result += letter
        
    return result


def add_indels(seq, rng):
    """At each position, chance INDEL_RATE of a 1-letter indel:
    half the time insert a random letter before it, half the time delete it."""
    result = ""
    for letter in seq:
        r = rng.random()
        if r < INDEL_RATE / 2:
            continue # deletion: skip this letter
        
        if r < INDEL_RATE:
            result += BASES[rng.integers(4)] # insertion: random letter first
        result += letter
    
    return result


# ---------- QUERIES ----------

def make_queries(P, n, length, level, seed):
    """n queries with known answers: (query, true start, true end (exclusive), strand).
    level "none" = sampling only; "few" = plus substitutions and indels (human distance)."""
    if level not in ("none", "few"):
        raise ValueError(f"unknown level '{level}'")
    rng = np.random.default_rng(seed)
    L = P.shape[1]
    queries = []
    
    for k in range(n):
        # random start
        start = rng.integers(0, L - length + 1)
        end = start + length
        query = ""
        
        # sample each letter from its col
        for j in range(start, end):
            query += BASES[rng.choice(4, p=P[:, j])]
        
        # mutations
        if level == "few":
            query = substitute(query, rng)
            query = add_indels(query, rng)
        strand = "+"
        
        # has is on other strand
        if rng.random() < 0.5:
            query = reverse_complement(query)
            strand = "-"
            
        queries.append((query, int(start), int(end), strand))
    
    return queries


# ---------- CHECKING A HIT ----------

def is_correct(hit, truth):
    """The top hit overlaps the true stretch, on the right strand."""
    score, start, end, strand, a_query, a_genome = hit
    query, true_start, true_end, true_strand = truth
    
    return strand == true_strand and start < true_end and true_start < end