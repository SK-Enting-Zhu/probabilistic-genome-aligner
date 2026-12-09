import numpy as np

from aligner.genome import BASES, build_matrix, load_genome, reverse_complement
from aligner.scoring import jukes_cantor, score_table, best_guess_matrix
from aligner.smith_waterman import GAP_OPEN, GAP_EXTEND, encode, best_end, genome_letter, align
from aligner.simulate import substitute, add_indels, make_queries, is_correct
from aligner.search import W, TAU, X_DROP, search_exact, spellings, build_index, find_seeds
from aligner.search import extend_ungapped, min_hsp, find_hsps, search

def test_tiny_genome():
    P = build_matrix("ACGT", [1.0, 0.5, 0.25, 0.98])
    assert np.allclose(P[:, 0], [1.0, 0.0, 0.0, 0.0])                  # A, sure
    assert np.allclose(P[:, 1], [0.5/3, 0.5, 0.5/3, 0.5/3])            # C, 50%
    assert np.allclose(P[:, 2], [0.25, 0.25, 0.25, 0.25])              # G, no idea
    assert np.allclose(P[:, 3], [0.02/3, 0.02/3, 0.02/3, 0.98])        # T, 98%


def raises_error(seq, conf):
    try:
        build_matrix(seq, conf)
    except ValueError:
        return True
    return False


def test_bad_inputs():
    assert raises_error("ACGT", [1.0, 0.5, 0.2, 0.98])    # confidence too low
    assert raises_error("ACGT", [1.0, 0.5, 1.01, 0.98])   # confidence too high
    assert raises_error("ACG", [1.0, 0.5, 0.25, 0.98])    # lengths differ
    assert raises_error("ACNT", [1.0, 0.5, 0.25, 0.98])   # N is not a base


def test_real_genome():
    P = load_genome()
    assert P.shape == (4, 604466)
    assert np.allclose(P.sum(axis=0), 1) # every column sums to 1



def close(x, expected):
    return abs(x - expected) < 0.01

def test_jukes_cantor():
    M = jukes_cantor(0.11)
    assert close(M[0, 0], 0.898) and close(M[1, 0], 0.034)
    for b in range(4):
        assert close(M[:, b].sum(), 1.0) # each column is a probability

def test_worked_example(): # scores at confidence 1.0, 0.98 and 0.5
    S = score_table(build_matrix("CCC", [1.0, 0.98, 0.5]))
    A, C = 0, 1
    assert close(S[C, 0], 1.84) and close(S[A, 0], -2.87)
    assert close(S[C, 1], 1.82) and close(S[A, 1], -2.65)
    assert close(S[C, 2], 0.90) and close(S[A, 2], -0.49)

def test_best_guess():
    G = best_guess_matrix(build_matrix("ACGT", [1.0, 0.5, 0.25, 0.98]))
    assert list(G[:, 1]) == [0, 1, 0, 0]              # C wins at 50%
    S = score_table(G)
    assert close(S[1, 1], 1.84) and close(S[0, 1], -2.87)   # plain match / mismatch


def plus_minus_one(genome):
    """Score table for a plain genome string: +1 match, -1 mismatch (lecture examples)."""
    S = np.zeros((4, len(genome)))
    for j in range(len(genome)):
        for q in range(4):
            if BASES[q] == genome[j]:
                S[q, j] = 1.0
            else:
                S[q, j] = -1.0
    return S


def test_lecture_example():                           # Alignment lecture PDF p35, gap -2
    S = plus_minus_one("CGTATACCGG")
    score, start, end, a_query, a_genome = align("ATATCACCT", S, -2.0, -2.0, 0, 10)
    assert score == 4
    assert a_query == "TATCACC" and a_genome == "TAT-ACC"
    assert start == 2 and end == 8
    assert best_end(encode("ATATCACCT"), S, -2.0, -2.0) == (4.0, 8)


def test_affine_gap():                                # one 2-letter gap costs -4 + -1 = -5
    S = plus_minus_one("AAAACCGTTGCAGTCCAGTTTT")
    score, start, end, a_query, a_genome = align("CCGTTGCTCCAGT", S, -4.0, -1.0, 0, 22)
    assert score == 8                                 # 13 matches - 5
    assert a_query == "CCGTTGC--TCCAGT" and a_genome == "CCGTTGCAGTCCAGT"


def test_best_end_matches_align():                    # the two versions agree
    rng = np.random.default_rng(0)
    for trial in range(200):
        n = rng.integers(5, 40)
        m = rng.integers(1, 12)
        S = rng.normal(0, 2, size=(4, n))
        query = ""
        for k in rng.integers(0, 4, m):
            query += BASES[k]
        score = align(query, S, -3.0, -1.0, 0, n)[0]
        best, best_j = best_end(encode(query), S, -3.0, -1.0)
        assert close(score, best)


def test_real_stretch():                              # a piece of the genome finds itself
    S = score_table(load_genome())
    query = ""
    for j in range(300000, 300200):
        query += genome_letter(S, j)
    score, start, end, a_query, a_genome = align(query, S, GAP_OPEN, GAP_EXTEND, 299900, 300300)
    assert start == 300000 and end == 300200


def test_reverse_complement():
    assert reverse_complement("AACG") == "CGTT"
    assert reverse_complement(reverse_complement("ACGTTGCA")) == "ACGTTGCA"


def test_same_seed_same_queries():
    P = load_genome()
    assert make_queries(P, 5, 50, "few", seed=1) == make_queries(P, 5, 50, "few", seed=1)
    assert make_queries(P, 5, 50, "few", seed=1) != make_queries(P, 5, 50, "few", seed=2)


def test_queries_without_mutation():
    P = load_genome()
    matches = 0
    total = 0
    for query, start, end, strand in make_queries(P, 200, 100, "none", seed=3):
        assert len(query) == 100 and end - start == 100
        if strand == "-":
            query = reverse_complement(query)         # back to the genome's strand
        for k in range(len(query)):
            b = BASES.index(query[k])
            assert P[b, start + k] > 0                # only letters the column allows
            if np.argmax(P[:, start + k]) == b:
                matches += 1
            total += 1
    assert abs(matches / total - 0.927) < 0.02        # best guess agrees at the mean confidence


def test_substitution_rate():
    rng = np.random.default_rng(4)
    mutated = substitute("A" * 100000, rng)
    changed = 0
    for letter in mutated:
        if letter != "A":
            changed += 1
    assert abs(changed / 100000 - 0.102) < 0.005


def test_indels_keep_length():                        # insertions and deletions balance
    rng = np.random.default_rng(5)
    assert abs(len(add_indels("ACGT" * 25000, rng)) - 100000) < 300


def test_exact_finds_easy_queries():
    P = load_genome()
    S = score_table(P)
    for truth in make_queries(P, 10, 100, "none", seed=6):
        hit = search_exact(truth[0], S, GAP_OPEN, GAP_EXTEND)
        assert is_correct(hit, truth)


def test_exact_window_loses_nothing():                # traceback window keeps the best score
    P = load_genome()
    S = score_table(P)
    for truth in make_queries(P, 5, 100, "few", seed=7):
        query = truth[0]
        hit = search_exact(query, S, GAP_OPEN, GAP_EXTEND)
        plus = best_end(encode(query), S, GAP_OPEN, GAP_EXTEND)[0]
        minus = best_end(encode(reverse_complement(query)), S, GAP_OPEN, GAP_EXTEND)[0]
        assert close(hit[0], max(plus, minus))


def test_spellings():                                 # one 50% column -> 4 spellings
    P = build_matrix("AAAAAAAAAAA", [1.0] * 10 + [0.5])
    words = sorted(spellings(P, 0, 11, 0.01))
    assert words == ["AAAAAAAAAAA", "AAAAAAAAAAC", "AAAAAAAAAAG", "AAAAAAAAAAT"]


def test_best_guess_always_indexed():                 # 0.39 ** 11 is far below tau
    P = build_matrix("ACGTACGTACG", [0.39] * 11)
    assert spellings(P, 0, 11, 0.01) == ["ACGTACGTACG"]


def test_extend_ungapped():                           # the 8-position example, words of 3
    S = score_table(build_matrix("TACGGATC", [1.0, 1.0, 1.0, 0.70, 0.85, 1.0, 1.0, 1.0]))
    score, end = extend_ungapped(encode("ACAGA"), S, 0, 1, 3, X_DROP)   # seed ACA at 1
    assert close(score, 6.10) and end == 6
    assert close(score, align("ACAGA", S, GAP_OPEN, GAP_EXTEND, 0, 8)[0])   # same as Smith-Waterman


def test_xdrop_stops():                               # 5 mismatches cost 5 > 3: never reaches the C's
    S = plus_minus_one("ACGT" + "AAAAA" + "CCCCCCCCCC")
    q = encode("ACGT" + "TTTTT" + "CCCCCCCCCC")
    assert extend_ungapped(q, S, 0, 0, 4, 3.0) == (4.0, 4)        # stops right after the seed
    assert extend_ungapped(q, S, 0, 0, 4, 100.0) == (9.0, 19)     # no drop-off: 4 - 5 + 10


def test_min_hsp():                                   # Methods 2.3: about 27 and 25 bits
    assert close(min_hsp(100, 604466), 26.85)
    assert close(min_hsp(30, 604466), 25.11)


def test_skip_inside_hsp():                           # 90 seeds on one diagonal -> one HSP
    P = load_genome()[:, 100000:130000]
    S = score_table(P)
    index = build_index(P, W, TAU)
    query = ""
    for j in range(10000, 10100):
        query += genome_letter(S, j)
    seeds_on_diagonal = 0
    for k, i in find_seeds(query, index, W):
        if i - k == 10000:
            seeds_on_diagonal += 1
    hsps_on_diagonal = 0
    for score, d in find_hsps(query, index, S):
        if d == 10000:
            hsps_on_diagonal += 1
    assert seeds_on_diagonal == 90 and hsps_on_diagonal == 1


def test_fast_matches_exact():                        # on 30,000 positions of the real genome
    P = load_genome()[:, 100000:130000]
    S = score_table(P)
    index = build_index(P, W, TAU)
    for truth in make_queries(P, 10, 100, "none", seed=8):
        fast = search(truth[0], index, S, GAP_OPEN, GAP_EXTEND)[0]
        exact = search_exact(truth[0], S, GAP_OPEN, GAP_EXTEND)
        assert close(fast[0], exact[0])
        assert is_correct(fast, truth)


if __name__ == "__main__":
    test_tiny_genome()
    test_bad_inputs()
    test_real_genome()
    test_jukes_cantor()
    test_worked_example()
    test_best_guess()
    test_lecture_example()
    test_affine_gap()
    test_best_end_matches_align()
    test_real_stretch()
    test_reverse_complement()
    test_same_seed_same_queries()
    test_queries_without_mutation()
    test_substitution_rate()
    test_indels_keep_length()
    test_exact_finds_easy_queries()
    test_exact_window_loses_nothing()
    test_spellings()
    test_best_guess_always_indexed()
    test_extend_ungapped()
    test_xdrop_stops()
    test_min_hsp()
    test_skip_inside_hsp()
    test_fast_matches_exact()
    print("all tests passed")