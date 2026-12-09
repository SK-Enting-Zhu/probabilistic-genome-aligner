import numpy as np

BASES = "ACGT"
FASTA_PATH = "chr22.maf.ancestors.42000000.complete.boreo.fa.txt"
CONF_PATH = "chr22.maf.ancestors.42000000.complete.boreo.conf.txt"


# ---------- BUILD THE MATRIX ----------

def build_matrix(seq, conf):
    """4 x L matrix, rows A, C, G, T: P[b, j] = probability of base b at position j."""
    if len(seq) != len(conf):
        raise ValueError(f"{len(seq)} letters but {len(conf)} confidences")

    P = np.zeros((4, len(seq)))
    for j in range(len(seq)):
        base = seq[j]
        c = conf[j]
        if base not in BASES:
            raise ValueError(f"position {j}: letter '{base}' is not A, C, G or T")
        if c < 0.25 or c > 1:
            raise ValueError(f"position {j}: confidence {c} is outside [0.25, 1]")

        # best guess gets c, the other three share the rest equally (course data page)
        for b in range(4):
            P[b, j] = (1 - c) / 3
        P[BASES.index(base), j] = c
    return P


# ---------- READ THE FILES ----------

def load_genome(fasta_path=FASTA_PATH, conf_path=CONF_PATH):
    with open(fasta_path) as f:
        seq = f.read().strip()
    with open(conf_path) as f:
        conf = [float(x) for x in f.read().split()]
    return build_matrix(seq, conf)


COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}

def reverse_complement(seq):
    """The same stretch read from the other strand: reversed, A<->T, C<->G."""
    result = ""
    for letter in reversed(seq):
        result += COMPLEMENT[letter]
        
    return result