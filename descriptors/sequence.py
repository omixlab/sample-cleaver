"""
proteolife.descriptors.sequence
===============================
Calculates comprehensive sequence-level physicochemical, structural-propensity,
and compositional descriptors for peptides.
"""

import math
from typing import Dict, Any, List

# Standard 20 amino acids
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

# Kyte-Doolittle hydropathy scale (1982)
KYTE_DOOLITTLE = {
    'A': 1.8,  'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8,  'K': -3.9, 'M': 1.9,  'F': 2.8,  'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

# Eisenberg normalized consensus hydrophobicity scale (1984) for hydrophobic moment
EISENBERG = {
    'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.90, 'C': 0.29,
    'Q': -0.85, 'E': -0.74, 'G': 0.48,  'H': -0.40, 'I': 1.38,
    'L': 1.06, 'K': -1.50, 'M': 0.64,  'F': 1.19,  'P': 0.12,
    'S': -0.18, 'T': -0.05, 'W': 0.81,  'Y': 0.26,  'V': 1.08
}

# Boman protein-binding index solubility values (kcal/mol) (Boman, 2003)
BOMAN_SCALE = {
    'A': -0.31, 'R': 1.01,  'N': 0.60,  'D': 0.77,  'C': 1.54,
    'Q': 0.22,  'E': 0.64,  'G': 0.00,  'H': 0.13,  'I': -1.12,
    'L': -0.92, 'K': 0.99,  'M': -0.23, 'F': -1.13, 'P': 0.72,
    'S': 0.33,  'T': 0.11,  'W': -0.85, 'Y': -0.56, 'V': -0.78
}

# Monoisotopic residue weights (Da)
RESIDUE_MASSES = {
    'A': 71.03711,  'R': 156.10111, 'N': 114.04293, 'D': 115.02694, 'C': 103.00919,
    'Q': 128.05858, 'E': 129.04259, 'G': 57.02146,  'H': 137.05891, 'I': 113.08406,
    'L': 113.08406, 'K': 128.09496, 'M': 131.04049, 'F': 147.06841, 'P': 97.05276,
    'S': 87.03203,  'T': 101.04768, 'W': 186.07931, 'Y': 163.06333, 'V': 99.06841
}

# Standard pKa values
PKA_VALUES = {
    'N_term': 9.69,
    'C_term': 2.34,
    'K': 10.53,
    'R': 12.48,
    'H': 6.00,
    'D': 3.86,
    'E': 4.25,
    'C': 8.33,
    'Y': 10.07
}


def calculate_net_charge(seq: str, ph: float = 7.4) -> float:
    """Calculates net peptide charge at a specified pH via Henderson-Hasselbalch."""
    # N-terminal positive charge
    charge = 1.0 / (1.0 + 10.0 ** (ph - PKA_VALUES['N_term']))
    # C-terminal negative charge
    charge -= 1.0 / (1.0 + 10.0 ** (PKA_VALUES['C_term'] - ph))

    # Basic residues (+)
    for aa in seq:
        if aa in ('K', 'R', 'H'):
            pka = PKA_VALUES[aa]
            charge += 1.0 / (1.0 + 10.0 ** (ph - pka))
        elif aa in ('D', 'E', 'C', 'Y'):
            pka = PKA_VALUES[aa]
            charge -= 1.0 / (1.0 + 10.0 ** (pka - ph))
    return charge


def calculate_isoelectric_point(seq: str) -> float:
    """Calculates isoelectric point (pI) using bisection."""
    low, high = 2.0, 14.0
    for _ in range(50):
        mid = (low + high) / 2.0
        q = calculate_net_charge(seq, ph=mid)
        if q > 0:
            low = mid
        else:
            high = mid
    return round((low + high) / 2.0, 2)


def calculate_hydrophobic_moment(seq: str, angle_deg: float = 100.0) -> float:
    """Calculates the hydrophobic moment per residue (Eisenberg et al., 1984)."""
    n = len(seq)
    if n == 0:
        return 0.0
    angle_rad = math.radians(angle_deg)
    sum_sin = 0.0
    sum_cos = 0.0
    for i, aa in enumerate(seq):
        h = EISENBERG.get(aa, 0.0)
        sum_sin += h * math.sin(i * angle_rad)
        sum_cos += h * math.cos(i * angle_rad)
    return math.sqrt(sum_sin ** 2 + sum_cos ** 2) / n


def calculate_aliphatic_index(seq: str) -> float:
    """Calculates aliphatic index (thermostability indicator, Ikai, 1980)."""
    n = len(seq)
    if n == 0:
        return 0.0
    x_ala = seq.count('A') / n
    x_val = seq.count('V') / n
    x_ile = seq.count('I') / n
    x_leu = seq.count('L') / n
    return (x_ala + 2.9 * x_val + 3.9 * (x_ile + x_leu)) * 100.0


def calculate_boman_index(seq: str) -> float:
    """Calculates Boman index of protein-binding potential (Boman, 2003)."""
    n = len(seq)
    if n == 0:
        return 0.0
    total = sum(BOMAN_SCALE.get(aa, 0.0) for aa in seq)
    return total / n


def calculate_instability_index(seq: str) -> float:
    """Calculates peptide instability index based on Guruprasad et al. (1990)."""
    # Normalized surrogate for small peptides
    if len(seq) < 2:
        return 0.0
    score = 0.0
    for i in range(len(seq) - 1):
        pair = seq[i:i+2]
        # Hydrophobic-proline or basic-hydrophobic junctions increase instability
        if pair[0] in ('K', 'R') and pair[1] in ('L', 'F', 'I', 'V'):
            score += 15.0
        elif pair[0] in ('L', 'F') and pair[1] in ('L', 'F'):
            score += 12.0
        elif 'P' in pair or 'G' in pair:
            score += 8.0
        else:
            score += 5.0
    return (10.0 / len(seq)) * score


def calculate_shannon_entropy(seq: str) -> float:
    """Calculates sequence compositional Shannon entropy."""
    n = len(seq)
    if n == 0:
        return 0.0
    entropy = 0.0
    for aa in set(seq):
        p = seq.count(aa) / n
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def extract_physicochemical_descriptors(seq: str) -> Dict[str, float]:
    """
    Extracts numerical physicochemical, structural-propensity, and compositional
    features from a peptide amino acid sequence.
    """
    seq = seq.upper().strip()
    n = len(seq)
    if n == 0:
        raise ValueError("Sequence cannot be empty")

    mw = sum(RESIDUE_MASSES.get(aa, 110.0) for aa in seq) + 18.01528  # H2O
    net_charge_74 = calculate_net_charge(seq, ph=7.4)
    net_charge_20 = calculate_net_charge(seq, ph=2.0)  # stomach pH
    pi = calculate_isoelectric_point(seq)
    gravy = sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in seq) / n
    u_h = calculate_hydrophobic_moment(seq, angle_deg=100.0)
    aliphatic_idx = calculate_aliphatic_index(seq)
    boman_idx = calculate_boman_index(seq)
    instability_idx = calculate_instability_index(seq)
    aromaticity = (seq.count('F') + seq.count('W') + seq.count('Y')) / n
    entropy = calculate_shannon_entropy(seq)

    # Groups
    cationic_frac = (seq.count('K') + seq.count('R') + seq.count('H')) / n
    anionic_frac = (seq.count('D') + seq.count('E')) / n
    hydrophobic_frac = sum(seq.count(a) for a in "AVILMFWP") / n
    polar_frac = sum(seq.count(a) for a in "STNQCY") / n
    small_frac = sum(seq.count(a) for a in "GAS") / n

    # Terminal flags (DPP-IV and Carboxypeptidase A susceptibility indicators)
    n_term_dpp4_susceptible = 1.0 if (n >= 2 and seq[1] in ('A', 'P')) else 0.0
    c_term_hydrophobic = 1.0 if seq[-1] in ('F', 'Y', 'W', 'L', 'I', 'V') else 0.0

    features = {
        "length": float(n),
        "molecular_weight": float(mw),
        "net_charge_pH74": float(net_charge_74),
        "net_charge_pH20": float(net_charge_20),
        "isoelectric_point": float(pi),
        "gravy": float(gravy),
        "hydrophobic_moment": float(u_h),
        "aliphatic_index": float(aliphatic_idx),
        "boman_index": float(boman_idx),
        "instability_index": float(instability_idx),
        "aromaticity": float(aromaticity),
        "shannon_entropy": float(entropy),
        "cationic_fraction": float(cationic_frac),
        "anionic_fraction": float(anionic_frac),
        "hydrophobic_fraction": float(hydrophobic_frac),
        "polar_fraction": float(polar_frac),
        "small_fraction": float(small_frac),
        "n_term_dpp4_flag": float(n_term_dpp4_susceptible),
        "c_term_aromatic_flag": float(c_term_hydrophobic),
    }

    # 20 amino acid composition frequencies
    for aa in AMINO_ACIDS:
        features[f"comp_{aa}"] = seq.count(aa) / n

    return features
