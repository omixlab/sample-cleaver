"""
proteolife.descriptors.protease
===============================
Implements continuous, probabilistic protease cleavage susceptibility scoring
based on MEROPS Schechter-Berger Position Weight Matrices (PWMs) and structural
solvent accessibility weighting.
"""

from typing import Dict, Any, List, Tuple, Optional
import math
import numpy as np

# Background amino acid frequency in human proteome (UniProt reference)
Q_BG = {
    'A': 0.0825, 'R': 0.0553, 'N': 0.0406, 'D': 0.0545, 'C': 0.0137,
    'Q': 0.0393, 'E': 0.0675, 'G': 0.0707, 'H': 0.0227, 'I': 0.0596,
    'L': 0.0966, 'K': 0.0584, 'M': 0.0242, 'F': 0.0386, 'P': 0.0470,
    'S': 0.0656, 'T': 0.0534, 'W': 0.0108, 'Y': 0.0292, 'V': 0.0687
}

# Calibrated MEROPS log2-odds ratios for canonical proteases across Schechter-Berger sub-sites
# Positions: P2, P1, P1', P2' (positive = favored, negative = disfavored)
MEROPS_PWM = {
    "Pepsin": {
        "P2":  {'F': 1.2, 'L': 1.1, 'A': 0.4, 'I': 0.8, 'V': 0.6, 'P': -2.5, 'K': -1.2, 'R': -1.5},
        "P1":  {'F': 2.8, 'L': 2.2, 'Y': 2.4, 'W': 2.3, 'M': 1.0, 'E': -1.5, 'P': -3.5, 'K': -2.0, 'R': -2.0},
        "P1'": {'F': 2.6, 'L': 2.4, 'I': 1.8, 'V': 1.5, 'A': 1.0, 'P': -3.0, 'K': -1.8, 'R': -1.8},
        "P2'": {'F': 0.9, 'L': 1.0, 'A': 0.5, 'E': 0.4, 'D': 0.3, 'P': -2.0, 'K': -0.8},
        "theta": 2.2,   # Calibration threshold
        "slope": 0.85
    },
    "Trypsin": {
        "P2":  {'P': 0.5, 'G': 0.4, 'A': 0.2, 'S': 0.3, 'D': -0.5, 'E': -0.4},
        "P1":  {'R': 3.8, 'K': 3.2, 'H': -2.5, 'A': -3.0, 'L': -3.0, 'F': -3.0},
        "P1'": {'P': -4.5, 'A': 0.8, 'S': 0.9, 'G': 0.7, 'L': 0.5, 'D': -1.2, 'E': -1.0},
        "P2'": {'D': 0.5, 'E': 0.6, 'P': -1.5, 'A': 0.2},
        "theta": 2.5,
        "slope": 1.20
    },
    "Chymotrypsin": {
        "P2":  {'P': 0.8, 'L': 0.5, 'A': 0.3, 'F': 0.4, 'K': -0.4},
        "P1":  {'F': 3.5, 'Y': 3.6, 'W': 3.4, 'L': 1.8, 'M': 1.4, 'P': -4.0, 'K': -2.5, 'R': -2.5},
        "P1'": {'P': -4.0, 'A': 1.0, 'S': 0.8, 'G': 0.6, 'L': 0.8, 'K': -0.5},
        "P2'": {'A': 0.5, 'L': 0.6, 'P': -1.5},
        "theta": 2.4,
        "slope": 0.95
    },
    "Elastase": {
        "P2":  {'P': 0.7, 'A': 0.5, 'G': 0.4, 'V': 0.3},
        "P1":  {'A': 3.2, 'V': 2.8, 'S': 2.1, 'G': 1.8, 'I': 1.2, 'F': -2.5, 'K': -3.0, 'R': -3.0, 'P': -3.5},
        "P1'": {'P': -3.5, 'A': 0.8, 'S': 0.6, 'G': 0.5, 'L': 0.4},
        "P2'": {'A': 0.4, 'L': 0.3, 'P': -1.0},
        "theta": 2.0,
        "slope": 1.00
    },
    "DPP-IV": {
        # Strictly cleaves dipeptides at N-terminus: position 2 must be P1
        "P2":  {'F': 1.2, 'Y': 1.4, 'W': 1.0, 'L': 0.8, 'A': 0.7, 'K': 0.5, 'D': -2.0, 'E': -2.0},
        "P1":  {'P': 4.5, 'A': 3.2, 'S': 1.8, 'V': 1.4, 'G': 1.0, 'K': -3.0, 'L': -2.5, 'F': -2.5},
        "P1'": {'P': -3.0, 'K': 1.0, 'R': 0.8, 'L': 0.6, 'A': 0.5},
        "P2'": {'L': 0.4, 'A': 0.3},
        "theta": 2.6,
        "slope": 1.30
    },
    "Neprilysin": {
        "P2":  {'K': 0.6, 'R': 0.5, 'A': 0.3, 'G': 0.2},
        "P1":  {'P': -3.0, 'K': 0.8, 'A': 0.5, 'G': 0.4, 'L': 0.6},
        "P1'": {'F': 3.2, 'L': 2.8, 'I': 2.4, 'V': 2.1, 'M': 1.6, 'P': -3.0, 'K': -1.5},
        "P2'": {'A': 0.5, 'L': 0.6, 'P': -1.2},
        "theta": 2.2,
        "slope": 0.90
    },
    "Carboxypeptidase_A": {
        # Exopeptidase at C-terminus: removes last residue if hydrophobic/aromatic
        "P2":  {'K': 0.5, 'A': 0.4, 'L': 0.6},
        "P1":  {'L': 1.2, 'A': 0.8, 'F': 0.6, 'K': 0.5},
        "P1'": {'F': 4.2, 'Y': 3.9, 'W': 3.8, 'L': 3.1, 'I': 2.8, 'V': 2.5, 'A': 1.2, 'R': -3.5, 'K': -3.5, 'P': -4.5},
        "P2'": {},
        "theta": 2.5,
        "slope": 1.40
    },
    "Kallikrein": {
        "P2":  {'F': 0.8, 'L': 0.6, 'P': 0.7, 'A': 0.4},
        "P1":  {'R': 3.6, 'K': 2.9, 'H': -2.0, 'P': -3.0},
        "P1'": {'S': 0.9, 'A': 0.8, 'L': 0.6, 'G': 0.5, 'P': -3.5},
        "P2'": {'A': 0.4, 'E': 0.3},
        "theta": 2.3,
        "slope": 1.10
    }
}
MEROPS_PWM_MODELS = MEROPS_PWM

def score_scissile_bond(seq: str, bond_idx: int, enzyme: str, rsa_weights: List[float]) -> float:
    """
    Computes continuous cleavage probability for bond_idx (between seq[bond_idx-1] and seq[bond_idx])
    using the calibrated Schechter-Berger PWM and structural accessibility (RSA).
    bond_idx is 1-indexed (1 means after residue 1, between 1 and 2).
    """
    pwm = MEROPS_PWM[enzyme]
    p1_idx = bond_idx - 1
    p1p_idx = bond_idx
    n = len(seq)

    # Enzyme-specific topological constraints
    if enzyme == "DPP-IV":
        # DPP-IV strictly requires the N-terminus at P2 (i.e. bond_idx == 2, cleavage of dipeptide)
        if bond_idx != 2:
            return 0.001
    elif enzyme == "Carboxypeptidase_A":
        # CPA strictly requires C-terminus at P1' (i.e. bond_idx == n - 1, releasing final residue)
        if bond_idx != n - 1:
            return 0.001

    raw_score = 0.0

    # P2
    if p1_idx - 1 >= 0:
        aa_p2 = seq[p1_idx - 1]
        raw_score += pwm["P2"].get(aa_p2, 0.0)

    # P1
    aa_p1 = seq[p1_idx]
    raw_score += pwm["P1"].get(aa_p1, 0.0)

    # P1'
    if p1p_idx < n:
        aa_p1p = seq[p1p_idx]
        raw_score += pwm["P1'"].get(aa_p1p, 0.0)

    # P2'
    if p1p_idx + 1 < n:
        aa_p2p = seq[p1p_idx + 1]
        raw_score += pwm["P2'"].get(aa_p2p, 0.0)

    # Structural accessibility weighting
    rsa_local = 0.75  # default if not provided
    if rsa_weights and len(rsa_weights) == n:
        r1 = rsa_weights[p1_idx]
        r2 = rsa_weights[p1p_idx] if p1p_idx < n else r1
        rsa_local = (r1 + r2) / 2.0

    # Solvent exposure boost (RSA > 0.5 increases probability, buried residues < 0.2 decrease it)
    exposure_term = 1.2 * (rsa_local - 0.5)
    effective_score = raw_score + exposure_term

    # Sigmoid mapping to [0.0, 1.0]
    theta = pwm["theta"]
    slope = pwm["slope"]
    prob = 1.0 / (1.0 + math.exp(-slope * (effective_score - theta)))
    return round(float(prob), 4)


def extract_protease_susceptibility_profiles(seq: str, rsa_per_res: Optional[List[float]] = None) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """
    Computes continuous cleavage probability profiles for all scissile bonds and
    summarizes protease susceptibility descriptors.

    Returns:
      (protease_features_dict, probability_matrix_dict)
    """
    seq = seq.upper().strip()
    n = len(seq)
    n_bonds = n - 1

    features: Dict[str, float] = {}
    prob_profiles: Dict[str, List[float]] = {}

    for enzyme in MEROPS_PWM.keys():
        probs = []
        for b in range(1, n):  # bonds 1 to n-1
            p = score_scissile_bond(seq, b, enzyme, rsa_per_res or [])
            probs.append(p)

        prob_profiles[enzyme] = probs
        p_arr = np.array(probs)

        # Feature summaries per enzyme
        max_p = float(np.max(p_arr)) if len(p_arr) > 0 else 0.0
        mean_p = float(np.mean(p_arr)) if len(p_arr) > 0 else 0.0
        n_high = int(np.sum(p_arr >= 0.50))
        
        # Terminal cleavage probability (first or last 2 bonds)
        terminal_p = float(max(p_arr[0], p_arr[1], p_arr[-1])) if len(p_arr) >= 2 else 0.0
        # Internal cleavage probability (core residues)
        internal_p = float(np.max(p_arr[2:-1])) if len(p_arr) >= 5 else 0.0

        # Cleavage entropy across bonds
        p_norm = p_arr / (np.sum(p_arr) + 1e-9)
        entropy = float(-np.sum([pi * math.log2(pi + 1e-12) for pi in p_norm if pi > 1e-6]))

        features[f"{enzyme.lower()}_max_score"] = round(max_p, 4)
        features[f"{enzyme.lower()}_mean_score"] = round(mean_p, 4)
        features[f"{enzyme.lower()}_n_sites"] = float(n_high)
        features[f"{enzyme.lower()}_terminal_prob"] = round(terminal_p, 4)
        features[f"{enzyme.lower()}_internal_prob"] = round(internal_p, 4)
        features[f"{enzyme.lower()}_entropy"] = round(entropy, 4)

    return features, prob_profiles


PROTEASE_COMPARTMENTS = {
    "Trypsin": "Intestinal Fluid (SIF) & Circulation",
    "Chymotrypsin": "Intestinal Fluid (SIF) & Circulation",
    "Pepsin": "Gastric Fluid (SGF) / Stomach",
    "Elastase": "Intestinal Fluid (SIF) & Neutrophils",
    "DPP-IV": "Blood Plasma & Endothelial Cell Surface",
    "Neprilysin": "Kidney, Blood Vessel Walls & Circulation",
    "Carboxypeptidase_A": "Intestinal Fluid (SIF) Pancreatic Exopeptidase",
    "Kallikrein": "Blood Plasma & Tissue Fluid"
}


def predict_protease_cleavages_and_fragments(
    seq: str,
    prob_profiles: Optional[Dict[str, List[float]]] = None,
    threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Predicts specific enzymatic scissile bonds and derived peptide fragments generated
    by physiological proteases based on MEROPS cleavage position weight matrices.

    Returns:
      {
        "cleavage_sites": list of predicted cleavage events,
        "derived_peptides_by_enzyme": dict mapping enzyme to list of derived fragments,
        "major_derived_peptides": list of major oligopeptide fragments (length >= 2)
      }
    """
    clean_seq = "".join([c for c in seq.upper() if c in "ACDEFGHIKLMNPQRSTVWY"])
    n = len(clean_seq)
    if n < 2:
        return {"cleavage_sites": [], "derived_peptides_by_enzyme": {}, "major_derived_peptides": []}

    if prob_profiles is None:
        _, prob_profiles = extract_protease_susceptibility_profiles(clean_seq)

    cleavage_sites: List[Dict[str, Any]] = []
    derived_by_enzyme: Dict[str, List[Dict[str, Any]]] = {}
    major_fragments: List[Dict[str, Any]] = []

    for enzyme, probs in prob_profiles.items():
        compartment = PROTEASE_COMPARTMENTS.get(enzyme, "Physiological Fluids")
        sites_for_enzyme = []

        for b_idx, p in enumerate(probs):
            bond_pos = b_idx + 1  # 1-indexed (after residue bond_pos)
            if p >= threshold:
                p1_res = clean_seq[bond_pos - 1]
                p1p_res = clean_seq[bond_pos] if bond_pos < n else ""
                site_info = {
                    "enzyme": enzyme,
                    "compartment": compartment,
                    "position": bond_pos,
                    "p1": f"{p1_res}{bond_pos}",
                    "p1_prime": f"{p1p_res}{bond_pos + 1}",
                    "scissile_bond": f"{p1_res}{bond_pos} ✂ {p1p_res}{bond_pos + 1}",
                    "probability": round(float(p), 4),
                    "confidence": "High" if p >= 0.70 else "Moderate"
                }
                cleavage_sites.append(site_info)
                sites_for_enzyme.append(bond_pos)

        # Generate derived fragments for this enzyme
        cut_points = sorted(list(set(sites_for_enzyme)))
        fragments = []
        start_idx = 0

        for cut in cut_points:
            frag_seq = clean_seq[start_idx:cut]
            if len(frag_seq) > 0:
                fragments.append({
                    "fragment_sequence": frag_seq,
                    "length": len(frag_seq),
                    "start_pos": start_idx + 1,
                    "end_pos": cut,
                    "range": f"{start_idx + 1}–{cut}",
                    "generating_enzyme": enzyme,
                    "compartment": compartment,
                    "n_terminal_bond": "Peptide N-terminus" if start_idx == 0 else f"{clean_seq[start_idx-1]}{start_idx} ✂ {clean_seq[start_idx]}{start_idx+1}",
                    "c_terminal_bond": f"{clean_seq[cut-1]}{cut} ✂ {clean_seq[cut]}{cut+1}" if cut < n else "Peptide C-terminus"
                })
            start_idx = cut

        # Last segment to C-terminus
        if start_idx < n:
            frag_seq = clean_seq[start_idx:n]
            if len(frag_seq) > 0:
                fragments.append({
                    "fragment_sequence": frag_seq,
                    "length": len(frag_seq),
                    "start_pos": start_idx + 1,
                    "end_pos": n,
                    "range": f"{start_idx + 1}–{n}",
                    "generating_enzyme": enzyme,
                    "compartment": compartment,
                    "n_terminal_bond": "Peptide N-terminus" if start_idx == 0 else f"{clean_seq[start_idx-1]}{start_idx} ✂ {clean_seq[start_idx]}{start_idx+1}",
                    "c_terminal_bond": "Peptide C-terminus"
                })

        derived_by_enzyme[enzyme] = fragments
        for f in fragments:
            if f["length"] >= 3:
                major_fragments.append(f)

    # Sort cleavage sites by descending probability
    cleavage_sites.sort(key=lambda s: -s["probability"])

    return {
        "cleavage_sites": cleavage_sites,
        "derived_peptides_by_enzyme": derived_by_enzyme,
        "major_derived_peptides": major_fragments
    }
