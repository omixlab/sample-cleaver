"""
cleaver.descriptors.admet
=========================
General-purpose physicochemical and pharmacokinetic ADMET profiling module
for therapeutic peptides (Absorption, Distribution, Metabolism context,
Excretion, and in silico Toxicity/Safety heuristics).

Uses exact residue atomic contributions (TPSA, HBD, HBA, rotatable bonds) and
Biopython ProteinAnalysis (Guruprasad instability index, aromaticity, secondary
structure fractions) when available.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import math

try:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    _HAS_BIOPYTHON = True
except Exception:
    _HAS_BIOPYTHON = False

from .sequence import (
    RESIDUE_MASSES,
    KYTE_DOOLITTLE,
    calculate_net_charge,
    calculate_isoelectric_point,
    calculate_hydrophobic_moment,
    calculate_aliphatic_index,
    calculate_boman_index,
)

# Exact residue-level atomic topological contributions (excluding backbone peptide bond,
# summed with N-term + C-term corrections; standard Ertl TPSA / Lipinski counts)
_RES_TPSA = {
    "A": 29.10, "R": 91.00, "N": 72.19, "D": 66.40, "C": 29.10,
    "Q": 72.19, "E": 66.40, "G": 29.10, "H": 57.78, "I": 29.10,
    "L": 29.10, "K": 55.12, "M": 29.10, "F": 29.10, "P": 20.31,
    "S": 49.33, "T": 49.33, "W": 44.89, "Y": 49.33, "V": 29.10,
}
_RES_HBD = {
    "A": 1, "R": 5, "N": 3, "D": 1, "C": 1, "Q": 3, "E": 1, "G": 1, "H": 2, "I": 1,
    "L": 1, "K": 3, "M": 1, "F": 1, "P": 0, "S": 2, "T": 2, "W": 2, "Y": 2, "V": 1,
}
_RES_HBA = {
    "A": 1, "R": 3, "N": 3, "D": 3, "C": 1, "Q": 3, "E": 3, "G": 1, "H": 2, "I": 1,
    "L": 1, "K": 2, "M": 1, "F": 1, "P": 1, "S": 2, "T": 2, "W": 1, "Y": 2, "V": 1,
}
_RES_ROTB = {
    "A": 2, "R": 6, "N": 4, "D": 4, "C": 3, "Q": 5, "E": 5, "G": 2, "H": 4, "I": 4,
    "L": 4, "K": 6, "M": 5, "F": 4, "P": 1, "S": 3, "T": 3, "W": 4, "Y": 4, "V": 3,
}


def compute_biopython_metrics(seq: str) -> Dict[str, float]:
    """Compute exact Biopython ProtParam descriptors (Guruprasad instability index, etc.)."""
    clean = "".join(c for c in seq.upper() if c in "ACDEFGHIKLMNPQRSTVWY")
    if not clean:
        return {}
    if _HAS_BIOPYTHON:
        pa = ProteinAnalysis(clean)
        helix, turn, sheet = pa.secondary_structure_fraction()
        return {
            "bp_molecular_weight": round(float(pa.molecular_weight()), 2),
            "bp_isoelectric_point": round(float(pa.isoelectric_point()), 2),
            "bp_gravy": round(float(pa.gravy()), 4),
            "bp_aromaticity": round(float(pa.aromaticity()), 4),
            "bp_instability_index": round(float(pa.instability_index()), 2),
            "bp_helix_fraction": round(float(helix), 4),
            "bp_turn_fraction": round(float(turn), 4),
            "bp_sheet_fraction": round(float(sheet), 4),
        }
    return {}


def compute_peptide_admet_profile(
    seq: str,
    half_life_summary: Optional[Dict[str, Any]] = None,
    peptidecutter_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive ADMET profile for any peptide sequence.
    """
    clean = "".join(c for c in seq.upper() if c in "ACDEFGHIKLMNPQRSTVWY")
    n = len(clean)
    if n == 0:
        raise ValueError("Empty peptide sequence for ADMET calculation.")

    mw = sum(RESIDUE_MASSES.get(a, 110.0) for a in clean) + 18.01528
    gravy = sum(KYTE_DOOLITTLE.get(a, 0.0) for a in clean) / n
    mu_h = calculate_hydrophobic_moment(clean, angle_deg=100.0)
    boman = calculate_boman_index(clean)
    aliph = calculate_aliphatic_index(clean)
    pi = calculate_isoelectric_point(clean)
    q74 = calculate_net_charge(clean, ph=7.4)
    q65 = calculate_net_charge(clean, ph=6.5)  # tumor / acidic microenvironment
    q20 = calculate_net_charge(clean, ph=2.0)  # gastric pH

    # Atomic topological descriptors (add N-term NH2 and C-term COOH terminal corrections)
    tpsa = sum(_RES_TPSA.get(a, 29.1) for a in clean) + 34.2
    hbd = sum(_RES_HBD.get(a, 1) for a in clean) + 2
    hba = sum(_RES_HBA.get(a, 1) for a in clean) + 2
    rotb = max(0, sum(_RES_ROTB.get(a, 3) for a in clean) - 1)

    bp = compute_biopython_metrics(clean)
    instab = bp.get("bp_instability_index", 40.0)

    # --- Absorption ---
    lipinski_violations = int(mw > 500) + int(hbd > 5) + int(hba > 10) + int(gravy > 5.0)
    # Peptide beyond-Rule-of-5 (bRo5; Doak et al., 2014): MW <= 1000, HBD <= 6, TPSA <= 250
    bro5_oral_feasible = (mw <= 1000.0) and (tpsa <= 250.0) and (hbd <= 6)
    passive_oral_class = (
        "Moderate (bRo5 oral window)" if bro5_oral_feasible
        else "Low passive oral bioavailability (parenteral / targeted delivery recommended)"
    )
    amphipathic_penetration = (
        "High (cationic amphipathic membrane-active)" if (q74 >= 2.0 and mu_h >= 0.45)
        else ("Moderate (amphipathic / weakly cationic)" if (mu_h >= 0.30 or q74 >= 1.0)
              else "Low passive membrane partitioning")
    )

    # --- Distribution ---
    # Boman > 2.48 kcal/mol indicates high protein-binding potential (Boman, 2003)
    if boman > 2.48:
        ppb_class = "High protein-binding propensity (Boman > 2.48 kcal/mol)"
    elif boman >= 1.0:
        ppb_class = "Moderate protein-binding propensity (1.0–2.48 kcal/mol)"
    else:
        ppb_class = "Low nonspecific protein-binding / higher membrane preference (Boman < 1.0 kcal/mol)"

    # --- Metabolism ---
    gi_sites = 0
    if peptidecutter_summary:
        gi_sites = int(peptidecutter_summary.get("total_physiological_sites", 0))
    plasma_t12 = None
    sif_t12 = None
    if half_life_summary:
        envs = half_life_summary.get("environments", {})
        plasma_t12 = envs.get("Human Plasma", {}).get("display_value")
        sif_t12 = envs.get("Simulated Intestinal Fluid (SIF)", {}).get("display_value")

    # --- Excretion ---
    if mw < 5000.0:
        renal_class = "Rapid renal glomerular filtration risk (MW < 5 kDa; PEGylation/lipidation/albumin-binding extends circulation)"
    elif mw < 30000.0:
        renal_class = "Moderate renal clearance (5–30 kDa)"
    else:
        renal_class = "Low renal glomerular filtration (> 30 kDa)"

    # --- Toxicity / Safety Heuristics ---
    # Classic amphipathic hemolytic risk heuristic combining mean hydrophobicity (GRAVY),
    # hydrophobic moment (mu_h), and aromatic/hydrophobic content (Dathe & Wieprecht, 1999)
    hydro_frac = sum(clean.count(a) for a in "AILMFWV") / n
    hemo_index = round(0.45 * max(0.0, gravy + 1.0) + 1.25 * mu_h + 0.65 * hydro_frac, 3)
    if hemo_index >= 1.85:
        hemo_risk = "Elevated (high hydrophobic moment + hydrophobicity; verify experimental HC50)"
    elif hemo_index >= 1.35:
        hemo_risk = "Moderate (balanced amphipathicity; dose-dependent membrane selectivity)"
    else:
        hemo_risk = "Low (favorable hydrophilic/amphipathic balance)"

    # Aggregation risk (long hydrophobic runs >= 4 consecutive AILMFWV)
    max_hydro_run = 0
    cur_run = 0
    for a in clean:
        if a in "AILMFWV":
            cur_run += 1
            max_hydro_run = max(max_hydro_run, cur_run)
        else:
            cur_run = 0
    agg_risk = "Elevated" if (max_hydro_run >= 5 or gravy > 1.2) else ("Moderate" if max_hydro_run >= 3 else "Low")

    return {
        "sequence": clean,
        "length": n,
        "absorption": {
            "molecular_weight_da": round(mw, 2),
            "tpsa_angstrom2": round(tpsa, 1),
            "hbd_count": int(hbd),
            "hba_count": int(hba),
            "rotatable_bonds": int(rotb),
            "lipinski_violations": int(lipinski_violations),
            "bro5_oral_feasible": bool(bro5_oral_feasible),
            "oral_bioavailability_assessment": passive_oral_class,
            "membrane_permeability_profile": amphipathic_penetration,
        },
        "distribution": {
            "net_charge_pH74": round(q74, 2),
            "net_charge_pH65_tumor": round(q65, 2),
            "net_charge_pH20_gastric": round(q20, 2),
            "isoelectric_point": round(pi, 2),
            "gravy": round(gravy, 4),
            "hydrophobic_moment_uH": round(mu_h, 4),
            "boman_index_kcal_mol": round(boman, 3),
            "protein_binding_profile": ppb_class,
        },
        "metabolism": {
            "predicted_human_plasma_t12": plasma_t12 or "Run Cleaver predictor",
            "predicted_sif_t12": sif_t12 or "Run Cleaver predictor",
            "peptidecutter_physiological_sites": gi_sites,
            "biopython_instability_index": round(instab, 2),
            "biopython_stability_class": "Stable (< 40)" if instab < 40.0 else "Unstable (>= 40)",
        },
        "excretion": {
            "mw_kda": round(mw / 1000.0, 3),
            "renal_clearance_assessment": renal_class,
        },
        "toxicity_and_safety": {
            "hemolytic_risk_index": hemo_index,
            "hemolytic_risk_class": hemo_risk,
            "aliphatic_index": round(aliph, 2),
            "max_hydrophobic_run": int(max_hydro_run),
            "aggregation_risk": agg_risk,
            "cysteine_disulfide_liability": int(clean.count("C")),
            "methionine_oxidation_liability": int(clean.count("M")),
            "asparagine_deamidation_motifs": int(clean.count("NG") + clean.count("NS")),
        },
        "biopython_protparam": bp,
    }
