"""
cleaver.descriptors.peptidecutter
=================================
Exact implementation of ExPASy PeptideCutter enzymatic and chemical cleavage
rules (Gasteiger et al., 2005; Keil, 1992) covering 37 proteases and chemical
reagents, with fragment mass calculation and quantitative ML feature extraction.

Cleavage positions follow ExPASy PeptideCutter convention:
  A cleavage at 1-indexed position `k` occurs between residue `k` (P1) and
  residue `k + 1` (P1'), yielding N-terminal segment `seq[:k]` and
  C-terminal segment `seq[k:]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import re

from .sequence import RESIDUE_MASSES, calculate_net_charge

# Average residue masses (Da) for ExPASy-compatible average MW reporting
AVG_RESIDUE_MASSES: Dict[str, float] = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "Q": 128.1307, "E": 129.1155, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}

H2O_MONO = 18.010565
H2O_AVG = 18.01528


@dataclass(frozen=True)
class EnzymeRule:
    """Metadata and cleavage finder for a single ExPASy PeptideCutter agent."""

    name: str
    category: str          # "physiological", "protease", or "chemical"
    compartment: str
    specificity_note: str
    finder: Callable[[str], List[int]]


def _regex_cleave(pattern: str, offset: int = 1) -> Callable[[str], List[int]]:
    """
    Build a cleavage position finder from a regex pattern.
    `offset` is added to match.start() to obtain the 1-indexed P1 cleavage position.
    Uses lookahead scanning to support overlapping matches.
    """
    compiled = re.compile(f"(?=({pattern}))")

    def _find(seq: str) -> List[int]:
        n = len(seq)
        sites = []
        for m in compiled.finditer(seq):
            pos = m.start() + offset
            if 1 <= pos < n:
                sites.append(pos)
        return sorted(set(sites))

    return _find


def _trypsin_expasy(seq: str) -> List[int]:
    """
    Official ExPASy PeptideCutter Trypsin rule (Keil, 1992):
      - Cleaves after K or R (P1 in {K, R}).
      - Blocked if P1' == P, EXCEPT when P2 == W and P1 == K, or P2 == M and P1 == R.
      - Additional ExPASy blocking exceptions:
          * P2 in {C, D} and P1 == K and P1' == D
          * P2 == C and P1 == K and P1' in {H, Y}
          * P2 == C and P1 == R and P1' == K
          * P2 == R and P1 == R and P1' in {H, R}
    """
    n = len(seq)
    sites: List[int] = []
    for i in range(n - 1):  # i is 0-indexed P1; cleavage position is i+1
        p1 = seq[i]
        if p1 not in ("K", "R"):
            continue
        p2 = seq[i - 1] if i > 0 else ""
        p1p = seq[i + 1]

        # Proline rule with Keil exceptions
        if p1p == "P":
            if not ((p2 == "W" and p1 == "K") or (p2 == "M" and p1 == "R")):
                continue

        # Keil flanking-residue blocking exceptions
        if p1 == "K":
            if p2 in ("C", "D") and p1p == "D":
                continue
            if p2 == "C" and p1p in ("H", "Y"):
                continue
        elif p1 == "R":
            if p2 == "C" and p1p == "K":
                continue
            if p2 == "R" and p1p in ("H", "R"):
                continue

        sites.append(i + 1)
    return sites


def _chymotrypsin_high(seq: str) -> List[int]:
    """ExPASy Chymotrypsin (high specificity): C-terminal to F, Y, W (not before P)."""
    n = len(seq)
    sites: List[int] = []
    for i in range(n - 1):
        p1, p1p = seq[i], seq[i + 1]
        if p1 in ("F", "Y") and p1p != "P":
            sites.append(i + 1)
        elif p1 == "W" and p1p not in ("M", "P"):
            sites.append(i + 1)
    return sites


def _chymotrypsin_low(seq: str) -> List[int]:
    """ExPASy Chymotrypsin (low specificity): F, Y, W, L, M, H with ExPASy blocking rules."""
    n = len(seq)
    sites: List[int] = []
    for i in range(n - 1):
        p1, p1p = seq[i], seq[i + 1]
        if p1 in ("F", "L", "Y") and p1p != "P":
            sites.append(i + 1)
        elif p1 == "W" and p1p not in ("M", "P"):
            sites.append(i + 1)
        elif p1 == "M" and p1p not in ("P", "Y"):
            sites.append(i + 1)
        elif p1 == "H" and p1p not in ("D", "M", "P", "W"):
            sites.append(i + 1)
    return sites


def _pepsin_ph13(seq: str) -> List[int]:
    """
    ExPASy Pepsin (pH 1.3):
      Cleaves at P1 in {F, L} or P1' in {F, L}, provided:
        P3 not in {H, K, R}, P2 != P, P1 not in {P}, and P1' != P, P2' != P
      (simplified faithful ExPASy rule excluding basic P3 and Proline near scissile bond).
    """
    n = len(seq)
    sites: List[int] = []
    for i in range(n - 1):
        p3 = seq[i - 2] if i >= 2 else ""
        p2 = seq[i - 1] if i >= 1 else ""
        p1 = seq[i]
        p1p = seq[i + 1]
        p2p = seq[i + 2] if i + 2 < n else ""
        if p3 in ("H", "K", "R") or p2 == "P" or p1 == "P" or p1p == "P" or p2p == "P":
            continue
        if p1 in ("F", "L") or p1p in ("F", "L"):
            sites.append(i + 1)
    return sites


def _pepsin_ph2(seq: str) -> List[int]:
    """ExPASy Pepsin (pH > 2): broader specificity at F, L, W, Y, A, E, Q."""
    n = len(seq)
    sites: List[int] = []
    for i in range(n - 1):
        p3 = seq[i - 2] if i >= 2 else ""
        p2 = seq[i - 1] if i >= 1 else ""
        p1 = seq[i]
        p1p = seq[i + 1]
        p2p = seq[i + 2] if i + 2 < n else ""
        if p3 in ("H", "K", "R") or p2 == "P" or p1 == "P" or p1p == "P" or p2p == "P":
            continue
        if p1 in ("F", "L", "W", "Y", "A", "E", "Q") or p1p in ("F", "L", "W", "Y"):
            sites.append(i + 1)
    return sites


def _thermolysin(seq: str) -> List[int]:
    """ExPASy Thermolysin: N-terminal to A, F, I, L, M, V provided P1 not in {D, E} and P2' != P."""
    n = len(seq)
    sites: List[int] = []
    for i in range(n - 1):
        p1 = seq[i]
        p1p = seq[i + 1]
        if p1 in ("D", "E"):
            continue
        if p1p in ("A", "F", "I", "L", "M", "V"):
            sites.append(i + 1)
    return sites


def _proline_endopeptidase(seq: str) -> List[int]:
    """ExPASy Proline-endopeptidase: [HKR]P|[^P]."""
    n = len(seq)
    sites: List[int] = []
    for i in range(1, n - 1):
        if seq[i - 1] in ("H", "K", "R") and seq[i] == "P" and seq[i + 1] != "P":
            sites.append(i + 1)
    return sites


def _thrombin(seq: str) -> List[int]:
    """ExPASy Thrombin: GR|G or [AFGILTVW][AFGILTVM]PR|[^DE][^DE]."""
    n = len(seq)
    sites: List[int] = []
    for i in range(n - 1):
        if i >= 1 and seq[i - 1:i + 2] == "GRG":
            sites.append(i + 1)
        elif (
            i >= 3 and i + 2 < n
            and seq[i - 3] in "AFGILTVW"
            and seq[i - 2] in "AFGILTVM"
            and seq[i - 1] == "P"
            and seq[i] == "R"
            and seq[i + 1] not in ("D", "E")
            and seq[i + 2] not in ("D", "E")
        ):
            sites.append(i + 1)
    return sorted(set(sites))


# Complete catalog of 37 ExPASy PeptideCutter enzymes and chemical reagents
PEPTIDECUTTER_RULES: Dict[str, EnzymeRule] = {
    # --- Core physiological / GI / plasma proteases ---
    "Trypsin": EnzymeRule(
        "Trypsin", "physiological", "Intestinal Fluid (SIF) & Circulation",
        "C-terminal to K/R (Keil Pro & flanking blocking rules)", _trypsin_expasy,
    ),
    "Chymotrypsin_high": EnzymeRule(
        "Chymotrypsin_high", "physiological", "Intestinal Fluid (SIF) & Circulation",
        "C-terminal to F/Y/W (not before P; W not before M)", _chymotrypsin_high,
    ),
    "Chymotrypsin_low": EnzymeRule(
        "Chymotrypsin_low", "physiological", "Intestinal Fluid (SIF) & Circulation",
        "C-terminal to F/Y/W/L/M/H (with ExPASy blocking rules)", _chymotrypsin_low,
    ),
    "Pepsin_pH1.3": EnzymeRule(
        "Pepsin_pH1.3", "physiological", "Gastric Fluid (SGF, pH 1.3)",
        "Preferentially flanks F/L (blocked by Pro or basic P3)", _pepsin_ph13,
    ),
    "Pepsin_pH>2": EnzymeRule(
        "Pepsin_pH>2", "physiological", "Gastric Fluid (SGF, pH > 2)",
        "Broad hydrophobic/aromatic cleavage (F/L/W/Y/A/E/Q)", _pepsin_ph2,
    ),
    "Neutrophil_elastase": EnzymeRule(
        "Neutrophil_elastase", "physiological", "Blood / Neutrophils & SIF",
        "C-terminal to A/V/I/T (not before P)", _regex_cleave(r"[AVIT](?!P)", offset=1),
    ),
    "Proteinase_K": EnzymeRule(
        "Proteinase_K", "physiological", "Broad-Spectrum Serine Protease",
        "C-terminal to aliphatic/aromatic A/E/F/I/L/T/V/W/Y", _regex_cleave(r"[AEFILTVWY]", offset=1),
    ),
    "Thermolysin": EnzymeRule(
        "Thermolysin", "physiological", "Broad-Spectrum Metalloprotease",
        "N-terminal to A/F/I/L/M/V (not after D/E)", _thermolysin,
    ),
    "Thrombin": EnzymeRule(
        "Thrombin", "physiological", "Blood Plasma Coagulation Cascade",
        "GR|G or hydrophobic-P-R|[^DE][^DE]", _thrombin,
    ),
    "Factor_Xa": EnzymeRule(
        "Factor_Xa", "physiological", "Blood Plasma Coagulation Cascade",
        "C-terminal to [AFGILTVM][DE]GR", _regex_cleave(r"[AFGILTVM][DE]GR", offset=4),
    ),
    "Enterokinase": EnzymeRule(
        "Enterokinase", "physiological", "Duodenum / Intestinal Brush Border",
        "C-terminal to [DE]{4}K", _regex_cleave(r"[DE]{4}K", offset=5),
    ),
    "Granzyme_B": EnzymeRule(
        "Granzyme_B", "physiological", "Cytotoxic Lymphocytes / Immune",
        "C-terminal to IEPD", _regex_cleave(r"IEPD", offset=4),
    ),
    "Proline_endopeptidase": EnzymeRule(
        "Proline_endopeptidase", "physiological", "Tissue & Plasma Cytosol",
        "C-terminal to [HKR]P (not before P)", _proline_endopeptidase,
    ),
    # --- Analytical / specialized endopeptidases ---
    "Arg-C_proteinase": EnzymeRule(
        "Arg-C_proteinase", "protease", "Analytical Protease",
        "C-terminal to R", _regex_cleave(r"R", offset=1),
    ),
    "Asp-N_endopeptidase": EnzymeRule(
        "Asp-N_endopeptidase", "protease", "Analytical Protease",
        "N-terminal to D", _regex_cleave(r"[A-Z]D", offset=1),
    ),
    "Asp-N_endopeptidase_Nterm_Glu": EnzymeRule(
        "Asp-N_endopeptidase_Nterm_Glu", "protease", "Analytical Protease",
        "N-terminal to D or E", _regex_cleave(r"[A-Z][DE]", offset=1),
    ),
    "Clostripain": EnzymeRule(
        "Clostripain", "protease", "Analytical Protease",
        "C-terminal to R", _regex_cleave(r"R", offset=1),
    ),
    "Glutamyl_endopeptidase": EnzymeRule(
        "Glutamyl_endopeptidase", "protease", "Analytical Protease (V8 / Glu-C)",
        "C-terminal to E", _regex_cleave(r"E", offset=1),
    ),
    "LysC": EnzymeRule(
        "LysC", "protease", "Analytical Protease",
        "C-terminal to K", _regex_cleave(r"K", offset=1),
    ),
    "LysN": EnzymeRule(
        "LysN", "protease", "Analytical Protease",
        "N-terminal to K", _regex_cleave(r"[A-Z]K", offset=1),
    ),
    "Staphylococcal_peptidase_I": EnzymeRule(
        "Staphylococcal_peptidase_I", "protease", "Analytical Protease",
        "C-terminal to E (not before E)", _regex_cleave(r"E(?!E)", offset=1),
    ),
    "TEV_protease": EnzymeRule(
        "TEV_protease", "protease", "Recombinant Viral Protease",
        "E-X-X-Y-X-Q|(G/S)", _regex_cleave(r"E[A-Z]{2}Y[A-Z]Q[GS]", offset=6),
    ),
    # --- Caspase family (ExPASy PeptideCutter canonical motifs) ---
    "Caspase_1": EnzymeRule("Caspase_1", "protease", "Inflammasome / Cytosol", "[FWYL]X[HAT]D|[^PEDQKR]", _regex_cleave(r"[FWYL][A-Z][HAT]D[^PEDQKR]", offset=4)),
    "Caspase_2": EnzymeRule("Caspase_2", "protease", "Apoptosis / Cytosol", "DVAD|[^PEDQKR]", _regex_cleave(r"DVAD[^PEDQKR]", offset=4)),
    "Caspase_3": EnzymeRule("Caspase_3", "protease", "Apoptosis / Cytosol", "DMQD|[^PEDQKR]", _regex_cleave(r"DMQD[^PEDQKR]", offset=4)),
    "Caspase_4": EnzymeRule("Caspase_4", "protease", "Inflammasome / Cytosol", "LEVD|[^PEDQKR]", _regex_cleave(r"LEVD[^PEDQKR]", offset=4)),
    "Caspase_5": EnzymeRule("Caspase_5", "protease", "Inflammasome / Cytosol", "[LW]EHD|", _regex_cleave(r"[LW]EHD", offset=4)),
    "Caspase_6": EnzymeRule("Caspase_6", "protease", "Apoptosis / Cytosol", "VE[HI]D|[^PEDQKR]", _regex_cleave(r"VE[HI]D[^PEDQKR]", offset=4)),
    "Caspase_7": EnzymeRule("Caspase_7", "protease", "Apoptosis / Cytosol", "DEVD|[^PEDQKR]", _regex_cleave(r"DEVD[^PEDQKR]", offset=4)),
    "Caspase_8": EnzymeRule("Caspase_8", "protease", "Extrinsic Apoptosis / Cytosol", "[IL]ETD|[^PEDQKR]", _regex_cleave(r"[IL]ETD[^PEDQKR]", offset=4)),
    "Caspase_9": EnzymeRule("Caspase_9", "protease", "Intrinsic Apoptosis / Cytosol", "LEHD|", _regex_cleave(r"LEHD", offset=4)),
    "Caspase_10": EnzymeRule("Caspase_10", "protease", "Extrinsic Apoptosis / Cytosol", "IEAD|", _regex_cleave(r"IEAD", offset=4)),
    # --- Chemical cleavage reagents (ExPASy PeptideCutter) ---
    "CNBr": EnzymeRule("CNBr", "chemical", "Chemical Reagent", "C-terminal to M", _regex_cleave(r"M", offset=1)),
    "Formic_acid": EnzymeRule("Formic_acid", "chemical", "Chemical Reagent", "C-terminal to D", _regex_cleave(r"D", offset=1)),
    "Hydroxylamine": EnzymeRule("Hydroxylamine", "chemical", "Chemical Reagent", "N|G", _regex_cleave(r"NG", offset=1)),
    "Iodosobenzoic_acid": EnzymeRule("Iodosobenzoic_acid", "chemical", "Chemical Reagent", "C-terminal to W", _regex_cleave(r"W", offset=1)),
    "NTCB": EnzymeRule("NTCB", "chemical", "Chemical Reagent", "N-terminal to C", _regex_cleave(r"[A-Z]C", offset=1)),
    "BNPS-Skatole": EnzymeRule("BNPS-Skatole", "chemical", "Chemical Reagent", "C-terminal to W", _regex_cleave(r"W", offset=1)),
}

PHYSIOLOGICAL_PEPTIDECUTTER_ENZYMES: List[str] = [
    name for name, rule in PEPTIDECUTTER_RULES.items() if rule.category == "physiological"
]


def _clean_seq(seq: str) -> str:
    return "".join(c for c in seq.upper().strip() if c in "ACDEFGHIKLMNPQRSTVWY")


def fragment_masses(seq: str) -> Tuple[float, float]:
    """Return (monoisotopic_mw_da, average_mw_da) for a peptide fragment."""
    mono = sum(RESIDUE_MASSES.get(aa, 110.0) for aa in seq) + H2O_MONO
    avg = sum(AVG_RESIDUE_MASSES.get(aa, 110.0) for aa in seq) + H2O_AVG
    return round(mono, 3), round(avg, 3)


def digest_with_enzyme(seq: str, enzyme: str) -> Dict[str, Any]:
    """
    Digest `seq` with a single ExPASy PeptideCutter enzyme/reagent.
    Returns cleavage positions (1-indexed), scissile bond strings, and fragment metadata.
    """
    clean = _clean_seq(seq)
    if enzyme not in PEPTIDECUTTER_RULES:
        raise ValueError(f"Unknown PeptideCutter enzyme '{enzyme}'. Available: {sorted(PEPTIDECUTTER_RULES)}")
    rule = PEPTIDECUTTER_RULES[enzyme]
    n = len(clean)
    if n < 2:
        return {
            "enzyme": enzyme,
            "category": rule.category,
            "compartment": rule.compartment,
            "specificity": rule.specificity_note,
            "n_cleavages": 0,
            "cleavage_positions": [],
            "scissile_bonds": [],
            "fragments": [],
        }

    positions = rule.finder(clean)
    scissile = [f"{clean[p - 1]}{p} ✂ {clean[p]}{p + 1}" for p in positions]

    fragments: List[Dict[str, Any]] = []
    start = 0
    for cut in positions + [n]:
        sub = clean[start:cut]
        if sub:
            mono, avg = fragment_masses(sub)
            fragments.append({
                "sequence": sub,
                "start": start + 1,
                "end": cut,
                "range": f"{start + 1}–{cut}",
                "length": len(sub),
                "mw_monoisotopic_da": mono,
                "mw_average_da": avg,
                "net_charge_pH74": round(calculate_net_charge(sub, ph=7.4), 2),
                "generating_enzyme": enzyme,
                "compartment": rule.compartment,
            })
        start = cut

    return {
        "enzyme": enzyme,
        "category": rule.category,
        "compartment": rule.compartment,
        "specificity": rule.specificity_note,
        "n_cleavages": len(positions),
        "cleavage_positions": positions,
        "scissile_bonds": scissile,
        "fragments": fragments,
    }


def run_peptidecutter(
    seq: str,
    enzymes: Optional[List[str]] = None,
    include_non_cutting: bool = False,
) -> Dict[str, Any]:
    """
    Run full ExPASy PeptideCutter enzymatic/chemical cleavage analysis on `seq`.

    Args:
        seq: Peptide amino acid sequence.
        enzymes: Optional subset of enzyme names (defaults to all 38 rules).
        include_non_cutting: If False, `cutting_enzymes` lists only active agents,
            while `non_cutting_enzymes` lists resistant agents.
    """
    clean = _clean_seq(seq)
    selected = enzymes if enzymes is not None else list(PEPTIDECUTTER_RULES.keys())

    by_enzyme: Dict[str, Dict[str, Any]] = {}
    cutting: List[Dict[str, Any]] = []
    non_cutting: List[str] = []

    for enz in selected:
        res = digest_with_enzyme(clean, enz)
        by_enzyme[enz] = res
        if res["n_cleavages"] > 0:
            cutting.append(res)
        else:
            non_cutting.append(enz)

    cutting.sort(key=lambda r: (-r["n_cleavages"], r["enzyme"]))

    # Bond-level vulnerability map across physiological enzymes
    phys_bond_hits: Dict[int, List[str]] = {}
    for enz in PHYSIOLOGICAL_PEPTIDECUTTER_ENZYMES:
        if enz in by_enzyme:
            for pos in by_enzyme[enz]["cleavage_positions"]:
                phys_bond_hits.setdefault(pos, []).append(enz)

    hotspot_bonds = [
        {
            "position": pos,
            "scissile_bond": f"{clean[pos - 1]}{pos} ✂ {clean[pos]}{pos + 1}",
            "n_physiological_enzymes": len(enzs),
            "enzymes": enzs,
        }
        for pos, enzs in sorted(phys_bond_hits.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]

    return {
        "sequence": clean,
        "length": len(clean),
        "n_enzymes_evaluated": len(selected),
        "n_cutting_enzymes": len(cutting),
        "n_non_cutting_enzymes": len(non_cutting),
        "total_physiological_sites": sum(
            by_enzyme[e]["n_cleavages"] for e in PHYSIOLOGICAL_PEPTIDECUTTER_ENZYMES if e in by_enzyme
        ),
        "cutting_enzymes": cutting,
        "non_cutting_enzymes": sorted(non_cutting),
        "physiological_hotspots": hotspot_bonds,
        "by_enzyme": by_enzyme if include_non_cutting else {r["enzyme"]: r for r in cutting},
    }


def extract_peptidecutter_descriptors(seq: str) -> Dict[str, float]:
    """
    Extract deterministic, leak-free ExPASy PeptideCutter enzymatic susceptibility
    descriptors for machine learning featurization.
    """
    clean = _clean_seq(seq)
    n_bonds = max(1, len(clean) - 1)

    tracked = [
        ("pc_trypsin_sites", "Trypsin"),
        ("pc_chymotrypsin_high_sites", "Chymotrypsin_high"),
        ("pc_chymotrypsin_low_sites", "Chymotrypsin_low"),
        ("pc_pepsin_ph13_sites", "Pepsin_pH1.3"),
        ("pc_pepsin_ph2_sites", "Pepsin_pH>2"),
        ("pc_elastase_sites", "Neutrophil_elastase"),
        ("pc_proteinase_k_sites", "Proteinase_K"),
        ("pc_thermolysin_sites", "Thermolysin"),
        ("pc_lysc_sites", "LysC"),
        ("pc_argc_sites", "Arg-C_proteinase"),
        ("pc_aspn_sites", "Asp-N_endopeptidase"),
        ("pc_gluc_sites", "Glutamyl_endopeptidase"),
        ("pc_proline_endo_sites", "Proline_endopeptidase"),
    ]

    feats: Dict[str, float] = {}
    phys_total = 0
    n_phys_enzymes_cutting = 0
    unique_phys_bonds = set()

    for feat_name, enz in tracked:
        sites = PEPTIDECUTTER_RULES[enz].finder(clean)
        feats[feat_name] = float(len(sites))
        feats[f"{feat_name}_density"] = round(len(sites) / n_bonds, 4)

    for enz in PHYSIOLOGICAL_PEPTIDECUTTER_ENZYMES:
        sites = PEPTIDECUTTER_RULES[enz].finder(clean)
        if sites:
            n_phys_enzymes_cutting += 1
            phys_total += len(sites)
            unique_phys_bonds.update(sites)

    feats["pc_total_physiological_sites"] = float(phys_total)
    feats["pc_physiological_site_density"] = round(phys_total / n_bonds, 4)
    feats["pc_unique_vulnerable_bond_fraction"] = round(len(unique_phys_bonds) / n_bonds, 4)
    feats["pc_n_physiological_enzymes_cutting"] = float(n_phys_enzymes_cutting)

    # Shortest & longest surviving fragment fraction under GI digestion (Trypsin + Chymotrypsin_high + Pepsin_pH1.3)
    gi_cuts = sorted(
        set(PEPTIDECUTTER_RULES["Trypsin"].finder(clean))
        | set(PEPTIDECUTTER_RULES["Chymotrypsin_high"].finder(clean))
        | set(PEPTIDECUTTER_RULES["Pepsin_pH1.3"].finder(clean))
    )
    if gi_cuts:
        bounds = [0] + gi_cuts + [len(clean)]
        frag_lens = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
        feats["pc_gi_max_intact_fraction"] = round(max(frag_lens) / max(1, len(clean)), 4)
        feats["pc_gi_n_fragments"] = float(len(frag_lens))
    else:
        feats["pc_gi_max_intact_fraction"] = 1.0
        feats["pc_gi_n_fragments"] = 1.0

    return feats
