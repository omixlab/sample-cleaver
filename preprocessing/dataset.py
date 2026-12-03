"""
cleaver.preprocessing.dataset
=============================
Deterministic PEPlife experimental degradation dataset curation, environment
conditioning, CD-HIT homology clustering, and multi-modal featurization
(physicochemical + MEROPS PWMs + ExPASy PeptideCutter + Biopython ProtParam
+ chemical modifications + experimental physiological compartment).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from ..descriptors.sequence import extract_physicochemical_descriptors
from ..descriptors.protease import extract_protease_susceptibility_profiles
from ..descriptors.peptidecutter import extract_peptidecutter_descriptors
from ..descriptors.structure import extract_structural_descriptors
from ..descriptors.admet import compute_biopython_metrics


_PKG_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_PARENT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DATA_DIR = _PKG_DATA_DIR if _PKG_DATA_DIR.exists() else _PARENT_DATA_DIR

DEFAULT_PEPLIFE_CSV = DATA_DIR / "peplife_raw.csv"
if not DEFAULT_PEPLIFE_CSV.exists() and (_PARENT_DATA_DIR / "peplife_raw.csv").exists():
    DEFAULT_PEPLIFE_CSV = _PARENT_DATA_DIR / "peplife_raw.csv"

CACHE_FILE = DATA_DIR / "peplife_v2_processed_cache.joblib"

# Real physiological assay environments present in curated PEPlife
PHYSIOLOGICAL_ENVIRONMENTS: List[str] = [
    "Human Plasma",
    "Mammalian Plasma",
    "Human Serum",
    "Mammalian Serum",
    "Whole Blood",
    "Simulated Intestinal Fluid (SIF)",
    "Other / Organ Fluids",
]

ENV_COL_MAP: Dict[str, str] = {
    env: f"env_{env.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')}"
    for env in PHYSIOLOGICAL_ENVIRONMENTS
}


def clean_peptide_sequence(raw_seq: str) -> str:
    """Clean raw sequence string to standard 20 natural amino acids."""
    s = (
        str(raw_seq)
        .replace("<br>", "")
        .replace("\n", "")
        .replace("\r", "")
        .replace(" ", "")
        .strip()
        .upper()
    )
    return "".join(c for c in s if c in "ACDEFGHIKLMNPQRSTVWY")


def parse_sequence_modifications(seq: str) -> Tuple[str, Dict[str, float]]:
    """Parse canonical modification prefixes/suffixes (Ac-, -NH2, cyclo-, D-aa, PEG) and clean sequence."""
    s = str(seq).strip()
    mod_nterm_acetylated = 1.0 if ("Ac-" in s or "ac-" in s or "acetyl" in s.lower()) else 0.0
    mod_cterm_amidated = 1.0 if ("-NH2" in s or "-nh2" in s or "amid" in s.lower()) else 0.0
    mod_cyclic = 1.0 if ("cyclo" in s.lower() or "cyclic" in s.lower()) else 0.0
    stripped = (
        s.replace("cyclo-", "").replace("CYCLO-", "")
        .replace("Ac-", "").replace("ac-", "")
        .replace("-NH2", "").replace("-nh2", "")
    )
    mod_d_amino = 1.0 if any(c.islower() for c in stripped if c.isalpha()) else 0.0
    mod_pegylated = 1.0 if "peg" in s.lower() else 0.0
    clean = clean_peptide_sequence(stripped)
    mods = {
        "mod_nterm_acetylated": mod_nterm_acetylated,
        "mod_cterm_amidated": mod_cterm_amidated,
        "mod_cyclic": mod_cyclic,
        "mod_d_amino": mod_d_amino,
        "mod_pegylated": mod_pegylated,
    }
    return clean, mods


def calculate_sequence_identity(seq1: str, seq2: str) -> float:
    """Pairwise sequence identity via LCS global dynamic programming alignment."""
    l1, l2 = len(seq1), len(seq2)
    if l1 == 0 or l2 == 0:
        return 0.0
    min_len = min(l1, l2)
    max_len = max(l1, l2)
    if min_len / max_len < 0.70:
        return 0.0
    if seq1 == seq2:
        return 1.0

    dp = [[0] * (l2 + 1) for _ in range(l1 + 1)]
    for i in range(1, l1 + 1):
        c1 = seq1[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, l2 + 1):
            if c1 == seq2[j - 1]:
                row[j] = prev[j - 1] + 1
            else:
                row[j] = prev[j] if prev[j] >= row[j - 1] else row[j - 1]
    return dp[l1][l2] / min_len


def cluster_sequences_cdhit(unique_sequences: List[str], threshold: float = 0.80) -> Dict[str, str]:
    """Greedy length-sorted CD-HIT-style sequence clustering at `threshold` identity."""
    sorted_seqs = sorted(set(unique_sequences), key=lambda s: (-len(s), s))
    cluster_map: Dict[str, str] = {}
    seeds: List[str] = []

    for seq in sorted_seqs:
        assigned = False
        for idx, seed in enumerate(seeds):
            if calculate_sequence_identity(seq, seed) >= threshold:
                cluster_map[seq] = f"CL_{idx:04d}"
                assigned = True
                break
        if not assigned:
            cluster_map[seq] = f"CL_{len(seeds):04d}"
            seeds.append(seq)
    return cluster_map


def map_physiological_environment(row: pd.Series) -> str:
    """Map raw PEPlife test_sample + protease text into standardized physiological compartments."""
    ts = str(row.get("test_sample", "")).lower()
    prot = str(row.get("protease", "")).lower()
    text = f"{ts} {prot}"

    if any(k in text for k in ["intestin", "sif", "chymo", "pancrea", "trypsin"]):
        return "Simulated Intestinal Fluid (SIF)"
    if any(k in text for k in ["gastric", "sgf", "pepsin", "stomach"]):
        return "Simulated Gastric Fluid (SGF)"
    if "human" in text and "plasma" in text:
        return "Human Plasma"
    if "plasma" in text:
        return "Mammalian Plasma"
    if "human" in text and "serum" in text:
        return "Human Serum"
    if "serum" in text:
        return "Mammalian Serum"
    if any(k in text for k in ["blood", "haemo", "hemo", "injected", "intravenous"]):
        return "Whole Blood"
    if "saliva" in text or "mouth" in text:
        return "Saliva"
    return "Other / Organ Fluids"


def featurize_single_peptide(
    seq: str,
    environment: str = "Human Plasma",
    modifications: Optional[Dict[str, float]] = None,
    pdb_path: Optional[Path] = None,
    chain_id: Optional[str] = "A",
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """
    Deterministic multi-modal featurization for a single peptide instance.
    Combines:
      1. Physicochemical & compositional sequence descriptors
      2. Biopython ProtParam descriptors (Guruprasad instability index, helix/turn/sheet)
      3. Structural SASA/RSA descriptors (3D PDB if supplied, analytical surrogate otherwise)
      4. MEROPS Schechter-Berger continuous PWM cleavage susceptibility profiles
      5. ExPASy PeptideCutter 38-agent cleavage density & GI fragment features
      6. Chemical modification flags & biological modulation of exopeptidase terms
      7. One-hot physiological environment conditioning vector
    """
    clean_seq, parsed_mods = parse_sequence_modifications(seq)
    if modifications:
        parsed_mods.update({k: float(v) for k, v in modifications.items()})
    if not clean_seq:
        raise ValueError(f"Sequence '{seq}' contains no valid standard amino acids.")

    seq_feats = extract_physicochemical_descriptors(clean_seq)
    bp_feats = compute_biopython_metrics(clean_seq)
    # Keep ML/AD structural features on the exact analytical scale used during PEPlife training
    # to prevent train/inference feature-scale covariate shift when a 3D PDB is supplied.
    struct_feats_ml = extract_structural_descriptors(clean_seq, pdb_path=None)
    if pdb_path is not None:
        struct_feats_3d = extract_structural_descriptors(clean_seq, pdb_path=pdb_path, chain_id=chain_id)
        rsa_per_res = [s / 180.0 for s in struct_feats_3d.get("per_residue_sasa", [])]
    else:
        rsa_per_res = [s / 180.0 for s in struct_feats_ml.get("per_residue_sasa", [])]
    prot_feats, prob_matrix = extract_protease_susceptibility_profiles(clean_seq, rsa_per_res=rsa_per_res)
    pc_feats = extract_peptidecutter_descriptors(clean_seq)

    combined: Dict[str, float] = {}
    combined.update(seq_feats)
    combined.update(bp_feats)
    for k, v in struct_feats_ml.items():
        if isinstance(v, (int, float)):
            combined[f"struct_{k}"] = float(v)
    if pdb_path is not None:
        combined["struct_has_experimental_structure"] = 1.0
    combined.update(prot_feats)
    combined.update(pc_feats)
    combined.update(parsed_mods)

    # Biologically grounded attenuation of terminal exopeptidase terms when chemically capped
    if parsed_mods["mod_nterm_acetylated"] > 0.5:
        combined["n_term_dpp4_flag"] = 0.0
        combined["dpp-iv_max_score"] *= 0.08
        combined["dpp-iv_terminal_prob"] *= 0.05
    if parsed_mods["mod_cterm_amidated"] > 0.5:
        combined["c_term_aromatic_flag"] = 0.0
        combined["carboxypeptidase_a_max_score"] *= 0.02
        combined["carboxypeptidase_a_terminal_prob"] *= 0.02
    if parsed_mods["mod_cyclic"] > 0.5:
        combined["n_term_dpp4_flag"] = 0.0
        combined["c_term_aromatic_flag"] = 0.0
        combined["dpp-iv_max_score"] *= 0.05
        combined["carboxypeptidase_a_max_score"] *= 0.01
        combined["struct_compactness"] = combined.get("struct_compactness", 1.0) * 0.75

    # One-hot physiological environment conditioning
    for env_name, col_name in ENV_COL_MAP.items():
        combined[col_name] = 1.0 if environment == env_name else 0.0

    return combined, prob_matrix


def prepare_peplife_dataset(
    csv_path: Optional[Path] = None,
    use_cache: bool = True,
    cluster_threshold: float = 0.80,
    save_artifacts_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Stage 1 (Preprocessing): Curate, deduplicate, cluster, and featurize PEPlife.

    Deduplication is performed per unique (clean_seq, modifications, environment)
    so that genuine cross-environment half-life measurements are preserved instead
    of artificially merged.
    """
    if csv_path is None:
        csv_path = DEFAULT_PEPLIFE_CSV

    if use_cache and CACHE_FILE.exists():
        try:
            cached = joblib.load(CACHE_FILE)
            if cached.get("cluster_threshold") == cluster_threshold:
                return cached["df_samples"], cached["X_features_df"], cached["feature_names"]
        except Exception:
            pass

    if not csv_path.exists():
        raise FileNotFoundError(f"PEPlife dataset not found at: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    df = raw_df[raw_df["id"] != "id"].drop_duplicates(subset=["id"]).reset_index(drop=True)
    df["clean_seq"] = df["seq"].apply(clean_peptide_sequence)
    df["hl_sec"] = pd.to_numeric(df["hl"], errors="coerce")

    mask_valid = (
        (df["hl_sec"] > 0)
        & (df["clean_seq"].str.len() >= 3)
        & (df["clean_seq"].str.len() <= 60)
    )
    df_clean = df[mask_valid].copy().reset_index(drop=True)

    nter_str = df_clean["nter"].fillna("Free")
    cter_str = df_clean["cter"].fillna("Free")
    lin_str = df_clean["lin_cyc"].fillna("Linear")
    chiral_str = df_clean["chiral"].fillna("L")
    chem_str = df_clean["chem_mod"].fillna("None")

    df_clean["mod_nterm_acetylated"] = nter_str.str.contains("acet", case=False, na=False).astype(float)
    df_clean["mod_cterm_amidated"] = cter_str.str.contains("amid", case=False, na=False).astype(float)
    df_clean["mod_cyclic"] = lin_str.str.contains("cyclic", case=False, na=False).astype(float)
    df_clean["mod_d_amino"] = (
        chiral_str.str.contains("mix", case=False, na=False)
        | df_clean["seq"].astype(str).str.contains(r"[a-z]", regex=True)
    ).astype(float)
    df_clean["mod_pegylated"] = (
        nter_str.str.contains("peg", case=False, na=False)
        | cter_str.str.contains("peg", case=False, na=False)
        | chem_str.str.contains("peg", case=False, na=False)
    ).astype(float)
    df_clean["environment"] = df_clean.apply(map_physiological_environment, axis=1)
    df_clean["log10_hl"] = np.log10(df_clean["hl_sec"])

    # Aggregate replicate measurements per (sequence, modification state, physiological environment)
    group_cols = [
        "clean_seq",
        "environment",
        "mod_nterm_acetylated",
        "mod_cterm_amidated",
        "mod_cyclic",
        "mod_d_amino",
        "mod_pegylated",
    ]
    df_samples = (
        df_clean.groupby(group_cols, as_index=False)
        .agg(log10_hl=("log10_hl", "median"), hl_sec=("hl_sec", "median"), n_measurements=("hl_sec", "count"))
        .sort_values(["clean_seq", "environment"])
        .reset_index(drop=True)
    )

    # Sequence-identity homology clustering (both 80% primary and 40% strict sensitivity clusters)
    unique_seqs = sorted(df_samples["clean_seq"].unique(), key=lambda s: (-len(s), s))
    cluster_80 = cluster_sequences_cdhit(unique_seqs, threshold=cluster_threshold)
    cluster_40 = cluster_sequences_cdhit(unique_seqs, threshold=0.40)
    df_samples["cluster"] = df_samples["clean_seq"].map(cluster_80)
    df_samples["cluster_40"] = df_samples["clean_seq"].map(cluster_40)

    # Precompute sequence-inherent descriptors once per unique sequence
    seq_cache: Dict[str, Dict[str, float]] = {}
    for seq in unique_seqs:
        sf = extract_physicochemical_descriptors(seq)
        bp = compute_biopython_metrics(seq)
        st = extract_structural_descriptors(seq, pdb_path=None)
        rsa = [s / 180.0 for s in st.get("per_residue_sasa", [])]
        pf, _ = extract_protease_susceptibility_profiles(seq, rsa_per_res=rsa)
        pc = extract_peptidecutter_descriptors(seq)
        merged = {**sf, **bp, **{f"struct_{k}": float(v) for k, v in st.items() if isinstance(v, (int, float))}, **pf, **pc}
        seq_cache[seq] = merged

    records: List[Dict[str, float]] = []
    for _, r in df_samples.iterrows():
        row_feats = dict(seq_cache[r["clean_seq"]])
        row_feats["mod_nterm_acetylated"] = float(r["mod_nterm_acetylated"])
        row_feats["mod_cterm_amidated"] = float(r["mod_cterm_amidated"])
        row_feats["mod_cyclic"] = float(r["mod_cyclic"])
        row_feats["mod_d_amino"] = float(r["mod_d_amino"])
        row_feats["mod_pegylated"] = float(r["mod_pegylated"])

        if row_feats["mod_nterm_acetylated"] > 0.5:
            row_feats["n_term_dpp4_flag"] = 0.0
            row_feats["dpp-iv_max_score"] *= 0.08
            row_feats["dpp-iv_terminal_prob"] *= 0.05
        if row_feats["mod_cterm_amidated"] > 0.5:
            row_feats["c_term_aromatic_flag"] = 0.0
            row_feats["carboxypeptidase_a_max_score"] *= 0.02
            row_feats["carboxypeptidase_a_terminal_prob"] *= 0.02
        if row_feats["mod_cyclic"] > 0.5:
            row_feats["n_term_dpp4_flag"] = 0.0
            row_feats["c_term_aromatic_flag"] = 0.0
            row_feats["dpp-iv_max_score"] *= 0.05
            row_feats["carboxypeptidase_a_max_score"] *= 0.01
            row_feats["struct_compactness"] = row_feats.get("struct_compactness", 1.0) * 0.75

        env = r["environment"]
        for env_name, col_name in ENV_COL_MAP.items():
            row_feats[col_name] = 1.0 if env == env_name else 0.0
        records.append(row_feats)

    X_features_df = pd.DataFrame(records).fillna(0.0)
    feature_names = list(X_features_df.columns)

    if use_cache:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "cluster_threshold": cluster_threshold,
                "df_samples": df_samples,
                "X_features_df": X_features_df,
                "feature_names": feature_names,
            },
            CACHE_FILE,
        )

    if save_artifacts_dir is not None:
        out = Path(save_artifacts_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_samples.to_csv(out / "peplife_processed.csv", index=False)
        X_features_df.to_csv(out / "peplife_features.csv", index=False)

    return df_samples, X_features_df, feature_names


# Backwards-compatible alias
load_peplife_dataset = prepare_peplife_dataset
