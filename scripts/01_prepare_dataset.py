#!/usr/bin/env python3
"""
cleaver/scripts/01_prepare_dataset.py
======================================
Prepares and featurizes the PEPlife experimental degradation benchmark dataset:
1. Cleans and deduplicates raw records.
2. Extracts sequence physicochemical descriptors and MEROPS protease susceptibility profiles.
3. Formulates explicit chemical modification descriptors (N-term acetylation, C-term amidation,
   cyclization, D-amino acid chirality, and PEGylation).
4. Partitions sequences into CD-HIT clusters at 80% sequence identity.
5. Saves clean processed data, feature matrix, and fast-loading cache into cleaver/data/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in [str(REPO_ROOT), str(REPO_ROOT.parent)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from cleaver.models.peplife_dataset import (
    load_peplife_dataset,
    clean_peptide_sequence,
    cluster_sequences_cdhit
)


def main():
    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = data_dir / "peplife_raw.csv"

    if not raw_csv.exists():
        parent_raw = REPO_ROOT.parent / "data" / "peplife_raw.csv"
        if parent_raw.exists():
            import shutil
            shutil.copy(parent_raw, raw_csv)
        else:
            raise FileNotFoundError(f"Raw PEPlife data file not found at: {raw_csv}")

    print("=" * 70)
    print("Cleaver Dataset Preparation & Feature Engineering Pipeline")
    print(f"Loading raw data from: {raw_csv}")
    print("=" * 70)

    # Force re-generation (bypass old cache)
    cache_path = data_dir / "peplife_processed_cache.joblib"
    if cache_path.exists():
        cache_path.unlink()

    df_samples, X_features_df, feature_names = load_peplife_dataset(csv_path=raw_csv, use_cache=True)

    print(f"Curated experimental samples: {len(df_samples)}")
    print(f"Unique peptide sequences: {df_samples['clean_seq'].nunique()}")
    print(f"Engineered feature columns: {len(feature_names)}")
    print(f"Target log10(hl [s]) range: [{df_samples['log10_hl'].min():.2f}, {df_samples['log10_hl'].max():.2f}] (mean={df_samples['log10_hl'].mean():.2f}, std={df_samples['log10_hl'].std():.2f})")

    # Save processed CSVs
    processed_csv = data_dir / "peplife_processed.csv"
    df_samples.to_csv(processed_csv, index=False)
    print(f"Saved processed samples -> {processed_csv}")

    features_csv = data_dir / "peplife_features.csv"
    export_df = pd.concat([df_samples[["clean_seq", "cluster", "log10_hl", "hl_sec"]], X_features_df], axis=1)
    export_df.to_csv(features_csv, index=False)
    print(f"Saved complete feature table -> {features_csv}")

    print("=" * 70)
    print("Dataset preparation complete.")


if __name__ == "__main__":
    main()
