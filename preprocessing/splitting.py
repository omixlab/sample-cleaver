"""
cleaver.preprocessing.splitting
===============================
Leak-free homology-grouped data splitting for QSAR / peptide ML validation.

Guarantees that no peptide sequence or homologous analog (same CD-HIT cluster)
is ever shared between training, conformal calibration, and external hold-out
test splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


@dataclass(frozen=True)
class DatasetSplits:
    """Immutable indices and metadata for strict train / external-test separation."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    group_col: str
    test_size_requested: float
    random_state: int

    def summary(self, df_samples: pd.DataFrame) -> Dict[str, Any]:
        tr_clusters = set(df_samples.iloc[self.train_idx][self.group_col])
        te_clusters = set(df_samples.iloc[self.test_idx][self.group_col])
        tr_seqs = set(df_samples.iloc[self.train_idx]["clean_seq"])
        te_seqs = set(df_samples.iloc[self.test_idx]["clean_seq"])
        return {
            "n_total": int(len(df_samples)),
            "n_train": int(len(self.train_idx)),
            "n_test": int(len(self.test_idx)),
            "test_fraction": round(len(self.test_idx) / max(1, len(df_samples)), 4),
            "n_train_clusters": int(len(tr_clusters)),
            "n_test_clusters": int(len(te_clusters)),
            "cluster_overlap": int(len(tr_clusters & te_clusters)),
            "sequence_overlap": int(len(tr_seqs & te_seqs)),
            "group_col": self.group_col,
            "random_state": self.random_state,
        }


def create_homology_splits(
    df_samples: pd.DataFrame,
    test_size: float = 0.20,
    group_col: str = "cluster",
    random_state: int = 42,
) -> DatasetSplits:
    """
    Create a locked, homology-grouped train / external-test split where
    all members of a sequence cluster are assigned exclusively to one partition.
    Selects a balanced split across physiological environments by trying a small
    deterministic seed offset if an environment is missing from train.
    """
    groups = df_samples[group_col].values
    n_envs = df_samples["environment"].nunique() if "environment" in df_samples.columns else 1

    best_split: Tuple[np.ndarray, np.ndarray] | None = None
    best_balance = float("inf")

    for offset in range(10):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state + offset)
        tr_idx, te_idx = next(gss.split(df_samples, groups=groups))
        if "environment" in df_samples.columns:
            tr_envs = df_samples.iloc[tr_idx]["environment"].nunique()
            te_envs = df_samples.iloc[te_idx]["environment"].nunique()
            if tr_envs < n_envs:
                continue
            # Prefer test split with closest fraction to target AND good compartment coverage
            frac_err = abs(len(te_idx) / len(df_samples) - test_size)
            env_pen = max(0, (n_envs - 1) - te_envs) * 0.25
            score = frac_err + env_pen
        else:
            score = abs(len(te_idx) / len(df_samples) - test_size)

        if score < best_balance:
            best_balance = score
            best_split = (tr_idx, te_idx)

    if best_split is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        best_split = next(gss.split(df_samples, groups=groups))

    splits = DatasetSplits(
        train_idx=best_split[0],
        test_idx=best_split[1],
        group_col=group_col,
        test_size_requested=test_size,
        random_state=random_state,
    )
    verify_no_homology_leakage(df_samples, splits)
    return splits


def verify_no_homology_leakage(df_samples: pd.DataFrame, splits: DatasetSplits) -> None:
    """Assert zero cluster and sequence overlap between training and external test splits."""
    info = splits.summary(df_samples)
    if info["cluster_overlap"] != 0 or info["sequence_overlap"] != 0:
        raise AssertionError(
            f"Data leakage detected! cluster_overlap={info['cluster_overlap']}, "
            f"sequence_overlap={info['sequence_overlap']}"
        )
