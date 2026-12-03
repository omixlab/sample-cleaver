"""
cleaver.training.trainer
========================
Stage 2 (Training): Orchestrates leak-free Cleaver v3.0 training on the
SVR-RBF + XGBoost + LightGBM + CatBoost basis, strictly isolating the external
hold-out test set and serializing an immutable versioned model bundle.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import pandas as pd

from ..preprocessing.dataset import (
    PHYSIOLOGICAL_ENVIRONMENTS,
    ENV_COL_MAP,
    prepare_peplife_dataset,
)
from ..preprocessing.splitting import DatasetSplits, create_homology_splits
from ..models.applicability_domain import ApplicabilityDomainModel
from .models import CleaverCoreRegressor

BUNDLE_SCHEMA_VERSION = "3.0.0"


@dataclass
class TrainingArtifacts:
    eval_regressor: CleaverCoreRegressor
    deploy_regressor: CleaverCoreRegressor
    eval_ad_model: ApplicabilityDomainModel
    deploy_ad_model: ApplicabilityDomainModel
    feature_names: List[str]
    splits: DatasetSplits
    env_empirical_medians: Dict[str, float]
    metadata: Dict[str, Any]


def train_cleaver_model(
    df_samples: Optional[pd.DataFrame] = None,
    X_features_df: Optional[pd.DataFrame] = None,
    splits: Optional[DatasetSplits] = None,
    test_size: float = 0.20,
    random_state: int = 42,
    n_jobs: int = -1,
    strategy: str = "SVR_RBF",
) -> TrainingArtifacts:
    if df_samples is None or X_features_df is None:
        df_samples, X_features_df, feature_names = prepare_peplife_dataset(use_cache=True)
    else:
        feature_names = list(X_features_df.columns)

    if splits is None:
        splits = create_homology_splits(df_samples, test_size=test_size, group_col="cluster", random_state=random_state)

    X_all = X_features_df.values
    y_all = df_samples["log10_hl"].values
    groups_all = df_samples["cluster"].values

    # 1. Train-only model (strictly zero leakage into external test set)
    X_tr, y_tr, g_tr = X_all[splits.train_idx], y_all[splits.train_idx], groups_all[splits.train_idx]
    eval_reg = CleaverCoreRegressor(random_state=random_state, n_jobs=n_jobs, strategy=strategy)
    eval_reg.fit(X_tr, y_tr, groups=g_tr, feature_names=feature_names, compute_importances=True)

    eval_ad = ApplicabilityDomainModel(n_components=10, random_state=random_state)
    eval_ad.fit(
        X_features_df.iloc[splits.train_idx].reset_index(drop=True),
        df_samples=df_samples.iloc[splits.train_idx].reset_index(drop=True),
    )

    # 2. Final production deployment model (trained on all curated data, OOF conformal residuals)
    deploy_reg = CleaverCoreRegressor(random_state=random_state, n_jobs=n_jobs, strategy=strategy)
    deploy_reg.fit(X_all, y_all, groups=groups_all, feature_names=feature_names, compute_importances=True)

    deploy_ad = ApplicabilityDomainModel(n_components=10, random_state=random_state)
    deploy_ad.fit(X_features_df.reset_index(drop=True), df_samples=df_samples.reset_index(drop=True))

    env_medians = {
        env: round(float(df_samples.loc[df_samples["environment"] == env, "log10_hl"].median()), 4)
        for env in PHYSIOLOGICAL_ENVIRONMENTS
        if (df_samples["environment"] == env).any()
    }

    metadata = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "n_features": len(feature_names),
        "split_summary": splits.summary(df_samples),
        "basis_models": deploy_reg.model_order_,
        "selected_strategy_eval": eval_reg.selected_strategy_,
        "selected_strategy_deploy": deploy_reg.selected_strategy_,
        "inner_oof_rmse_eval": eval_reg.inner_oof_rmse_,
        "inner_oof_rmse_deploy": deploy_reg.inner_oof_rmse_,
        "ensemble_weights_eval": {k: round(float(w), 4) for k, w in zip(eval_reg.model_order_, eval_reg.weights_)},
        "ensemble_weights_deploy": {k: round(float(w), 4) for k, w in zip(deploy_reg.model_order_, deploy_reg.weights_)},
        "environments": PHYSIOLOGICAL_ENVIRONMENTS,
        "env_col_map": ENV_COL_MAP,
        "top_15_features": dict(list(deploy_reg.importances_.items())[:15]),
    }

    return TrainingArtifacts(
        eval_regressor=eval_reg,
        deploy_regressor=deploy_reg,
        eval_ad_model=eval_ad,
        deploy_ad_model=deploy_ad,
        feature_names=feature_names,
        splits=splits,
        env_empirical_medians=env_medians,
        metadata=metadata,
    )


def save_model_bundle(
    artifacts: TrainingArtifacts,
    filepath: Path,
    validation_report: Optional[Dict[str, Any]] = None,
    benchmark_report: Optional[Dict[str, Any]] = None,
) -> Path:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "regressor": artifacts.deploy_regressor,
        "ad_model": artifacts.deploy_ad_model,
        "feature_names": artifacts.feature_names,
        "env_empirical_medians": artifacts.env_empirical_medians,
        "metadata": artifacts.metadata,
        "validation_report": validation_report or {},
        "benchmark_report": benchmark_report or {},
    }
    joblib.dump(bundle, filepath)
    return filepath


def load_model_bundle(filepath: Path) -> Dict[str, Any]:
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Cleaver model bundle not found at: {filepath}")
    return joblib.load(filepath)
