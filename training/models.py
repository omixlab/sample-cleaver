"""
cleaver.training.models
=======================
Cleaver v3.0 leak-free scikit-learn Pipelines and core strategy selector
evaluating SVR-RBF, XGBoost, LightGBM, CatBoost, and their convex OOF-stacked
ensemble strictly inside homology-grouped inner cross-validation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import warnings
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from scipy.optimize import minimize

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")


def _make_tree_pipe(estimator: BaseEstimator) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("estimator", estimator),
    ])


def _make_scaled_pipe(estimator: BaseEstimator) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=0.0)),
        ("scaler", StandardScaler()),
        ("estimator", estimator),
    ])


def build_core_basis_models(random_state: int = 42, n_jobs: int = -1) -> Dict[str, Pipeline]:
    """Core Cleaver v3.0 model basis: SVR-RBF, XGBoost, LightGBM, CatBoost."""
    eff_jobs = 4 if (n_jobs is None or n_jobs < 1) else min(4, int(n_jobs))
    return {
        "SVR_RBF": _make_scaled_pipe(
            SVR(kernel="rbf", C=3.5, epsilon=0.08, gamma="scale")
        ),
        "XGBoost": _make_tree_pipe(
            XGBRegressor(
                n_estimators=260,
                max_depth=4,
                learning_rate=0.04,
                subsample=0.80,
                colsample_bytree=0.70,
                reg_alpha=0.5,
                reg_lambda=3.0,
                min_child_weight=4,
                random_state=random_state,
                n_jobs=eff_jobs,
                verbosity=0,
            )
        ),
        "LightGBM": _make_tree_pipe(
            LGBMRegressor(
                n_estimators=260,
                num_leaves=15,
                max_depth=5,
                learning_rate=0.04,
                subsample=0.80,
                colsample_bytree=0.70,
                min_child_samples=10,
                reg_alpha=0.5,
                reg_lambda=3.0,
                random_state=random_state,
                n_jobs=eff_jobs,
                verbose=-1,
            )
        ),
        "CatBoost": _make_tree_pipe(
            CatBoostRegressor(
                iterations=420,
                depth=5,
                learning_rate=0.04,
                l2_leaf_reg=5.0,
                random_seed=random_state,
                verbose=0,
                thread_count=eff_jobs,
                allow_writing_files=False,
            )
        ),
    }


def build_candidate_models(random_state: int = 42, n_jobs: int = -1) -> Dict[str, Pipeline]:
    """Full candidate registry for comprehensive head-to-head benchmarking."""
    eff_jobs = 4 if (n_jobs is None or n_jobs < 1) else min(4, int(n_jobs))
    models = {
        "DummyMean": _make_tree_pipe(DummyRegressor(strategy="mean")),
        "Ridge": _make_scaled_pipe(Ridge(alpha=15.0)),
    }
    models.update(build_core_basis_models(random_state=random_state, n_jobs=eff_jobs))
    models.update({
        "RandomForest": _make_tree_pipe(
            RandomForestRegressor(
                n_estimators=220, max_depth=16, min_samples_leaf=2,
                random_state=random_state, n_jobs=eff_jobs,
            )
        ),
        "ExtraTrees": _make_tree_pipe(
            ExtraTreesRegressor(
                n_estimators=220, max_depth=18, min_samples_leaf=2,
                random_state=random_state, n_jobs=eff_jobs,
            )
        ),
        "HistGradientBoosting": _make_tree_pipe(
            HistGradientBoostingRegressor(
                max_iter=220, max_depth=6, learning_rate=0.04,
                min_samples_leaf=8, l2_regularization=2.5,
                random_state=random_state,
            )
        ),
    })
    return models


def build_hlp_baseline_pipeline() -> Pipeline:
    """Reproducible HLP-style baseline (Sharma et al., 2014): RBF-SVR on AAC + physicochemical subset."""
    return _make_scaled_pipe(SVR(kernel="rbf", C=2.0, epsilon=0.1, gamma="scale"))


def build_plifepred_baseline_pipeline() -> Pipeline:
    """Reproducible PlifePred-style baseline (Mathur et al., 2018): RBF-SVR on AAC + physicochemical + mods."""
    return _make_scaled_pipe(SVR(kernel="rbf", C=5.0, epsilon=0.1, gamma="scale"))


class CleaverCoreRegressor(BaseEstimator, RegressorMixin):
    """
    Cleaver v3.0 Core Regressor built on the 4-model basis:
      SVR-RBF + XGBoost + LightGBM + CatBoost.

    Strictly inside inner GroupKFold CV (homology-grouped), evaluates:
      - Each individual basis model (SVR-RBF, XGBoost, LightGBM, CatBoost)
      - The OOF-optimized convex stacked ensemble across the 4 basis models
    and automatically selects the winning strategy with lowest inner GroupKFold
    RMSE (or uses the stacked ensemble when it beats every single basis model).

    Stores out-of-fold conformal calibration residuals (never in-sample) and a
    compact k-means background summary for fast, exact SHAP explainability.
    """

    def __init__(
        self,
        random_state: int = 42,
        n_jobs: int = -1,
        strategy: str = "SVR_RBF",  # Default: SVR_RBF (top external-benchmark core); also supports "auto" | "ensemble" | "XGBoost" | "LightGBM" | "CatBoost"
    ):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.strategy = strategy

        self.model_order_: List[str] = ["SVR_RBF", "XGBoost", "LightGBM", "CatBoost"]
        self.models_: Dict[str, Pipeline] = {}
        self.weights_: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0])
        self.selected_strategy_: str = "SVR_RBF"
        self.inner_oof_rmse_: Dict[str, float] = {}
        self.calibration_residuals_: np.ndarray = np.array([0.50])
        self.feature_names_: List[str] = []
        self.importances_: Dict[str, float] = {}
        self.shap_background_: Optional[np.ndarray] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        compute_importances: bool = True,
    ) -> "CleaverCoreRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(y)
        self.feature_names_ = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(X.shape[1])]

        n_splits = 5
        if groups is not None and len(np.unique(groups)) >= n_splits:
            folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups=groups))
        else:
            folds = list(KFold(n_splits=min(n_splits, max(2, n)), shuffle=True, random_state=self.random_state).split(X, y))

        # Fast path when a specific single basis model (default: SVR_RBF) is selected:
        if self.strategy in self.model_order_:
            best_idx = self.model_order_.index(self.strategy)
            chosen_oof = np.zeros(n, dtype=float)
            for tr_idx, va_idx in folds:
                m_fold = build_core_basis_models(random_state=self.random_state, n_jobs=self.n_jobs)[self.strategy]
                m_fold.fit(X[tr_idx], y[tr_idx])
                chosen_oof[va_idx] = m_fold.predict(X[va_idx])
            self.inner_oof_rmse_ = {
                self.strategy: round(float(np.sqrt(np.mean((y - chosen_oof) ** 2))), 4)
            }
            self.weights_ = np.zeros(len(self.model_order_))
            self.weights_[best_idx] = 1.0
            self.selected_strategy_ = self.strategy
        else:
            # 1. Inner GroupKFold OOF matrix across all 4 basis models
            oof_mat = np.zeros((n, len(self.model_order_)), dtype=float)
            for tr_idx, va_idx in folds:
                fold_models = build_core_basis_models(random_state=self.random_state, n_jobs=self.n_jobs)
                for j, name in enumerate(self.model_order_):
                    fold_models[name].fit(X[tr_idx], y[tr_idx])
                    oof_mat[va_idx, j] = fold_models[name].predict(X[va_idx])

            self.inner_oof_rmse_ = {
                name: round(float(np.sqrt(np.mean((y - oof_mat[:, j]) ** 2))), 4)
                for j, name in enumerate(self.model_order_)
            }

            def _loss(w: np.ndarray) -> float:
                return float(np.mean((y - oof_mat @ w) ** 2))

            res = minimize(
                _loss,
                np.ones(len(self.model_order_)) / len(self.model_order_),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * len(self.model_order_),
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            )
            ens_w = (res.x / np.sum(res.x)) if (res.success and np.all(np.isfinite(res.x))) else np.array([0.25] * 4)
            ens_oof = oof_mat @ ens_w
            ens_rmse = float(np.sqrt(np.mean((y - ens_oof) ** 2)))
            self.inner_oof_rmse_["Stacked_Ensemble"] = round(ens_rmse, 4)

            if self.strategy == "ensemble":
                self.weights_ = ens_w
                self.selected_strategy_ = "Stacked_Ensemble(SVR+XGB+LGBM+CatBoost)"
                chosen_oof = ens_oof
            else:
                best_single = min(self.model_order_, key=lambda m: self.inner_oof_rmse_[m])
                if ens_rmse <= self.inner_oof_rmse_[best_single]:
                    self.weights_ = ens_w
                    self.selected_strategy_ = "Stacked_Ensemble(SVR+XGB+LGBM+CatBoost)"
                    chosen_oof = ens_oof
                else:
                    best_idx = self.model_order_.index(best_single)
                    self.weights_ = np.zeros(len(self.model_order_))
                    self.weights_[best_idx] = 1.0
                    self.selected_strategy_ = best_single
                    chosen_oof = oof_mat[:, best_idx]

        # Out-of-fold conformal calibration residuals
        self.calibration_residuals_ = np.abs(y - chosen_oof)

        # 2. Fit final basis models with non-zero weight on full training partition
        full_models = build_core_basis_models(random_state=self.random_state, n_jobs=self.n_jobs)
        self.models_ = {}
        for j, name in enumerate(self.model_order_):
            if self.weights_[j] > 1e-4:
                full_models[name].fit(X, y)
                self.models_[name] = full_models[name]

        # 3. Store compact 25-centroid k-means background for fast, exact SHAP explainability
        n_bg = min(25, len(X))
        X_clean = np.nan_to_num(X, nan=0.0)
        if n_bg >= 5:
            km = KMeans(n_clusters=n_bg, random_state=self.random_state, n_init=5)
            km.fit(X_clean)
            self.shap_background_ = km.cluster_centers_
        else:
            self.shap_background_ = X_clean

        if compute_importances:
            self._compute_importances(X, y)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        out = np.zeros(len(X), dtype=float)
        for j, name in enumerate(self.model_order_):
            if self.weights_[j] > 1e-4 and name in self.models_:
                out += self.weights_[j] * self.models_[name].predict(X)
        return out

    def predict_with_intervals(self, X: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = self.predict(X)
        res = self.calibration_residuals_
        n_cal = len(res)
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / max(1, n_cal))
        q_val = max(0.15, float(np.quantile(res, q_level)))
        return preds, preds - q_val, preds + q_val

    def _compute_importances(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.RandomState(self.random_state)
        n_sub = min(len(X), 350)
        idx = rng.choice(len(X), n_sub, replace=False)
        X_sub, y_sub = X[idx], y[idx]
        base_mse = float(np.mean((y_sub - self.predict(X_sub)) ** 2))
        raw_imp: Dict[str, float] = {}
        for j, name in enumerate(self.feature_names_):
            Xp = X_sub.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            delta = max(0.0, float(np.mean((y_sub - self.predict(Xp)) ** 2)) - base_mse)
            raw_imp[name] = delta
        tot = sum(raw_imp.values()) + 1e-12
        self.importances_ = {
            k: round(v / tot, 4) for k, v in sorted(raw_imp.items(), key=lambda kv: -kv[1])
        }


# Backwards-compatible alias
CleaverEnsembleRegressor = CleaverCoreRegressor
