"""
cleaver.evaluation.validator
============================
Gold-standard ML / OECD Principle 4 validation suite for Cleaver v3.0:
  1. Strict External Hold-Out Evaluation (20% unseen CD-HIT clusters):
       R2_ext, Q2_F1, Q2_F2, Lin's CCC, RMSE, MAE, Median_AE, Fold_Error,
       Pearson r, Spearman rho, and out-of-sample Conformal PICP_95 / MPIW_95.
  2. Within-Compartment Stratified Evaluation (Blood/Plasma/Serum vs. SIF).
  3. Homology-Grouped 5x5 Nested Cross-Validation (GroupKFold on 80% clusters).
  4. Strict 40% Sequence-Identity GroupKFold Sensitivity Check.
  5. Transparent Non-Grouped Random 5-Fold Reference.
  6. Bootstrapped Grouped Y-Randomization (100 iterations x 90% subsampling)
     comparing True Model bootstrap distribution vs. Y-Scrambled null distribution
     with automatic Shapiro-Wilk -> ANOVA/Kruskal + CLD + Tropsha cR2p.
  7. External Test Applicability Domain Error Stratification (In-Domain vs OOD).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from joblib import Parallel, delayed

from ..training.models import CleaverCoreRegressor
from ..training.trainer import TrainingArtifacts
from .stats_utils import compare_groups_with_cld


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train_mean: Optional[float] = None,
    lower95: Optional[np.ndarray] = None,
    upper95: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n < 2:
        return {"N_samples": n}

    residuals = np.abs(y_true - y_pred)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / (ss_tot + 1e-12))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(residuals))
    med_ae = float(np.median(residuals))
    fold_err = float(10.0 ** mae)

    pr, p_val = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-12 and np.std(y_true) > 1e-12 else (0.0, 1.0)
    sr, s_val = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-12 and np.std(y_true) > 1e-12 else (0.0, 1.0)

    mu_t, mu_p = float(np.mean(y_true)), float(np.mean(y_pred))
    var_t, var_p = float(np.var(y_true)), float(np.var(y_pred))
    cov_tp = float(np.mean((y_true - mu_t) * (y_pred - mu_p)))
    ccc = float((2.0 * cov_tp) / (var_t + var_p + (mu_t - mu_p) ** 2 + 1e-12))

    out: Dict[str, Any] = {
        "N_samples": int(n),
        "R2": round(r2, 4),
        "CCC": round(ccc, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "Median_AE": round(med_ae, 4),
        "Pearson_r": round(float(pr), 4),
        "Pearson_pval": float(p_val),
        "Spearman_rho": round(float(sr), 4),
        "Spearman_pval": float(s_val),
        "Fold_Error": round(fold_err, 2),
    }

    if y_train_mean is not None:
        ss_tot_tr = float(np.sum((y_true - y_train_mean) ** 2))
        out["Q2_F1"] = round(float(1.0 - ss_res / (ss_tot_tr + 1e-12)), 4)
        out["Q2_F2"] = round(r2, 4)

    if lower95 is not None and upper95 is not None:
        covered = (y_true >= lower95) & (y_true <= upper95)
        out["PICP_95"] = round(float(np.mean(covered) * 100.0), 2)
        out["MPIW_95"] = round(float(np.mean(upper95 - lower95)), 3)

    return out


def run_external_holdout_evaluation(
    df_samples: pd.DataFrame,
    X_features_df: pd.DataFrame,
    artifacts: TrainingArtifacts,
) -> Dict[str, Any]:
    tr_idx = artifacts.splits.train_idx
    te_idx = artifacts.splits.test_idx
    X_te = X_features_df.values[te_idx]
    y_te = df_samples["log10_hl"].values[te_idx]
    y_tr_mean = float(np.mean(df_samples["log10_hl"].values[tr_idx]))

    pred, lo95, hi95 = artifacts.eval_regressor.predict_with_intervals(X_te, alpha=0.05)
    overall = compute_regression_metrics(y_te, pred, y_train_mean=y_tr_mean, lower95=lo95, upper95=hi95)

    df_te = df_samples.iloc[te_idx].copy().reset_index(drop=True)
    df_te["y_pred"] = pred
    df_te["lower95"] = lo95
    df_te["upper95"] = hi95
    df_te["abs_error"] = np.abs(y_te - pred)

    circulation_envs = {"Human Plasma", "Mammalian Plasma", "Human Serum", "Mammalian Serum", "Whole Blood"}
    circ_mask = df_te["environment"].isin(circulation_envs).values
    sif_mask = (df_te["environment"] == "Simulated Intestinal Fluid (SIF)").values

    stratified: Dict[str, Any] = {}
    if np.sum(circ_mask) >= 5:
        stratified["Blood_Plasma_Serum"] = compute_regression_metrics(
            y_te[circ_mask], pred[circ_mask], lower95=lo95[circ_mask], upper95=hi95[circ_mask]
        )
    if np.sum(sif_mask) >= 5:
        stratified["Simulated_Intestinal_Fluid"] = compute_regression_metrics(
            y_te[sif_mask], pred[sif_mask], lower95=lo95[sif_mask], upper95=hi95[sif_mask]
        )

    in_ad_flags, ad_decisions = [], []
    for i in range(len(df_te)):
        feat_dict = X_features_df.iloc[te_idx[i]].to_dict()
        ad_res = artifacts.eval_ad_model.evaluate_peptide(feat_dict, peptide_sequence=df_te.loc[i, "clean_seq"])
        in_ad_flags.append(bool(ad_res["is_inside_domain"]))
        ad_decisions.append(ad_res["decision"])

    df_te["in_applicability_domain"] = in_ad_flags
    df_te["ad_decision"] = ad_decisions
    in_mask = np.asarray(in_ad_flags, dtype=bool)
    ad_strat = {
        "n_in_domain": int(np.sum(in_mask)),
        "n_out_of_domain": int(np.sum(~in_mask)),
        "in_domain_fraction": round(float(np.mean(in_mask)), 4),
        "in_domain_metrics": compute_regression_metrics(y_te[in_mask], pred[in_mask]) if np.sum(in_mask) >= 3 else {},
        "out_of_domain_metrics": compute_regression_metrics(y_te[~in_mask], pred[~in_mask]) if np.sum(~in_mask) >= 3 else {},
    }

    return {
        "metrics": overall,
        "stratified_by_compartment": stratified,
        "applicability_domain_stratification": ad_strat,
        "test_predictions_df": df_te,
        "y_true": y_te,
        "y_pred": pred,
        "lower95": lo95,
        "upper95": hi95,
    }


def run_grouped_nested_cv(
    df_samples: pd.DataFrame,
    X_features_df: pd.DataFrame,
    train_idx: Optional[np.ndarray] = None,
    group_col: str = "cluster",
    outer_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    """Homology-Grouped 5x5 Nested CV (outer 5-fold GroupKFold, inner 5-fold GroupKFold inside CleaverCoreRegressor)."""
    idx = train_idx if train_idx is not None else np.arange(len(df_samples))
    X = X_features_df.values[idx]
    y = df_samples["log10_hl"].values[idx]
    groups = df_samples[group_col].values[idx]
    envs = df_samples["environment"].values[idx]
    n = len(y)

    outer_gkf = GroupKFold(n_splits=outer_splits)
    oof_pred = np.zeros(n)
    oof_lo = np.zeros(n)
    oof_hi = np.zeros(n)
    fold_metrics: List[Dict[str, Any]] = []

    for fold_i, (tr, te) in enumerate(outer_gkf.split(X, y, groups=groups)):
        core = CleaverCoreRegressor(random_state=random_state + fold_i, n_jobs=n_jobs, strategy="SVR_RBF")
        core.fit(X[tr], y[tr], groups=groups[tr], compute_importances=False)
        p_te, l_te, u_te = core.predict_with_intervals(X[te], alpha=0.05)
        oof_pred[te], oof_lo[te], oof_hi[te] = p_te, l_te, u_te
        fm = compute_regression_metrics(y[te], p_te, lower95=l_te, upper95=u_te)
        fm["fold"] = fold_i + 1
        fm["selected_strategy"] = core.selected_strategy_
        fold_metrics.append(fm)

    overall = compute_regression_metrics(y, oof_pred, lower95=oof_lo, upper95=oof_hi)
    overall["Outer_Splits"] = outer_splits
    overall["Inner_Splits"] = 5
    overall["Group_Col"] = group_col

    circ_mask = np.isin(envs, ["Human Plasma", "Mammalian Plasma", "Human Serum", "Mammalian Serum", "Whole Blood"])
    sif_mask = (envs == "Simulated Intestinal Fluid (SIF)")
    strat = {}
    if np.sum(circ_mask) >= 5:
        strat["Blood_Plasma_Serum"] = compute_regression_metrics(y[circ_mask], oof_pred[circ_mask],
                                                                 lower95=oof_lo[circ_mask], upper95=oof_hi[circ_mask])
    if np.sum(sif_mask) >= 5:
        strat["Simulated_Intestinal_Fluid"] = compute_regression_metrics(y[sif_mask], oof_pred[sif_mask],
                                                                         lower95=oof_lo[sif_mask], upper95=oof_hi[sif_mask])

    return {
        "metrics": overall,
        "fold_metrics": fold_metrics,
        "stratified_by_compartment": strat,
        "y_true": y,
        "oof_preds": oof_pred,
        "oof_lower95": oof_lo,
        "oof_upper95": oof_hi,
        "residuals": np.abs(y - oof_pred),
    }


def run_strict_40pct_group_cv(
    df_samples: pd.DataFrame,
    X_features_df: pd.DataFrame,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    X = X_features_df.values
    y = df_samples["log10_hl"].values
    groups = df_samples["cluster_40"].values
    gkf = GroupKFold(n_splits=5)
    oof, lo, hi = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for i, (tr, te) in enumerate(gkf.split(X, y, groups=groups)):
        core = CleaverCoreRegressor(random_state=random_state + i, n_jobs=n_jobs, strategy="SVR_RBF")
        core.fit(X[tr], y[tr], groups=groups[tr], compute_importances=False)
        oof[te], lo[te], hi[te] = core.predict_with_intervals(X[te], alpha=0.05)
    m = compute_regression_metrics(y, oof, lower95=lo, upper95=hi)
    m["identity_threshold"] = 0.40
    m["n_clusters_40"] = int(df_samples["cluster_40"].nunique())
    return {"metrics": m, "oof_preds": oof}


def run_random_cv_reference(
    df_samples: pd.DataFrame,
    X_features_df: pd.DataFrame,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    X = X_features_df.values
    y = df_samples["log10_hl"].values
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    oof, lo, hi = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for i, (tr, te) in enumerate(kf.split(X, y)):
        core = CleaverCoreRegressor(random_state=random_state + i, n_jobs=n_jobs, strategy="SVR_RBF")
        core.fit(X[tr], y[tr], compute_importances=False)
        oof[te], lo[te], hi[te] = core.predict_with_intervals(X[te], alpha=0.05)
    m = compute_regression_metrics(y, oof, lower95=lo, upper95=hi)
    m["note"] = "Non-grouped random 5-fold CV (literature comparison only; subject to sequence homology overlap)"
    return {"metrics": m, "oof_preds": oof}


def run_y_randomization_bootstrapped(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    oof_true: np.ndarray,
    n_subsamples: int = 100,
    subsample_frac: float = 0.90,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    """
    Bootstrapped Grouped Y-Randomization test (100 subsamples x 90% subsampling):
      - True Model Bootstrap: 100 x 90% subsamples of (y, oof_true) -> true R2 distribution.
      - Y-Scrambled Null Bootstrap: 100 x 90% subsamples with scrambled y evaluated
        under 5-fold GroupKFold -> null R2 distribution.
      - Normality-checked statistical comparison (ANOVA/Tukey or Kruskal/Dunn) + Tropsha cR2p.
    """
    n = len(y)
    sub_n = max(20, int(round(n * subsample_frac)))

    # 1. True model 90% x 100 bootstrap R2 distribution
    rng_t = np.random.RandomState(random_state)
    true_r2s = []
    for _ in range(n_subsamples):
        idx = rng_t.choice(n, size=sub_n, replace=False)
        yt, yp = y[idx], oof_true[idx]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        true_r2s.append(1.0 - ss_res / (ss_tot + 1e-12))
    true_r2s = np.asarray(true_r2s, dtype=float)

    # 2. Y-scrambled 90% x 100 grouped CV null R2 distribution
    def _one_scrambled(seed: int) -> float:
        rng = np.random.RandomState(seed)
        idx = rng.choice(n, size=sub_n, replace=False)
        Xs, ys, gs = X[idx], rng.permutation(y[idx]), groups[idx]
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(ys))
        for tr, te in gkf.split(Xs, ys, groups=gs):
            m = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("svr", SVR(kernel="rbf", C=3.0, epsilon=0.1)),
            ])
            m.fit(Xs[tr], ys[tr])
            oof[te] = m.predict(Xs[te])
        ss_res = float(np.sum((ys - oof) ** 2))
        ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
        return float(1.0 - ss_res / (ss_tot + 1e-12))

    rand_r2s = np.asarray(
        Parallel(n_jobs=n_jobs)(delayed(_one_scrambled)(random_state + 1000 + s) for s in range(n_subsamples)),
        dtype=float,
    )

    q2_true = float(np.mean(true_r2s))
    mean_rand = float(np.mean(rand_r2s))
    cr2p = float(q2_true * np.sqrt(max(0.0, q2_true - mean_rand)))

    stat_cmp = compare_groups_with_cld(
        {"True Model (Grouped CV)": true_r2s, "Y-Scrambled Null": rand_r2s},
        lower_is_better=False,
    )

    metrics = {
        "N_subsamples": int(n_subsamples),
        "Subsample_Fraction": float(subsample_frac),
        "Mean_R2_true_boot": round(q2_true, 4),
        "Std_R2_true_boot": round(float(np.std(true_r2s, ddof=1)), 4),
        "Mean_R2_rand": round(mean_rand, 4),
        "Std_R2_rand": round(float(np.std(rand_r2s, ddof=1)), 4),
        "Max_R2_rand": round(float(np.max(rand_r2s)), 4),
        "Min_R2_rand": round(float(np.min(rand_r2s)), 4),
        "cR2p": round(cr2p, 4),
        "Pass_cR2p_threshold": bool(cr2p > 0.50),
        "stat_method": stat_cmp["method"],
        "stat_p": stat_cmp["omnibus_p"],
        "cld": stat_cmp["cld"],
    }
    return {
        "metrics": metrics,
        "true_r2_distributions": true_r2s.tolist(),
        "r2_distributions": rand_r2s.tolist(),
    }


def run_full_validation_suite(
    df_samples: pd.DataFrame,
    X_features_df: pd.DataFrame,
    artifacts: TrainingArtifacts,
    n_yrand: int = 100,
    random_state: int = 42,
    n_jobs: int = -1,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    print("[Validation 1/5] Evaluating strictly unseen External Hold-Out Test Set (20% unseen clusters)...")
    ext_res = run_external_holdout_evaluation(df_samples, X_features_df, artifacts)

    print("[Validation 2/5] Running Homology-Grouped Nested 5x5 CV (80% CD-HIT clusters, train partition)...")
    nested_res = run_grouped_nested_cv(
        df_samples, X_features_df, train_idx=artifacts.splits.train_idx,
        group_col="cluster", outer_splits=5, random_state=random_state, n_jobs=n_jobs,
    )

    print("[Validation 3/5] Running Strict 40% Sequence-Identity GroupKFold Sensitivity Check...")
    strict40_res = run_strict_40pct_group_cv(df_samples, X_features_df, random_state=random_state, n_jobs=n_jobs)

    print("[Validation 4/5] Running Non-Grouped Random 5-Fold CV Reference (for literature comparison)...")
    rand_res = run_random_cv_reference(df_samples, X_features_df, random_state=random_state, n_jobs=n_jobs)

    print(f"[Validation 5/5] Running Bootstrapped Grouped Y-Randomization ({n_yrand}x 90% subsamples)...")
    tr_idx = artifacts.splits.train_idx
    yrand_res = run_y_randomization_bootstrapped(
        X_features_df.values[tr_idx],
        df_samples["log10_hl"].values[tr_idx],
        df_samples["cluster"].values[tr_idx],
        oof_true=nested_res["oof_preds"],
        n_subsamples=n_yrand,
        subsample_frac=0.90,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    report = {
        "schema_version": "3.0.0",
        "selected_core_strategy": artifacts.eval_regressor.selected_strategy_,
        "inner_oof_rmse_comparison": artifacts.eval_regressor.inner_oof_rmse_,
        "split_summary": artifacts.splits.summary(df_samples),
        "external_holdout": ext_res["metrics"],
        "external_stratified": ext_res["stratified_by_compartment"],
        "external_ad_stratification": ext_res["applicability_domain_stratification"],
        "grouped_nested_cv_80pct": nested_res["metrics"],
        "grouped_nested_cv_stratified": nested_res["stratified_by_compartment"],
        "grouped_nested_cv_folds": nested_res["fold_metrics"],
        "strict_40pct_group_cv": strict40_res["metrics"],
        "random_5fold_reference": rand_res["metrics"],
        "y_randomization": yrand_res["metrics"],
    }

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "cleaver_validation_metrics.json", "w") as fh:
            json.dump(report, fh, indent=2)
        ext_res["test_predictions_df"].to_csv(out / "cleaver_external_test_predictions.tsv", sep="\t", index=False)
        pd.DataFrame({
            "clean_seq": df_samples.iloc[tr_idx]["clean_seq"].values,
            "environment": df_samples.iloc[tr_idx]["environment"].values,
            "cluster": df_samples.iloc[tr_idx]["cluster"].values,
            "y_true": nested_res["y_true"],
            "oof_pred": nested_res["oof_preds"],
            "lower95": nested_res["oof_lower95"],
            "upper95": nested_res["oof_upper95"],
        }).to_csv(out / "cleaver_grouped_oof_predictions.tsv", sep="\t", index=False)

    return {
        "report": report,
        "external_raw": ext_res,
        "nested_raw": nested_res,
        "yrand_raw": yrand_res,
    }
