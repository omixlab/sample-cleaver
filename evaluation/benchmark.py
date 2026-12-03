"""
cleaver.evaluation.benchmark
============================
Comprehensive Cleaver v3.0 head-to-head benchmark against SVR-RBF, XGBoost,
LightGBM, CatBoost, sklearn baselines, and comparable peptide tools/webservers
(PlifePred, HLP, PROSPER/MEROPS-PWM, ExPASy PeptideCutter, Biopython ProtParam)
with 90% subsampling x 100 bootstrap resamples on the locked unseen external
hold-out test set, Shapiro-Wilk normality checks, ANOVA+Tukey / Kruskal+Dunn
(Holm) statistical tests, and Compact Letter Display (CLD) significance letters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..descriptors.peptidecutter import run_peptidecutter
from ..descriptors.protease import extract_protease_susceptibility_profiles, predict_protease_cleavages_and_fragments
from ..training.models import (
    CleaverCoreRegressor,
    build_candidate_models,
    build_hlp_baseline_pipeline,
    build_plifepred_baseline_pipeline,
)
from ..training.trainer import TrainingArtifacts
from .stats_utils import compare_groups_with_cld
from .validator import compute_regression_metrics

CANONICAL_BENCHMARK_PEPTIDES: List[Dict[str, str]] = [
    {"id": "Melittin", "organism": "Apis mellifera", "sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ"},
    {"id": "Cecropin_A", "organism": "Hyalophora cecropia", "sequence": "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"},
    {"id": "Mastoparan", "organism": "Vespa xanthoptera", "sequence": "INLKALAALAKKIL"},
    {"id": "Papiliocin", "organism": "Papilio xuthus", "sequence": "RWKIFKKIEKVGQNIRDGIVKAGPAVAVVGQAATI"},
    {"id": "Drosocin", "organism": "Drosophila melanogaster", "sequence": "GKPRPYSPRPTSHPRPIRV"},
    {"id": "Insulin_B_chain", "organism": "Homo sapiens", "sequence": "FVNQHLCGSHLVEALYLVCGERGFFYTPKT"},
    {"id": "Glucagon", "organism": "Homo sapiens", "sequence": "HSQGTFTSDYSKYLDSRRAQDFVQWLMNT"},
    {"id": "Bradykinin", "organism": "Homo sapiens", "sequence": "RPPGFSPFR"},
]

PUBLISHED_TOOLS_COMPARISON: List[Dict[str, Any]] = [
    {
        "tool": "Cleaver v3.0 (This Work)",
        "interface": "CLI + Web UI + REST API + Python API",
        "dataset": "Curated PEPlife (721 peptide-env instances, 149 features)",
        "validation_rigor": "Homology-grouped Nested 5x5 CV (80% & 40% CD-HIT) + External Hold-Out + 100x90% Bootstrap + Y-Rand + Conformal 95% CI + SHAP",
        "cleavage_engine": "MEROPS PWMs + Exact ExPASy PeptideCutter (38 agents) + Visual Cut Diagram + Derived Fragment t1/2",
        "oecd_ad": "Yes (Explicit Inside/Outside + Leverage, Mahalanobis, BBox, k-NN distance)",
        "admet_profile": "Yes (Absorption, Distribution, Metabolism, Excretion, Safety)",
        "modifications": "Ac-Nterm, Cterm-NH2, Cyclic, D-AA, PEG + Rational Design",
        "published_ref": "This study (2026)",
    },
    {
        "tool": "PlifePred",
        "interface": "Webserver only (offline/legacy)",
        "dataset": "PEPlife (natural + modified subsets)",
        "validation_rigor": "10-fold random CV + test split (r = 0.751 natural, 0.712 modified)",
        "cleavage_engine": "None",
        "oecd_ad": "No",
        "admet_profile": "Half-life only",
        "modifications": "Natural + chemical SMILES subset",
        "published_ref": "Mathur et al., Sci. Rep. 2018",
    },
    {
        "tool": "HLP (Half-Life Predictor)",
        "interface": "Webserver only",
        "dataset": "Intestinal crude protease (10-mer / 16-mer peptides)",
        "validation_rigor": "5-fold / 10-fold random CV (r = 0.64–0.88 on intestinal 10-mers)",
        "cleavage_engine": "None",
        "oecd_ad": "No",
        "admet_profile": "Intestinal stability only",
        "modifications": "Natural L-peptides only",
        "published_ref": "Sharma et al., Sci. Rep. 2014",
    },
    {
        "tool": "ExPASy PeptideCutter",
        "interface": "Webserver (Expasy SIB)",
        "dataset": "Rule-based biochemical cleavage rules (Keil 1992)",
        "validation_rigor": "Deterministic enzymatic specificity rules (no ML half-life)",
        "cleavage_engine": "37 enzymes & chemical reagents (integrated inside Cleaver v3.0)",
        "oecd_ad": "N/A",
        "admet_profile": "Cleavage sites only (no t1/2 or ADMET)",
        "modifications": "Unmodified natural sequences only",
        "published_ref": "Gasteiger et al., 2005",
    },
    {
        "tool": "Biopython ProtParam",
        "interface": "Python library / CLI",
        "dataset": "Guruprasad dipeptide weights (proteins)",
        "validation_rigor": "Heuristic instability index (< 40 stable vs >= 40 unstable)",
        "cleavage_engine": "None",
        "oecd_ad": "N/A",
        "admet_profile": "Physicochemical descriptors only",
        "modifications": "Unmodified natural sequences only",
        "published_ref": "Cock et al., Bioinformatics 2009",
    },
    {
        "tool": "PROSPER / DeepCleave",
        "interface": "Webserver / CLI",
        "dataset": "MEROPS protease substrate cleavage sites",
        "validation_rigor": "Classification AUC for individual protease sites (no PK half-life)",
        "cleavage_engine": "Protease cleavage site classification only",
        "oecd_ad": "No",
        "admet_profile": "Cleavage sites only",
        "modifications": "Unmodified natural sequences only",
        "published_ref": "Song et al., 2012 / Li et al., 2020",
    },
]


def _select_feature_subsets(feature_names: List[str]) -> Dict[str, List[int]]:
    env_idx = [i for i, c in enumerate(feature_names) if c.startswith("env_")]
    comp_idx = [i for i, c in enumerate(feature_names) if c.startswith("comp_")]
    phys_core = {
        "length", "molecular_weight", "net_charge_pH74", "isoelectric_point",
        "gravy", "hydrophobic_moment", "aliphatic_index", "boman_index",
        "aromaticity", "cationic_fraction", "anionic_fraction", "hydrophobic_fraction",
        "polar_fraction", "small_fraction",
    }
    phys_idx = [i for i, c in enumerate(feature_names) if c in phys_core]
    mod_idx = [i for i, c in enumerate(feature_names) if c.startswith("mod_")]
    pc_idx = [i for i, c in enumerate(feature_names) if c.startswith("pc_")]
    bp_idx = [i for i, c in enumerate(feature_names) if c.startswith("bp_")]
    merops_keys = ("pepsin_", "trypsin_", "chymotrypsin_", "elastase_", "dpp-iv_", "neprilysin_", "carboxypeptidase_a_", "kallikrein_")
    merops_idx = [i for i, c in enumerate(feature_names) if c.startswith(merops_keys)]

    return {
        "all": list(range(len(feature_names))),
        "biopython_only": bp_idx + env_idx,
        "peptidecutter_only": pc_idx + env_idx,
        "prosper_merops_only": merops_idx + env_idx,
        "hlp_scope": sorted(set(comp_idx + phys_idx)),
        "plifepred_scope": sorted(set(comp_idx + phys_idx + mod_idx + env_idx)),
    }


def _bootstrap_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 100,
    frac: float = 0.90,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    rng = np.random.RandomState(seed)
    n = len(y_true)
    sub_n = max(15, int(round(n * frac)))
    rmses, maes, r2s = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n, size=sub_n, replace=False)
        yt, yp = y_true[idx], y_pred[idx]
        err = yt - yp
        rmses[b] = np.sqrt(np.mean(err ** 2))
        maes[b] = np.mean(np.abs(err))
        ss_res = np.sum(err ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2s[b] = 1.0 - ss_res / (ss_tot + 1e-12)
    return {"rmse": rmses, "mae": maes, "r2": r2s}


def run_head_to_head_benchmark(
    df_samples: pd.DataFrame,
    X_features_df: pd.DataFrame,
    artifacts: TrainingArtifacts,
    n_boot: int = 100,
    boot_frac: float = 0.90,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    X_all = X_features_df.values
    y_all = df_samples["log10_hl"].values
    groups_all = df_samples["cluster"].values
    tr_idx = artifacts.splits.train_idx
    te_idx = artifacts.splits.test_idx
    y_tr = y_all[tr_idx]
    y_te = y_all[te_idx]
    y_tr_mean = float(np.mean(y_tr))

    subsets = _select_feature_subsets(list(X_features_df.columns))
    cv_folds = list(GroupKFold(n_splits=5).split(X_all[tr_idx], y_tr, groups=groups_all[tr_idx]))

    cands = build_candidate_models(random_state=random_state, n_jobs=n_jobs)
    competitors = [
        ("Stacked (SVR+GBDT)", "Core Basis", "all", lambda: CleaverCoreRegressor(random_state=random_state, n_jobs=n_jobs, strategy="ensemble")),
        ("CatBoost (Full)", "Core Basis", "all", lambda: cands["CatBoost"]),
        ("XGBoost (Full)", "Core Basis", "all", lambda: cands["XGBoost"]),
        ("LightGBM (Full)", "Core Basis", "all", lambda: cands["LightGBM"]),
        ("HistGradBoost (Full)", "ML Baseline", "all", lambda: cands["HistGradientBoosting"]),
        ("Random Forest (Full)", "ML Baseline", "all", lambda: cands["RandomForest"]),
        ("Extra-Trees (Full)", "ML Baseline", "all", lambda: cands["ExtraTrees"]),
        ("Ridge (Full)", "ML Baseline", "all", lambda: cands["Ridge"]),
        ("PlifePred-like SVR", "Webserver Re-impl.", "plifepred_scope", build_plifepred_baseline_pipeline),
        ("HLP-like SVM", "Webserver Re-impl.", "hlp_scope", build_hlp_baseline_pipeline),
        ("PROSPER/MEROPS-PWM", "Tool Baseline", "prosper_merops_only",
         lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))])),
        ("ExPASy PeptideCutter", "Webserver Baseline", "peptidecutter_only",
         lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))])),
        ("Biopython ProtParam", "CLI Tool Baseline", "biopython_only",
         lambda: Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=10.0))])),
        ("Dummy Mean", "Null Baseline", "all", lambda: cands["DummyMean"]),
    ]

    rows: List[Dict[str, Any]] = []
    boot_rmse_map: Dict[str, np.ndarray] = {}
    boot_mae_map: Dict[str, np.ndarray] = {}
    boot_r2_map: Dict[str, np.ndarray] = {}

    for name, cat, sub_key, factory in competitors:
        cols = subsets[sub_key]
        X_tr_sub = X_all[tr_idx][:, cols]
        X_te_sub = X_all[te_idx][:, cols]

        oof = np.zeros(len(y_tr))
        for f_tr, f_va in cv_folds:
            m = factory()
            m.fit(X_tr_sub[f_tr], y_tr[f_tr])
            oof[f_va] = m.predict(X_tr_sub[f_va])
        cv_m = compute_regression_metrics(y_tr, oof)

        t0 = time.perf_counter()
        m_full = factory()
        m_full.fit(X_tr_sub, y_tr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_pred = m_full.predict(X_te_sub)
        pred_ms = (time.perf_counter() - t1) * 1000.0
        ext_m = compute_regression_metrics(y_te, y_pred, y_train_mean=y_tr_mean)

        bs = _bootstrap_predictions(y_te, y_pred, n_boot=n_boot, frac=boot_frac, seed=random_state)
        boot_rmse_map[name] = bs["rmse"]
        boot_mae_map[name] = bs["mae"]
        boot_r2_map[name] = bs["r2"]

        rows.append({
            "Model": name,
            "Category": cat,
            "N_Features": len(cols),
            "GroupCV_R2": cv_m["R2"],
            "GroupCV_RMSE": cv_m["RMSE"],
            "GroupCV_MAE": cv_m["MAE"],
            "ExtTest_R2": ext_m["R2"],
            "ExtTest_Q2_F1": ext_m["Q2_F1"],
            "ExtTest_CCC": ext_m["CCC"],
            "ExtTest_RMSE": ext_m["RMSE"],
            "ExtTest_MAE": ext_m["MAE"],
            "ExtTest_Pearson_r": ext_m["Pearson_r"],
            "ExtTest_Spearman_rho": ext_m["Spearman_rho"],
            "ExtTest_FoldError": ext_m["Fold_Error"],
            "Boot_RMSE_Mean": round(float(bs["rmse"].mean()), 4),
            "Boot_RMSE_SD": round(float(bs["rmse"].std(ddof=1)), 4),
            "Boot_MAE_Mean": round(float(bs["mae"].mean()), 4),
            "Boot_MAE_SD": round(float(bs["mae"].std(ddof=1)), 4),
            "Boot_R2_Mean": round(float(bs["r2"].mean()), 4),
            "Boot_R2_SD": round(float(bs["r2"].std(ddof=1)), 4),
            "Fit_Time_s": round(fit_s, 3),
            "Infer_Time_ms": round(pred_ms, 2),
        })

    # Cleaver v3.0 Default Core: SVR-RBF (Full 149-feature pipeline + conformal calibration)
    core_name = "Cleaver v3.0 (SVR-RBF)"
    oof_core = np.zeros(len(y_tr))
    for i, (f_tr, f_va) in enumerate(cv_folds):
        c_cv = CleaverCoreRegressor(random_state=random_state + i, n_jobs=n_jobs, strategy="SVR_RBF")
        c_cv.fit(X_all[tr_idx][f_tr], y_tr[f_tr], groups=groups_all[tr_idx][f_tr], compute_importances=False)
        oof_core[f_va] = c_cv.predict(X_all[tr_idx][f_va])
    cv_core = compute_regression_metrics(y_tr, oof_core)

    t1 = time.perf_counter()
    y_pred_core, lo_core, hi_core = artifacts.eval_regressor.predict_with_intervals(X_all[te_idx], alpha=0.05)
    pred_ms_core = (time.perf_counter() - t1) * 1000.0
    ext_core = compute_regression_metrics(y_te, y_pred_core, y_train_mean=y_tr_mean, lower95=lo_core, upper95=hi_core)
    bs_core = _bootstrap_predictions(y_te, y_pred_core, n_boot=n_boot, frac=boot_frac, seed=random_state)
    boot_rmse_map[core_name] = bs_core["rmse"]
    boot_mae_map[core_name] = bs_core["mae"]
    boot_r2_map[core_name] = bs_core["r2"]

    rows.append({
        "Model": core_name,
        "Category": "Cleaver v3.0 (Default Core)",
        "N_Features": X_all.shape[1],
        "GroupCV_R2": cv_core["R2"],
        "GroupCV_RMSE": cv_core["RMSE"],
        "GroupCV_MAE": cv_core["MAE"],
        "ExtTest_R2": ext_core["R2"],
        "ExtTest_Q2_F1": ext_core["Q2_F1"],
        "ExtTest_CCC": ext_core["CCC"],
        "ExtTest_RMSE": ext_core["RMSE"],
        "ExtTest_MAE": ext_core["MAE"],
        "ExtTest_Pearson_r": ext_core["Pearson_r"],
        "ExtTest_Spearman_rho": ext_core["Spearman_rho"],
        "ExtTest_FoldError": ext_core["Fold_Error"],
        "Boot_RMSE_Mean": round(float(bs_core["rmse"].mean()), 4),
        "Boot_RMSE_SD": round(float(bs_core["rmse"].std(ddof=1)), 4),
        "Boot_MAE_Mean": round(float(bs_core["mae"].mean()), 4),
        "Boot_MAE_SD": round(float(bs_core["mae"].std(ddof=1)), 4),
        "Boot_R2_Mean": round(float(bs_core["r2"].mean()), 4),
        "Boot_R2_SD": round(float(bs_core["r2"].std(ddof=1)), 4),
        "Fit_Time_s": 0.0,
        "Infer_Time_ms": round(pred_ms_core, 2),
    })

    # Statistical tests (Shapiro-Wilk -> ANOVA+Tukey or Kruskal+Dunn Holm) + CLD letters on 100 bootstraps!
    stat_rmse = compare_groups_with_cld(boot_rmse_map, lower_is_better=True)
    stat_mae = compare_groups_with_cld(boot_mae_map, lower_is_better=True)
    stat_r2 = compare_groups_with_cld(boot_r2_map, lower_is_better=False)

    df_bench = pd.DataFrame(rows)
    df_bench["CLD_RMSE"] = df_bench["Model"].map(stat_rmse["cld"])
    df_bench["CLD_MAE"] = df_bench["Model"].map(stat_mae["cld"])
    df_bench["CLD_R2"] = df_bench["Model"].map(stat_r2["cld"])
    df_bench = df_bench.sort_values("Boot_RMSE_Mean", ascending=True).reset_index(drop=True)

    return {
        "df_models": df_bench,
        "boot_rmse": {k: v.tolist() for k, v in boot_rmse_map.items()},
        "boot_mae": {k: v.tolist() for k, v in boot_mae_map.items()},
        "boot_r2": {k: v.tolist() for k, v in boot_r2_map.items()},
        "stats_rmse": {k: v for k, v in stat_rmse.items() if k != "p_matrix"},
        "stats_mae": {k: v for k, v in stat_mae.items() if k != "p_matrix"},
        "stats_r2": {k: v for k, v in stat_r2.items() if k != "p_matrix"},
    }


def run_cleavage_and_throughput_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()
    records = []
    hits = total = 0
    for item in CANONICAL_BENCHMARK_PEPTIDES:
        seq = item["sequence"]
        pc = run_peptidecutter(seq)
        _, probs = extract_protease_susceptibility_profiles(seq)
        merops = predict_protease_cleavages_and_fragments(seq, probs, threshold=0.50)
        pc_tryp = set(pc["by_enzyme"].get("Trypsin", {}).get("cleavage_positions", []))
        mer_tryp = {s["position"] for s in merops["cleavage_sites"] if s["enzyme"] == "Trypsin"}
        union = pc_tryp | mer_tryp
        inter = pc_tryp & mer_tryp
        jaccard = len(inter) / len(union) if union else 1.0
        hits += len(inter)
        total += len(union)
        records.append({
            "id": item["id"],
            "length": len(seq),
            "peptidecutter_cutting_enzymes": pc["n_cutting_enzymes"],
            "peptidecutter_physiological_sites": pc["total_physiological_sites"],
            "peptidecutter_trypsin_sites": len(pc_tryp),
            "merops_trypsin_sites": len(mer_tryp),
            "trypsin_jaccard_concordance": round(jaccard, 3),
            "merops_total_sites_p50": len(merops["cleavage_sites"]),
        })
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n_canonical_peptides": len(CANONICAL_BENCHMARK_PEPTIDES),
        "elapsed_ms": round(elapsed_ms, 2),
        "cleavage_throughput_peptides_per_sec": round(len(CANONICAL_BENCHMARK_PEPTIDES) / max(1e-6, elapsed_ms / 1000.0), 1),
        "trypsin_merops_vs_expasy_jaccard": round(hits / max(1, total), 4),
        "per_peptide": records,
    }


def run_full_benchmark_suite(
    df_samples: pd.DataFrame,
    X_features_df: pd.DataFrame,
    artifacts: TrainingArtifacts,
    n_boot: int = 100,
    boot_frac: float = 0.90,
    random_state: int = 42,
    n_jobs: int = -1,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    print(f"[Benchmark 1/2] Running 15-model head-to-head benchmark ({n_boot}x {int(boot_frac*100)}% external bootstraps + CLD stats)...")
    h2h = run_head_to_head_benchmark(
        df_samples, X_features_df, artifacts, n_boot=n_boot, boot_frac=boot_frac,
        random_state=random_state, n_jobs=n_jobs,
    )
    print("[Benchmark 2/2] Running ExPASy PeptideCutter vs. MEROPS cleavage concordance & throughput benchmark...")
    cleavage_bench = run_cleavage_and_throughput_benchmark()

    df_bench = h2h["df_models"]
    report = {
        "n_boot": n_boot,
        "boot_frac": boot_frac,
        "head_to_head_models": df_bench.to_dict(orient="records"),
        "bootstrap_stats_rmse": h2h["stats_rmse"],
        "bootstrap_stats_mae": h2h["stats_mae"],
        "bootstrap_stats_r2": h2h["stats_r2"],
        "boot_rmse": h2h["boot_rmse"],
        "boot_mae": h2h["boot_mae"],
        "boot_r2": h2h["boot_r2"],
        "cleavage_and_throughput": cleavage_bench,
        "published_tools_matrix": PUBLISHED_TOOLS_COMPARISON,
    }

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        df_bench.to_csv(out / "cleaver_benchmark_models.tsv", sep="\t", index=False)
        pd.DataFrame(PUBLISHED_TOOLS_COMPARISON).to_csv(out / "cleaver_comparable_tools_matrix.tsv", sep="\t", index=False)
        with open(out / "cleaver_benchmark_report.json", "w") as fh:
            json.dump(report, fh, indent=2)

    return report
