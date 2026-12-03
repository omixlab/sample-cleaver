#!/usr/bin/env python3
"""
cleaver/scripts/02_train_and_validate.py
=========================================
Runs rigorous gold-standard machine learning validation on the PEPlife benchmark:
1. Leave-One-Out (LOO) Cross-Validation (Q²_LOO)
2. Nested Cross-Validation (5x5) for unbiased generalization estimation
3. Y-Randomization (50 iterations) for chance correlation testing (cR²p)
4. Distribution-free Conformal Prediction coverage (PICP 95%, MPIW 95%)
5. Serializes trained pipeline to cleaver/data/cleaver_model.joblib
6. Exports validation tables (TSV/JSON) and publication-ready multi-panel figure.
"""

import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in [str(REPO_ROOT), str(REPO_ROOT.parent)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from cleaver.models.peplife_dataset import load_peplife_dataset
from cleaver.models.multitask_regressor import validate_model_gold_standard
from cleaver.pipeline import CleaverPipeline


def generate_validation_plots(val_res: dict, out_dir: Path):
    """Generates 4-panel 300 DPI publication validation figure."""
    out_dir.mkdir(parents=True, exist_ok=True)

    y_true = val_res["y_true"]
    loo_preds = val_res["loo_preds"]
    nested_preds = val_res["nested_preds"]
    loo_m = val_res["loo_validation"]
    nest_m = val_res["nested_cv_validation"]
    yrand_m = val_res["y_randomization"]
    y_rand_r2s = val_res["y_rand_r2s"]
    overall = val_res["overall_metrics"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
    plt.subplots_adjust(hspace=0.32, wspace=0.32)

    # -------------------------------------------------------------
    # Panel A: Leave-One-Out (LOO) Cross-Validation Parity Plot
    # -------------------------------------------------------------
    ax = axes[0, 0]
    ax.scatter(y_true, loo_preds, alpha=0.40, color="#1f77b4", edgecolors="none", s=30, label="Peptide LOO Preds")
    min_v = min(np.min(y_true), np.min(loo_preds)) - 0.5
    max_v = max(np.max(y_true), np.max(loo_preds)) + 0.5
    ax.plot([min_v, max_v], [min_v, max_v], "r--", lw=1.8, label="Ideal Parity (1:1)")
    mae_val = loo_m["MAE"]
    ax.fill_between([min_v, max_v], [min_v - mae_val, max_v - mae_val], [min_v + mae_val, max_v + mae_val],
                    color="gray", alpha=0.15, label=f"±1 MAE Envelope ({mae_val:.2f} log10 s)")

    ax.set_xlim(min_v, max_v)
    ax.set_ylim(min_v, max_v)
    ax.set_xlabel(r"Experimental $\log_{10}(t_{1/2}\ \mathrm{[s]})$", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"Leave-One-Out Predicted $\log_{10}(t_{1/2}\ \mathrm{[s]})$", fontsize=11, fontweight="bold")
    ax.set_title(r"$\mathbf{A}$  Leave-One-Out (LOO) Cross-Validation", fontsize=12, fontweight="bold", loc="left")

    stats_text = (
        f"$N = {loo_m['N_samples']}$\n"
        f"$Q^2_{{\mathrm{{LOO}}}} = {loo_m['Q2_LOO']:.4f}$\n"
        f"$\mathrm{{RMSE}} = {loo_m['RMSE']:.3f}$\n"
        f"$\mathrm{{MAE}} = {loo_m['MAE']:.3f}$\n"
        f"Pearson $r = {loo_m['Pearson_r']:.3f}$\n"
        f"Spearman $\\rho = {loo_m['Spearman_rho']:.3f}$\n"
        f"Fold-Error $= {loo_m['Fold_Error']:.2f}\\times$"
    )
    ax.text(0.04, 0.96, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="gray"))
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)

    # -------------------------------------------------------------
    # Panel B: Nested Cross-Validation (5x5) Parity Plot
    # -------------------------------------------------------------
    ax = axes[0, 1]
    ax.scatter(y_true, nested_preds, alpha=0.40, color="#2ca02c", edgecolors="none", s=30, label="Nested CV Preds")
    ax.plot([min_v, max_v], [min_v, max_v], "r--", lw=1.8, label="Ideal Parity (1:1)")
    ax.fill_between([min_v, max_v], [min_v - nest_m["MAE"], max_v - nest_m["MAE"]], [min_v + nest_m["MAE"], max_v + nest_m["MAE"]],
                    color="gray", alpha=0.15, label=f"±1 MAE Envelope ({nest_m['MAE']:.2f} log10 s)")

    ax.set_xlim(min_v, max_v)
    ax.set_ylim(min_v, max_v)
    ax.set_xlabel(r"Experimental $\log_{10}(t_{1/2}\ \mathrm{[s]})$", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"Nested CV Out-of-Fold Predicted $\log_{10}(t_{1/2}\ \mathrm{[s]})$", fontsize=11, fontweight="bold")
    ax.set_title(r"$\mathbf{B}$  Nested Cross-Validation (5 Outer × 5 Inner Folds)", fontsize=12, fontweight="bold", loc="left")

    stats_text_nest = (
        f"Outer $\\times$ Inner $= 5 \\times 5$\n"
        f"$R^2_{{\mathrm{{nested}}}} = {nest_m['R2_nested']:.4f}$\n"
        f"$\mathrm{{RMSE}} = {nest_m['RMSE']:.3f}$\n"
        f"$\mathrm{{MAE}} = {nest_m['MAE']:.3f}$\n"
        f"Pearson $r = {nest_m['Pearson_r']:.3f}$\n"
        f"Spearman $\\rho = {nest_m['Spearman_rho']:.3f}$\n"
        f"Fold-Error $= {nest_m['Fold_Error']:.2f}\\times$"
    )
    ax.text(0.04, 0.96, stats_text_nest, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="gray"))
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)

    # -------------------------------------------------------------
    # Panel C: Y-Randomization (Y-Scrambling) Test
    # -------------------------------------------------------------
    ax = axes[1, 0]
    ax.hist(y_rand_r2s, bins=15, color="#ff7f0e", alpha=0.7, edgecolor="black", lw=0.5, label="Scrambled $Y$ Fits ($N=50$)")
    ax.axvline(loo_m["Q2_LOO"], color="red", linestyle="--", lw=2.2, label=f"True $Q^2_{{\mathrm{{LOO}}}} = {loo_m['Q2_LOO']:.4f}$")
    ax.axvline(yrand_m["Mean_R2_rand"], color="blue", linestyle=":", lw=1.8, label=f"Mean $R^2_{{\mathrm{{rand}}}} = {yrand_m['Mean_R2_rand']:.4f}$")

    ax.set_xlabel(r"Model $R^2$ / $Q^2$ Metric", fontsize=11, fontweight="bold")
    ax.set_ylabel("Frequency", fontsize=11, fontweight="bold")
    ax.set_title(r"$\mathbf{C}$  Y-Randomization Test (Chance Correlation Assessment)", fontsize=12, fontweight="bold", loc="left")

    yrand_stats = (
        f"Permutations $= {yrand_m['N_iterations']}$\n"
        f"True $Q^2 = {loo_m['Q2_LOO']:.4f}$\n"
        f"Mean $R^2_{{\mathrm{{rand}}}} = {yrand_m['Mean_R2_rand']:.4f} \\pm {yrand_m['Std_R2_rand']:.4f}$\n"
        f"Max $R^2_{{\mathrm{{rand}}}} = {yrand_m['Max_R2_rand']:.4f}$\n"
        f"$cR^2_p = {yrand_m['cR2p']:.4f}$ (Pass > 0.50)"
    )
    ax.text(0.04, 0.96, yrand_stats, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="gray"))
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)

    # -------------------------------------------------------------
    # Panel D: Conformal Prediction Calibration & Empirical Coverage
    # -------------------------------------------------------------
    ax = axes[1, 1]
    res = val_res["loo_residuals"]
    calib_nom = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
    calib_emp = [float(np.mean(res <= np.percentile(res, cov * 100.0))) for cov in calib_nom]

    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", lw=1.5, label="Perfect Calibration")
    ax.plot(calib_nom, calib_emp, "o-", color="#d62728", lw=2.0, markersize=7, label="Conformal Model Coverage")
    ax.plot(0.95, overall["PICP_95"] / 100.0, "bs", markersize=9, label=f"Nominal 95% $\\to$ Empirical {overall['PICP_95']:.1f}%")

    ax.set_xlim(0.48, 1.01)
    ax.set_ylim(0.48, 1.01)
    ax.set_xlabel("Nominal Coverage Probability $(1 - \\alpha)$", fontsize=11, fontweight="bold")
    ax.set_ylabel("Empirical Coverage Fraction (PICP)", fontsize=11, fontweight="bold")
    ax.set_title(r"$\mathbf{D}$  Conformal Uncertainty Calibration", fontsize=12, fontweight="bold", loc="left")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.6)

    plot_file = out_dir / "cleaver_validation_overview.png"
    plt.tight_layout()
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"Saved publication validation figure -> {plot_file}")


def main():
    data_dir = REPO_ROOT / "data"
    plots_dir = REPO_ROOT / "plots"

    print("=" * 70)
    print("Cleaver Model Training & Gold-Standard Machine Learning Validation")
    print("=" * 70)

    # 1. Load dataset
    df_samples, X_features_df, feature_names = load_peplife_dataset(use_cache=True)
    print(f"Dataset: {len(df_samples)} curated instances, {len(feature_names)} features.")

    # 2. Run LOO, Nested CV, and Y-randomization
    val_res = validate_model_gold_standard(df_samples, X_features_df, random_state=42, n_jobs=-1)

    overall = val_res["overall_metrics"]
    print("\n" + "=" * 50)
    print("GOLD-STANDARD VALIDATION SUMMARY")
    print("=" * 50)
    print(f"  • Leave-One-Out Q2 (Q²_LOO)         : {overall['Q2_LOO']:.4f}")
    print(f"  • Nested CV R2 (R²_nested, 5x5)     : {overall['R2_nested']:.4f}")
    print(f"  • Leave-One-Out RMSE                : {overall['RMSE_LOO']:.4f} log10(s)")
    print(f"  • Leave-One-Out MAE                 : {overall['MAE_LOO']:.4f} log10(s)")
    print(f"  • Leave-One-Out Pearson r           : {overall['Pearson_r_LOO']:.4f}")
    print(f"  • Leave-One-Out Spearman rho        : {overall['Spearman_rho_LOO']:.4f}")
    print(f"  • Geometric Fold-Error              : {overall['Fold_Error_LOO']:.2f}×")
    print(f"  • Y-Randomization cR²p (Pass > 0.50): {overall['cR2p']:.4f}")
    print(f"  • Mean Scrambled R²_rand            : {overall['Mean_R2_rand']:.4f}")
    print(f"  • Conformal 95% Coverage (PICP)     : {overall['PICP_95']:.2f}%")
    print(f"  • Mean Prediction Interval Width    : {overall['MPIW_95']:.3f} log10(s)")
    print("=" * 50)

    # 3. Train final model & applicability domain
    pipeline = CleaverPipeline(random_state=42)
    pipeline.validation_results = val_res
    pipeline.model.overall_metrics = overall
    pipeline.model.loo_metrics = val_res["loo_validation"]
    pipeline.model.nested_cv_metrics = val_res["nested_cv_validation"]
    pipeline.model.y_randomization_metrics = val_res["y_randomization"]

    print("\nFitting final production ensemble and Applicability Domain model...")
    pipeline.model.fit(
        X_features_df, df_samples["log10_hl"].values,
        df_samples=df_samples,
        calibration_residuals=val_res["loo_residuals"]
    )
    pipeline.ad_model.fit(X_features_df, df_samples=df_samples)
    pipeline.is_trained = True

    # 4. Save model artifact
    model_path = data_dir / "cleaver_model.joblib"
    pipeline.save(model_path)
    print(f"Saved trained pipeline -> {model_path} ({model_path.stat().st_size} bytes)")

    # 5. Export validation metrics JSON & TSV
    metrics_json = data_dir / "cleaver_validation_metrics.json"
    with open(metrics_json, "w") as f:
        json.dump({
            "overall_metrics": overall,
            "loo_validation": val_res["loo_validation"],
            "nested_cv_validation": val_res["nested_cv_validation"],
            "y_randomization": val_res["y_randomization"]
        }, f, indent=2)
    print(f"Saved validation metrics JSON -> {metrics_json}")

    metrics_tsv = data_dir / "cleaver_validation_metrics.tsv"
    tsv_rows = []
    for k, v in overall.items():
        tsv_rows.append({"Metric": k, "Value": v})
    pd.DataFrame(tsv_rows).to_csv(metrics_tsv, sep="\t", index=False)
    print(f"Saved validation metrics TSV -> {metrics_tsv}")

    # 6. Export LOO predictions table
    loo_tsv = data_dir / "cleaver_loo_predictions.tsv"
    df_loo = pd.DataFrame({
        "clean_seq": df_samples["clean_seq"],
        "cluster": df_samples["cluster"],
        "experimental_log10_hl": df_samples["log10_hl"],
        "experimental_hl_sec": df_samples["hl_sec"],
        "loo_predicted_log10_hl": np.round(val_res["loo_preds"], 4),
        "nested_predicted_log10_hl": np.round(val_res["nested_preds"], 4),
        "loo_residual_abs": np.round(val_res["loo_residuals"], 4)
    })
    df_loo.to_csv(loo_tsv, sep="\t", index=False)
    print(f"Saved LOO predictions -> {loo_tsv}")

    # 7. Generate publication plots
    generate_validation_plots(val_res, plots_dir)

    print("\nTraining and validation complete.")


if __name__ == "__main__":
    main()
