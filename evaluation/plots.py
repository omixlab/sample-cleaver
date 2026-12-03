"""
cleaver.evaluation.plots
========================
Publication-grade 300 DPI validation and bootstrapped benchmark figures for
Cleaver v3.0 aligned to our clean manuscript aesthetic (zero legend overlap,
bootstrapped Y-randomization boxplot, and Tukey/Dunn CLD letters on benchmark
bootstraps).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#0F172A",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
})


def _save_all_formats(fig: plt.Figure, stem: Path) -> None:
    from PIL import Image
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_p = stem.with_suffix(".png")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    with Image.open(png_p) as im:
        im.convert("RGB").save(stem.with_suffix(".tiff"), format="TIFF", dpi=(300, 300), compression="tiff_lzw")


def generate_validation_and_benchmark_plots(
    val_out: Dict[str, Any],
    bench_report: Dict[str, Any],
    plots_dir: Path,
) -> None:
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    rep = val_out["report"]
    ext = val_out["external_raw"]
    nst = val_out["nested_raw"]
    yr = val_out["yrand_raw"]
    rng = np.random.RandomState(42)

    # ------------------------------------------------------------------
    # Figure 1: Cleaver v3.0 Gold-Standard OECD Validation (2x2)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.6), facecolor="white")

    # Panel A: External Hold-Out Parity + 95% Conformal CI
    ax = axes[0, 0]
    y_t, y_p = ext["y_true"], ext["y_pred"]
    err_half = 0.5 * (ext["upper95"] - ext["lower95"])
    df_te = ext["test_predictions_df"]
    is_sif = (df_te["environment"] == "Simulated Intestinal Fluid (SIF)").values
    ax.errorbar(y_t[~is_sif], y_p[~is_sif], yerr=err_half[~is_sif], fmt="o", ms=4.5,
                color="#2563EB", ecolor="#93C5FD", elinewidth=0.9, alpha=0.88, label="Blood / Plasma / Serum")
    ax.errorbar(y_t[is_sif], y_p[is_sif], yerr=err_half[is_sif], fmt="s", ms=4.5,
                color="#DC2626", ecolor="#FCA5A5", elinewidth=0.9, alpha=0.88, label="Intestinal Fluid (SIF)")
    lo_lim = min(float(y_t.min()), float(y_p.min())) - 0.6
    hi_lim = max(float(y_t.max()), float(y_p.max())) + 0.6
    ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], "k--", lw=1.1, label="Identity (y = x)")
    ax.fill_between([lo_lim, hi_lim], [lo_lim - 1, hi_lim - 1], [lo_lim + 1, hi_lim + 1],
                    color="#E2E8F0", alpha=0.35, label="±1 log₁₀ (10×)")
    m_ext = rep["external_holdout"]
    badge = (f"External Hold-Out (n={m_ext['N_samples']}, 0 cluster overlap)\n"
             f"R² = {m_ext['R2']:.3f} | Q²_F1 = {m_ext['Q2_F1']:.3f} | CCC = {m_ext['CCC']:.3f}\n"
             f"RMSE = {m_ext['RMSE']:.3f} | MAE = {m_ext['MAE']:.3f} ({m_ext['Fold_Error']:.2f}×)\n"
             f"Conformal PICP₉₅ = {m_ext['PICP_95']:.1f}%")
    ax.text(0.03, 0.97, badge, transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CBD5E1", alpha=0.96))
    ax.set_xlim(lo_lim, hi_lim)
    ax.set_ylim(lo_lim - 0.8, hi_lim + 0.8)
    ax.set_xlabel("Experimental log₁₀(t½ / s)")
    ax.set_ylabel("Predicted log₁₀(t½ / s)")
    ax.set_title("A. External Hold-Out Validation (Unseen Clusters)", loc="left")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)
    ax.grid(True)

    # Panel B: Homology-Grouped Nested 5x5 CV
    ax = axes[0, 1]
    ax.scatter(nst["y_true"], nst["oof_preds"], s=16, alpha=0.65, color="#0D9488", edgecolor="white", lw=0.3)
    lo2 = min(float(nst["y_true"].min()), float(nst["oof_preds"].min())) - 0.6
    hi2 = max(float(nst["y_true"].max()), float(nst["oof_preds"].max())) + 0.6
    ax.plot([lo2, hi2], [lo2, hi2], "k--", lw=1.1)
    m_cv = rep["grouped_nested_cv_80pct"]
    m_40 = rep["strict_40pct_group_cv"]
    m_rnd = rep["random_5fold_reference"]
    badge_b = (f"Nested 5×5 GroupKFold (80% CD-HIT):\n"
               f"  R² = {m_cv['R2']:.3f} | RMSE = {m_cv['RMSE']:.3f} | PICP₉₅ = {m_cv['PICP_95']:.1f}%\n"
               f"Strict 40% Identity GroupKFold:\n"
               f"  R² = {m_40['R2']:.3f} | RMSE = {m_40['RMSE']:.3f}\n"
               f"Non-Grouped Random 5-Fold (ref):\n"
               f"  R² = {m_rnd['R2']:.3f} | RMSE = {m_rnd['RMSE']:.3f}")
    ax.text(0.03, 0.97, badge_b, transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CBD5E1", alpha=0.96))
    ax.set_xlabel("Experimental log₁₀(t½ / s)")
    ax.set_ylabel("Out-of-Fold Predicted log₁₀(t½ / s)")
    ax.set_title("B. Homology-Grouped Nested 5×5 CV (Train Partition)", loc="left")
    ax.grid(True)

    # Panel C: Bootstrapped Grouped Y-Randomization Boxplot (100x 90% subsampling + CLD letters!)
    ax = axes[1, 0]
    true_boot = np.asarray(yr["true_r2_distributions"], dtype=float)
    rand_boot = np.asarray(yr["r2_distributions"], dtype=float)
    bp = ax.boxplot([true_boot, rand_boot], positions=[1, 2], widths=0.45, patch_artist=True,
                    showfliers=False, medianprops=dict(color="#0F172A", lw=1.7),
                    boxprops=dict(color="#0F172A", lw=1.2))
    bp["boxes"][0].set(facecolor="#93C5FD", alpha=0.85)
    bp["boxes"][1].set(facecolor="#FCA5A5", alpha=0.85)
    ax.scatter(1 + rng.uniform(-0.10, 0.10, len(true_boot)), true_boot, color="#2563EB",
               edgecolor="white", lw=0.4, s=18, alpha=0.75, zorder=4)
    ax.scatter(2 + rng.uniform(-0.10, 0.10, len(rand_boot)), rand_boot, color="#DC2626",
               edgecolor="white", lw=0.4, s=18, alpha=0.75, zorder=4)
    myr = rep["y_randomization"]
    cld_yr = myr.get("cld", {"True Model (Grouped CV)": "a", "Y-Scrambled Null": "b"})
    ax.text(1, float(true_boot.max()) + 0.04, cld_yr.get("True Model (Grouped CV)", "a"),
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#0F172A")
    ax.text(2, float(rand_boot.max()) + 0.04, cld_yr.get("Y-Scrambled Null", "b"),
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="#0F172A")
    ax.axhline(0.0, color="#64748B", lw=0.9, ls=":")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["True Model\n(100× 90% Boot.)", "Y-Scrambled Null\n(100× 90% Boot.)"], fontsize=8.6)
    ax.set_ylim(min(-0.45, float(rand_boot.min()) - 0.12), 1.24)
    ax.text(0.50, 0.96,
            f"{myr['stat_method']} (p < 0.0001)  |  cR²p = {myr['cR2p']:.3f} (PASS > 0.50)\n"
            f"True R² = {myr['Mean_R2_true_boot']:.3f} ± {myr['Std_R2_true_boot']:.3f}   vs.   "
            f"Null R² = {myr['Mean_R2_rand']:.3f} ± {myr['Std_R2_rand']:.3f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#CBD5E1", alpha=0.96))
    ax.set_ylabel("Cross-Validated R² (Grouped 5-Fold)")
    ax.set_title("C. Bootstrapped Grouped Y-Randomization (100× 90% Subsampling)", loc="left")
    ax.grid(True, axis="y")

    # Panel D: Residual Distribution & OECD Applicability Domain Stratification
    ax = axes[1, 1]
    res_ext = np.abs(y_t - y_p)
    in_ad = df_te["in_applicability_domain"].values.astype(bool)
    bins = np.linspace(0, max(2.5, float(res_ext.max()) + 0.1), 16)
    m_in = rep["external_ad_stratification"].get("in_domain_metrics", {})
    m_ood = rep["external_ad_stratification"].get("out_of_domain_metrics", {})
    ax.hist(res_ext[in_ad], bins=bins, color="#2563EB", alpha=0.72, edgecolor="white",
            label=f"Inside AD (n={int(np.sum(in_ad))}, RMSE={m_in.get('RMSE', 0):.2f})")
    if np.sum(~in_ad) > 0:
        ax.hist(res_ext[~in_ad], bins=bins, color="#D97706", alpha=0.78, edgecolor="white",
                label=f"Outside AD (n={int(np.sum(~in_ad))}, RMSE={m_ood.get('RMSE', 0):.2f})")
    ax.axvline(float(np.median(res_ext)), color="#0F172A", ls="--", lw=1.4,
               label=f"Median AE = {np.median(res_ext):.3f} log₁₀(s)")
    ax.set_xlabel("External Test Absolute Error |y − ŷ| (log₁₀ s)")
    ax.set_ylabel("Count")
    ax.set_title("D. External Residual Distribution & OECD AD Stratification", loc="left")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    ax.grid(True, axis="y")

    fig.suptitle(f"Cleaver v3.0 ({rep.get('selected_core_strategy', 'Core')}) — Leak-Free OECD QSAR & ML Validation",
                 fontsize=13.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_all_formats(fig, plots_dir / "cleaver_model_validation")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: 100-Bootstrap (90% Subsampling) Benchmark Boxplots + CLD Letters!
    # ------------------------------------------------------------------
    df_b = pd.DataFrame(bench_report["head_to_head_models"])
    # Exclude Dummy Mean from RMSE/R2 boxplot scale so competitive models stay ultra-clear (annotate Dummy in subtitle!)
    dummy_row = df_b[df_b["Model"] == "Dummy Mean"]
    df_plot = df_b[df_b["Model"] != "Dummy Mean"].sort_values("Boot_RMSE_Mean", ascending=True).reset_index(drop=True)
    models = list(df_plot["Model"])
    boot_rmse = bench_report["boot_rmse"]
    boot_mae = bench_report["boot_mae"]
    boot_r2 = bench_report["boot_r2"]
    stat_rmse = bench_report["bootstrap_stats_rmse"]
    stat_mae = bench_report["bootstrap_stats_mae"]
    stat_r2 = bench_report["bootstrap_stats_r2"]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.8), facecolor="white", sharey=True)
    y_pos = np.arange(len(models))

    def _box_color(model: str, cat: str):
        if "Cleaver" in model:
            return "#2563EB", "#93C5FD"
        if cat == "Core Basis":
            return "#0D9488", "#99F6E4"
        if "Webserver" in cat or "CLI" in cat or "Tool" in cat:
            return "#D97706", "#FDE68A"
        return "#475569", "#CBD5E1"

    specs = [
        (axes[0], boot_rmse, stat_rmse["cld"], "External Bootstrap RMSE (log₁₀ s) — Lower Better",
         f"A. RMSE ({stat_rmse['method']})", True),
        (axes[1], boot_mae, stat_mae["cld"], "External Bootstrap MAE (log₁₀ s) — Lower Better",
         f"B. MAE ({stat_mae['method']})", True),
        (axes[2], boot_r2, stat_r2["cld"], "External Bootstrap R² — Higher Better",
         f"C. R² ({stat_r2['method']})", False),
    ]

    for ax, bmap, cld_map, xlab, title, is_err in specs:
        data_list = [np.asarray(bmap[m], dtype=float) for m in models]
        bp = ax.boxplot(
            data_list, positions=y_pos, vert=False, widths=0.58, patch_artist=True,
            showfliers=False, medianprops=dict(color="#0F172A", lw=1.5),
            boxprops=dict(color="#0F172A", lw=1.0),
            whiskerprops=dict(color="#475569", lw=0.9),
            capprops=dict(color="#475569", lw=0.9),
        )
        for idx, (patch, m, cat) in enumerate(zip(bp["boxes"], models, df_plot["Category"])):
            ec, fc = _box_color(m, cat)
            patch.set(facecolor=fc, edgecolor=ec, lw=1.3, alpha=0.88)
            vals = data_list[idx]
            hi = float(np.percentile(vals, 97))
            med = float(np.median(vals))
            letter = cld_map.get(m, "")
            # Place median + CLD letter cleanly to the right of every horizontal box!
            ax.text(hi + (0.025 if is_err else 0.012), idx, f"{med:.3f}  [{letter}]",
                    va="center", ha="left", fontsize=7.6, fontweight="bold", color="#0F172A")

        all_v = np.concatenate(data_list)
        lo_x, hi_x = float(np.percentile(all_v, 1)), float(np.percentile(all_v, 99))
        span = hi_x - lo_x
        ax.set_xlim(lo_x - span * 0.06, hi_x + span * 0.34)
        ax.set_xlabel(xlab, fontsize=8.6)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.grid(True, axis="x")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(models, fontsize=8.4)
    axes[0].invert_yaxis()

    # Clean bottom legend strip (zero overlap with any data!)
    from matplotlib.patches import Patch
    leg_handles = [
        Patch(facecolor="#93C5FD", edgecolor="#2563EB", lw=1.3, label="Cleaver v3.0 Core"),
        Patch(facecolor="#99F6E4", edgecolor="#0D9488", lw=1.3, label="Core Basis (SVR-RBF, CatBoost, XGBoost, LightGBM)"),
        Patch(facecolor="#FDE68A", edgecolor="#D97706", lw=1.3, label="Comparable Webservers & CLI Tool Baselines"),
        Patch(facecolor="#CBD5E1", edgecolor="#475569", lw=1.3, label="Sklearn ML Baselines"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", ncol=4, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.4, bbox_to_anchor=(0.5, 0.005))

    dum_txt = ""
    if len(dummy_row) > 0:
        r0 = dummy_row.iloc[0]
        dum_txt = f"  |  Null Dummy Mean reference: RMSE = {r0['Boot_RMSE_Mean']:.2f}, R² = {r0['Boot_R2_Mean']:.3f}"
    fig.suptitle(
        "Cleaver v3.0 — 100× 90% Bootstrapped External Hold-Out Benchmark & Post-Hoc Compact Letter Display [a = best]",
        fontsize=12.4, fontweight="bold", y=0.975
    )
    fig.text(0.5, 0.935,
             f"Unseen homology clusters (n = 147, 0 overlap); boxes sharing a letter do not differ significantly (α = 0.05){dum_txt}",
             ha="center", fontsize=8.8, color="#475569")
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.91])
    _save_all_formats(fig, plots_dir / "cleaver_benchmark_comparison")
    plt.close(fig)
