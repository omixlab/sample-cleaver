"""
cleaver.evaluation.explain
==========================
SHAP explainability + Peptide Cleavage-Site & Explicit OECD Applicability Domain
diagram generator for Cleaver v3.0 (used by both CLI and Web UI).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


AA_COLORS = {
    "K": "#2563EB", "R": "#1D4ED8", "H": "#60A5FA",            # Cationic (blue)
    "D": "#DC2626", "E": "#EF4444",                            # Anionic (red)
    "F": "#7C3AED", "W": "#6D28D9", "Y": "#8B5CF6",            # Aromatic (purple)
    "L": "#D97706", "I": "#F59E0B", "V": "#FBBF24", "A": "#EAB308", "M": "#CA8A04",  # Hydrophobic (gold)
    "S": "#0D9488", "T": "#14B8A6", "N": "#2DD4BF", "Q": "#0F766E", "C": "#0891B2",  # Polar (teal)
    "G": "#64748B", "P": "#475569",                            # Special (slate)
}

FRIENDLY_FEATURE_NAMES = {
    "env_human_plasma": "Environment: Human Plasma",
    "env_human_serum": "Environment: Human Serum",
    "env_simulated_intestinal_fluid_sif": "Environment: Intestinal Fluid (SIF)",
    "env_whole_blood": "Environment: Whole Blood",
    "pc_trypsin_sites": "PeptideCutter: Trypsin Sites",
    "pc_pepsin_ph13_sites": "PeptideCutter: Pepsin (pH 1.3) Sites",
    "pc_total_physiological_sites": "PeptideCutter: Total Phys. Sites",
    "pc_physiological_site_density": "PeptideCutter: Site Density",
    "dpp-iv_max_score": "MEROPS: DPP-IV Vulnerability",
    "carboxypeptidase_a_max_score": "MEROPS: Carboxypeptidase A",
    "pepsin_max_score": "MEROPS: Pepsin Max Score",
    "trypsin_max_score": "MEROPS: Trypsin Max Score",
    "trypsin_n_sites": "MEROPS: Trypsin Sites",
    "chymotrypsin_max_score": "MEROPS: Chymotrypsin Score",
    "elastase_max_score": "MEROPS: Elastase Score",
    "neprilysin_max_score": "MEROPS: Neprilysin Score",
    "kallikrein_max_score": "MEROPS: Kallikrein Score",
    "mod_cterm_amidated": "Modification: C-Term Amidation",
    "mod_nterm_acetylated": "Modification: N-Term Acetylation",
    "mod_cyclic": "Modification: Cyclization",
    "mod_d_amino": "Modification: D-Amino Acid",
    "net_charge_pH74": "Net Charge (pH 7.4)",
    "gravy": "Hydropathy (GRAVY)",
    "hydrophobic_moment": "Hydrophobic Moment (µH)",
    "boman_index": "Boman Protein-Binding Index",
    "molecular_weight": "Molecular Weight (Da)",
    "length": "Peptide Length (AA)",
    "bp_instability_index": "Biopython Instability Index",
    "aliphatic_index": "Aliphatic Index",
}


def _pretty_feat(name: str) -> str:
    if name in FRIENDLY_FEATURE_NAMES:
        return FRIENDLY_FEATURE_NAMES[name]
    return name.replace("_", " ").title()


def compute_peptide_shap(
    regressor,
    feature_names: List[str],
    feature_dict: Dict[str, float],
    top_k: int = 12,
    nsamples: int = 120,
) -> Dict[str, Any]:
    """
    Compute local SHAP values (in log10 half-life units) explaining why the
    input peptide received its predicted half-life relative to the PEPlife
    training background.
    """
    x_vec = np.array([[float(feature_dict.get(fn, 0.0)) for fn in feature_names]], dtype=float)
    bg = getattr(regressor, "shap_background_", None)
    if bg is None or len(bg) == 0:
        bg = np.zeros((1, len(feature_names)), dtype=float)

    explainer = shap.KernelExplainer(regressor.predict, bg)
    sv = explainer.shap_values(x_vec, nsamples=nsamples, silent=True)
    sv = np.asarray(sv).reshape(-1)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    pred_val = float(regressor.predict(x_vec)[0])

    # Exclude environment dummy zeros (focus on active/non-zero informative features)
    order = np.argsort(-np.abs(sv))
    top_items = []
    for idx in order:
        fn = feature_names[idx]
        val = float(feature_dict.get(fn, 0.0))
        phi = float(sv[idx])
        if fn.startswith("env_") and abs(val) < 0.5 and abs(phi) < 0.05:
            continue
        top_items.append({
            "feature": fn,
            "label": _pretty_feat(fn),
            "feature_value": round(val, 4),
            "shap_log10_s": round(phi, 4),
            "direction": "Stabilizing (+t½)" if phi >= 0 else "Destabilizing (−t½)",
        })
        if len(top_items) >= top_k:
            break

    return {
        "base_value_log10_s": round(base_val, 4),
        "predicted_log10_s": round(pred_val, 4),
        "top_contributions": top_items,
    }


def render_peptide_explanation_figure(
    pred_result: Dict[str, Any],
    shap_result: Dict[str, Any],
    save_path: Optional[Path] = None,
    return_base64: bool = False,
) -> Optional[str]:
    """
    Generate a clean 3-panel 300 DPI diagram for any query peptide:
      Panel A: Sequence & Proteolytic Cleavage-Site Map (color-coded AA tiles,
               cut arrows, enzyme labels, MEROPS cleavage probabilities & ★ ExPASy cuts).
      Panel B: SHAP Local Feature Explainability correlating sequence/protease features
               with predicted half-life (stabilizing vs. destabilizing Δlog10 s).
      Panel C: Explicit OECD Principle 3 Domain of Applicability Gauge showing
               INSIDE / OUTSIDE status and exact Leverage & Mahalanobis distances.
    """
    seq = pred_result["clean_sequence"]
    n = len(seq)
    ad = pred_result["applicability_domain"]
    lev = ad["leverage"]
    mah = ad["mahalanobis"]
    bbox = ad["bounding_box"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(13.2, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], width_ratios=[1.35, 1.0],
                          left=0.06, right=0.97, top=0.90, bottom=0.08, wspace=0.28, hspace=0.38)

    # ------------------------------------------------------------------
    # Panel A (full top row): Sequence + Cleavage Sites + Probabilities
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, :])
    axA.set_xlim(-0.8, max(n, 8) + 0.3)
    axA.set_ylim(-1.65, 2.55)
    axA.axis("off")

    # Draw residue tiles
    for i, aa in enumerate(seq):
        c = AA_COLORS.get(aa, "#64748B")
        rect = mpatches.FancyBboxPatch(
            (i - 0.38, -0.35), 0.76, 0.72,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=c, edgecolor="#0F172A", linewidth=1.0, zorder=3
        )
        axA.add_patch(rect)
        axA.text(i, 0.01, aa, ha="center", va="center", color="white",
                 fontsize=10.5, fontweight="bold", zorder=4)
        axA.text(i, -0.62, str(i + 1), ha="center", va="top", color="#475569", fontsize=7.6)

    # Gather strongest cleavage per scissile bond (1..n-1)
    pc_by = pred_result.get("peptidecutter", {}).get("by_enzyme", {})
    pc_phys_bonds: Dict[int, List[str]] = {}
    for enz_name, enz_data in pc_by.items():
        if enz_data.get("category") == "physiological":
            for pos in enz_data.get("cleavage_positions", []):
                pc_phys_bonds.setdefault(pos, []).append(enz_name.replace("_", " "))

    bond_best: Dict[int, List[Dict[str, Any]]] = {}
    for s in pred_result.get("cleavage_sites", []):
        bond_best.setdefault(int(s["position"]), []).append(s)

    # Plot cleavage arrows alternating slightly in height so labels NEVER collide
    tier_y = [1.05, 1.65, 2.20]
    cut_positions = sorted(set(bond_best.keys()) | set(pc_phys_bonds.keys()))
    for k_idx, pos in enumerate(cut_positions):
        x_cut = pos - 0.5
        mer_list = sorted(bond_best.get(pos, []), key=lambda d: -d["probability"])
        top_mer = mer_list[0] if mer_list else None
        is_pc = pos in pc_phys_bonds

        if top_mer:
            prob = top_mer["probability"]
            enz_short = top_mer["enzyme"].replace("Carboxypeptidase_A", "CPA").replace("Chymotrypsin", "Chymo")
            lbl = f"{'★ ' if is_pc else ''}{enz_short} ({prob*100:.0f}%)"
            col = "#DC2626" if prob >= 0.75 else "#D97706"
        else:
            enz_short = pc_phys_bonds[pos][0].split()[0][:6]
            lbl = f"★ {enz_short}"
            col = "#0F766E"

        y_txt = tier_y[k_idx % len(tier_y)]
        axA.annotate(
            "", xy=(x_cut, 0.42), xytext=(x_cut, y_txt - 0.14),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.35, shrinkA=0, shrinkB=0),
            zorder=5
        )
        axA.text(x_cut, y_txt, lbl, ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                 color=col, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col, lw=0.7, alpha=0.95),
                 zorder=6)

    # Compact legend strip at bottom of Panel A
    leg_txt = (
        "Residue colors:  Blue = Cationic (K/R/H)   |   Gold = Hydrophobic (A/V/I/L/M)   |   "
        "Purple = Aromatic (F/Y/W)   |   Teal = Polar (S/T/N/Q/C)   |   Red = Anionic (D/E)     "
        "||   ★ = ExPASy PeptideCutter exact cut   |   % = MEROPS cleavage probability"
    )
    axA.text(0.5, 0.04, leg_txt, transform=axA.transAxes, ha="center", va="bottom",
             fontsize=7.6, color="#334155",
             bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#CBD5E1"))
    axA.set_title(
        f"A. Peptide Sequence & Proteolytic Cleavage Diagram — {pred_result['sequence']} "
        f"(Predicted {pred_result['primary_environment']} t½ = {pred_result['display_value']}, "
        f"95% CI: {pred_result['display_95_ci']})",
        loc="left", fontsize=10.2, fontweight="bold", color="#0F172A", pad=4
    )

    # ------------------------------------------------------------------
    # Panel B (bottom-left): SHAP Local Feature Explainability
    # ------------------------------------------------------------------
    axB = fig.add_subplot(gs[1, 0])
    items = shap_result.get("top_contributions", [])[:10]
    labels = [f"{it['label']} ({it['feature_value']:.2g})" for it in items]
    phis = [it["shap_log10_s"] for it in items]
    b_cols = ["#1D4ED8" if v >= 0 else "#DC2626" for v in phis]
    ypos = np.arange(len(items))
    axB.barh(ypos, phis, color=b_cols, alpha=0.86, edgecolor="white", height=0.64)
    axB.axvline(0.0, color="#0F172A", lw=1.0)
    axB.set_yticks(ypos)
    axB.set_yticklabels(labels, fontsize=7.8)
    axB.invert_yaxis()
    max_abs = max([abs(v) for v in phis] + [0.15])
    axB.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    for idx, v in enumerate(phis):
        ha = "left" if v >= 0 else "right"
        dx = max_abs * 0.04 if v >= 0 else -max_abs * 0.04
        axB.text(v + dx, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=7.5, fontweight="bold",
                 color="#1E3A8A" if v >= 0 else "#991B1B")
    axB.set_xlabel("SHAP Contribution to Predicted log₁₀(t½ / s)  [Blue = Stabilizing | Red = Destabilizing]")
    axB.set_title(
        f"B. SHAP Local Explainability (Base = {shap_result['base_value_log10_s']:.2f} → "
        f"Pred = {shap_result['predicted_log10_s']:.2f} log₁₀ s)",
        loc="left", fontsize=9.8, fontweight="bold", color="#0F172A", pad=6
    )
    axB.grid(True, axis="x", color="#E2E8F0", lw=0.6)

    # ------------------------------------------------------------------
    # Panel C (bottom-right): Explicit OECD Applicability Domain Gauge
    # ------------------------------------------------------------------
    axC = fig.add_subplot(gs[1, 1])
    ratios = [
        ("Williams Leverage\n(h / h*)", float(lev["leverage_ratio"]), 1.0),
        ("Mahalanobis Dist.\n(D / D₉₅)", float(mah["distance_ratio_to_95"]), 1.0),
        ("k-NN Latent Dist.\n(d / d₉₅)", round(ad["knn_neighborhood"]["mean_distance_k5"] / max(1e-6, ad["knn_neighborhood"]["training_95pct"]), 2), 1.0),
    ]
    y_ad = np.arange(len(ratios))
    r_vals = [r[1] for r in ratios]
    r_cols = ["#16A34A" if v <= 1.0 else ("#D97706" if v <= 1.25 else "#DC2626") for v in r_vals]
    axC.barh(y_ad, r_vals, color=r_cols, alpha=0.86, edgecolor="#0F172A", lw=0.8, height=0.52)
    axC.axvline(1.0, color="#DC2626", lw=1.6, ls="--", label="OECD Threshold (Ratio = 1.0)")
    axC.set_yticks(y_ad)
    axC.set_yticklabels([r[0] for r in ratios], fontsize=8.0)
    axC.invert_yaxis()
    axC.set_xlim(0, max(1.6, max(r_vals) * 1.35))
    for i, v in enumerate(r_vals):
        status_txt = "INSIDE" if v <= 1.0 else f"+{(v-1.0)*100:.0f}% ABOVE"
        axC.text(v + 0.04, i, f"{v:.2f} ({status_txt})", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")

    is_in = bool(ad["is_inside_domain"])
    banner_col = "#DCFCE7" if is_in else "#FEE2E2"
    banner_ec = "#16A34A" if is_in else "#DC2626"
    verdict_txt = (
        f"Status: {'INSIDE DOMAIN' if is_in else 'OUTSIDE DOMAIN'} ({ad['decision']})\n"
        f"Leverage: {lev['h_query']:.4f} / {lev['h_critical_warning']:.4f} (ratio {lev['leverage_ratio']:.2f})  |  "
        f"Mahalanobis: {mah['distance']:.2f} / {mah['threshold_95pct']:.2f} (D₉₉={mah['threshold_99pct']:.2f})\n"
        f"Physicochemical Bounding-Box Violations: {bbox['n_violations']} / {bbox['n_properties_checked']}"
    )
    axC.text(0.5, -0.32, verdict_txt, transform=axC.transAxes, ha="center", va="top",
             fontsize=7.3, color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.32", fc=banner_col, ec=banner_ec, lw=1.1))
    axC.set_xlabel("Normalized Distance to Training Space (≤ 1.0 = Core Domain)")
    axC.set_title("C. OECD Principle 3 Domain of Applicability", loc="left", fontsize=9.8, fontweight="bold", color="#0F172A", pad=6)
    axC.legend(loc="lower right", fontsize=7.4)
    axC.grid(True, axis="x", color="#E2E8F0", lw=0.6)

    fig.suptitle("Cleaver v3.0 — Proteolytic Cleavage Diagram, SHAP Feature Attribution & Applicability Domain",
                 fontsize=12.5, fontweight="bold", color="#0F172A", y=0.965)

    b64_out = None
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if return_base64:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
        buf.seek(0)
        b64_out = base64.b64encode(buf.read()).decode("ascii")
    plt.close(fig)
    return b64_out
