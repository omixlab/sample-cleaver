"""
cleaver.deployment.predictor
============================
Production inference engine loading a versioned Cleaver v3.0 model bundle.
Separates inference strictly from training and validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..descriptors.admet import compute_peptide_admet_profile
from ..descriptors.peptidecutter import run_peptidecutter
from ..descriptors.protease import predict_protease_cleavages_and_fragments
from ..evaluation.explain import compute_peptide_shap, render_peptide_explanation_figure
from ..preprocessing.dataset import (
    DATA_DIR,
    PHYSIOLOGICAL_ENVIRONMENTS,
    featurize_single_peptide,
    parse_sequence_modifications,
)
from ..training.trainer import load_model_bundle

DEFAULT_MODEL_PATH = DATA_DIR / "cleaver_model.joblib"


def format_half_life(t_sec: float, t_low: float, t_up: float) -> Tuple[str, str]:
    if t_sec < 180.0:
        return f"{t_sec:.1f} s", f"{t_low:.1f} – {t_up:.1f} s"
    if t_sec < 7200.0:
        return f"{t_sec / 60.0:.1f} min", f"{t_low / 60.0:.1f} – {t_up / 60.0:.1f} min"
    return f"{t_sec / 3600.0:.2f} h", f"{t_low / 3600.0:.2f} – {t_up / 3600.0:.2f} h"


def classify_stability(t_sec: float) -> str:
    if t_sec < 60.0:
        return "Ultra-Rapid Cleavage (< 1 min)"
    if t_sec < 1800.0:
        return "Rapid Cleavage (1 – 30 min)"
    if t_sec < 14400.0:
        return "Moderate Stability (0.5 – 4 hours)"
    if t_sec < 86400.0:
        return "High Stability (4 – 24 hours)"
    return "Very High Stability (> 24 hours)"


class CleaverPredictor:
    """Stateless, thread-safe deployment predictor backed by an immutable model bundle."""

    def __init__(self, bundle: Dict[str, Any]):
        self.bundle = bundle
        self.schema_version: str = bundle.get("schema_version", "2.0.0")
        self.regressor = bundle["regressor"]
        self.ad_model = bundle["ad_model"]
        self.feature_names: List[str] = list(bundle["feature_names"])
        self.metadata: Dict[str, Any] = bundle.get("metadata", {})
        self.validation_report: Dict[str, Any] = bundle.get("validation_report", {})
        self.benchmark_report: Dict[str, Any] = bundle.get("benchmark_report", {})

    @classmethod
    def from_file(cls, model_path: Optional[Path] = None) -> "CleaverPredictor":
        path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        return cls(load_model_bundle(path))

    def _predict_single_env(self, features: Dict[str, float], alpha: float = 0.05) -> Dict[str, Any]:
        x_vec = np.array([[float(features.get(fn, 0.0)) for fn in self.feature_names]], dtype=float)
        pred_arr, lo_arr, hi_arr = self.regressor.predict_with_intervals(x_vec, alpha=alpha)
        p_log, l_log, u_log = float(pred_arr[0]), float(lo_arr[0]), float(hi_arr[0])
        t_sec, t_lo, t_hi = 10.0 ** p_log, 10.0 ** l_log, 10.0 ** u_log
        disp, ci_disp = format_half_life(t_sec, t_lo, t_hi)
        return {
            "pred_log10_s": round(p_log, 3),
            "lower_log10_s": round(l_log, 3),
            "upper_log10_s": round(u_log, 3),
            "t_half_seconds": round(t_sec, 4) if t_sec < 1.0 else round(t_sec, 2),
            "t_half_minutes": round(t_sec / 60.0, 4) if (t_sec / 60.0) < 1.0 else round(t_sec / 60.0, 2),
            "t_half_hours": round(t_sec / 3600.0, 4) if (t_sec / 3600.0) < 1.0 else round(t_sec / 3600.0, 2),
            "display_value": disp,
            "display_95_ci": ci_disp,
            "stability_class": classify_stability(t_sec),
        }

    def predict(
        self,
        seq: str,
        pdb_path: Optional[Path] = None,
        chain_id: Optional[str] = "A",
        environments: Optional[List[str]] = None,
        primary_environment: str = "Human Plasma",
        include_modifications: bool = True,
        include_fragment_predictions: bool = True,
        include_shap: bool = True,
        plot_path: Optional[Path] = None,
        return_plot_base64: bool = False,
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """Run full Cleaver v3.0 deployment inference (PK half-life + PeptideCutter + MEROPS + ADMET + OECD AD)."""
        clean_seq, parsed_mods = parse_sequence_modifications(seq)
        target_envs = environments if environments is not None else list(PHYSIOLOGICAL_ENVIRONMENTS)

        # 1. Predict across all genuine PEPlife-trained physiological environments
        env_predictions: Dict[str, Dict[str, Any]] = {}
        primary_feats: Optional[Dict[str, float]] = None
        prob_matrix: Dict[str, List[float]] = {}

        for env in target_envs:
            feats, pm = featurize_single_peptide(
                seq, environment=env, pdb_path=pdb_path, chain_id=chain_id
            )
            env_predictions[env] = self._predict_single_env(feats, alpha=alpha)
            if env == primary_environment or primary_feats is None:
                primary_feats = feats
                prob_matrix = pm

        assert primary_feats is not None
        primary_pred = env_predictions.get(primary_environment, next(iter(env_predictions.values())))

        # 2. OECD Principle 3 Domain of Applicability
        ad_report = self.ad_model.evaluate_peptide(primary_feats, peptide_sequence=clean_seq)

        # 3. ExPASy PeptideCutter (all 38 enzymes/reagents)
        pc_report = run_peptidecutter(clean_seq, include_non_cutting=False)

        # 4. MEROPS continuous cleavage sites & derived peptide fragments
        cleavage_info = predict_protease_cleavages_and_fragments(clean_seq, prob_matrix)
        major_derived = cleavage_info.get("major_derived_peptides", [])
        if include_fragment_predictions:
            for frag in major_derived:
                fseq = frag["fragment_sequence"]
                if 3 <= len(fseq) <= 60:
                    ff, _ = featurize_single_peptide(fseq, environment=primary_environment)
                    fp = self._predict_single_env(ff, alpha=alpha)
                    frag["predicted_half_life"] = fp["display_value"]
                    frag["predicted_95_ci"] = fp["display_95_ci"]
                    frag["t_half_minutes"] = fp["t_half_minutes"]
                    frag["stability_class"] = fp["stability_class"]
                else:
                    frag["predicted_half_life"] = "N/A (< 3 AA)"
                    frag["predicted_95_ci"] = "N/A"
                    frag["t_half_minutes"] = None
                    frag["stability_class"] = "Amino Acid / Dipeptide"

        # 5. Peptide ADMET profile
        admet_report = compute_peptide_admet_profile(
            clean_seq,
            half_life_summary={"environments": env_predictions},
            peptidecutter_summary=pc_report,
        )

        # 6. Degradation drivers
        drivers = self._identify_degradation_drivers(primary_feats, pc_report)

        # 7. Rational stabilization design
        mod_results = (
            self._evaluate_modifications(clean_seq, primary_environment=primary_environment, pdb_path=pdb_path, alpha=alpha)
            if include_modifications else []
        )

        # 8. Explicit human-readable OECD Applicability Domain verdict & distance summary
        lev = ad_report["leverage"]
        mah = ad_report["mahalanobis"]
        bbox = ad_report["bounding_box"]
        in_dom = bool(ad_report["is_inside_domain"])
        if in_dom:
            ad_message = (
                f"INSIDE applicability domain ({ad_report['decision']}): "
                f"Williams leverage h/h* = {lev['leverage_ratio']:.2f} (<=1.0), "
                f"Mahalanobis D/D95 = {mah['distance_ratio_to_95']:.2f}, "
                f"{bbox['n_violations']} physicochemical range violations."
            )
        else:
            excess_h = max(0.0, lev["leverage_ratio"] - 1.0) * 100.0
            excess_m = max(0.0, mah["distance_ratio_to_95"] - 1.0) * 100.0
            ad_message = (
                f"OUTSIDE applicability domain ({ad_report['decision']}): "
                f"Williams leverage h/h* = {lev['leverage_ratio']:.2f} (+{excess_h:.0f}% over cutoff), "
                f"Mahalanobis D/D95 = {mah['distance_ratio_to_95']:.2f} (+{excess_m:.0f}% over D95), "
                f"{bbox['n_violations']} bounding-box violations — treat prediction as extrapolation."
            )
        ad_report["explicit_user_message"] = ad_message

        # 9. SHAP local explainability (correlating peptide features with predicted half-life)
        shap_report = (
            compute_peptide_shap(self.regressor, self.feature_names, primary_feats, top_k=12, nsamples=100)
            if include_shap else {}
        )

        out_payload = {
            "schema_version": self.schema_version,
            "selected_core_strategy": getattr(self.regressor, "selected_strategy_", "CleaverCore"),
            "sequence": seq,
            "clean_sequence": clean_seq,
            "length": len(clean_seq),
            "parsed_modifications": parsed_mods,
            "primary_environment": primary_environment,
            "display_value": primary_pred["display_value"],
            "display_95_ci": primary_pred["display_95_ci"],
            "t_half_seconds": primary_pred["t_half_seconds"],
            "t_half_minutes": primary_pred["t_half_minutes"],
            "t_half_hours": primary_pred["t_half_hours"],
            "stability_class": primary_pred["stability_class"],
            "environments": env_predictions,
            "predictions": env_predictions,
            "features": {
                "molecular_weight": round(primary_feats.get("molecular_weight", 0.0), 2),
                "net_charge_pH74": round(primary_feats.get("net_charge_pH74", 0.0), 2),
                "isoelectric_point": round(primary_feats.get("isoelectric_point", 0.0), 2),
                "gravy": round(primary_feats.get("gravy", 0.0), 4),
                "hydrophobic_moment": round(primary_feats.get("hydrophobic_moment", 0.0), 4),
                "boman_index": round(primary_feats.get("boman_index", 0.0), 3),
                "bp_instability_index": round(primary_feats.get("bp_instability_index", 0.0), 2),
            },
            "admet": admet_report,
            "peptidecutter": pc_report,
            "applicability_domain": ad_report,
            "shap_explainability": shap_report,
            "probability_matrix": prob_matrix,
            "cleavage_sites": cleavage_info.get("cleavage_sites", []),
            "derived_peptides": major_derived,
            "derived_peptides_by_enzyme": cleavage_info.get("derived_peptides_by_enzyme", {}),
            "degradation_drivers": drivers,
            "rational_modifications": mod_results,
            "validation_summary": self.validation_report.get("external_holdout", {}),
        }

        if plot_path is not None or return_plot_base64:
            b64 = render_peptide_explanation_figure(
                out_payload, shap_report, save_path=plot_path, return_base64=return_plot_base64
            )
            if b64 is not None:
                out_payload["explanation_diagram_base64"] = b64
            if plot_path is not None:
                out_payload["explanation_diagram_path"] = str(plot_path)

        return out_payload

    @staticmethod
    def _identify_degradation_drivers(features: Dict[str, float], pc_report: Dict[str, Any]) -> List[Dict[str, Any]]:
        drivers = []
        if features.get("dpp-iv_max_score", 0.0) >= 0.40:
            drivers.append({
                "factor": "N-Terminal Dipeptide Susceptibility (DPP-IV)",
                "impact": "High",
                "compartments": "Blood / Plasma",
                "detail": "Penultimate Ala/Pro creates a canonical P1 substrate for dipeptidyl peptidase IV.",
            })
        if features.get("carboxypeptidase_a_max_score", 0.0) >= 0.40:
            drivers.append({
                "factor": "C-Terminal Exopeptidase Trimming (Carboxypeptidase A)",
                "impact": "High",
                "compartments": "Small Intestine / Tissues",
                "detail": "Uncapped C-terminal hydrophobic/aromatic residue susceptible to pancreatic exopeptidases.",
            })
        n_tryp = int(features.get("pc_trypsin_sites", 0.0))
        if n_tryp >= 2:
            drivers.append({
                "factor": "Multi-Site Trypsin / Serine Protease Cleavage (PeptideCutter + MEROPS)",
                "impact": "Critical",
                "compartments": "Small Intestine (SIF) & Circulation",
                "detail": f"{n_tryp} canonical ExPASy Trypsin scissile bonds (Lys/Arg not blocked by Pro).",
            })
        n_pep = int(features.get("pc_pepsin_ph13_sites", 0.0))
        if n_pep >= 2:
            drivers.append({
                "factor": "Hydrophobic Core Cleavage (Pepsin / Gastric Proteolysis)",
                "impact": "Critical",
                "compartments": "Stomach (Gastric Fluid)",
                "detail": f"{n_pep} ExPASy Pepsin (pH 1.3) cleavage junctions flanking Phe/Leu motifs.",
            })
        if pc_report.get("total_physiological_sites", 0) >= 15:
            drivers.append({
                "factor": "High Multi-Protease Cleavage Density",
                "impact": "High",
                "compartments": "Systemic & Gastrointestinal",
                "detail": f"{pc_report['total_physiological_sites']} total physiological PeptideCutter sites across {pc_report['n_cutting_enzymes']} cutting agents.",
            })
        if features.get("struct_mean_rsa", 0.0) >= 0.60:
            drivers.append({
                "factor": "High Solvent Accessible Surface Area (SASA)",
                "impact": "Moderate",
                "compartments": "All Compartments",
                "detail": "Solvent-exposed backbone permits unrestricted protease active-site cleft access.",
            })
        return drivers

    def _evaluate_modifications(
        self,
        clean_seq: str,
        primary_environment: str = "Human Plasma",
        pdb_path: Optional[Path] = None,
        alpha: float = 0.05,
    ) -> List[Dict[str, Any]]:
        base_feats, _ = featurize_single_peptide(clean_seq, environment=primary_environment, pdb_path=pdb_path)
        base_pred = self._predict_single_env(base_feats, alpha=alpha)
        base_t = max(1e-5, base_pred["t_half_seconds"])

        mods = [
            ("N-Terminal Acetylation (Ac-Nterm)", f"Ac-{clean_seq}", "Blocks aminopeptidases and DPP-IV N-terminal dipeptide cleavage"),
            ("C-Terminal Amidation (Cterm-NH2)", f"{clean_seq}-NH2", "Protects against carboxypeptidase A/B C-terminal trimming"),
            ("Dual Terminal Capping (Ac- ... -NH2)", f"Ac-{clean_seq}-NH2", "Eliminates free terminal charges and dual exopeptidase recognition"),
            ("Head-to-Tail Backbone Cyclization", f"cyclo-{clean_seq}", "Eliminates termini and constrains conformational access to endopeptidases"),
            ("D-Amino Acid / Stereochemical Inversion", clean_seq.lower(), "Inverts L-chiral backbone stereocenters to resist L-specific proteases"),
        ]

        out = []
        for label, mod_seq, mech in mods:
            mf, _ = featurize_single_peptide(mod_seq, environment=primary_environment, pdb_path=pdb_path)
            mp = self._predict_single_env(mf, alpha=alpha)
            fold_inc = round(mp["t_half_seconds"] / base_t, 2)
            out.append({
                "modification": label,
                "modified_sequence": mod_seq,
                "environment": primary_environment,
                "predicted_half_life": mp["display_value"],
                "predicted_95_ci": mp["display_95_ci"],
                "t_half_minutes": mp["t_half_minutes"],
                "fold_increase": f"{fold_inc:.2f}×",
                "fold_increase_numeric": fold_inc,
                "stability_class": mp["stability_class"],
                "mechanism": mech,
            })
        return out
