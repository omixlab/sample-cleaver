"""
cleaver.models.applicability_domain
====================================
OECD Principle 3 compliant Domain of Applicability (AD) evaluation framework
for peptide degradation and pharmacokinetic machine learning models.

Implements multiple orthogonal domain assessment methodologies:
1. Williams Plot Leverage (Hat Matrix in orthogonal latent PCA space)
2. Mahalanobis Distance in Latent Feature Space
3. Physicochemical Property Bounding Box (Range & Percentile Limits)
4. k-Nearest Neighbors (k-NN) Feature Space Distance & Reference Peptides
"""

from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import joblib


KEY_BOUNDING_BOX_PROPERTIES = [
    "length",
    "molecular_weight",
    "net_charge_pH74",
    "isoelectric_point",
    "gravy",
    "aromaticity",
    "hydrophobic_moment",
    "instability_index",
    "aliphatic_index",
    "boman_index",
]


class ApplicabilityDomainModel:
    """
    Evaluates whether a target peptide lies within the chemical, structural,
    and property space reliably spanned by the training dataset according to
    OECD QSAR / Machine Learning validation principles.
    """

    def __init__(self, n_components: int = 10, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.knn = NearestNeighbors(n_neighbors=5, metric="euclidean")

        self.feature_names: List[str] = []
        self.n_samples: int = 0
        self.h_star: float = 0.0
        self.cov_inv: Optional[np.ndarray] = None
        self.d_train: Optional[np.ndarray] = None
        self.d95: float = 0.0
        self.d99: float = 0.0
        self.knn_d_train: Optional[np.ndarray] = None
        self.knn_pct95: float = 0.0
        self.knn_pct99: float = 0.0
        self.bounding_box: Dict[str, Dict[str, float]] = {}
        self.training_peptides: Optional[pd.DataFrame] = None
        self.is_fitted: bool = False

    def fit(self, X_df: pd.DataFrame, df_samples: Optional[pd.DataFrame] = None) -> "ApplicabilityDomainModel":
        """
        Fits the domain model on training feature matrix (excluding categorical one-hot env columns)
        and computes reference distributions for leverage, Mahalanobis distance, bounding box, and k-NN.
        """
        # Focus structural applicability domain on peptide-inherent physicochemical and protease features
        self.feature_names = [c for c in X_df.columns if not c.startswith("env_")]
        X_pep = X_df[self.feature_names].values
        self.n_samples = len(X_pep)

        # 1. Standardize and project to principal components
        X_scaled = self.scaler.fit_transform(X_pep)
        Z = self.pca.fit_transform(X_scaled)

        # 2. Williams Leverage Hat Matrix cutoff: h* = 3 * (p + 1) / n
        p = self.n_components
        self.h_star = float(3.0 * (p + 1) / self.n_samples)
        self.cov_inv = np.linalg.pinv(np.dot(Z.T, Z))

        # 3. Mahalanobis distance in orthogonal latent space
        mu = np.mean(Z, axis=0)
        diff = Z - mu
        sigma = np.cov(Z, rowvar=False)
        sigma_inv = np.linalg.pinv(sigma)
        self.sigma_inv = sigma_inv
        self.mu = mu

        self.d_train = np.sqrt(np.sum(np.dot(diff, sigma_inv) * diff, axis=1))
        self.d95 = float(np.percentile(self.d_train, 95.0))
        self.d99 = float(np.percentile(self.d_train, 99.0))

        # 4. Physicochemical Bounding Box
        self.bounding_box = {}
        for prop in KEY_BOUNDING_BOX_PROPERTIES:
            if prop in X_df.columns:
                vals = X_df[prop].dropna().values
                self.bounding_box[prop] = {
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "pct_01": float(np.percentile(vals, 1.0)),
                    "pct_99": float(np.percentile(vals, 99.0)),
                }

        # 5. k-NN Density in Latent Space
        self.knn.fit(Z)
        knn_dist, _ = self.knn.kneighbors(Z)
        # Exclude distance to self (index 0)
        self.knn_d_train = np.mean(knn_dist[:, 1:], axis=1)
        self.knn_pct95 = float(np.percentile(self.knn_d_train, 95.0))
        self.knn_pct99 = float(np.percentile(self.knn_d_train, 99.0))

        if df_samples is not None:
            cols = [c for c in ["clean_seq", "environment", "hl_sec"] if c in df_samples.columns]
            self.training_peptides = df_samples[cols].copy().reset_index(drop=True)

        self.is_fitted = True
        return self

    def evaluate_peptide(
        self,
        peptide_features: Dict[str, float],
        peptide_sequence: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluates a query peptide across all four applicability domain pillars.
        Returns a structured evaluation report including numerical metrics, threshold comparisons,
        nearest neighbors, and an OECD-compliant domain decision.
        """
        if not self.is_fitted:
            raise RuntimeError("ApplicabilityDomainModel must be fitted before evaluating peptides.")

        # Construct query vector in peptide feature space
        x_vec = np.array([[peptide_features.get(c, 0.0) for c in self.feature_names]])
        x_scaled = self.scaler.transform(x_vec)
        z_q = self.pca.transform(x_scaled)

        # 1. Williams Leverage
        h_q = float(np.sum(np.dot(z_q, self.cov_inv) * z_q, axis=1)[0])
        inside_leverage = bool(h_q <= self.h_star)
        leverage_ratio = round(h_q / max(1e-6, self.h_star), 3)

        # 2. Mahalanobis Distance in Latent Space
        diff_q = z_q - self.mu
        d_q = float(np.sqrt(np.sum(np.dot(diff_q, self.sigma_inv) * diff_q, axis=1)[0]))
        inside_mahalanobis_95 = bool(d_q <= self.d95)
        inside_mahalanobis_99 = bool(d_q <= self.d99)

        # 3. Physicochemical Bounding Box
        bbox_results = {}
        bbox_violations = []
        for prop, bounds in self.bounding_box.items():
            val = float(peptide_features.get(prop, 0.0))
            is_in = bool(bounds["min"] <= val <= bounds["max"])
            is_core = bool(bounds["pct_01"] <= val <= bounds["pct_99"])
            bbox_results[prop] = {
                "query_value": round(val, 2),
                "training_min": round(bounds["min"], 2),
                "training_max": round(bounds["max"], 2),
                "training_p01": round(bounds["pct_01"], 2),
                "training_p99": round(bounds["pct_99"], 2),
                "within_full_range": is_in,
                "within_core_percentile": is_core
            }
            if not is_in:
                bbox_violations.append(f"{prop} ({val:.2f} outside [{bounds['min']:.2f}, {bounds['max']:.2f}])")

        inside_bounding_box = len(bbox_violations) == 0

        # 4. k-NN Latent Space Neighbors
        d_knn_q, idx_knn_q = self.knn.kneighbors(z_q)
        mean_knn_dist = float(np.mean(d_knn_q))
        knn_percentile = float(np.mean(self.knn_d_train < mean_knn_dist) * 100.0)

        nearest_neighbors = []
        if self.training_peptides is not None:
            for idx in idx_knn_q[0]:
                row = self.training_peptides.iloc[idx]
                nearest_neighbors.append({
                    "sequence": row["clean_seq"],
                    "length": len(row["clean_seq"]),
                    "environment": row.get("environment", "Overall Physiological"),
                    "half_life_seconds": float(row["hl_sec"]),
                })

        # Final Synthetic Decision
        # Core: inside leverage, inside 95% Mahalanobis, 0 bounding box violations
        # Acceptable: inside leverage, inside 99% Mahalanobis, 0 bounding box violations
        if inside_leverage and inside_mahalanobis_95 and inside_bounding_box:
            decision = "INSIDE_DOMAIN_HIGH_CONFIDENCE"
            confidence = "High (Core Training Domain)"
            is_inside = True
        elif inside_leverage and inside_mahalanobis_99 and inside_bounding_box:
            decision = "INSIDE_DOMAIN_MODERATE_CONFIDENCE"
            confidence = "Moderate (Acceptable Borderline Domain)"
            is_inside = True
        elif inside_leverage and inside_bounding_box:
            decision = "BORDERLINE_EXTRAPOLATION"
            confidence = "Low / Cautionary (Structural Outlier in Latent Space)"
            is_inside = False
        else:
            decision = "OUT_OF_DOMAIN"
            confidence = "Unreliable Extrapolation"
            is_inside = False

        variance_explained = float(np.sum(self.pca.explained_variance_ratio_))

        return {
            "peptide_sequence": peptide_sequence or "N/A",
            "is_inside_domain": is_inside,
            "decision": decision,
            "confidence_level": confidence,
            "leverage": {
                "h_query": round(h_q, 4),
                "h_critical_warning": round(self.h_star, 4),
                "leverage_ratio": leverage_ratio,
                "is_inside": inside_leverage,
                "criterion": "h <= h* = 3*(p+1)/N"
            },
            "mahalanobis": {
                "distance": round(d_q, 2),
                "threshold_95pct": round(self.d95, 2),
                "threshold_99pct": round(self.d99, 2),
                "is_inside_95": inside_mahalanobis_95,
                "is_inside_99": inside_mahalanobis_99,
                "distance_ratio_to_95": round(d_q / max(1e-6, self.d95), 2),
            },
            "latent_space": {
                "n_components": self.n_components,
                "explained_variance_ratio": round(variance_explained, 4),
                "explained_variance_percentage": f"{variance_explained * 100.0:.1f}%"
            },
            "bounding_box": {
                "n_properties_checked": len(self.bounding_box),
                "n_violations": len(bbox_violations),
                "violations": bbox_violations,
                "is_inside": inside_bounding_box,
                "property_details": bbox_results
            },
            "knn_neighborhood": {
                "mean_distance_k5": round(mean_knn_dist, 2),
                "training_95pct": round(self.knn_pct95, 2),
                "training_99pct": round(self.knn_pct99, 2),
                "percentile_in_training": round(knn_percentile, 1),
                "nearest_peptides": nearest_neighbors
            },
            "oecd_compliance": {
                "principle_1_defined_endpoint": "Yes (log10 metabolic half-life in seconds across defined physiological media)",
                "principle_2_unambiguous_algorithm": "Yes (Leak-free Sklearn Pipeline Ensemble + MEROPS PWMs + ExPASy PeptideCutter + Analytical/3D SASA)",
                "principle_3_defined_domain_of_applicability": "Yes (Williams Leverage, Mahalanobis PCA, Physicochemical Box, k-NN)",
                "principle_4_appropriate_goodness_of_fit_and_robustness": "Yes (Homology-Grouped 5x5 Nested CV, Locked External Hold-Out, Y-Randomization, Out-of-Sample Conformal CI)",
                "principle_5_mechanistic_interpretation": "Yes (ExPASy PeptideCutter + MEROPS scissile bonds, steric accessibility, terminal capping)"
            }
        }

    def save(self, filepath: Union[str, Path]):
        """Serializes domain model to file."""
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath: Union[str, Path]) -> "ApplicabilityDomainModel":
        """Loads domain model from file."""
        return joblib.load(filepath)
