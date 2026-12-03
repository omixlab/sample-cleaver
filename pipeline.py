"""
cleaver.pipeline
================
Clean high-level facade orchestrating the four strictly separated stages:
  1. Preprocessing (`cleaver.preprocessing`)
  2. Training      (`cleaver.training`)
  3. Evaluation    (`cleaver.evaluation`)
  4. Deployment    (`cleaver.deployment`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .preprocessing.dataset import prepare_peplife_dataset, featurize_single_peptide
from .preprocessing.splitting import create_homology_splits
from .training.trainer import (
    TrainingArtifacts,
    train_cleaver_model,
    save_model_bundle,
    load_model_bundle,
)
from .evaluation.validator import run_full_validation_suite
from .evaluation.benchmark import run_full_benchmark_suite
from .evaluation.plots import generate_validation_and_benchmark_plots
from .deployment.predictor import CleaverPredictor, DEFAULT_MODEL_PATH


class CleaverPipeline:
    """
    Backwards-compatible orchestrator combining Cleaver v3.0 preprocessing,
    training, validation, benchmarking, and deployment inference.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.artifacts: Optional[TrainingArtifacts] = None
        self.predictor: Optional[CleaverPredictor] = None
        self.validation_results: Optional[Dict[str, Any]] = None
        self.benchmark_results: Optional[Dict[str, Any]] = None
        self.is_trained: bool = False

    def featurize_sequence(
        self,
        seq: str,
        pdb_path: Optional[Path] = None,
        chain_id: Optional[str] = "A",
        environment: str = "Human Plasma",
    ):
        return featurize_single_peptide(seq, environment=environment, pdb_path=pdb_path, chain_id=chain_id)

    def train_on_peplife(
        self,
        use_cache: bool = True,
        run_validation: bool = True,
        run_benchmark: bool = False,
        save_dir: Optional[Path] = None,
        plots_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        df_samples, X_features_df, _ = prepare_peplife_dataset(use_cache=use_cache, save_artifacts_dir=save_dir)
        splits = create_homology_splits(df_samples, test_size=0.20, group_col="cluster", random_state=self.random_state)
        self.artifacts = train_cleaver_model(df_samples, X_features_df, splits=splits, random_state=self.random_state)

        val_report: Dict[str, Any] = {}
        bench_report: Dict[str, Any] = {}
        val_out = None

        if run_validation:
            val_out = run_full_validation_suite(
                df_samples, X_features_df, self.artifacts,
                n_yrand=50, random_state=self.random_state, save_dir=save_dir,
            )
            self.validation_results = val_out["report"]
            val_report = val_out["report"]

        if run_benchmark:
            bench_report = run_full_benchmark_suite(
                df_samples, X_features_df, self.artifacts,
                random_state=self.random_state, save_dir=save_dir,
            )
            self.benchmark_results = bench_report

        if plots_dir is not None and val_out is not None and bench_report:
            generate_validation_and_benchmark_plots(val_out, bench_report, plots_dir)

        bundle = {
            "schema_version": self.artifacts.metadata["schema_version"],
            "regressor": self.artifacts.deploy_regressor,
            "ad_model": self.artifacts.deploy_ad_model,
            "feature_names": self.artifacts.feature_names,
            "env_empirical_medians": self.artifacts.env_empirical_medians,
            "metadata": self.artifacts.metadata,
            "validation_report": val_report,
            "benchmark_report": bench_report,
        }
        self.predictor = CleaverPredictor(bundle)
        self.is_trained = True
        return val_report

    def predict(
        self,
        seq: str,
        pdb_path: Optional[Path] = None,
        chain_id: Optional[str] = "A",
        environments: Optional[List[str]] = None,
        primary_environment: str = "Human Plasma",
    ) -> Dict[str, Any]:
        if not self.is_trained or self.predictor is None:
            if DEFAULT_MODEL_PATH.exists():
                self.predictor = CleaverPredictor.from_file(DEFAULT_MODEL_PATH)
                self.is_trained = True
            else:
                self.train_on_peplife(use_cache=True, run_validation=False)
        assert self.predictor is not None
        return self.predictor.predict(
            seq=seq,
            pdb_path=pdb_path,
            chain_id=chain_id,
            environments=environments,
            primary_environment=primary_environment,
        )

    def evaluate_applicability_domain(
        self,
        seq: str,
        pdb_path: Optional[Path] = None,
        chain_id: Optional[str] = "A",
    ) -> Dict[str, Any]:
        res = self.predict(seq, pdb_path=pdb_path, chain_id=chain_id)
        return res["applicability_domain"]

    def save(self, filepath: Path) -> Path:
        if self.artifacts is None:
            raise RuntimeError("No trained artifacts to save. Run train_on_peplife() first.")
        return save_model_bundle(
            self.artifacts,
            filepath=filepath,
            validation_report=self.validation_results,
            benchmark_report=self.benchmark_results,
        )

    @classmethod
    def load(cls, filepath: Path) -> "CleaverPipeline":
        bundle = load_model_bundle(filepath)
        pipe = cls()
        pipe.predictor = CleaverPredictor(bundle)
        pipe.validation_results = bundle.get("validation_report")
        pipe.benchmark_results = bundle.get("benchmark_report")
        pipe.is_trained = True
        return pipe
