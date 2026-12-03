"""
cleaver.training
================
Strictly isolated model definitions, leak-free scikit-learn pipelines,
hyperparameter optimization inside GroupKFold, and versioned bundle training.
"""

from .models import (
    CleaverEnsembleRegressor,
    build_candidate_models,
    build_hlp_baseline_pipeline,
    build_plifepred_baseline_pipeline,
)
from .trainer import (
    TrainingArtifacts,
    train_cleaver_model,
    save_model_bundle,
    load_model_bundle,
)

__all__ = [
    "CleaverEnsembleRegressor",
    "build_candidate_models",
    "build_hlp_baseline_pipeline",
    "build_plifepred_baseline_pipeline",
    "TrainingArtifacts",
    "train_cleaver_model",
    "save_model_bundle",
    "load_model_bundle",
]
