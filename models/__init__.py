"""
cleaver.models
==============
Ensemble regression models, PEPlife dataset parsing, and gold-standard
validation (Leave-One-Out, Nested CV, Y-Randomization) with conformal uncertainty estimation.
"""

from .peplife_dataset import (
    load_peplife_dataset,
    cluster_sequences_cdhit,
    clean_peptide_sequence,
    calculate_sequence_identity,
    PHYSIOLOGICAL_ENVIRONMENTS
)
from .multitask_regressor import (
    CleaverEnsembleRegressor,
    MultiTaskCleaverModel,
    run_leave_one_out_cv,
    run_nested_cv,
    run_y_randomization,
    validate_model_gold_standard,
    run_gold_standard_cv
)
from .applicability_domain import ApplicabilityDomainModel

__all__ = [
    "load_peplife_dataset",
    "cluster_sequences_cdhit",
    "clean_peptide_sequence",
    "calculate_sequence_identity",
    "PHYSIOLOGICAL_ENVIRONMENTS",
    "CleaverEnsembleRegressor",
    "MultiTaskCleaverModel",
    "run_leave_one_out_cv",
    "run_nested_cv",
    "run_y_randomization",
    "validate_model_gold_standard",
    "run_gold_standard_cv",
    "ApplicabilityDomainModel",
]
