"""
cleaver.preprocessing
=====================
Isolated data ingestion, curation, sequence-identity clustering, featurization,
and leak-free homology-grouped train/calibration/test splitting.
"""

from .dataset import (
    PHYSIOLOGICAL_ENVIRONMENTS,
    DEFAULT_PEPLIFE_CSV,
    clean_peptide_sequence,
    calculate_sequence_identity,
    cluster_sequences_cdhit,
    map_physiological_environment,
    featurize_single_peptide,
    prepare_peplife_dataset,
    load_peplife_dataset,
)
from .splitting import (
    DatasetSplits,
    create_homology_splits,
    verify_no_homology_leakage,
)

__all__ = [
    "PHYSIOLOGICAL_ENVIRONMENTS",
    "DEFAULT_PEPLIFE_CSV",
    "clean_peptide_sequence",
    "calculate_sequence_identity",
    "cluster_sequences_cdhit",
    "map_physiological_environment",
    "featurize_single_peptide",
    "prepare_peplife_dataset",
    "load_peplife_dataset",
    "DatasetSplits",
    "create_homology_splits",
    "verify_no_homology_leakage",
]
