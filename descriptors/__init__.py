"""
cleaver.descriptors
===================
Multi-modal peptide descriptor modules:
  - sequence: physicochemical, compositional, and amphipathicity descriptors
  - structure: 3D PDB SASA/RSA and analytical compactness descriptors
  - protease: MEROPS Schechter-Berger continuous PWM cleavage profiles
  - peptidecutter: exact ExPASy PeptideCutter 38-agent enzymatic & chemical cleavage rules
  - admet: peptide ADMET profiling & Biopython ProtParam descriptors
"""

from .sequence import extract_physicochemical_descriptors
from .structure import extract_structural_descriptors
from .protease import (
    extract_protease_susceptibility_profiles,
    predict_protease_cleavages_and_fragments,
    MEROPS_PWM,
)
from .peptidecutter import (
    PEPTIDECUTTER_RULES,
    PHYSIOLOGICAL_PEPTIDECUTTER_ENZYMES,
    digest_with_enzyme,
    run_peptidecutter,
    extract_peptidecutter_descriptors,
)
from .admet import compute_biopython_metrics, compute_peptide_admet_profile

__all__ = [
    "extract_physicochemical_descriptors",
    "extract_structural_descriptors",
    "extract_protease_susceptibility_profiles",
    "predict_protease_cleavages_and_fragments",
    "MEROPS_PWM",
    "PEPTIDECUTTER_RULES",
    "PHYSIOLOGICAL_PEPTIDECUTTER_ENZYMES",
    "digest_with_enzyme",
    "run_peptidecutter",
    "extract_peptidecutter_descriptors",
    "compute_biopython_metrics",
    "compute_peptide_admet_profile",
]
