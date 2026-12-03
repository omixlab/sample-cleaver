"""
Cleaver v3.0
============
Modular machine learning and enzymatic cleavage platform for predicting
peptide half-life, ADMET properties, ExPASy PeptideCutter & MEROPS cleavage
sites, derived peptide fragments, and OECD Principle 3 Domain of Applicability.
"""

__version__ = "3.0.0"

from .pipeline import CleaverPipeline
from .deployment.predictor import CleaverPredictor
from .descriptors.peptidecutter import run_peptidecutter, digest_with_enzyme
from .descriptors.admet import compute_peptide_admet_profile
from .preprocessing.dataset import prepare_peplife_dataset, PHYSIOLOGICAL_ENVIRONMENTS

__all__ = [
    "__version__",
    "CleaverPipeline",
    "CleaverPredictor",
    "run_peptidecutter",
    "digest_with_enzyme",
    "compute_peptide_admet_profile",
    "prepare_peplife_dataset",
    "PHYSIOLOGICAL_ENVIRONMENTS",
]
