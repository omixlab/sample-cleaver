"""
cleaver.deployment
==================
Stage 4 (Deployment & Inference): Immutable versioned model bundle loader and
high-throughput prediction service (Half-Life + Environments + ExPASy PeptideCutter
+ MEROPS PWMs + Derived Fragment Stability + Peptide ADMET + OECD AD).
"""

from .predictor import CleaverPredictor, DEFAULT_MODEL_PATH

__all__ = ["CleaverPredictor", "DEFAULT_MODEL_PATH"]
