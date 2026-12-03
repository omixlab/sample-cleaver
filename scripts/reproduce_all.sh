#!/usr/bin/env bash
# ==============================================================================
# Cleaver v3.0 Master Reproduction Script
# Runs leak-free SVR-RBF core training, OECD validation (external hold-out,
# nested 5x5 GroupKFold, 40% ID check, 100x90% bootstrapped Y-randomization),
# 15-model 100x90% external bootstrap benchmark with CLD, Melittin demo report,
# and full pytest verification.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

echo "=== [1/3] Training Cleaver v3.0 (SVR-RBF Core), OECD Validation & 15-Model Benchmark ==="
OMP_NUM_THREADS=4 cleaver train --with-eval --with-benchmark --yrand 100

echo "=== [2/3] Generating Example Melittin Prediction & Visual Cleavage/SHAP/AD Diagram ==="
cleaver predict \
    --sequence "GIGAVLKVLTTGLPALISWIKRKRQQ" \
    --pdb "${ROOT_DIR}/data/structures/melittin.pdb" \
    --chain "A" \
    --environment "Human Plasma" \
    --outdir "${ROOT_DIR}/data/melittin_demo" \
    --plot

echo "=== [3/3] Running Full Unit & Integration Test Suite ==="
pytest "${ROOT_DIR}/tests" -v

echo "=== Cleaver v3.0 Reproduction Complete ==="
