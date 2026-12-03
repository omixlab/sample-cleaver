#!/usr/bin/env python3
"""
cleaver/scripts/04_predict_peptide.py
======================================
Inference, stability classification, and rational optimization script for Cleaver:
1. Predicts overall half-life with 95% Conformal Prediction intervals.
2. Evaluates OECD Principle 3 Applicability Domain.
3. Identifies scissile bonds and enzymatic degradation mechanisms.
4. Evaluates in silico rational stabilization strategies.
Default target: Melittin (Apis mellifera insect antimicrobial peptide).
"""

import sys
import argparse
from pathlib import Path
import json

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in [str(REPO_ROOT), str(REPO_ROOT.parent)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from cleaver.pipeline import CleaverPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Cleaver: Machine learning framework for predicting peptide half-life and degradation."
    )
    parser.add_argument("--sequence", "-s", type=str, default="GIGAVLKVLTTGLPALISWIKRKRQQ",
                        help="Peptide sequence (default: Melittin, Apis mellifera insect AMP)")
    parser.add_argument("--pdb", "-p", type=str, default=str(REPO_ROOT / "data" / "structures" / "melittin.pdb"),
                        help="Path to 3D PDB structure file (default: 2MLT)")
    parser.add_argument("--chain", "-c", type=str, default="A", help="Chain ID in PDB (default: A)")
    parser.add_argument("--out", "-o", type=str, default=str(REPO_ROOT / "data" / "melittin_prediction_report.json"),
                        help="Output JSON path")
    args = parser.parse_args()

    data_dir = REPO_ROOT / "data"
    pdb_p = Path(args.pdb) if args.pdb and Path(args.pdb).exists() else None

    print("=" * 70)
    print("Cleaver Pharmacokinetic & Degradation Prediction Engine")
    print(f"Target Peptide   : {args.sequence} (Length: {len(args.sequence)} AA)")
    print(f"PDB Structure    : {pdb_p if pdb_p else 'Analytical Fallback (No PDB)'}")
    print("=" * 70)

    model_path = data_dir / "cleaver_model.joblib"
    if model_path.exists():
        pipe = CleaverPipeline.load(model_path)
    else:
        pipe = CleaverPipeline(random_state=42)
        pipe.train_on_peplife(use_cache=True, run_validation=False)

    results = pipe.predict(args.sequence, pdb_path=pdb_p, chain_id=args.chain)

    print("\nPredicted Overall Pharmacokinetic Stability:")
    print("-" * 70)
    print(f"• Estimated Half-Life : {results['display_value']}")
    print(f"• Conformal 95% CI    : {results['display_95_ci']}")
    print(f"• Stability Class     : {results['stability_class']}")
    print(f"• Exact Half-Life     : {results['t_half_minutes']:.2f} min ({results['t_half_hours']:.2f} hours)")

    print("\nEstimated Reference Media Compartments:")
    print("-" * 70)
    for env, p in results.get("environments", {}).items():
        print(f"• {env:<35}: {p['display_value']:<10} (95% CI: {p['display_95_ci']})")

    ad = results.get("applicability_domain", {})
    print("\nDomain of Applicability (OECD Principle 3):")
    print("-" * 70)
    print(f"• Decision            : {ad.get('decision', 'N/A')}")
    print(f"• Confidence          : {ad.get('confidence_level', 'N/A')}")
    print(f"• Williams Leverage   : {ad.get('leverage', {}).get('h_query', 'N/A')} (Threshold h*: {ad.get('leverage', {}).get('h_critical_warning', 'N/A')}) -> Inside: {ad.get('leverage', {}).get('is_inside', 'N/A')}")
    print(f"• Mahalanobis Dist    : {ad.get('mahalanobis', {}).get('distance', 'N/A')} (95th Cutoff: {ad.get('mahalanobis', {}).get('threshold_95pct', 'N/A')}) -> Inside: {ad.get('mahalanobis', {}).get('is_inside_95', 'N/A')}")
    print(f"• Bounding Box        : {ad.get('bounding_box', {}).get('n_violations', 0)} violations -> Inside: {ad.get('bounding_box', {}).get('is_inside', 'N/A')}")

    print("\nPredicted Enzymatic Cleavage Sites (MEROPS Specificity):")
    print("-" * 70)
    for c in results.get("cleavage_sites", [])[:8]:
        print(f"• {c['enzyme']:<18}: {c['scissile_bond']:<14} [Bond {c['position']:>2}] (Prob: {c['probability']*100:.1f}%, {c['confidence']}) -> {c['compartment']}")

    print("\nPredicted Derived Peptides (Proteolytic Breakdown Products & Stability):")
    print("-" * 70)
    for f in results.get("derived_peptides", [])[:8]:
        print(f"• [{f['generating_enzyme']:<12}] {f['fragment_sequence']:<18} ({f['range']:>5}, {f['length']} AA): t_1/2 = {f.get('predicted_half_life', 'N/A'):<10} [{f.get('stability_class', '')}]")

    print("\nIdentified Biological Degradation Drivers:")
    print("-" * 70)
    for d in results.get("degradation_drivers", []):
        print(f"• [{d['impact']}] {d['factor']} ({d['compartments']}): {d['detail']}")

    print("\nIn Silico Rational Modification Optimization:")
    print("-" * 70)
    for m in results.get("rational_modifications", []):
        print(f"• {m['modification']:<45}: {m['predicted_half_life']} ({m['fold_increase']}) -> {m['mechanism']}")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nFull serialized results saved -> {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
