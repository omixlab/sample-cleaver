#!/usr/bin/env python3
"""
cleaver/scripts/03_evaluate_applicability_domain.py
===================================================
Evaluates the OECD Principle 3 Domain of Applicability for the insect antimicrobial
peptide Melittin (Apis mellifera, GIGAVLKVLTTGLPALISWIKRKRQQ):
1. Loads fitted ApplicabilityDomainModel and Cleaver pipeline.
2. Uses experimental coordinates from cleaver/data/structures/melittin.pdb (PDB: 2MLT)
   for rigorous SASA, compactness, and solvent accessibility calculation.
3. Computes:
   - Williams Leverage (h) vs critical cutoff (h*)
   - Mahalanobis Distance in latent PCA space (D) vs 95th/99th percentiles
   - Physicochemical Bounding Box across 10 global molecular descriptors
   - k-NN local neighborhood density (k=5) and retrieves nearest experimental analogues
4. Serializes report to cleaver/data/domain_of_applicability_melittin.json.
"""

import sys
import argparse
from pathlib import Path
import json

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in [str(REPO_ROOT), str(REPO_ROOT.parent)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from cleaver.models.peplife_dataset import load_peplife_dataset
from cleaver.models.applicability_domain import ApplicabilityDomainModel
from cleaver.pipeline import CleaverPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Cleaver: OECD Principle 3 Applicability Domain Evaluation"
    )
    parser.add_argument("--sequence", "-s", type=str, default="GIGAVLKVLTTGLPALISWIKRKRQQ",
                        help="Target peptide sequence (default: Melittin, Apis mellifera AMP)")
    parser.add_argument("--pdb", "-p", type=str, default=str(REPO_ROOT / "data" / "structures" / "melittin.pdb"),
                        help="Path to 3D PDB structure file (default: 2MLT)")
    parser.add_argument("--chain", "-c", type=str, default="A", help="Chain ID in PDB (default: A)")
    parser.add_argument("--out", "-o", type=str, default=str(REPO_ROOT / "data" / "domain_of_applicability_melittin.json"),
                        help="Output JSON path")
    args = parser.parse_args()

    data_dir = REPO_ROOT / "data"
    pdb_path = Path(args.pdb) if args.pdb and Path(args.pdb).exists() else None

    print("=" * 70)
    print("Cleaver: OECD Principle 3 Applicability Domain Evaluation")
    print(f"Target Peptide: {args.sequence} (Length: {len(args.sequence)} AA)")
    print(f"PDB Structure : {pdb_path if pdb_path else 'None (Analytical SASA)'}")
    print("=" * 70)

    # 1. Load trained pipeline or fit if needed
    model_path = data_dir / "cleaver_model.joblib"
    if model_path.exists():
        print(f"Loading pre-fitted Cleaver pipeline from: {model_path}")
        pipeline = CleaverPipeline.load(model_path)
    else:
        print("Pre-fitted model not found, fitting from dataset...")
        pipeline = CleaverPipeline(random_state=42)
        pipeline.train_on_peplife(use_cache=True, run_validation=False)

    # 2. Featurize peptide
    print(f"\nExtracting multi-modal features for {args.sequence}...")
    features, _ = pipeline.featurize_sequence(args.sequence, pdb_path=pdb_path, chain_id=args.chain)

    print(f"  • Total SASA              : {features.get('struct_total_sasa', 'N/A')} Å²")
    print(f"  • Mean RSA                : {features.get('struct_mean_rsa', 'N/A')}")
    print(f"  • Radius of Gyration (Rg) : {features.get('struct_radius_of_gyration', 'N/A')} Å")
    print(f"  • Compactness             : {features.get('struct_compactness', 'N/A')}")
    print(f"  • Alpha-Helix Fraction    : {features.get('struct_helix_fraction', 'N/A')}")

    # 3. Evaluate Domain of Applicability
    print("\nEvaluating domain boundaries...")
    ad_result = pipeline.ad_model.evaluate_peptide(features, peptide_sequence=args.sequence)

    lev = ad_result["leverage"]
    mah = ad_result["mahalanobis"]
    bbox = ad_result["bounding_box"]
    knn = ad_result["knn_neighborhood"]
    lat = ad_result["latent_space"]

    print("\n" + "=" * 70)
    print(f"APPLICABILITY DOMAIN DECISION: {ad_result['decision']}")
    print(f"CONFIDENCE LEVEL: {ad_result['confidence_level']}")
    print("=" * 70)

    print(f"\n1. Williams Plot Leverage (Hat Matrix in {lat['n_components']}D PCA Space):")
    print(f"   • Query Leverage (h)        : {lev['h_query']:.4f}")
    print(f"   • Warning Threshold (h*)    : {lev['h_critical_warning']:.4f} [Criterion: h <= 3*(p+1)/N]")
    print(f"   • Leverage Ratio (h/h*)     : {lev['leverage_ratio']:.3f}")
    print(f"   • Status                    : {'INSIDE DOMAIN (Low structural leverage)' if lev['is_inside'] else 'OUT OF DOMAIN (Extrapolation)'}")

    print(f"\n2. Mahalanobis Distance in Latent Space (Explaining {lat['explained_variance_percentage']} Variance):")
    print(f"   • Query Distance (D)        : {mah['distance']:.2f}")
    print(f"   • 95th Percentile Cutoff    : {mah['threshold_95pct']:.2f}")
    print(f"   • 99th Percentile Cutoff    : {mah['threshold_99pct']:.2f}")
    print(f"   • Ratio to 95th Percentile  : {mah['distance_ratio_to_95']:.2f}")
    print(f"   • Status                    : {'INSIDE CORE DOMAIN (< 95th percentile)' if mah['is_inside_95'] else ('INSIDE EXTENDED DOMAIN (< 99th)' if mah['is_inside_99'] else 'OUTLIER')}")

    print(f"\n3. Physicochemical Property Bounding Box ({bbox['n_properties_checked']} Properties Checked):")
    for prop, details in bbox["property_details"].items():
        status = "✓ OK" if details["within_full_range"] else "✗ OUT"
        print(f"   • {prop:<22}: {details['query_value']:>8.2f}  [Training: {details['training_min']:>8.2f} to {details['training_max']:>8.2f}] -> {status}")
    print(f"   • Bounding Box Status       : {bbox['n_violations']} violations ({'STRICTLY CONFINED INSIDE TRAINING ENVELOPE' if bbox['is_inside'] else 'OUTSIDE BOUNDS'})")

    print(f"\n4. k-Nearest Neighbors (k=5) Local Density in Feature Space:")
    print(f"   • Mean Distance to 5 NNs    : {knn['mean_distance_k5']:.2f} (Training 95th: {knn['training_95pct']:.2f})")
    print(f"   • Percentile in Training    : {knn['percentile_in_training']:.1f}%")
    print(f"   • Nearest Peptides in PEPlife Database:")
    for i, neighbor in enumerate(knn.get("nearest_peptides", [])):
        print(f"     {i+1}. {neighbor['sequence']} (Length {neighbor['length']}) -> t_1/2: {neighbor['half_life_seconds']:.1f} s")

    # 4. Serialize JSON
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(ad_result, f, indent=2, default=str)
    print(f"\nSaved domain evaluation report -> {out_path}")


if __name__ == "__main__":
    main()
