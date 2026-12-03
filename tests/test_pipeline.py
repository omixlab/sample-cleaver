"""
Tests for end-to-end CleaverPipeline prediction on antimicrobial and benchmark peptides.
"""

import unittest
from pathlib import Path
from cleaver.pipeline import CleaverPipeline

MELITTIN_PDB = Path(__file__).resolve().parent.parent / "data" / "structures" / "melittin.pdb"


class TestCleaverPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        model_path = Path(__file__).resolve().parent.parent / "data" / "cleaver_model.joblib"
        if model_path.exists():
            cls.pipeline = CleaverPipeline.load(model_path)
        else:
            cls.pipeline = CleaverPipeline(random_state=42)

    def test_featurize_melittin(self):
        pdb_p = MELITTIN_PDB if MELITTIN_PDB.exists() else None
        features, prob_matrix = self.pipeline.featurize_sequence("GIGAVLKVLTTGLPALISWIKRKRQQ", pdb_path=pdb_p, chain_id="A")

        self.assertIn("length", features)
        self.assertIn("molecular_weight", features)
        self.assertIn("trypsin_max_score", features)
        self.assertIn("Trypsin", prob_matrix)

        if pdb_p:
            self.assertEqual(features.get("struct_has_experimental_structure"), 1.0)
            self.assertIn("struct_total_sasa", features)

    def test_predict_melittin_and_ad(self):
        pdb_p = MELITTIN_PDB if MELITTIN_PDB.exists() else None
        results = self.pipeline.predict("GIGAVLKVLTTGLPALISWIKRKRQQ", pdb_path=pdb_p, chain_id="A")

        # Check top-level keys
        self.assertIn("predictions", results)
        self.assertIn("display_value", results)
        self.assertIn("display_95_ci", results)
        self.assertIn("stability_class", results)
        self.assertIn("applicability_domain", results)
        self.assertIn("degradation_drivers", results)
        self.assertIn("rational_modifications", results)

        # Check prediction structure and conformal intervals
        for env in ["Human Plasma", "Human Serum", "Whole Blood", "Simulated Intestinal Fluid (SIF)"]:
            self.assertIn(env, results["predictions"])
            p_data = results["predictions"][env]
            self.assertGreaterEqual(p_data["t_half_seconds"], 0.0)
            self.assertLessEqual(p_data["lower_log10_s"], p_data["pred_log10_s"])
            self.assertGreaterEqual(p_data["upper_log10_s"], p_data["pred_log10_s"])

        # Check Applicability Domain
        ad = results["applicability_domain"]
        self.assertTrue(ad["is_inside_domain"])
        self.assertTrue(ad["leverage"]["is_inside"])
        self.assertTrue(ad["bounding_box"]["is_inside"])

        # Check rational modifications
        self.assertGreater(len(results["rational_modifications"]), 0)


if __name__ == "__main__":
    unittest.main()
