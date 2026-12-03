"""
Tests for 3D structural, SASA, and compactness descriptor extraction.
"""

import unittest
from pathlib import Path
from cleaver.descriptors.structure import extract_structural_descriptors

MELITTIN_PDB = Path(__file__).resolve().parent.parent / "data" / "structures" / "melittin.pdb"


class TestStructureDescriptors(unittest.TestCase):

    def test_pdb_structure_descriptors(self):
        if not MELITTIN_PDB.exists():
            self.skipTest(f"PDB file not found at {MELITTIN_PDB}")

        feats = extract_structural_descriptors("GIGAVLKVLTTGLPALISWIKRKRQQ", pdb_path=MELITTIN_PDB, chain_id="A")

        self.assertEqual(feats["has_experimental_structure"], 1.0)
        self.assertGreater(feats["total_sasa"], 500.0)
        self.assertLess(feats["total_sasa"], 3000.0)
        self.assertGreater(feats["mean_rsa"], 0.1)
        self.assertLess(feats["mean_rsa"], 0.8)
        self.assertGreater(feats["radius_of_gyration"], 5.0)
        self.assertLess(feats["radius_of_gyration"], 15.0)
        self.assertGreater(feats["compactness"], 0.3)
        self.assertLess(feats["compactness"], 1.2)
        self.assertEqual(len(feats["per_residue_sasa"]), 26)

    def test_analytical_fallback(self):
        feats = extract_structural_descriptors("GIGAVLKVLTTGLPALISWIKRKRQQ", pdb_path=None)

        self.assertEqual(feats["has_experimental_structure"], 0.0)
        self.assertGreater(feats["total_sasa"], 500.0)
        self.assertGreater(feats["radius_of_gyration"], 3.0)
        self.assertGreater(feats["compactness"], 0.2)
        self.assertEqual(len(feats["per_residue_sasa"]), 26)


if __name__ == "__main__":
    unittest.main()
