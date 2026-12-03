"""
Tests for sequence & physicochemical descriptor extraction.
"""

import unittest
from cleaver.descriptors.sequence import extract_physicochemical_descriptors


class TestSequenceDescriptors(unittest.TestCase):

    def test_melittin_descriptors(self):
        seq = "GIGAVLKVLTTGLPALISWIKRKRQQ"
        feats = extract_physicochemical_descriptors(seq)

        self.assertEqual(feats["length"], 26.0)
        self.assertAlmostEqual(feats["molecular_weight"], 2845.74, places=1)
        self.assertAlmostEqual(feats["net_charge_pH74"], 4.99, places=1)
        self.assertGreater(feats["isoelectric_point"], 11.0)
        self.assertGreater(feats["hydrophobic_moment"], 0.2)
        self.assertGreater(feats["gravy"], 0.0)
        self.assertGreater(feats["cationic_fraction"], 0.15)

    def test_composition_sums(self):
        seq = "ACDEFGHIKLMNPQRSTVWY"
        feats = extract_physicochemical_descriptors(seq)
        comp_sum = sum(feats[f"comp_{aa}"] for aa in seq)
        self.assertAlmostEqual(comp_sum, 1.0, places=4)

    def test_cationic_peptide(self):
        seq = "KKKKRRRR"
        feats = extract_physicochemical_descriptors(seq)
        self.assertAlmostEqual(feats["cationic_fraction"], 1.0, places=3)
        self.assertEqual(feats["anionic_fraction"], 0.0)
        self.assertGreater(feats["net_charge_pH74"], 7.0)


if __name__ == "__main__":
    unittest.main()
