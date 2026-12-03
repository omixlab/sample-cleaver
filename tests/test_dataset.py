"""
Tests for PEPlife dataset parsing, cleaning, and CD-HIT sequence clustering.
"""

import unittest
from cleaver.models.peplife_dataset import (
    clean_peptide_sequence,
    calculate_sequence_identity,
    cluster_sequences_cdhit,
    map_physiological_environment
)
import pandas as pd


class TestDatasetUtils(unittest.TestCase):

    def test_clean_sequence(self):
        raw = "  Ac-GIGAVLK VLTTGLP-NH2\n "
        cleaned = clean_peptide_sequence(raw)
        self.assertEqual(cleaned, "ACGIGAVLKVLTTGLPNH")

    def test_sequence_identity_identical(self):
        seq = "GIGAVLKVLTTGLPALISWIKRKRQQ"
        ident = calculate_sequence_identity(seq, seq)
        self.assertEqual(ident, 1.0)

    def test_sequence_identity_dissimilar(self):
        seq1 = "AAAAAAAAAA"
        seq2 = "WWWWWWWWWW"
        ident = calculate_sequence_identity(seq1, seq2)
        self.assertEqual(ident, 0.0)

    def test_cdhit_clustering(self):
        seqs = [
            "GIGAVLKVLTTGLPALISWIKRKRQQ",
            "GIGAVLKVLTTGLPALISWIKRKRQA",  # 25/26 identical -> should share cluster with seed
            "WWWWWWWWWW",
            "WWWWWWWWWK",   # 9/10 identical -> should share cluster with WW... seed
        ]
        cmap = cluster_sequences_cdhit(seqs, threshold=0.80)
        self.assertEqual(len(cmap), 4)
        self.assertEqual(cmap[seqs[0]], cmap[seqs[1]])
        self.assertEqual(cmap[seqs[2]], cmap[seqs[3]])
        self.assertNotEqual(cmap[seqs[0]], cmap[seqs[2]])

    def test_environment_mapping(self):
        row_plasma = pd.Series({"test_sample": "Human Plasma", "protease": "none"})
        self.assertEqual(map_physiological_environment(row_plasma), "Human Plasma")

        row_sif = pd.Series({"test_sample": "intestinal fluid", "protease": "pancreatin"})
        self.assertEqual(map_physiological_environment(row_sif), "Simulated Intestinal Fluid (SIF)")

        row_sgf = pd.Series({"test_sample": "gastric juice", "protease": "pepsin"})
        self.assertEqual(map_physiological_environment(row_sgf), "Simulated Gastric Fluid (SGF)")


if __name__ == "__main__":
    unittest.main()
