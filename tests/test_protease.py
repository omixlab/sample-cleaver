"""
Tests for MEROPS protease susceptibility profiles and PWM scoring.
"""

import unittest
from cleaver.descriptors.protease import (
    extract_protease_susceptibility_profiles,
    MEROPS_PWM_MODELS
)


class TestProteaseDescriptors(unittest.TestCase):

    def test_pwm_models_exist(self):
        expected_proteases = ["Trypsin", "Pepsin", "DPP-IV", "Carboxypeptidase_A", "Neprilysin"]
        for p in expected_proteases:
            self.assertIn(p, MEROPS_PWM_MODELS)

    def test_trypsin_scoring_on_basic_peptides(self):
        # Sequence with Lys and Arg should score high for trypsin
        seq = "GIGAVLKVLTTGLPALISWIKRKRQQ"
        feats, prob_matrix = extract_protease_susceptibility_profiles(seq)

        self.assertIn("trypsin_max_score", feats)
        self.assertGreater(feats["trypsin_max_score"], 0.4)
        self.assertGreaterEqual(feats["trypsin_n_sites"], 1.0)
        self.assertEqual(len(prob_matrix["Trypsin"]), 25)

    def test_dpp4_scoring(self):
        # Sequence starting with Ala-Pro has canonical penultimate Pro for DPP-IV
        seq = "APRLRFYSL"
        feats, prob_matrix = extract_protease_susceptibility_profiles(seq)

        self.assertGreater(feats["dpp-iv_terminal_prob"], 0.4)
        self.assertGreater(feats["dpp-iv_max_score"], 0.4)

    def test_probabilities_bounded(self):
        seq = "ACDEFGHIKLMNPQRSTVWY"
        feats, prob_matrix = extract_protease_susceptibility_profiles(seq)

        for prot, probs in prob_matrix.items():
            for p_val in probs:
                self.assertGreaterEqual(p_val, 0.0)
                self.assertLessEqual(p_val, 1.0)


if __name__ == "__main__":
    unittest.main()
