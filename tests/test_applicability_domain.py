"""
Tests for OECD Principle 3 Applicability Domain evaluation.
"""

import unittest
import numpy as np
import pandas as pd
from cleaver.models.applicability_domain import ApplicabilityDomainModel, KEY_BOUNDING_BOX_PROPERTIES


class TestApplicabilityDomain(unittest.TestCase):

    def setUp(self):
        # Create a synthetic dataset of 100 samples with 15 features
        np.random.seed(42)
        n_samples = 100
        cols = KEY_BOUNDING_BOX_PROPERTIES + [f"feat_{i}" for i in range(5)]
        data = np.random.normal(loc=10.0, scale=2.0, size=(n_samples, len(cols)))
        self.df = pd.DataFrame(data, columns=cols)
        self.df["length"] = np.random.randint(5, 40, size=n_samples).astype(float)
        self.df["molecular_weight"] = self.df["length"] * 110.0

        self.ad = ApplicabilityDomainModel(n_components=5, random_state=42)
        self.ad.fit(self.df)

    def test_fit_attributes(self):
        self.assertTrue(self.ad.is_fitted)
        self.assertEqual(self.ad.n_samples, 100)
        self.assertGreater(self.ad.h_star, 0.0)
        self.assertGreater(self.ad.d95, 0.0)
        self.assertGreater(self.ad.d99, self.ad.d95)

    def test_in_domain_evaluation(self):
        # Mean vector should be strictly inside domain
        mean_sample = self.df.mean().to_dict()
        res = self.ad.evaluate_peptide(mean_sample, peptide_sequence="TESTPEP")

        self.assertTrue(res["is_inside_domain"])
        self.assertIn("INSIDE_DOMAIN", res["decision"])
        self.assertTrue(res["leverage"]["is_inside"])
        self.assertTrue(res["mahalanobis"]["is_inside_95"])
        self.assertTrue(res["bounding_box"]["is_inside"])

    def test_out_of_domain_extreme_outlier(self):
        # Query with extreme out-of-range values
        outlier = {k: 99999.0 for k in self.df.columns}
        res = self.ad.evaluate_peptide(outlier, peptide_sequence="OUTLIER")

        self.assertFalse(res["is_inside_domain"])
        self.assertFalse(res["leverage"]["is_inside"])
        self.assertFalse(res["bounding_box"]["is_inside"])
        self.assertGreater(res["bounding_box"]["n_violations"], 0)


if __name__ == "__main__":
    unittest.main()
