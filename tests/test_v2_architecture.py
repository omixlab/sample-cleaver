"""
Comprehensive unit & integration tests for Cleaver v2.0 architecture:
  - ExPASy PeptideCutter exact enzymatic/chemical rules & fragment masses
  - Leak-free homology splitting (zero cluster & sequence overlap)
  - Peptide ADMET descriptor engine
  - Immutable deployment predictor
  - CLI subcommands (`cut`, `predict`)
  - Flask Web REST API endpoints (`/api/health`, `/api/model-info`, `/api/peptidecutter`, `/api/predict`, exports)
"""

import json
import unittest
from pathlib import Path

from cleaver.descriptors.peptidecutter import (
    PEPTIDECUTTER_RULES,
    digest_with_enzyme,
    extract_peptidecutter_descriptors,
    run_peptidecutter,
)
from cleaver.descriptors.admet import compute_peptide_admet_profile
from cleaver.preprocessing.dataset import prepare_peplife_dataset
from cleaver.preprocessing.splitting import create_homology_splits, verify_no_homology_leakage
from cleaver.deployment.predictor import CleaverPredictor, DEFAULT_MODEL_PATH
from cleaver.cli import main as cli_main
from cleaver.web import app as flask_app


class TestPeptideCutter(unittest.TestCase):
    def test_bradykinin_trypsin_pro_blocking(self):
        # RPPGFSPFR: R1-P2 is Pro-blocked, R9 is C-terminal -> 0 Trypsin cuts!
        res = digest_with_enzyme("RPPGFSPFR", "Trypsin")
        self.assertEqual(res["n_cleavages"], 0)
        self.assertEqual(len(res["fragments"]), 1)
        self.assertEqual(res["fragments"][0]["sequence"], "RPPGFSPFR")

    def test_drosocin_trypsin_keil_rules(self):
        # GKPRPYSPRPTSHPRPIRV: K2-P3, R4-P5, R9-P10, R15-P16 blocked; only R18|V19 cuts
        res = digest_with_enzyme("GKPRPYSPRPTSHPRPIRV", "Trypsin")
        self.assertEqual(res["cleavage_positions"], [18])

    def test_melittin_full_peptidecutter(self):
        rep = run_peptidecutter("GIGAVLKVLTTGLPALISWIKRKRQQ")
        self.assertEqual(rep["n_enzymes_evaluated"], len(PEPTIDECUTTER_RULES))
        self.assertGreaterEqual(rep["n_cutting_enzymes"], 10)
        self.assertGreater(rep["total_physiological_sites"], 20)

    def test_peptidecutter_ml_descriptors(self):
        feats = extract_peptidecutter_descriptors("GIGAVLKVLTTGLPALISWIKRKRQQ")
        self.assertIn("pc_trypsin_sites", feats)
        self.assertEqual(feats["pc_trypsin_sites"], 5.0)
        self.assertGreater(feats["pc_physiological_site_density"], 0.0)


class TestLeakFreeSplitting(unittest.TestCase):
    def test_zero_homology_leakage(self):
        df, X_df, _ = prepare_peplife_dataset(use_cache=True)
        splits = create_homology_splits(df, test_size=0.20, group_col="cluster", random_state=42)
        verify_no_homology_leakage(df, splits)
        summary = splits.summary(df)
        self.assertEqual(summary["cluster_overlap"], 0)
        self.assertEqual(summary["sequence_overlap"], 0)
        self.assertEqual(len(df), len(X_df))


class TestADMETAndDeployment(unittest.TestCase):
    def test_admet_profile(self):
        prof = compute_peptide_admet_profile("GIGAVLKVLTTGLPALISWIKRKRQQ")
        self.assertGreater(prof["absorption"]["molecular_weight_da"], 2800.0)
        self.assertGreater(prof["distribution"]["net_charge_pH74"], 4.0)
        self.assertIn("hemolytic_risk_index", prof["toxicity_and_safety"])

    def test_deployment_predictor_melittin(self):
        self.assertTrue(DEFAULT_MODEL_PATH.exists(), "Pre-trained model bundle must exist")
        pred = CleaverPredictor.from_file(DEFAULT_MODEL_PATH)
        out = pred.predict("GIGAVLKVLTTGLPALISWIKRKRQQ")
        self.assertIn("Human Plasma", out["environments"])
        self.assertIn("Simulated Intestinal Fluid (SIF)", out["environments"])
        self.assertIn("peptidecutter", out)
        self.assertIn("admet", out)
        self.assertIn("applicability_domain", out)
        self.assertGreater(len(out["rational_modifications"]), 0)

    def test_cli_cut_subcommand(self):
        rc = cli_main(["cut", "--sequence", "GIGAVLKVLTTGLPALISWIKRKRQQ", "--enzymes", "Trypsin,Chymotrypsin_high"])
        self.assertEqual(rc, 0)


class TestWebAPIv2(unittest.TestCase):
    def setUp(self):
        self.client = flask_app.test_client()

    def test_health_and_model_info(self):
        r1 = self.client.get("/api/health")
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.get_json()["model_ready"])

        r2 = self.client.get("/api/model-info")
        self.assertEqual(r2.status_code, 200)
        info = r2.get_json()
        self.assertEqual(info["schema_version"], "3.0.0")
        self.assertIn("external_holdout", info["validation_report"])

    def test_peptidecutter_endpoint(self):
        r = self.client.post("/api/peptidecutter", json={"sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ"})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["status"], "success")
        self.assertGreater(data["peptidecutter"]["n_cutting_enzymes"], 5)

    def test_predict_and_exports(self):
        r = self.client.post("/api/predict", json={"text": "GIGAVLKVLTTGLPALISWIKRKRQQ"})
        self.assertEqual(r.status_code, 200)
        payload = r.get_json()
        self.assertEqual(payload["count"], 1)
        pep = payload["peptides"][0]
        self.assertIn("admet", pep)
        self.assertIn("peptidecutter", pep)

        for ep in ("/api/export/csv", "/api/export/xlsx", "/api/export/json"):
            rexp = self.client.post(ep, json={"peptides": payload["peptides"]})
            self.assertEqual(rexp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
