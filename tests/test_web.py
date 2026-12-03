"""
Tests for Cleaver Flask web interface and REST API endpoints.
"""

import unittest
import json
import io
from cleaver.web import app, parse_sequence_input


class TestCleaverWeb(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_sequence_parser_single(self):
        peps = parse_sequence_input(text="GIGAVLKVLTTGLPALISWIKRKRQQ")
        self.assertEqual(len(peps), 1)
        self.assertEqual(peps[0][1], "GIGAVLKVLTTGLPALISWIKRKRQQ")

    def test_sequence_parser_multiline(self):
        text = "GIGAVLKVLTTGLPALISWIKRKRQQ\nAPRLRFYSL\nYGGFLRRL"
        peps = parse_sequence_input(text=text)
        self.assertEqual(len(peps), 3)
        self.assertEqual(peps[1][1], "APRLRFYSL")

    def test_sequence_parser_fasta(self):
        fasta = ">Melittin\nGIGAVLKVLTTGLPALISWIKRKRQQ\n>PEP_B\nAPRLRFYSL"
        peps = parse_sequence_input(text=fasta)
        self.assertEqual(len(peps), 2)
        self.assertEqual(peps[0][0], "Melittin")
        self.assertEqual(peps[0][1], "GIGAVLKVLTTGLPALISWIKRKRQQ")
        self.assertEqual(peps[1][0], "PEP_B")

    def test_index_route(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"CLEAVER", res.data)
        self.assertIn(b"Peptide Half-Life", res.data)

    def test_sample_endpoints(self):
        for stype in ["single", "multiple", "fasta"]:
            res = self.client.get(f"/api/sample/{stype}")
            self.assertEqual(res.status_code, 200)
            data = json.loads(res.data)
            self.assertIn("text", data)
            self.assertGreater(len(data["text"]), 0)

    def test_predict_endpoint_json(self):
        payload = {"text": "GIGAVLKVLTTGLPALISWIKRKRQQ"}
        res = self.client.post("/api/predict", json=payload)
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)

        self.assertEqual(data["status"], "success")
        self.assertEqual(data["count"], 1)
        pep = data["peptides"][0]
        self.assertEqual(pep["sequence"], "GIGAVLKVLTTGLPALISWIKRKRQQ")
        self.assertIn("plasma", pep)
        self.assertIn("ad_status", pep)
        self.assertTrue(pep["is_inside_domain"])

    def test_predict_endpoint_file_upload(self):
        fasta_bytes = b">TestPeptide\nAPRLRFYSL\n"
        data = {
            "file": (io.BytesIO(fasta_bytes), "test.fasta")
        }
        res = self.client.post("/api/predict", data=data, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200)
        resp_json = json.loads(res.data)
        self.assertEqual(resp_json["count"], 1)
        self.assertEqual(resp_json["peptides"][0]["sequence"], "APRLRFYSL")

    def test_export_csv_endpoint(self):
        sample_peptides = [{
            "id": "MEL_01", "sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ", "length": 26, "mw": 2845.7, "charge": 5.0,
            "plasma": "102.1 min", "plasma_ci": "6.0 - 1745.2 min", "mam_plasma": "91.0 min",
            "serum": "81.1 min", "mam_serum": "72.3 min", "blood": "86.9 min", "saliva": "45.6 min",
            "sgf": "8.2 min", "sif": "28.8 min", "ad_status": "INSIDE_DOMAIN_HIGH_CONFIDENCE",
            "ad_confidence": "High", "leverage_ratio": 0.17, "mahalanobis_ratio": 0.46,
            "bbox_violations": 0, "primary_driver": "Trypsin"
        }]
        res = self.client.post("/api/export/csv", json={"peptides": sample_peptides})
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"GIGAVLKVLTTGLPALISWIKRKRQQ", res.data)
        self.assertEqual(res.mimetype, "text/csv")

    def test_export_xlsx_endpoint(self):
        sample_peptides = [{
            "id": "MEL_01", "sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ", "length": 26, "mw": 2845.7, "charge": 5.0,
            "plasma": "102.1 min", "plasma_ci": "6.0 - 1745.2 min", "mam_plasma": "91.0 min",
            "serum": "81.1 min", "mam_serum": "72.3 min", "blood": "86.9 min", "saliva": "45.6 min",
            "sgf": "8.2 min", "sif": "28.8 min", "ad_status": "INSIDE_DOMAIN_HIGH_CONFIDENCE",
            "ad_confidence": "High", "leverage_ratio": 0.17, "mahalanobis_ratio": 0.46,
            "bbox_violations": 0, "primary_driver": "Trypsin"
        }]
        res = self.client.post("/api/export/xlsx", json={"peptides": sample_peptides})
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"PK", res.data[:4])  # ZIP / Excel signature


if __name__ == "__main__":
    unittest.main()
