"""
cleaver.web
===========
Production Flask Web Interface and REST API for Cleaver v3.0:
  - GET  /                    : Interactive Web UI (Half-Life, ADMET, PeptideCutter, MEROPS, OECD AD)
  - GET  /api/health          : Service health & model schema status
  - GET  /api/model-info      : Validation metrics, benchmark table & model metadata
  - GET  /api/sample/<type>   : Canonical insect/bioactive AMP test suites
  - POST /api/predict         : Full half-life + ADMET + PeptideCutter + MEROPS + OECD AD prediction
  - POST /api/peptidecutter   : Standalone ExPASy PeptideCutter 38-agent digestion endpoint
  - POST /api/export/csv      : Download CSV summary table
  - POST /api/export/xlsx     : Download multi-sheet Excel workbook (Half-Life, ADMET, PeptideCutter, OECD AD)
  - POST /api/export/json     : Download full JSON report
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file

from .deployment.predictor import CleaverPredictor, DEFAULT_MODEL_PATH
from .descriptors.peptidecutter import run_peptidecutter

app = Flask(__name__, template_folder="templates")

_PREDICTOR: Optional[CleaverPredictor] = None


def get_predictor() -> CleaverPredictor:
    """Lazy-load immutable versioned model bundle once per server worker."""
    global _PREDICTOR
    if _PREDICTOR is None:
        if not DEFAULT_MODEL_PATH.exists():
            # Fallback train only if bundle is absent on fresh checkout
            from .pipeline import CleaverPipeline
            pipe = CleaverPipeline(random_state=42)
            pipe.train_on_peplife(use_cache=True, run_validation=False)
            pipe.save(DEFAULT_MODEL_PATH)
        _PREDICTOR = CleaverPredictor.from_file(DEFAULT_MODEL_PATH)
    return _PREDICTOR


# Backwards-compatible alias for tests/scripts
get_pipeline = get_predictor


def parse_sequence_input(
    text: str = "",
    file_bytes: Optional[bytes] = None,
    filename: str = "",
) -> List[Tuple[str, str]]:
    """Parse single sequence, multi-line text, FASTA, or CSV/TSV uploads."""
    raw_content = file_bytes.decode("utf-8", errors="replace") if file_bytes else (text or "")
    lines = [line.strip() for line in raw_content.strip().splitlines() if line.strip()]
    if not lines:
        return []

    is_fasta = any(line.startswith(">") for line in lines)
    peptides: List[Tuple[str, str]] = []

    if is_fasta:
        cur_id, cur_seq = "Sequence_1", []
        for line in lines:
            if line.startswith(">"):
                if cur_seq:
                    seq_str = "".join(cur_seq).replace(" ", "")
                    if sum(c.upper() in "ACDEFGHIKLMNPQRSTVWY" for c in seq_str) >= 3:
                        peptides.append((cur_id, seq_str))
                    cur_seq = []
                cur_id = line[1:].strip() or f"Sequence_{len(peptides) + 1}"
            else:
                cur_seq.append(line.replace(" ", "").strip())
        if cur_seq:
            seq_str = "".join(cur_seq).replace(" ", "")
            if sum(c.upper() in "ACDEFGHIKLMNPQRSTVWY" for c in seq_str) >= 3:
                peptides.append((cur_id, seq_str))
        return peptides

    first_line = lines[0].lower()
    if ("," in lines[0] or "\t" in lines[0]) and any(k in first_line for k in ["seq", "peptide", "id", "name"]):
        delim = "\t" if "\t" in lines[0] else ","
        try:
            df = pd.read_csv(io.StringIO(raw_content), sep=delim)
            col_seq = next((c for c in df.columns if "seq" in c.lower() or "pep" in c.lower()), None)
            col_id = next((c for c in df.columns if "id" in c.lower() or "name" in c.lower()), None)
            if col_seq:
                for idx, row in df.iterrows():
                    raw_s = str(row[col_seq]).strip()
                    pid = str(row[col_id]) if col_id else f"PEP_{idx + 1:03d}"
                    if sum(c.upper() in "ACDEFGHIKLMNPQRSTVWY" for c in raw_s) >= 3:
                        peptides.append((pid, raw_s))
                return peptides
        except Exception:
            pass

    for i, line in enumerate(lines):
        if "\t" in line or "," in line:
            parts = line.replace("\t", ",").split(",")
            if len(parts) >= 2:
                pid, raw_s = parts[0].strip(), parts[1].strip()
                if sum(c.upper() in "ACDEFGHIKLMNPQRSTVWY" for c in raw_s) >= 3:
                    peptides.append((pid, raw_s))
                    continue
        if sum(c.upper() in "ACDEFGHIKLMNPQRSTVWY" for c in line) >= 3:
            peptides.append((f"Peptide_{i + 1}", line))

    return peptides


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def api_health():
    pred = get_predictor()
    return jsonify({
        "status": "ok",
        "version": pred.schema_version,
        "n_features": len(pred.feature_names),
        "model_ready": True,
    })


@app.route("/api/model-info")
def api_model_info():
    pred = get_predictor()
    return jsonify({
        "schema_version": pred.schema_version,
        "metadata": pred.metadata,
        "validation_report": pred.validation_report,
        "benchmark_report": pred.benchmark_report,
    })


@app.route("/api/sample/<sample_type>")
def get_sample(sample_type: str):
    if sample_type == "single":
        return jsonify({
            "type": "single",
            "text": "GIGAVLKVLTTGLPALISWIKRKRQQ",
            "description": "Melittin (Apis mellifera honeybee venom AMP, 26 AA)",
        })
    if sample_type == "multiple":
        return jsonify({
            "type": "multiple",
            "text": (
                "GIGAVLKVLTTGLPALISWIKRKRQQ\n"
                "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK\n"
                "INLKALAALAKKIL\n"
                "RWKIFKKIEKVGQNIRDGIVKAGPAVAVVGQAATI\n"
                "GKPRPYSPRPTSHPRPIRV"
            ),
            "description": "Five Canonical Insect Antimicrobial Peptides (Melittin, Cecropin A, Mastoparan, Papiliocin, Drosocin)",
        })
    if sample_type == "fasta":
        return jsonify({
            "type": "fasta",
            "text": (
                ">Melittin_Apis_mellifera\nGIGAVLKVLTTGLPALISWIKRKRQQ\n"
                ">CecropinA_Hyalophora_cecropia\nKWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK\n"
                ">Mastoparan_Vespa_xanthoptera\nINLKALAALAKKIL\n"
                ">Insulin_B_chain\nFVNQHLCGSHLVEALYLVCGERGFFYTPKT\n"
                ">Glucagon\nHSQGTFTSDYSKYLDSRRAQDFVQWLMNT\n"
            ),
            "description": "FASTA Suite of Canonical Bioactive & Therapeutic Peptides",
        })
    return jsonify({"error": "Unknown sample type"}), 400


@app.route("/api/peptidecutter", methods=["POST"])
def api_peptidecutter():
    data = request.get_json() or {}
    seq = data.get("sequence", "").strip()
    enzymes = data.get("enzymes")
    if not seq or sum(c.upper() in "ACDEFGHIKLMNPQRSTVWY" for c in seq) < 2:
        return jsonify({"status": "error", "message": "Provide a valid peptide sequence (>= 2 AA)."}), 400
    rep = run_peptidecutter(seq, enzymes=enzymes, include_non_cutting=False)
    return jsonify({"status": "success", "peptidecutter": rep})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    text_input = ""
    file_bytes = None
    filename = ""
    if request.is_json:
        data = request.get_json() or {}
        text_input = data.get("text") or data.get("sequence") or data.get("sequences") or ""
    else:
        text_input = request.form.get("text") or request.form.get("sequence") or request.form.get("sequences") or ""
        if "file" in request.files:
            upload = request.files["file"]
            if upload.filename:
                file_bytes = upload.read()
                filename = upload.filename

    peptides = parse_sequence_input(text=text_input, file_bytes=file_bytes, filename=filename)
    if not peptides:
        return jsonify({
            "status": "error",
            "message": "No valid peptide sequences found (minimum 3 standard amino acids).",
        }), 400

    peptides = peptides[:200]
    predictor = get_predictor()
    results = []

    for pid, seq in peptides:
        pred_data = predictor.predict(
            seq, pdb_path=None,
            include_shap=(len(peptides) <= 10),
            return_plot_base64=(len(peptides) <= 10),
        )
        envs = pred_data.get("environments", {})
        ad = pred_data.get("applicability_domain", {})
        lev = ad.get("leverage", {})
        mah = ad.get("mahalanobis", {})
        bbox = ad.get("bounding_box", {})
        drivers = pred_data.get("degradation_drivers", [])
        feats = pred_data.get("features", {})
        admet = pred_data.get("admet", {})
        pc = pred_data.get("peptidecutter", {})

        results.append({
            "id": pid,
            "sequence": pred_data["clean_sequence"],
            "raw_input": seq,
            "length": pred_data["length"],
            "mw": feats.get("molecular_weight", 0.0),
            "charge": feats.get("net_charge_pH74", 0.0),
            "pi": feats.get("isoelectric_point", 0.0),
            "gravy": feats.get("gravy", 0.0),
            "boman": feats.get("boman_index", 0.0),
            "instability": feats.get("bp_instability_index", 0.0),
            "overall_t12": pred_data.get("display_value", "N/A"),
            "overall_ci": pred_data.get("display_95_ci", "N/A"),
            "stability_class": pred_data.get("stability_class", "N/A"),
            "plasma": envs.get("Human Plasma", {}).get("display_value", "N/A"),
            "plasma_ci": envs.get("Human Plasma", {}).get("display_95_ci", "N/A"),
            "mam_plasma": envs.get("Mammalian Plasma", {}).get("display_value", "N/A"),
            "serum": envs.get("Human Serum", {}).get("display_value", "N/A"),
            "mam_serum": envs.get("Mammalian Serum", {}).get("display_value", "N/A"),
            "blood": envs.get("Whole Blood", {}).get("display_value", "N/A"),
            "sif": envs.get("Simulated Intestinal Fluid (SIF)", {}).get("display_value", "N/A"),
            "ad_status": ad.get("decision", "UNKNOWN"),
            "ad_confidence": ad.get("confidence_level", "Unknown"),
            "ad_user_message": ad.get("explicit_user_message", ""),
            "is_inside_domain": ad.get("is_inside_domain", False),
            "leverage_ratio": lev.get("leverage_ratio", 0.0),
            "mahalanobis_ratio": mah.get("distance_ratio_to_95", 0.0),
            "bbox_violations": bbox.get("n_violations", 0),
            "primary_driver": drivers[0]["factor"] if drivers else "None identified",
            "degradation_drivers": drivers,
            "rational_modifications": pred_data.get("rational_modifications", []),
            "cleavage_sites": pred_data.get("cleavage_sites", []),
            "derived_peptides": pred_data.get("derived_peptides", []),
            "derived_peptides_by_enzyme": pred_data.get("derived_peptides_by_enzyme", {}),
            "peptidecutter": pc,
            "pc_n_cutting": pc.get("n_cutting_enzymes", 0),
            "pc_phys_sites": pc.get("total_physiological_sites", 0),
            "admet": admet,
            "shap_explainability": pred_data.get("shap_explainability", {}),
            "explanation_diagram_base64": pred_data.get("explanation_diagram_base64", ""),
            "tpsa": admet.get("absorption", {}).get("tpsa_angstrom2", 0.0),
            "hemo_risk_idx": admet.get("toxicity_and_safety", {}).get("hemolytic_risk_index", 0.0),
            "hemo_risk_class": admet.get("toxicity_and_safety", {}).get("hemolytic_risk_class", "N/A"),
            "oral_class": admet.get("absorption", {}).get("oral_bioavailability_assessment", "N/A"),
            "renal_class": admet.get("excretion", {}).get("renal_clearance_assessment", "N/A"),
        })

    return jsonify({
        "status": "success",
        "schema_version": predictor.schema_version,
        "count": len(results),
        "peptides": results,
    })


@app.route("/api/export/csv", methods=["POST"])
def export_csv():
    data = request.get_json() or {}
    peptides = data.get("peptides", [])
    if not peptides:
        return jsonify({"error": "No peptide data to export"}), 400
    rows = [
        {
            "Peptide_ID": p.get("id"),
            "Sequence": p.get("sequence"),
            "Length_AA": p.get("length"),
            "MW_Da": p.get("mw"),
            "Net_Charge_pH74": p.get("charge"),
            "pI": p.get("pi"),
            "GRAVY": p.get("gravy"),
            "TPSA_A2": p.get("tpsa"),
            "Boman_kcal_mol": p.get("boman"),
            "Instability_Index": p.get("instability"),
            "Human_Plasma_t12": p.get("plasma"),
            "Human_Plasma_95_CI": p.get("plasma_ci"),
            "Human_Serum_t12": p.get("serum"),
            "Whole_Blood_t12": p.get("blood"),
            "Intestinal_SIF_t12": p.get("sif"),
            "Stability_Class": p.get("stability_class"),
            "PeptideCutter_Cutting_Enzymes": p.get("pc_n_cutting"),
            "PeptideCutter_Physiological_Sites": p.get("pc_phys_sites"),
            "Hemolytic_Risk_Index": p.get("hemo_risk_idx"),
            "OECD_AD_Status": p.get("ad_status"),
            "Primary_Degradation_Driver": p.get("primary_driver"),
        }
        for p in peptides
    ]
    return Response(
        pd.DataFrame(rows).to_csv(index=False),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=cleaver_v2_predictions.csv"},
    )


@app.route("/api/export/xlsx", methods=["POST"])
def export_xlsx():
    data = request.get_json() or {}
    peptides = data.get("peptides", [])
    if not peptides:
        return jsonify({"error": "No peptide data to export"}), 400

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame([
            {
                "Peptide ID": p.get("id"),
                "Sequence": p.get("sequence"),
                "Length (AA)": p.get("length"),
                "Human Plasma t1/2": p.get("plasma"),
                "Human Plasma 95% CI": p.get("plasma_ci"),
                "Human Serum": p.get("serum"),
                "Mammalian Plasma": p.get("mam_plasma"),
                "Whole Blood": p.get("blood"),
                "Intestinal Fluid (SIF)": p.get("sif"),
                "Stability Class": p.get("stability_class"),
                "OECD Domain": p.get("ad_status"),
            }
            for p in peptides
        ]).to_excel(writer, sheet_name="Half-Life Predictions", index=False)

        pd.DataFrame([
            {
                "Peptide ID": p.get("id"),
                "MW (Da)": p.get("mw"),
                "TPSA (A2)": p.get("tpsa"),
                "Net Charge (pH 7.4)": p.get("charge"),
                "pI": p.get("pi"),
                "GRAVY": p.get("gravy"),
                "Boman Index": p.get("boman"),
                "Biopython Instability": p.get("instability"),
                "Hemolytic Risk Index": p.get("hemo_risk_idx"),
                "Oral Bioavailability": p.get("oral_class"),
                "Renal Clearance": p.get("renal_class"),
            }
            for p in peptides
        ]).to_excel(writer, sheet_name="ADMET Profile", index=False)

        pc_rows = []
        for p in peptides:
            for enz in p.get("peptidecutter", {}).get("cutting_enzymes", []):
                pc_rows.append({
                    "Peptide ID": p.get("id"),
                    "Enzyme / Reagent": enz["enzyme"],
                    "Category": enz["category"],
                    "Compartment": enz["compartment"],
                    "N Cleavages": enz["n_cleavages"],
                    "Positions": ", ".join(str(x) for x in enz["cleavage_positions"]),
                    "Scissile Bonds": "; ".join(enz["scissile_bonds"]),
                })
        pd.DataFrame(pc_rows or [{"Note": "No cleavages detected"}]).to_excel(
            writer, sheet_name="PeptideCutter Digestion", index=False
        )

    output.seek(0)
    return send_file(
        output,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name="cleaver_v2_predictions.xlsx",
    )


@app.route("/api/export/json", methods=["POST"])
def export_json():
    data = request.get_json() or {}
    return Response(
        json.dumps(data, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment; filename=cleaver_v2_predictions.json"},
    )


def main():
    parser = argparse.ArgumentParser(description="Start the Cleaver v3.0 Web Application.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    get_predictor()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
