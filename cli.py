"""
cleaver.cli
===========
Production command-line interface for Cleaver v3.0 with cleanly separated
subcommands mirroring the ML lifecycle:
  - cleaver preprocess : Curate PEPlife, compute CD-HIT clusters & multi-modal features
  - cleaver train      : Train leak-free Cleaver ensemble & save versioned model bundle
  - cleaver evaluate   : Run full OECD/QSAR validation (External Hold-Out, Nested Group-CV, Y-Rand)
  - cleaver benchmark  : Benchmark against HLP, PlifePred, Biopython, PeptideCutter & ML baselines
  - cleaver predict    : Predict half-life, ADMET, PeptideCutter, MEROPS & OECD AD for sequences/FASTA
  - cleaver cut        : Run standalone ExPASy PeptideCutter (38 enzymes/reagents) digestion
  - cleaver serve      : Launch the interactive Flask Web UI & REST API

Also preserves backwards compatibility with legacy `cleaver --sequence ...` and `cleaver --web`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Tuple

import pandas as pd

from .deployment.predictor import CleaverPredictor, DEFAULT_MODEL_PATH
from .descriptors.peptidecutter import run_peptidecutter, PEPTIDECUTTER_RULES
from .evaluation.benchmark import run_full_benchmark_suite
from .evaluation.plots import generate_validation_and_benchmark_plots
from .evaluation.validator import run_full_validation_suite
from .preprocessing.dataset import DATA_DIR, prepare_peplife_dataset, PHYSIOLOGICAL_ENVIRONMENTS
from .preprocessing.splitting import create_homology_splits
from .training.trainer import save_model_bundle, train_cleaver_model

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def _parse_fasta_or_seq(sequence: str | None, fasta: str | None) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    if sequence:
        items.append(("Query_1", sequence.strip()))
    if fasta:
        text = Path(fasta).read_text()
        cur_id, cur_seq = "Seq_1", []
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_seq:
                    items.append((cur_id, "".join(cur_seq)))
                    cur_seq = []
                cur_id = s[1:].strip() or f"Seq_{len(items) + 1}"
            else:
                cur_seq.append(s)
        if cur_seq:
            items.append((cur_id, "".join(cur_seq)))
    return items


def cmd_preprocess(args: argparse.Namespace) -> int:
    outdir = Path(args.outdir)
    df, X_df, feat_names = prepare_peplife_dataset(
        csv_path=Path(args.csv) if args.csv else None,
        use_cache=(not args.no_cache),
        cluster_threshold=args.cluster_threshold,
        save_artifacts_dir=outdir,
    )
    splits = create_homology_splits(df, test_size=args.test_size, random_state=args.seed)
    summary = splits.summary(df)
    print(f"[Preprocess] Curated {len(df)} peptide-environment entries, {len(feat_names)} features.")
    print(f"[Preprocess] 80% clusters: {df['cluster'].nunique()} | 40% clusters: {df['cluster_40'].nunique()}")
    print(f"[Preprocess] Locked split: train={summary['n_train']} ({summary['n_train_clusters']} clusters) | "
          f"external_test={summary['n_test']} ({summary['n_test_clusters']} clusters) | overlap={summary['cluster_overlap']}")
    print(f"[Preprocess] Saved artifacts -> {outdir}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    df, X_df, _ = prepare_peplife_dataset(use_cache=(not args.no_cache))
    splits = create_homology_splits(df, test_size=args.test_size, random_state=args.seed)
    artifacts = train_cleaver_model(df, X_df, splits=splits, random_state=args.seed)
    val_rep, bench_rep = {}, {}
    val_out = None
    if args.with_eval:
        val_out = run_full_validation_suite(df, X_df, artifacts, n_yrand=args.yrand,
                                            random_state=args.seed, save_dir=DATA_DIR)
        val_rep = val_out["report"]
    if args.with_benchmark:
        bench_rep = run_full_benchmark_suite(df, X_df, artifacts, random_state=args.seed, save_dir=DATA_DIR)
    if val_out is not None and bench_rep:
        generate_validation_and_benchmark_plots(val_out, bench_rep, PLOTS_DIR)
    out_model = Path(args.model)
    save_model_bundle(artifacts, out_model, validation_report=val_rep, benchmark_report=bench_rep)
    print(f"[Train] Saved versioned Cleaver v3.0 bundle -> {out_model}")
    print(f"[Train] Ensemble deploy weights: {artifacts.metadata['ensemble_weights_deploy']}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    df, X_df, _ = prepare_peplife_dataset(use_cache=True)
    splits = create_homology_splits(df, test_size=args.test_size, random_state=args.seed)
    artifacts = train_cleaver_model(df, X_df, splits=splits, random_state=args.seed)
    val_out = run_full_validation_suite(
        df, X_df, artifacts, n_yrand=args.yrand, random_state=args.seed, save_dir=Path(args.outdir)
    )
    rep = val_out["report"]
    print("\n=== Cleaver v3.0 Gold-Standard OECD ML Validation ===")
    print(f"External Hold-Out (unseen clusters, n={rep['external_holdout']['N_samples']}): "
          f"R2={rep['external_holdout']['R2']:.4f}, Q2_F1={rep['external_holdout']['Q2_F1']:.4f}, "
          f"CCC={rep['external_holdout']['CCC']:.4f}, RMSE={rep['external_holdout']['RMSE']:.4f}, "
          f"MAE={rep['external_holdout']['MAE']:.4f} ({rep['external_holdout']['Fold_Error']}x), "
          f"PICP95={rep['external_holdout']['PICP_95']:.1f}%")
    print(f"Homology-Grouped Nested 5x5 CV (80%): "
          f"R2={rep['grouped_nested_cv_80pct']['R2']:.4f}, RMSE={rep['grouped_nested_cv_80pct']['RMSE']:.4f}, "
          f"PICP95={rep['grouped_nested_cv_80pct']['PICP_95']:.1f}%")
    print(f"Strict 40% Identity GroupKFold:       "
          f"R2={rep['strict_40pct_group_cv']['R2']:.4f}, RMSE={rep['strict_40pct_group_cv']['RMSE']:.4f}")
    print(f"Y-Randomization ({rep['y_randomization']['N_iterations']}x grouped):    "
          f"Mean R2_rand={rep['y_randomization']['Mean_R2_rand']:.4f}, cR2p={rep['y_randomization']['cR2p']:.4f} "
          f"(Pass={rep['y_randomization']['Pass_cR2p_threshold']})")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    df, X_df, _ = prepare_peplife_dataset(use_cache=True)
    splits = create_homology_splits(df, test_size=args.test_size, random_state=args.seed)
    artifacts = train_cleaver_model(df, X_df, splits=splits, random_state=args.seed)
    bench = run_full_benchmark_suite(df, X_df, artifacts, random_state=args.seed, save_dir=Path(args.outdir))
    df_m = pd.DataFrame(bench["head_to_head_models"])
    print("\n=== Head-to-Head External Hold-Out Benchmark ===")
    print(df_m[["Model", "N_Features", "GroupCV_R2", "ExtTest_R2", "ExtTest_RMSE", "ExtTest_MAE", "ExtTest_Pearson_r"]].to_string(index=False))
    cb = bench["cleavage_and_throughput"]
    print(f"\n=== Cleavage & Throughput Benchmark ({cb['n_canonical_peptides']} canonical peptides) ===")
    print(f"Throughput: {cb['cleavage_throughput_peptides_per_sec']} peptides/s | "
          f"Trypsin MEROPS vs ExPASy Jaccard concordance: {cb['trypsin_merops_vs_expasy_jaccard']:.4f}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    items = _parse_fasta_or_seq(args.sequence, args.fasta)
    if not items:
        raise SystemExit("Error: provide --sequence/-s or --fasta/-f.")

    predictor = CleaverPredictor.from_file(Path(args.model))
    all_results = []
    outdir = Path(args.outdir) if args.outdir else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
    for pid, seq in items:
        plot_file = (outdir / f"{pid}_cleaver_diagram.png") if (outdir and getattr(args, "plot", False)) else None
        res = predictor.predict(
            seq=seq,
            pdb_path=Path(args.pdb) if args.pdb else None,
            chain_id=args.chain,
            primary_environment=args.environment,
            include_shap=(not getattr(args, "no_shap", False)),
            plot_path=plot_file,
        )
        res["id"] = pid
        all_results.append(res)

        print("\n" + "=" * 78)
        print(f"Cleaver v3.0 ({res['selected_core_strategy']}) — {pid}: {res['sequence']} ({res['length']} AA)")
        print("=" * 78)
        print(f"Primary Half-Life ({res['primary_environment']}): {res['display_value']} "
              f"(95% Conformal CI: {res['display_95_ci']}) — {res['stability_class']}")
        ad = res["applicability_domain"]
        print(f"OECD Applicability Domain: {ad['explicit_user_message']}")
        print("Physiological Media:")
        for env, ed in res["environments"].items():
            print(f"  • {env:<34}: {ed['display_value']:<10} (95% CI: {ed['display_95_ci']})")
        pc = res["peptidecutter"]
        print(f"ExPASy PeptideCutter: {pc['n_cutting_enzymes']}/{pc['n_enzymes_evaluated']} agents cut "
              f"({pc['total_physiological_sites']} physiological cleavage sites)")
        shap_items = res.get("shap_explainability", {}).get("top_contributions", [])[:5]
        if shap_items:
            print("Top SHAP Feature Contributions (Δlog10 t½):")
            for it in shap_items:
                print(f"  • {it['label']:<36}: {it['shap_log10_s']:+.4f} ({it['direction']})")
        if plot_file:
            print(f"Cleavage + SHAP + AD Diagram saved -> {plot_file}")
        admet = res["admet"]
        print(f"ADMET Summary: MW={admet['absorption']['molecular_weight_da']} Da | "
              f"TPSA={admet['absorption']['tpsa_angstrom2']} Å² | "
              f"Charge(pH7.4)={admet['distribution']['net_charge_pH74']:+.2f} | "
              f"Boman={admet['distribution']['boman_index_kcal_mol']} | "
              f"Instability={admet['metabolism']['biopython_instability_index']} | "
              f"Hemolytic Index={admet['toxicity_and_safety']['hemolytic_risk_index']}")

    if args.outdir:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        out_json = outdir / "cleaver_results.json"
        payload = all_results[0] if len(all_results) == 1 else {"count": len(all_results), "peptides": all_results}
        with open(out_json, "w") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print(f"\nFull JSON report saved -> {out_json}")
    return 0


def cmd_cut(args: argparse.Namespace) -> int:
    enzymes = [e.strip() for e in args.enzymes.split(",")] if args.enzymes else None
    rep = run_peptidecutter(args.sequence, enzymes=enzymes, include_non_cutting=False)
    print(f"ExPASy PeptideCutter Digestion — {rep['sequence']} ({rep['length']} AA)")
    print(f"Cutting agents: {rep['n_cutting_enzymes']} / {rep['n_enzymes_evaluated']} "
          f"| Physiological sites: {rep['total_physiological_sites']}")
    for row in rep["cutting_enzymes"]:
        pos_str = ", ".join(str(p) for p in row["cleavage_positions"])
        print(f"  • {row['enzyme']:<30} ({row['n_cleavages']:2d} cuts): positions [{pos_str}]")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump(rep, fh, indent=2)
        print(f"Saved PeptideCutter JSON -> {args.output}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .web import app, get_predictor
    print("=" * 72)
    print(f"Starting Cleaver v3.0 Web Interface & REST API at http://{args.host}:{args.port}")
    get_predictor()
    print("Cleaver v3.0 engine ready.")
    print("=" * 72)
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cleaver",
        description="Cleaver v3.0: Modular ML & ExPASy PeptideCutter platform for peptide half-life, cleavage & ADMET.",
    )
    sub = parser.add_subparsers(dest="command")

    # preprocess
    p_pre = sub.add_parser("preprocess", help="Curate PEPlife, CD-HIT clusters & multi-modal features")
    p_pre.add_argument("--csv", default=None, help="Path to raw PEPlife CSV")
    p_pre.add_argument("--outdir", default=str(DATA_DIR), help="Output directory")
    p_pre.add_argument("--cluster-threshold", type=float, default=0.80)
    p_pre.add_argument("--test-size", type=float, default=0.20)
    p_pre.add_argument("--seed", type=int, default=42)
    p_pre.add_argument("--no-cache", action="store_true")
    p_pre.set_defaults(func=cmd_preprocess)

    # train
    p_tr = sub.add_parser("train", help="Train leak-free Cleaver ensemble & save versioned bundle")
    p_tr.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Output model bundle path")
    p_tr.add_argument("--test-size", type=float, default=0.20)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--yrand", type=int, default=50)
    p_tr.add_argument("--no-cache", action="store_true")
    p_tr.add_argument("--with-eval", action="store_true", help="Also run full OECD validation suite")
    p_tr.add_argument("--with-benchmark", action="store_true", help="Also run head-to-head benchmark suite")
    p_tr.set_defaults(func=cmd_train)

    # evaluate
    p_ev = sub.add_parser("evaluate", help="Run full leak-free OECD/QSAR validation suite")
    p_ev.add_argument("--outdir", default=str(DATA_DIR))
    p_ev.add_argument("--test-size", type=float, default=0.20)
    p_ev.add_argument("--yrand", type=int, default=50)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.set_defaults(func=cmd_evaluate)

    # benchmark
    p_bm = sub.add_parser("benchmark", help="Benchmark against HLP, PlifePred, Biopython, PeptideCutter & ML baselines")
    p_bm.add_argument("--outdir", default=str(DATA_DIR))
    p_bm.add_argument("--test-size", type=float, default=0.20)
    p_bm.add_argument("--seed", type=int, default=42)
    p_bm.set_defaults(func=cmd_benchmark)

    # predict
    p_pr = sub.add_parser("predict", help="Predict half-life, ADMET, PeptideCutter, SHAP & OECD AD")
    p_pr.add_argument("--sequence", "-s", default=None, help="Peptide sequence")
    p_pr.add_argument("--fasta", "-f", default=None, help="Input FASTA file")
    p_pr.add_argument("--pdb", "-p", default=None, help="Optional 3D PDB structure")
    p_pr.add_argument("--chain", "-c", default="A")
    p_pr.add_argument("--environment", "-e", default="Human Plasma", choices=PHYSIOLOGICAL_ENVIRONMENTS)
    p_pr.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    p_pr.add_argument("--outdir", "-o", default="reports/cleaver")
    p_pr.add_argument("--plot", action="store_true", help="Save 300 DPI Cleavage + SHAP + AD diagram PNG")
    p_pr.add_argument("--no-shap", action="store_true", help="Skip SHAP computation for ultra-fast batch mode")
    p_pr.set_defaults(func=cmd_predict)

    # cut (ExPASy PeptideCutter)
    p_cut = sub.add_parser("cut", help="Run ExPASy PeptideCutter 38-agent enzymatic cleavage analysis")
    p_cut.add_argument("--sequence", "-s", required=True)
    p_cut.add_argument("--enzymes", default=None, help=f"Comma-separated subset (default: all {len(PEPTIDECUTTER_RULES)} rules)")
    p_cut.add_argument("--output", "-o", default=None)
    p_cut.set_defaults(func=cmd_cut)

    # serve
    p_srv = sub.add_parser("serve", help="Launch interactive Cleaver v3.0 Web UI & REST API")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=5000)
    p_srv.add_argument("--debug", action="store_true")
    p_srv.set_defaults(func=cmd_serve)

    # Legacy top-level flags for 100% backwards compatibility
    parser.add_argument("--sequence", "-s", default=None)
    parser.add_argument("--pdb", "-p", default=None)
    parser.add_argument("--chain", "-c", default="A")
    parser.add_argument("--outdir", "-o", default="reports/cleaver")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "func", None) is not None:
        return int(args.func(args))
    if args.web:
        args.debug = False
        return cmd_serve(args)
    if args.sequence:
        args.fasta = None
        args.environment = "Human Plasma"
        args.model = str(DEFAULT_MODEL_PATH)
        return cmd_predict(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
