"""Run the stock ranking project: model demo, data, training, evaluation and reproduction."""

import argparse
from pathlib import Path
import sys

from stockrank.backtest import cli as backtest_cli
from stockrank.evaluation import cli as evaluation_cli
from stockrank.reproduction import cli as reproduction_cli
from stockrank.config import load_config
from stockrank.data import prepare_data, verify_snapshot
from stockrank.demo import run_demo
from stockrank.universe import freeze_universe
from stockrank.panel import build_panel, verify_panel
from stockrank.folds import prepare_folds, verify_folds
from stockrank.validation import validation_plan, run_validation, verify_validation
from stockrank.final_fit import fit_final_models, verify_final_models
from stockrank.prediction import PREDICTION_SPECIFICATIONS, predict_panel, verify_predictions
from stockrank.posttraining.cli import COMMANDS as POSTTRAINING_COMMANDS, register, dispatch


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Fit Ridge and LightGBM on a small offline synthetic sample")
    demo.add_argument("--output", type=Path, help="Save predictions and metrics to a new JSON file")
    prepare = commands.add_parser("prepare-data", help="Download and audit a new immutable snapshot")
    prepare.add_argument("--config", required=True, help="Path to acquisition YAML")
    prepare.add_argument("--reuse", help="Reuse verified successes from an identical request; retry failures")
    verify = commands.add_parser("verify-data", help="Verify existing snapshot hashes without network access")
    verify.add_argument("--snapshot", required=True)
    select = commands.add_parser("select-universe", help="Freeze 50 issuers using only a 2015 snapshot")
    select.add_argument("--snapshot", required=True)
    select.add_argument("--candidates", default="configs/candidates.csv")
    select.add_argument("--source", default="configs/candidate_source.json")
    select.add_argument("--output-dir", default="configs")
    panel = commands.add_parser("build-panel", help="Build weekly development features and labels offline")
    panel.add_argument("--snapshot", required=True)
    panel.add_argument("--universe", default="configs/universe.csv")
    panel.add_argument("--metadata", default="configs/universe_metadata.json")
    panel.add_argument("--output-dir", default="data/panels")
    check_panel = commands.add_parser("verify-panel", help="Verify an existing panel offline")
    check_panel.add_argument("--panel", required=True)
    folds = commands.add_parser("prepare-folds", help="Prepare development splits and training-only preprocessing offline")
    folds.add_argument("--panel", required=True)
    folds.add_argument("--output-dir", default="data/folds")
    check_folds = commands.add_parser("verify-folds", help="Verify a prepared development fold artifact offline")
    check_folds.add_argument("--folds", required=True)
    commands.add_parser("plan-validation", help="Describe the 192-fit plan without fitting or reading data")
    validation = commands.add_parser("validate", help="Run the fixed development search on verified folds")
    validation.add_argument("--folds", required=True)
    validation.add_argument("--output-dir", default="artifacts/validation")
    check_validation = commands.add_parser("verify-validation", help="Verify retained development search outputs")
    check_validation.add_argument("--validation", required=True)
    final = commands.add_parser("fit-final", help="Fit the six verified development winners, without accessing holdout")
    final.add_argument("--validation", required=True)
    final.add_argument("--output-dir", default="artifacts/final_models")
    check_final = commands.add_parser("verify-final-models", help="Verify saved models and their preprocessing offline")
    check_final.add_argument("--models", required=True)
    predict = commands.add_parser("predict", help="Frozen development-only inference; no fitting or scoring")
    predict.add_argument("--models", required=True)
    predict.add_argument("--panel", required=True)
    predict.add_argument("--specifications", nargs="+", choices=PREDICTION_SPECIFICATIONS)
    predict.add_argument("--output-dir", default="artifacts/predictions")
    register(commands)
    evaluation_cli.register(commands)
    backtest_cli.register(commands)
    reproduction_cli.register(commands)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            run_demo(args.output)
            return 0
        if args.command in reproduction_cli.COMMANDS:
            return reproduction_cli.dispatch(args)
        if args.command in backtest_cli.COMMANDS:
            return backtest_cli.dispatch(args)
        if args.command in evaluation_cli.COMMANDS:
            return evaluation_cli.dispatch(args)
        if args.command in POSTTRAINING_COMMANDS:
            return dispatch(args)
        if args.command in {"fit-final", "verify-final-models"}:
            path = (fit_final_models(args.validation, args.output_dir,
                                     progress=lambda r: print(f"{r['specification']}: {r['status']}", file=sys.stderr))
                    if args.command == "fit-final" else args.models)
            result = verify_final_models(path)
            print(f"Final models: {path}; status: {result['status']}; planned fits: 6; holdout not accessed")
            return 0 if result["status"] == "completed" else 2
        if args.command == "predict":
            path = predict_panel(args.models, args.panel, args.output_dir, specifications=args.specifications)
            result = verify_predictions(path)
            print(f"Predictions: {path}; rows: {result['prediction_rows']}; no fitting, scoring or holdout access")
            return 0
        if args.command == "plan-validation":
            print(f"Planned fits: {len(validation_plan())}; 2 models x 3 feature groups x 8 configurations x 4 folds; no models trained")
            return 0
        if args.command in {"validate", "verify-validation"}:
            path = (run_validation(args.folds, args.output_dir,
                                   progress=lambda r: print(f"{r['trial_id']}: {r['status']}", file=sys.stderr))
                    if args.command == "validate" else args.validation)
            result = verify_validation(path)
            print(f"Validation: {path}; status: {result['status']}; planned fits: {result['planned_fits']}; no final fitting or holdout access")
            return 0 if result["status"] == "completed" else 2
        if args.command in {"prepare-folds", "verify-folds"}:
            path = (prepare_folds(args.panel, args.output_dir)
                    if args.command == "prepare-folds" else args.folds)
            result = verify_folds(path)
            print(f"Folds: {path}; integrity: verified; validation years: {result['validation_years']}; no models trained")
            return 0
        if args.command == "select-universe":
            path = freeze_universe(args.snapshot, args.candidates, args.source, args.output_dir)
            print(f"Frozen universe: {path}")
            return 0
        if args.command in {"build-panel", "verify-panel"}:
            path = (build_panel(args.snapshot, args.universe, args.metadata, args.output_dir)
                    if args.command == "build-panel" else args.panel)
            result = verify_panel(path)
            print(f"Panel: {path}; integrity: verified; audit: {result['audit']}")
            return 0 if result["audit"]["status"] == "checks_passed" else 2
        if args.command == "prepare-data":
            snapshot = prepare_data(load_config(args.config), reuse=args.reuse,
                                    progress=lambda i, n, ticker, status: print(f"{i}/{n} {ticker}: {status}", file=sys.stderr))
        else:
            snapshot = args.snapshot
        manifest = verify_snapshot(snapshot)
    except KeyboardInterrupt:
        message = ("Validation interrupted; retained logs identify cancelled and unrun fits."
                   if args.command == "validate" else "Operation interrupted.")
        print(message, file=sys.stderr)
        return 130
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Snapshot: {snapshot}")
    print(f"Integrity: verified; acquisition status: {manifest['status']}")
    print(f"Audit: {snapshot}/audit.md")
    for ticker, item in manifest["tickers"].items():
        if "error" in item:
            print(f"{ticker}: {item['error']}", file=sys.stderr)
        else:
            print(f"{ticker}: {item['audit']['status']}, {item['audit']['rows']} rows")
    return 0 if manifest["status"] == "checks_passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
