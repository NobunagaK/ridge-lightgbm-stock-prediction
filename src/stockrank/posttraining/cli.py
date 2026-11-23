"""Extension CLI registration; planning never fits or reads market data."""

import json

COMMANDS = {
    "plan-posttraining", "validate-posttraining", "verify-posttraining",
    "fit-final-posttraining", "verify-final-posttraining", "predict-posttraining",
    "verify-predictions-posttraining", "diagnose-posttraining", "verify-posttraining-diagnostics",
}


def register(commands):
    commands.add_parser("plan-posttraining", help="Show all 144 curves, budgets and ablation counts without fitting")
    run = commands.add_parser("validate-posttraining", help="Run sealed-test development post-training")
    run.add_argument("--panel", required=True)
    run.add_argument("--source-snapshot", help="Verified source snapshot for an older panel lacking embedded provenance")
    run.add_argument("--output-dir", default="artifacts/posttraining")
    run.add_argument("--teaching", action="store_true", help="One-eighth budgets on explicitly synthetic inputs only")
    run.add_argument("--resume", help="Resume a retained run with the identical inputs, mode and environment")
    verify = commands.add_parser("verify-posttraining", help="Recompute post-training development selection")
    verify.add_argument("--run", required=True)
    final = commands.add_parser("fit-final-posttraining", help="Final A/B fits; does not grant test access")
    final.add_argument("--validation", required=True)
    final.add_argument("--output-dir", default="artifacts/posttraining_final")
    check = commands.add_parser("verify-final-posttraining", help="Check all seventeen final predictors")
    check.add_argument("--models", required=True)
    predict = commands.add_parser("predict-posttraining", help="Frozen development-only extension predictions")
    predict.add_argument("--models", required=True)
    predict.add_argument("--panel", required=True)
    predict.add_argument("--source-snapshot", help="Verified source snapshot for an older panel lacking embedded provenance")
    predict.add_argument("--output-dir", default="artifacts/posttraining_predictions")
    check = commands.add_parser("verify-predictions-posttraining", help="Check independent extension prediction schema")
    check.add_argument("--predictions", required=True)
    diagnostic = commands.add_parser("diagnose-posttraining", help="Simulated relationship and shuffled-training retraining diagnostics; never market data")
    diagnostic.add_argument("--output-dir", default="artifacts/posttraining_diagnostics")
    diagnostic.add_argument("--teaching", action="store_true", help="Use one-eighth first-node budgets, still with three seeds")
    diagnostic.add_argument("--resume", help="Resume the identical retained simulated diagnostic")
    check = commands.add_parser("verify-posttraining-diagnostics", help="Replay simulated diagnostic evidence without fitting")
    check.add_argument("--run", required=True)


def dispatch(args):
    if args.command == "plan-posttraining":
        from stockrank.posttraining.protocol import posttraining_plan
        print(json.dumps(posttraining_plan(), ensure_ascii=False, indent=2))
        return 0
    if args.command in {"diagnose-posttraining", "verify-posttraining-diagnostics"}:
        from stockrank.posttraining.diagnostics import run_diagnostics, verify_diagnostics
        path = (run_diagnostics(args.output_dir, teaching=args.teaching, resume=args.resume)
                if args.command == "diagnose-posttraining" else args.run)
        result = verify_diagnostics(path)
        print(f"Simulated post-training diagnostics: {path}; status: {result['status']}; synthetic: True; no research selection or holdout")
        return 0 if result["status"] == "completed" else 2
    from stockrank.posttraining.runner import (
        fit_final_posttraining, predict_posttraining, run_posttraining,
        verify_final_posttraining, verify_posttraining, verify_posttraining_predictions,
    )
    if args.command in {"validate-posttraining", "verify-posttraining"}:
        path = (run_posttraining(args.panel, args.output_dir, teaching=args.teaching, resume=args.resume,
                                source_snapshot=args.source_snapshot)
                if args.command == "validate-posttraining" else args.run)
        result = verify_posttraining(path)
    elif args.command in {"fit-final-posttraining", "verify-final-posttraining"}:
        path = (fit_final_posttraining(args.validation, args.output_dir)
                if args.command == "fit-final-posttraining" else args.models)
        result = verify_final_posttraining(path)
    elif args.command in {"predict-posttraining", "verify-predictions-posttraining"}:
        path = (predict_posttraining(args.models, args.panel, args.output_dir, source_snapshot=args.source_snapshot)
                if args.command == "predict-posttraining" else args.predictions)
        result = verify_posttraining_predictions(path)
    else:
        raise ValueError("Unknown post-training command")
    print(f"Post-training artifact: {path}; status: {result['status']}; mode: {result['mode']}; holdout not accessed")
    return 0 if result["status"] == "completed" else 2
