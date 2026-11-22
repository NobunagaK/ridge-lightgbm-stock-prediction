"""Explicit acquisition, universe selection and offline panel commands."""

import argparse
import sys

from stockrank.config import load_config
from stockrank.data import prepare_data, verify_snapshot
from stockrank.universe import freeze_universe
from stockrank.panel import build_panel, verify_panel
from stockrank.folds import prepare_folds, verify_folds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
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
    args = parser.parse_args(argv)
    try:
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
