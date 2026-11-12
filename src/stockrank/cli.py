"""Command line entry points for data feasibility and offline integrity checks."""

import argparse
import sys

from stockrank.config import load_config
from stockrank.data import prepare_data, verify_snapshot


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-data", help="Download and audit a new feasibility snapshot")
    prepare.add_argument("--config", required=True, help="Path to feasibility YAML")
    verify = commands.add_parser("verify-data", help="Verify existing snapshot hashes without network access")
    verify.add_argument("--snapshot", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare-data":
            snapshot = prepare_data(load_config(args.config))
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
