"""Command-line entry points for the two registered portfolio experiments."""

FAMILIES = ("mainline", "posttraining")
COMMANDS = {name for family in FAMILIES
            for name in (f"backtest-{family}", f"verify-backtest-{family}")}


def register(commands):
    for family in FAMILIES:
        run = commands.add_parser(f"backtest-{family}", help="Simulate portfolios from fixed development scores")
        inputs = run.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--predictions", help="Verified frozen predictions on development history")
        inputs.add_argument("--validation", help="Verified development validation bundle")
        run.add_argument("--snapshot", required=True, help="Daily snapshot bound to the original panel")
        run.add_argument("--output", "--output-dir", dest="output", default=f"artifacts/backtest/{family}")
        verify = commands.add_parser(f"verify-backtest-{family}", help="Replay all accounts from retained inputs")
        verify.add_argument("--backtest", required=True)


def dispatch(args):
    from .runner import run_backtest, verify_backtest

    family = args.command.rsplit("-", 1)[-1]
    if args.command.startswith("verify-"):
        manifest = verify_backtest(family, args.backtest)
        print(f"Verified {family} backtest ({manifest['purpose']}, {manifest['origin']}): {args.backtest}")
    else:
        kind = "predictions" if args.predictions else "validation"
        path = run_backtest(family, kind, getattr(args, kind), args.snapshot, args.output)
        print(f"Backtest saved: {path}")
    return 0
