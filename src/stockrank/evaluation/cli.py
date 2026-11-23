"""Command-line entry points for read-only development evaluation."""

FAMILIES = ("mainline", "posttraining")
COMMANDS = {name for family in FAMILIES
            for name in (f"evaluate-{family}", f"verify-evaluation-{family}")}


def register(commands):
    for family in FAMILIES:
        run = commands.add_parser(f"evaluate-{family}", help="Evaluate a verified development package")
        inputs = run.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--predictions", help="Frozen development predictions (in-sample)")
        inputs.add_argument("--validation", help="Verified V1–V4 development search (selected candidates)")
        run.add_argument("--output", "--output-dir", dest="output", default=f"artifacts/evaluation/{family}")
        verify = commands.add_parser(f"verify-evaluation-{family}", help="Replay a portable evaluation report")
        verify.add_argument("--evaluation", required=True)


def dispatch(args):
    from .runner import run_evaluation, verify_evaluation

    family = args.command.rsplit("-", 1)[-1]
    if args.command.startswith("verify-"):
        manifest = verify_evaluation(family, args.evaluation)
        print(f"Verified {family} evaluation ({manifest['purpose']}, {manifest['origin']}): {args.evaluation}")
    else:
        kind = "predictions" if args.predictions else "validation"
        path = run_evaluation(family, kind, getattr(args, kind), args.output)
        print(f"Evaluation saved: {path}")
    return 0
