"""Stage 7 commands. Reading or acquiring test prices is an explicit operation."""

COMMANDS = {
    "freeze", "freeze-protocol", "verify-freeze", "bind-final-models", "verify-binding",
    "build-holdout-panel", "verify-holdout", "evaluate-test", "verify-test",
    "build-report-assets", "build-report-bundle", "verify-report-assets", "compare-reproduction",
}


def register(commands):
    def command(name, help_text, inputs=(), output=None, aliases=()):
        parser = commands.add_parser(name, help=help_text, aliases=list(aliases))
        for flag in inputs:
            parser.add_argument("--" + flag, required=True)
        if output:
            parser.add_argument("--output", default="artifacts/reproduction/" + output)
        return parser

    freeze = command("freeze", "Freeze joint development decisions before fitting final models",
                     ("mainline-validation", "extension-validation"), "freezes", ("freeze-protocol",))
    freeze.add_argument("--holdout-access-status", required=True,
                        choices=("untouched", "unknown", "accessed_exploratory"))
    command("verify-freeze", "Verify joint development decisions", ("freeze",))
    command("bind-final-models", "Register both final model families after the rule freeze",
            ("freeze", "mainline-models", "extension-models"), "bindings")
    parents = ("freeze", "binding")
    command("verify-binding", "Verify the linked final model packages", parents)
    panel = command("build-holdout-panel", "Record access then construct the sealed test panel",
                    (*parents, "development-snapshot"), "holdouts")
    panel.add_argument("--access-dir", help="Persistent study access registry shared by all bindings and retries")
    inputs = panel.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--snapshot", help="Read an existing full-span daily snapshot")
    inputs.add_argument("--download-holdout", action="store_true", help="Acquire the registered market data")
    parents = (*parents, "holdout")
    command("verify-holdout", "Verify the sealed panel against its inputs", parents)
    command("evaluate-test", "Execute the registered test and cost accounts", parents, "tests")
    parents = (*parents, "test")
    command("verify-test", "Replay predictions, evaluation and accounting in the locked environment", parents)
    command("build-report-assets", "Build traceable course tables, figures and cases",
            parents, "reports", ("build-report-bundle",))
    verifier = command("verify-report-assets", "Replay the self-contained course report", ("report",))
    for flag in parents:
        verifier.add_argument("--" + flag, help="Optional complete set of original parent packages")
    compare = command("compare-reproduction", "Compare a reload or an independent training run",
                      ("reference", "candidate"), "comparisons")
    compare.add_argument("--mode", choices=("reload", "retrain"), required=True)
    compare.add_argument("--allow-version-drift", action="store_true",
                         help="Explicit cross-version diagnostic; existing model version guards still apply")


def dispatch(args):
    name = args.command
    if name in {"freeze", "freeze-protocol", "verify-freeze", "bind-final-models", "verify-binding"}:
        from .freeze import freeze_protocol, verify_freeze, bind_final_models, verify_binding

        if name in {"freeze", "freeze-protocol"}:
            result = freeze_protocol(args.mainline_validation, args.extension_validation, args.output,
                                     holdout_access_status=args.holdout_access_status)
        elif name == "bind-final-models":
            result = bind_final_models(args.freeze, args.mainline_models, args.extension_models, args.output)
        else:
            if name == "verify-freeze":
                verify_freeze(args.freeze)
                result = args.freeze
            else:
                verify_binding(args.freeze, args.binding)
                result = args.binding
    elif name in {"build-holdout-panel", "verify-holdout"}:
        from .holdout import prepare_holdout, verify_holdout

        if name == "build-holdout-panel":
            result = prepare_holdout(args.freeze, args.binding, args.development_snapshot,
                                     args.output, snapshot_dir=args.snapshot, download=args.download_holdout,
                                     access_dir=args.access_dir)
        else:
            verify_holdout(args.freeze, args.binding, args.holdout)
            result = args.holdout
    elif name in {"evaluate-test", "verify-test"}:
        from .evaluate import evaluate_test, verify_test

        if name == "evaluate-test":
            result = evaluate_test(args.freeze, args.binding, args.holdout, args.output)
        else:
            verify_test(args.freeze, args.binding, args.holdout, args.test)
            result = args.test
    elif name in {"build-report-assets", "build-report-bundle", "verify-report-assets"}:
        from .report import build_report_assets, verify_report_assets

        paths = (args.freeze, args.binding, args.holdout, args.test)
        if name == "verify-report-assets":
            verify_report_assets(*paths, args.report)
            result = args.report
        else:
            result = build_report_assets(*paths, args.output)
    else:
        from .compare import compare_reproduction, load_descriptor

        result = compare_reproduction(load_descriptor(args.reference), load_descriptor(args.candidate),
                                      args.output, mode=args.mode, allow_version_drift=args.allow_version_drift)
    print(f"{name}: {result}")
    return 0
