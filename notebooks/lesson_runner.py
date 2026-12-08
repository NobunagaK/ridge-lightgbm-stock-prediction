"""Execute only registered synthetic lesson modules in the project environment."""

import argparse
import importlib
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson", choices=("stage0", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6", "stage7", "stage_e"), required=True)
    parser.add_argument("--step", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    def no_network(event, values):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise RuntimeError("Teaching lesson computations must remain offline")

    # Reject Python socket requests during calculations; setup downloads happen separately.
    sys.addaudithook(no_network)
    if args.lesson in {"stage6", "stage7"}:
        # The prerequisite builder reuses the existing notebook input generator.
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    module = importlib.import_module("lessons." + args.lesson)
    data = (module.run_step(args.step, work_dir=args.output.parent / (args.lesson + "_work"))
            if args.lesson in {"stage4", "stage5", "stage6", "stage7", "stage_e"} else module.run_step(args.step))
    if not isinstance(data, dict):
        raise TypeError("A lesson step must return a JSON record")
    record = {"schema_version": 1, "lesson": args.lesson, "step": args.step,
              "synthetic": True, "holdout_accessed": False, "holdout_scope": "real_market",
              "synthetic_holdout_exercise": args.lesson == "stage7", "data": data}
    serialized = json.dumps(record, ensure_ascii=False, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")


if __name__ == "__main__":
    main()
