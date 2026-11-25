"""Freeze scientific rules before final fitting; append model identities separately.

Manifest hashes and recorded local timestamps establish internal consistency,
not independent attestation of a researcher's history or wall clock.
"""

from copy import deepcopy
from collections import OrderedDict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import sys

import pandas as pd
import yaml
from threadpoolctl import threadpool_info

from stockrank.data import sha256_file
from stockrank.evaluation.runner import _files, _producer, _source_inventory, _verify_producer
from stockrank.features import FEATURE_GROUPS
from stockrank.final_fit import SPECIFICATIONS, verify_final_models
from stockrank.panel import SOURCE_MANIFEST_NAME, resolve_panel_provenance
from stockrank.posttraining.artifacts import read_json, write_json
from stockrank.posttraining.protocol import (CONTROLS, DEVELOPMENT_SEEDS, FINAL_SEEDS, METHODS,
                                           posttraining_plan)
from stockrank.posttraining.runner import verify_final_posttraining, verify_posttraining
from stockrank.posttraining.splits import _bounds
from stockrank.validation import validation_plan, verify_selection

from .bundle import copy_tree, manifest_hash, publish, verify_bundle


FREEZE_KIND = "joint_protocol_freeze"
BINDING_KIND = "final_model_binding"
ACCESS_STATUSES = ("untouched", "unknown", "accessed_exploratory")
_SELECTION_REPLAY_CACHE = OrderedDict()


def _producer_record():
    """Record the producing machine without requiring a later reader to match it."""
    record = _producer()
    record["dependencies"].update({name: version(name) for name in ("yfinance", "matplotlib")})
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if not cpu and cpuinfo.is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name") and ":" in line), "")
    record.update(platform=platform.platform(), machine=platform.machine(),
                  cpu=cpu or None, logical_cpu_count=os.cpu_count(),
                  thread_environment={key: os.environ.get(key) for key in (
                      "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
                  blas=[{key: value for key, value in item.items() if key != "filepath"}
                        for item in threadpool_info()])
    return record


def require_complete_execution_identity(record):
    """Require usable code/lock identities for new work, not historical replay.

    A pair of missing Git commits or lock digests is not evidence that two
    executions used the same version. Older archives may still be inspected by
    the ordinary producer verifier, which deliberately accepts missing values.
    """
    _verify_producer(record)
    missing = [name for name in ("git_commit", "lock_sha256") if record[name] is None]
    if missing:
        raise ValueError("Incomplete execution identity: " + ", ".join(missing))


def require_frozen_runtime(frozen_header):
    """Gate new acquisition or computation against a previously verified freeze.

    Both synthetic and market execution use the exact frozen code, Git commit,
    lock, Python and dependency identities. Hardware observations may differ.
    Callers first verify the parent bundle; historical read-only verification
    deliberately does not call this execution-only gate.
    """
    if (not isinstance(frozen_header, dict) or frozen_header.get("artifact_type") != FREEZE_KIND
            or type(frozen_header.get("schema_version")) is not int or frozen_header["schema_version"] != 1
            or frozen_header.get("status") != "completed"
            or frozen_header.get("origin") not in {"market", "synthetic"}
            or frozen_header.get("holdout_accessed") is not False):
        raise ValueError("Execution requires a verified completed joint protocol freeze")
    recorded = frozen_header.get("producer")
    current = _producer_record()
    try:
        require_complete_execution_identity(recorded)
        require_complete_execution_identity(current)
    except ValueError as error:
        raise ValueError("Execution runtime differs from frozen protocol: " + str(error)) from error
    fields = ("source_sha256", "git_commit", "lock_sha256", "python", "dependencies")
    changed = [field for field in fields if current.get(field) != recorded.get(field)]
    if changed:
        raise ValueError("Execution runtime differs from frozen protocol: " + ", ".join(changed))


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _yaml(value):
    return yaml.safe_dump(value, sort_keys=True, allow_unicode=True)


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError("An immutable producer creation timestamp is required")
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid producer timestamp") from error
    if pd.isna(result) or result.tzinfo is None:
        raise ValueError("Producer timestamps must include an explicit timezone")
    return result.tz_convert("UTC")


def _status(value):
    if not isinstance(value, str) or value not in ACCESS_STATUSES:
        raise ValueError("holdout_access_status must be untouched, unknown or accessed_exploratory")
    return value


def _outside(output, *inputs):
    parent = Path(output).resolve()
    if any(parent.is_relative_to(Path(path).resolve()) for path in inputs):
        raise ValueError("Output must be outside every retained immutable input")


def _production_record(manifest, extension=False):
    record = manifest.get("provenance", {}) if extension else manifest
    hashes, dependencies = record.get("source_sha256"), record.get("dependencies")
    if (not isinstance(hashes, dict) or not hashes or not isinstance(dependencies, dict) or not dependencies
            or any(not isinstance(k, str) or not isinstance(v, str)
                   or re.fullmatch(r"[0-9a-f]{64}", v) is None for k, v in hashes.items())
            or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in dependencies.items())):
        raise ValueError("Development/final producers must retain source hashes and dependency versions")
    return {"source_sha256": hashes, "dependencies": dependencies,
            "git_commit": record.get("git_commit"), "lock_sha256": record.get("lock_sha256"),
            "python": record.get("python", record.get("python_version"))}


def _environment_differences(record, producer):
    differences = []
    for section in ("source_sha256", "dependencies"):
        for name, value in record[section].items():
            if producer.get(section, {}).get(name) != value:
                differences.append({"field": section + "." + name, "recorded": value,
                                    "frozen": producer.get(section, {}).get(name)})
    for name in ("git_commit", "lock_sha256", "python"):
        if record.get(name) is not None and record[name] != producer.get(name):
            differences.append({"field": name, "recorded": record[name], "frozen": producer.get(name)})
    return differences


def _verified_selections(mainline, extension, main_header, extension_header):
    """Cache semantic replay only after rehashing every actual retained input.

    This cache never survives a process. Its key also changes with numerical
    source/versions, current rules, or substituted verifier functions. An
    unchanged manifest alone is never sufficient to skip reading its payloads.
    """
    for root, header in ((mainline, main_header), (extension, extension_header)):
        for relative, digest in header["files"].items():
            if sha256_file(root / relative) != digest:
                raise ValueError("Development input SHA-256 mismatch before semantic replay")
    code = Path(__file__).resolve().parents[1]
    repository = code.parents[1]
    semantic = {
        "source": {path.relative_to(code).as_posix(): sha256_file(path) for path in sorted(code.rglob("*.py"))},
        "lock": sha256_file(repository / "uv.lock"), "python": sys.version,
        "versions": {name: version(name) for name in
                     ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "exchange-calendars")},
        "rules": _rules(extension_header.get("mode")),
    }
    key = (manifest_hash(mainline), manifest_hash(extension), _digest(semantic),
           verify_selection, verify_posttraining)
    if key not in _SELECTION_REPLAY_CACHE:
        _SELECTION_REPLAY_CACHE[key] = deepcopy((verify_selection(mainline), verify_posttraining(extension)))
        while len(_SELECTION_REPLAY_CACHE) > 4:
            _SELECTION_REPLAY_CACHE.popitem(last=False)
    else:
        _SELECTION_REPLAY_CACHE.move_to_end(key)
    return deepcopy(_SELECTION_REPLAY_CACHE[key])


def _development(mainline, extension):
    """Replay actual selections, then bind the common unmodified source panel."""
    mainline, extension = Path(mainline), Path(extension)
    main_header = _source_inventory(mainline.resolve(), "mainline", "validation")
    extension_header = _source_inventory(extension.resolve(), "posttraining", "validation")
    main_selection, verified = _verified_selections(mainline, extension, main_header, extension_header)
    extension_selection = read_json(extension / "selection.json")
    if (main_selection.get("status") != "completed"
            or set(main_selection.get("selected", {})) != set(SPECIFICATIONS)
            or verified.get("status") != "completed"
            or extension_selection.get("status") != "completed"
            or set(extension_selection.get("selected", {})) != set(METHODS)):
        raise ValueError("Joint freezing requires complete real mainline and extension selections")
    main_inputs, extension_inputs = mainline / "inputs/folds", extension / "inputs"
    for filename in ("panel.csv", "source_panel_manifest.json"):
        if sha256_file(main_inputs / filename) != sha256_file(extension_inputs / filename):
            raise ValueError("Mainline and extension must retain exactly the same development panel and provenance")
    panel = read_json(main_inputs / "source_panel_manifest.json")
    snapshots = [path / SOURCE_MANIFEST_NAME for path in (main_inputs, extension_inputs)
                 if (path / SOURCE_MANIFEST_NAME).is_file()]
    if not snapshots or len({sha256_file(path) for path in snapshots}) != 1:
        raise ValueError("A common exactly bound development snapshot manifest must be retained")
    snapshot = read_json(snapshots[0])
    snapshot_digest = sha256_file(snapshots[0])
    resolved = resolve_panel_provenance(panel, source_manifest=snapshot, source_digest=snapshot_digest)
    origin = resolved["data_origin"]["kind"]
    if origin not in {"market", "synthetic"}:
        raise ValueError("Joint freeze requires verified market or explicitly synthetic origin")
    expected_mode = "research" if origin == "market" else "teaching"
    if (extension_header.get("mode") != expected_mode
            or extension_header.get("synthetic") is not (origin == "synthetic")
            or extension_selection.get("purpose") != expected_mode
            or read_json(extension / "plan.json") != posttraining_plan(teaching=origin == "synthetic")):
        raise ValueError("Market experiments require the full research budget; teaching remains synthetic")
    universe = panel.get("universe_sha256")
    if (not isinstance(universe, str) or re.fullmatch(r"[0-9a-f]{64}", universe) is None
            or universe != snapshot.get("tickers_file_sha256")
            or not isinstance(snapshot.get("tickers"), dict) or len(snapshot["tickers"]) != 50):
        raise ValueError("Joint freeze requires the common registered 50-stock universe")
    producers = {"mainline": _production_record(main_header),
                 "extension": _production_record(extension_header, True)}
    return {
        "origin": origin, "mode": expected_mode, "universe_sha256": universe,
        "development_snapshot_manifest_sha256": snapshot_digest,
        "development_snapshot_run_id": snapshot["run_id"],
        "development_panel_sha256": sha256_file(main_inputs / "panel.csv"),
        "development_panel_manifest_sha256": sha256_file(main_inputs / "source_panel_manifest.json"),
        "mainline_validation_manifest_sha256": manifest_hash(mainline),
        "extension_validation_manifest_sha256": manifest_hash(extension),
        "mainline_selection_sha256": sha256_file(mainline / "selection.json"),
        "extension_selection_sha256": sha256_file(extension / "selection.json"),
        "source_producers": producers,
    }, main_selection, extension_selection


def _rules(mode):
    from .report import REPORT_POLICY

    plan = posttraining_plan(teaching=mode == "teaching")
    # Selected endpoints belong in ``selected``. The rule describes how the
    # fixed eighteen ablations inherit them, without hashing a winner as a rule.
    return {
        "mode": mode, "calendar": "XNYS", "timezone": "America/New_York",
        "feature_groups": {k: list(v) for k, v in FEATURE_GROUPS.items()},
        "development": {"warmup_start": "2015-01-01", "entry_start": "2016-01-01",
                        "end_exclusive": "2024-01-01", "validation_years": [2020, 2021, 2022, 2023]},
        "holdout": {"entry_start": "2024-01-01", "entry_end_exclusive": "2026-01-01",
                    "exit_last_session": "2025-12-31", "allow_internal_cross_year": True,
                    "include_only_complete_holding_periods": True,
                    "parameter_updates": False, "calibration": False, "early_stopping": False},
        "preprocessing": {"clip_quantiles": [.01, .99], "quantile_method": "linear",
                          "ridge_scaler": "StandardScaler; ddof=0", "lightgbm_scaled": False,
                          "mainline_fit_scope": "each legal training split; final all legal development rows",
                          "extension_fit_scope": "A only, shared by all five groups"},
        "mainline": {"validation_plan": validation_plan(), "final_specifications": list(SPECIFICATIONS),
                     "tie_tolerance": 1e-6,
                     "ridge_tie_break": "larger lambda",
                     "lightgbm_tie_break": ["fewer leaves", "more minimum child samples", "fewer trees"],
                     "ridge_alpha": "n_training_rows * lambda_normalized"},
        "extension": {"plan": plan, "splits": [_bounds(year) for year in (2020, 2021, 2022, 2023, None)],
                      "controls": list(CONTROLS), "methods": list(METHODS),
                      "development_seeds": list(DEVELOPMENT_SEEDS), "final_seeds": list(FINAL_SEEDS),
                      "tie_tolerance": 1e-6,
                      "tie_break": ["smaller budget", "larger beta_kl", "smaller learning_rate"],
                      "objectives": {
                          "E-PG": "maximize equal-week expected Rank IC minus mean per-stock Gaussian KL",
                          "E-SPSA": "maximize equal-week expected Rank IC minus mean per-stock Gaussian KL",
                          "C-RANK": "minimize equal-week mean unequal-label-pair logistic loss plus mean per-stock Gaussian KL"},
                      "parameter_count": 15, "fixed_intercept_and_A_scale": True,
                      "initialization": {
                          "model": "Ridge; alpha=n*lambda; independent intercept",
                          "lambda_grid": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1., 10.],
                          "internal_validation": "last complete year of the relevant A or C-SUP interval",
                          "selection": "equal-week Rank IC; ties within 1e-6 choose larger lambda",
                          "d0": "sqrt(equal-week mean of ddof=0 prediction cross-sectional variances on valid A weeks)",
                          "theta0": "beta0/d0", "mu": "b0/d0 + x@theta", "return_prediction": "d0*mu",
                          "C-SUP": "all legal mature A-start to V/test cutoff rows, including internal A/B-crossing labels; A preprocessing"},
                      "reward_mask": "signal eligible_count>=40, then mature finite labeled eligible stocks; at least 2 and nonconstant labels",
                      "kl_reduction": "mean over active stocks, then equal-weight mean over sampled weeks",
                      "pg_score_reduction": "joint log probability sums active stocks; no extra division by stock count",
                      "spsa_noise": "common actions/noise for each positive-negative pair; independent across directions",
                      "initial_scale_minimum_exclusive": 1e-8,
                      "adam": {"beta1": .9, "beta2": .999, "epsilon": 1e-8, "weight_decay": 0},
                      "gradient_clip_norm": 5., "spsa_radius": "0.05 / (iteration+1)**0.101",
                      "spsa_rate": "selected_a / (iteration+10)**0.602",
                      "loo": "other K-1 actions from the same week; fixed-action score gradient",
                      "required_ablations": {"variants": ["E-PG:no_kl", "E-SPSA:no_kl", "E-PG:no_loo"],
                                             "years": [2022, 2023], "seeds": list(DEVELOPMENT_SEEDS),
                                             "count": 18, "budget": "inherit selected method endpoint",
                                             "holdout_enabled": False},
                      "final_fit_count": 17, "failure_policy": "retain failure; no replacement seeds or partial success"},
        "evaluation": {
            "rank_ic": "cross-sectional Spearman; mean ranks for ties; equal weeks",
            "signal_minimum": 40, "active_rank_minimum": 2,
            "common_sample": "prediction independent; eligible + available label; constant target undefined",
            "missing_prediction": "do not delete individual stocks; record invalid predictor/week",
            "mainline_metrics": {"learned": ["rank_ic", "mse"], "B0": ["mse"], "B1": ["rank_ic"]},
            "extension_metrics": ["rank_ic", "mse", "mae"],
            "seed_aggregation": "weekly mean of all seed ICs, then equal-week mean; not a score ensemble",
            "mainline": {"comparison": "L3-R3", "block_length": 4, "repetitions": 2000,
                         "seed": 42, "confidence": .95},
            "extension": {"comparisons": {"H1": "E-PG-C-SUP", "H2": "E-SPSA-C-SUP"},
                          "block_length": 8, "sensitivity_blocks": [4, 13], "repetitions": 5000,
                          "seed": 20261109, "confidence": .975, "correction": "Bonferroni over H1/H2",
                          "support": "C-SUP and all PG/SPSA seeds shared valid weeks; own losses also disclosed"},
            "bootstrap": "PCG64; overlapping noncircular blocks; preserve each contiguous segment length",
            "short_segment_policy": "no interval if any segment shorter than block or resampling structurally degenerate",
            "quantile_method": "linear", "rolling_ic_weeks": 13,
            "coverage": {"denominator": "complete expected XNYS holdout calendar",
                         "unstable": "shared excluded weeks * 20 > expected weeks"},
            "mainline_confirmation": {"mean_difference_strictly_positive": True,
                                      "interval_lower_strictly_positive": True,
                                      "confidence": .95, "positive_entry_years": [2024, 2025],
                                      "maximum_shared_coverage_loss_fraction": .05,
                                      "requires_independent_eligible_test": True},
            "extension_confirmation": {"minimum_ic_difference": .005, "interval_lower_strictly_positive": True,
                                       "positive_entry_years": [2024, 2025], "positive_seeds": 4,
                                       "required_seeds": 5, "mse_tradeoff_ratio_strictly_greater": 1.05}},
        "backtest": {"cost_bps": [0, 10, 25], "minimum_eligible": 40, "top_fraction": .2,
                     "selected_count": "ceil(0.2*N)", "ties": "ticker ascending", "target": "equal weight",
                     "B2": "all signal-eligible stocks equally weighted", "B0_portfolio": False,
                     "execution": "next XNYS open after signal close", "valuation": "adjusted close",
                     "cash_return": 0., "leverage": False, "shorting": False,
                     "cost_equation": "z + c*sum(abs(z*target-pre)) = 1",
                     "initial_and_terminal_costs": True, "terminal": "last complete holding period exit open",
                     "missing_new_open": "leave selected allocation in cash; no substitute or renormalization",
                     "missing_held_quote_or_required_score": "invalid account; retain prefix, no full-period metrics",
                     "test_segments": 1, "seed_aggregation": "account metrics first; no ensemble",
                     "main_table": ["R3", "L3", "B1", "B2"], "main_figure_cost_bps": 10,
                     "cagr_year_days": 365.25, "volatility": "sample ddof=1 close returns times sqrt(252)"},
        "tolerances": {"ridge_restore": {"atol": 1e-12, "rtol": 1e-12},
                       "lightgbm_restore": {"atol": 1e-10, "rtol": 1e-10},
                       "extension_restore": {"atol": 1e-12, "rtol": 1e-12},
                       "extension_rng_and_counts": "exact",
                       "ridge_to_policy": {"atol": 1e-10, "rtol": 1e-8},
                       "cross_hardware_forward_returns": {"atol": 1e-6, "rtol": 1e-4,
                                                          "also_report_rank_changes": True},
                       "accounting": {"atol": 1e-12, "rtol": 1e-12}},
        "report_policy": deepcopy(REPORT_POLICY),
    }


def _protocol(evidence, main_selection, extension_selection, status):
    main_fields = ("model", "feature_group", "candidate_id", "parameters")
    extension_fields = ("method", "configuration", "learning_rate", "beta_kl", "step")
    return {"schema_version": 1, "rules": _rules(evidence["mode"]),
            "selected": {"mainline": {s: {k: deepcopy(r[k]) for k in main_fields}
                                        for s, r in main_selection["selected"].items()},
                         "extension": {s: {k: deepcopy(r[k]) for k in extension_fields}
                                       for s, r in extension_selection["selected"].items()}},
            "development": {k: v for k, v in evidence.items() if k not in {"source_producers"}},
            "holdout_access": {"status": _status(status), "evidence": "researcher_self_declaration",
                               "external_history_independently_attested": False}}


def _freeze_header(evidence, protocol, record):
    _timestamp(record.get("created_utc"))
    _verify_producer(record.get("producer"))
    differences = {name: _environment_differences(value, record["producer"])
                   for name, value in evidence["source_producers"].items()}
    if evidence["origin"] == "market" and any(differences.values()):
        raise ValueError("Market freeze refuses recorded source, dependency, Git or lock drift")
    access = protocol["holdout_access"]["status"]
    return {**evidence, **record, "status": "completed", "holdout_access_status": access,
            "confirmation_eligible": evidence["origin"] == "market" and access == "untouched",
            "holdout_accessed": False, "models_fitted": False,
            "rules_sha256": _digest(protocol["rules"]),
            "protocol_sha256": sha256(_yaml(protocol).encode()).hexdigest(),
            "source_environment_differences": differences,
            "chronology_evidence": "immutable local producer timestamps; not external clock attestation"}


def freeze_protocol(mainline_validation, extension_validation, output_dir, *, holdout_access_status):
    """Freeze verified development winners and full rules; never fit or inspect test data."""
    status = _status(holdout_access_status)
    _outside(output_dir, mainline_validation, extension_validation)
    producer = _producer_record()
    require_complete_execution_identity(producer)
    originals = [manifest_hash(path) for path in (mainline_validation, extension_validation)]
    def build(root):
        main, extension = root / "inputs/mainline_validation", root / "inputs/extension_validation"
        copy_tree(mainline_validation, main)
        copy_tree(extension_validation, extension)
        if [manifest_hash(p) for p in (main, extension)] != originals:
            raise ValueError("Development source changed while retaining it")
        evidence, main_selection, extension_selection = _development(main, extension)
        protocol = _protocol(evidence, main_selection, extension_selection, status)
        current = _producer_record()
        require_complete_execution_identity(current)
        fields = ("source_sha256", "git_commit", "lock_sha256", "python", "dependencies")
        if any(current[name] != producer[name] for name in fields):
            raise ValueError("Execution identity changed while freezing the protocol")
        record = {"created_utc": datetime.now(timezone.utc).isoformat(), "producer": current}
        metadata = _freeze_header(evidence, protocol, record)
        (root / "frozen_protocol.yaml").write_text(_yaml(protocol), encoding="utf-8", newline="\n")
        write_json(root / "freeze_record.json", record)
        return metadata
    return publish(output_dir, FREEZE_KIND, build)


def verify_freeze(freeze_dir):
    """Replay selections and frozen rules from retained evidence, without fitting."""
    root = Path(freeze_dir)
    manifest = verify_bundle(root, FREEZE_KIND)
    main, extension = root / "inputs/mainline_validation", root / "inputs/extension_validation"
    expected_files = ({"inputs/mainline_validation/" + p for p in _files(main)}
                      | {"inputs/extension_validation/" + p for p in _files(extension)}
                      | {"frozen_protocol.yaml", "freeze_record.json"})
    if set(manifest["files"]) != expected_files:
        raise ValueError("Unexpected joint-freeze payload files")
    evidence, main_selection, extension_selection = _development(main, extension)
    protocol = _protocol(evidence, main_selection, extension_selection, manifest.get("holdout_access_status"))
    if (root / "frozen_protocol.yaml").read_text(encoding="utf-8") != _yaml(protocol):
        raise ValueError("Frozen protocol differs from the verified registered rules and selections")
    expected = _freeze_header(evidence, protocol, read_json(root / "freeze_record.json"))
    if {k: v for k, v in manifest.items() if k not in {"schema_version", "artifact_type", "files"}} != expected:
        raise ValueError("Freeze metadata disagrees with its retained evidence")
    return manifest


def _model_header(path, purpose):
    root = Path(path)
    files = _files(root)
    header = read_json(root / "manifest.json")
    if (header.get("purpose") != purpose or header.get("status") != "completed"
            or header.get("final_models_fitted") is not True or header.get("holdout_accessed") is not False
            or files != set(header.get("files", {})) | {"manifest.json"}):
        raise ValueError("Binding requires a complete development-only final-model package")
    return header


def _binding_header(freeze, freeze_digest, mainline, extension, record):
    mainline, extension = Path(mainline), Path(extension)
    main = _model_header(mainline, "final_models")
    extra = _model_header(extension, "posttraining_final")
    verify_final_models(mainline)
    verify_final_posttraining(extension)
    for name, directory, header in (("mainline", mainline, main), ("extension", extension, extra)):
        expected = freeze[name + "_validation_manifest_sha256"]
        if (header.get("source_validation_manifest_sha256") != expected
                or sha256_file(directory / "inputs/source_validation_manifest.json") != expected
                or sha256_file(directory / "inputs/panel.csv") != freeze["development_panel_sha256"]
                or sha256_file(directory / "inputs/source_panel_manifest.json") != freeze["development_panel_manifest_sha256"]
                or sha256_file(directory / "inputs/selection.json") != freeze[name + "_selection_sha256"]):
            raise ValueError("Final models do not descend from this exact frozen development selection")
    if extra.get("mode") != freeze["mode"] or extra.get("synthetic") is not (freeze["origin"] == "synthetic"):
        raise ValueError("Final extension origin or research budget differs from the freeze")
    runtime_paths = [path for path in extra["files"] if path.startswith("runtime/") and path.endswith(".json")]
    if not runtime_paths:
        raise ValueError("Extension final fitting lacks immutable production start evidence")
    starts = {"mainline": _timestamp(main.get("created_utc")),
              "extension": min(_timestamp(read_json(extension / p).get("started_utc")) for p in runtime_paths)}
    cutoff = _timestamp(freeze["created_utc"])
    if any(start < cutoff for start in starts.values()):
        raise ValueError("Final fitting must start after the joint rule freeze; old final models cannot be adopted")
    produced = _timestamp(record.get("created_utc"))
    if any(start > produced for start in starts.values()):
        raise ValueError("Final producer timestamp is later than the model-binding record")
    _verify_producer(record.get("producer"))
    producers = {"mainline": _production_record(main), "extension": _production_record(extra, True)}
    differences = {name: _environment_differences(value, freeze["producer"]) for name, value in producers.items()}
    if any(differences.values()):
        raise ValueError("Final fitting source/environment differs from the frozen producer")
    return {**record, "status": "completed", "origin": freeze["origin"], "mode": freeze["mode"],
            "holdout_access_status": freeze["holdout_access_status"],
            "confirmation_eligible": freeze["confirmation_eligible"],
            "freeze_manifest_sha256": freeze_digest, "rules_sha256": freeze["rules_sha256"],
            "development_panel_sha256": freeze["development_panel_sha256"],
            "development_snapshot_manifest_sha256": freeze["development_snapshot_manifest_sha256"],
            "universe_sha256": freeze["universe_sha256"],
            "mainline_models_manifest_sha256": manifest_hash(mainline),
            "extension_models_manifest_sha256": manifest_hash(extension),
            "final_fit_started_utc": {name: value.isoformat() for name, value in starts.items()},
            "mainline_specifications": list(SPECIFICATIONS),
            "extension_predictors": [{"specification": name, "seed": None} for name in CONTROLS]
            + [{"specification": name, "seed": seed} for name in METHODS for seed in FINAL_SEEDS],
            "source_environment_differences": differences,
            "chronology_evidence": "immutable local producer timestamps; not external clock attestation",
            "models_fitted": False, "holdout_accessed": False}


def bind_final_models(freeze_dir, mainline_models, extension_models, output_dir):
    """Append completed final fits as a new package; leave the rule freeze untouched."""
    _outside(output_dir, freeze_dir, mainline_models, extension_models)
    freeze = verify_freeze(freeze_dir)
    frozen_digest = manifest_hash(freeze_dir)
    originals = [manifest_hash(p) for p in (mainline_models, extension_models)]
    def build(root):
        main, extension = root / "models/mainline", root / "models/extension"
        copy_tree(mainline_models, main)
        copy_tree(extension_models, extension)
        if [manifest_hash(p) for p in (main, extension)] != originals:
            raise ValueError("Final input changed while retaining it")
        record = {"created_utc": datetime.now(timezone.utc).isoformat(), "producer": _producer_record()}
        require_complete_execution_identity(record["producer"])
        metadata = _binding_header(freeze, frozen_digest, main, extension, record)
        write_json(root / "binding_record.json", record)
        return metadata
    return publish(output_dir, BINDING_KIND, build)


def verify_binding(freeze_dir, binding_dir):
    """Verify a portable model append against its explicitly supplied immutable parent."""
    freeze = verify_freeze(freeze_dir)
    root = Path(binding_dir)
    manifest = verify_bundle(root, BINDING_KIND)
    main, extension = root / "models/mainline", root / "models/extension"
    expected_files = ({"models/mainline/" + p for p in _files(main)}
                      | {"models/extension/" + p for p in _files(extension)} | {"binding_record.json"})
    if set(manifest["files"]) != expected_files:
        raise ValueError("Unexpected final-binding payload files")
    expected = _binding_header(freeze, manifest_hash(freeze_dir), main, extension,
                               read_json(root / "binding_record.json"))
    if {k: v for k, v in manifest.items() if k not in {"schema_version", "artifact_type", "files"}} != expected:
        raise ValueError("Model binding differs from its freeze, final packages or producer evidence")
    return manifest
