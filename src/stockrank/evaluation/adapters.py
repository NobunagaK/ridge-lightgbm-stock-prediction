"""Read verified frozen or fold-held-out predictions without fitting or scoring."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from stockrank.baselines import predict_baseline
from stockrank.calendar import weekly_windows
from stockrank.data import sha256_file
from stockrank.panel import SOURCE_MANIFEST_NAME, resolve_panel_provenance
from stockrank.persistence import _read_json
from stockrank.prediction import PREDICTION_SPECIFICATIONS, verify_predictions
from stockrank.splits import TIMEZONE, VALIDATION_YEARS, load_panel
from stockrank.validation import verify_selection
from stockrank.posttraining.artifacts import panel_copy_provenance, read_panel_copy
from stockrank.posttraining.protocol import CONTROLS, METHODS, DEVELOPMENT_SEEDS, FINAL_SEEDS
from stockrank.posttraining.runner import verify_posttraining, verify_posttraining_predictions
from stockrank.posttraining.splits import split_posttraining


PREDICTION_COLUMNS = ["row_id", "specification", "seed", "score_norm", "y_pred_return",
                      "eligible", "status"]


@dataclass(frozen=True)
class EvaluationInput:
    """Audited source data plus an independent, complete expected weekly calendar."""

    panel: pd.DataFrame
    predictions: pd.DataFrame
    calendar: pd.DataFrame
    purpose: str
    origin: str
    provenance: dict


def _read_csv(path):
    return pd.read_csv(path, converters={name: lambda value: float(value or "nan")
                                        for name in ("prediction", "score_norm", "y_pred_return")})


def _bound(root, manifest, relative):
    if not isinstance(relative, str) or relative not in manifest.get("files", {}):
        raise ValueError("Evaluation source must be a manifest-covered file")
    path = root / relative
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError("Evaluation source file escapes its retained artifact")
    return path


def _origin(root, manifest, panel_manifest_path, snapshot_path=None):
    panel_manifest = _read_json(_bound(root, manifest, panel_manifest_path))
    snapshot, digest = None, None
    if snapshot_path is not None and snapshot_path in manifest["files"]:
        source = _bound(root, manifest, snapshot_path)
        snapshot, digest = _read_json(source), sha256_file(source)
    resolved = resolve_panel_provenance(panel_manifest, source_manifest=snapshot, source_digest=digest)
    return resolved["data_origin"]


@lru_cache(maxsize=2)
def _expected_calendar(purpose):
    first_year = 2016 if purpose == "in_sample" else 2020
    start = pd.Timestamp(f"{first_year}-01-01", tz=TIMEZONE).tz_convert("UTC")
    end = pd.Timestamp("2024-01-01", tz=TIMEZONE).tz_convert("UTC")
    # The extra dates are exchange-calendar queries, never price/label access.
    windows = weekly_windows(f"{first_year - 1}-12-01", "2024-01-01")
    windows = windows.loc[windows.entry_time.ge(start) & windows.entry_time.lt(end)].copy()
    return pd.DataFrame({"signal_session": windows.signal_session.to_numpy(),
                         "entry_year": windows.entry_session.dt.year.to_numpy(dtype=int)})


def _roster(family, source_kind):
    if family == "mainline":
        return [{"specification": spec, "seed": None} for spec in PREDICTION_SPECIFICATIONS]
    seeds = FINAL_SEEDS if source_kind == "predictions" else DEVELOPMENT_SEEDS
    return ([{"specification": spec, "seed": None} for spec in CONTROLS]
            + [{"specification": spec, "seed": seed} for spec in METHODS for seed in seeds])


def _policies(family):
    if family == "mainline":
        return {spec: (["mse"] if spec == "B0" else ["rank_ic"] if spec == "B1"
                       else ["rank_ic", "mse"]) for spec in PREDICTION_SPECIFICATIONS}
    return {spec: ["rank_ic", "mse", "mae"] for spec in (*CONTROLS, *METHODS)}


def _canonical(rows, specification, seed, scores, returns=None):
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(rows),):
        raise ValueError("Source predictions must match every original panel row")
    if returns is None:
        returns = values if specification != "B1" else np.full(len(rows), np.nan)
    return pd.DataFrame({"row_id": rows.row_id.to_numpy(), "specification": specification,
                         "seed": pd.Series([seed] * len(rows), dtype=object),
                         "score_norm": values, "y_pred_return": np.asarray(returns, dtype=np.float64),
                         "eligible": rows.eligible.to_numpy(dtype=bool),
                         "status": np.where(rows.eligible, "ok", "signal_ineligible")})


def _mainline_predictions(root):
    manifest = verify_predictions(root)
    if set(manifest["specifications"]) != set(PREDICTION_SPECIFICATIONS):
        raise ValueError("Mainline evaluation requires all six learning models and B0/B1")
    panel = load_panel(_bound(root, manifest, "inputs/panel.csv"))
    saved = _read_csv(_bound(root, manifest, "predictions.csv"))
    frames = []
    for spec in PREDICTION_SPECIFICATIONS:
        part = saved.loc[saved.specification.eq(spec)]
        if part.row_id.tolist() != panel.row_id.tolist():
            raise ValueError("Mainline predictions are not aligned to their source panel")
        frames.append(_canonical(panel, spec, None, part.prediction.to_numpy()))
    origin = _origin(root, manifest, "inputs/source_panel_manifest.json",
                     "inputs/" + SOURCE_MANIFEST_NAME)
    return panel, frames, manifest, origin, {
        "model_manifest_sha256": manifest["source_model_manifest_sha256"],
        "source_role": "frozen_models_on_development_history",
        "selection_scope": "final_models_fitted_on_development_history; not_out_of_sample",
    }


def _mainline_validation(root):
    # verify_selection already verifies the entire 192-fit bundle and six winners.
    selection = verify_selection(root)
    manifest = _read_json(root / "manifest.json")
    source = load_panel(_bound(root, manifest, "inputs/folds/panel.csv"))
    trials = _read_json(_bound(root, manifest, "trials.json"))
    rows_by_year = {}
    for year in VALIDATION_YEARS:
        start, end = (pd.Timestamp(f"{y}-01-01", tz=TIMEZONE).tz_convert("UTC") for y in (year, year + 1))
        # This is the source validator's exact full-cross-section OOF row contract.
        # Its excluded boundary weeks stay absent, visible in the independent calendar.
        rows_by_year[year] = source.loc[source.entry_time.ge(start) & source.entry_time.lt(end)
                                       & source.exit_time.lt(end)].copy().reset_index(drop=True)
    frames, evidence = [], []
    for spec, winner in selection["selected"].items():
        for year in VALIDATION_YEARS:
            selected = [trial for trial in trials if trial["model"] == winner["model"]
                        and trial["feature_group"] == winner["feature_group"]
                        and trial["candidate_id"] == winner["candidate_id"]
                        and trial["validation_year"] == year]
            if len(selected) != 1 or selected[0]["status"] != "completed":
                raise ValueError("Selected mainline model requires one authentic completed trial per fold")
            trial, rows = selected[0], rows_by_year[year]
            path = trial["predictions_path"]
            saved = _read_csv(_bound(root, manifest, path))
            if saved.row_id.tolist() != rows.row_id.tolist():
                raise ValueError("Selected OOF predictions disagree with their validation rows")
            frames.append(_canonical(rows, spec, None, saved.prediction.to_numpy()))
            evidence.append({"specification": spec, "validation_year": year,
                             "trial_id": trial["trial_id"], "predictions_path": path})
    panel = pd.concat(rows_by_year.values(), ignore_index=True)
    for spec in ("B0", "B1"):
        baseline = predict_baseline(panel, spec)
        frames.append(_canonical(panel, spec, None, baseline.prediction.to_numpy()))
    origin = _origin(root, manifest, "inputs/folds/source_panel_manifest.json",
                     "inputs/folds/" + SOURCE_MANIFEST_NAME)
    return panel, frames, manifest, origin, {
        "source_role": "selected_mainline_fold_held_out_predictions",
        "selection_scope": "V1-V4 used for global candidate selection; not_an_independent_test",
        "selection_sha256": sha256_file(root / "selection.json"), "selected_sources": evidence,
        "baseline_source": "fixed B0/B1 signal formulas on the same OOF panel",
    }


def _posttraining_predictions(root):
    manifest = verify_posttraining_predictions(root)
    panel = read_panel_copy(root)
    saved = _read_csv(_bound(root, manifest, "predictions.csv"))
    frames = []
    for identity in _roster("posttraining", "predictions"):
        spec, seed = identity["specification"], identity["seed"]
        selected = saved.specification.eq(spec) & (saved.seed.isna() if seed is None else saved.seed.eq(seed))
        part = saved.loc[selected]
        if part.row_id.tolist() != panel.row_id.tolist():
            raise ValueError("Post-training predictors do not preserve their full source rows")
        frames.append(_canonical(panel, spec, seed, part.score_norm.to_numpy(), part.y_pred_return.to_numpy()))
    origin = panel_copy_provenance(root)["data_origin"]
    return panel, frames, manifest, origin, {
        "source_role": "frozen_final_A_B_predictors_on_development_history",
        "selection_scope": "final_A_B_models_on_development_history; not_out_of_sample",
        "model_manifest_sha256": manifest["source_models_manifest_sha256"],
    }


def _posttraining_validation(root):
    manifest = verify_posttraining(root)
    if manifest["status"] != "completed":
        raise ValueError("Post-training evaluation requires a completed globally selected development run")
    source = read_panel_copy(root)
    selection = _read_json(_bound(root, manifest, "selection.json"))
    trials = _read_json(_bound(root, manifest, "trials.json"))
    rows_by_year = {year: split_posttraining(source, year).validation for year in VALIDATION_YEARS}
    frames, evidence = [], []
    for year, rows in rows_by_year.items():
        for spec in CONTROLS:
            path = f"folds/{year}/{spec}/predictions.csv"
            saved = _read_csv(_bound(root, manifest, path))
            if saved.row_id.tolist() != rows.row_id.tolist():
                raise ValueError("Post-training control predictions disagree with their original fold")
            frames.append(_canonical(rows, spec, None, saved.score_norm.to_numpy(), saved.y_pred_return.to_numpy()))
            evidence.append({"specification": spec, "seed": None, "validation_year": year,
                             "predictions_path": path})
        for spec in METHODS:
            winner = selection["selected"][spec]
            for seed in DEVELOPMENT_SEEDS:
                selected = [trial for trial in trials if trial["method"] == spec
                            and trial["configuration"] == winner["configuration"]
                            and trial["validation_year"] == year and trial["seed"] == seed]
                if len(selected) != 1:
                    raise ValueError("Post-training winner requires every registered fold and seed")
                trial = selected[0]
                nodes = [node for node in trial["nodes"] if node["step"] == winner["step"]]
                if len(nodes) != 1 or nodes[0]["status"] != "valid":
                    raise ValueError("Post-training winner has no valid retained selected-budget node")
                path = nodes[0]["predictions_path"]
                saved = _read_csv(_bound(root, manifest, path))
                if saved.row_id.tolist() != rows.row_id.tolist():
                    raise ValueError("Post-training selected node differs from its fold rows")
                frames.append(_canonical(rows, spec, seed, saved.score_norm.to_numpy(), saved.y_pred_return.to_numpy()))
                evidence.append({"specification": spec, "seed": seed, "validation_year": year,
                                 "trial_id": trial["trial_id"], "step": winner["step"], "predictions_path": path})
    origin = panel_copy_provenance(root)["data_origin"]
    return pd.concat(rows_by_year.values(), ignore_index=True), frames, manifest, origin, {
        "source_role": "selected_posttraining_fold_held_out_predictions",
        "selection_scope": "V1-V4 used for global configuration_and_budget_selection; not_an_independent_test",
        "selection_sha256": sha256_file(root / "selection.json"), "selected_sources": evidence,
        "label_policy": "each fold's exit/maturity/availability strictly before its validation end",
    }


def load_evaluation_input(family, source_kind, path) -> EvaluationInput:
    """Load one complete registered source, without changing its files or models.

    Frozen development predictions are in-sample diagnostics. Selected OOF rows
    remain development-validation evidence, not an independent final test.
    """
    loaders = {("mainline", "predictions"): _mainline_predictions,
               ("mainline", "validation"): _mainline_validation,
               ("posttraining", "predictions"): _posttraining_predictions,
               ("posttraining", "validation"): _posttraining_validation}
    if not isinstance(family, str) or not isinstance(source_kind, str) or (family, source_kind) not in loaders:
        raise ValueError("Expected mainline/posttraining and predictions/validation")
    root = Path(path).resolve()
    panel, frames, manifest, origin, details = loaders[(family, source_kind)](root)
    if manifest.get("holdout_accessed") is not False:
        raise ValueError("Stage 5 development adapters cannot authorize holdout data")
    purpose = "in_sample" if source_kind == "predictions" else "development_validation"
    predictions = pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS]
    predictions["seed"] = pd.Series([None if pd.isna(seed) else int(seed)
                                     for seed in predictions.seed], dtype=object)
    if predictions.duplicated(["row_id", "specification", "seed"]).any():
        raise ValueError("Duplicated evaluation prediction identities")
    roster = _roster(family, source_kind)
    if len(predictions) != len(panel) * len(roster):
        raise ValueError("Incomplete evaluation predictor roster")
    # Frozen packages can legitimately retain 2015 warm-up signals. Verify their
    # complete predictions first, then apply the same entry-period mask to all.
    warmup = panel.entry_session.dt.year.lt(2016)
    if source_kind != "predictions" and warmup.any():
        raise ValueError("Development validation cannot include warm-up entries")
    details.update(excluded_warmup_rows=int(warmup.sum()),
                   excluded_warmup_weeks=int(panel.loc[warmup, "signal_session"].nunique()))
    panel = panel.loc[~warmup].copy(deep=True)
    predictions = predictions.loc[predictions.row_id.isin(panel.row_id)].reset_index(drop=True)
    calendar = _expected_calendar(purpose).copy(deep=True)
    if panel.row_id.duplicated().any() or not panel.signal_session.isin(calendar.signal_session).all():
        raise ValueError("Evaluation panel contains duplicate rows or signals outside its registered calendar")
    by_session = calendar.set_index("signal_session").entry_year
    if not panel.entry_session.dt.year.eq(panel.signal_session.map(by_session)).all():
        raise ValueError("Evaluation entry years disagree with the independent XNYS calendar")
    panel = panel.reset_index(drop=True)
    panel["entry_year"] = panel.entry_session.dt.year
    return EvaluationInput(panel, predictions, calendar, purpose, origin["kind"], {
        "family": family, "source_kind": source_kind, "source_manifest_sha256": sha256_file(root / "manifest.json"),
        "source_purpose": manifest["purpose"], "source_origin": origin,
        "roster": roster, "seed_count": 0 if family == "mainline" else (5 if source_kind == "predictions" else 3),
        "metric_policies": _policies(family), "calendar": "XNYS",
        "entry_years": list(range(2016 if purpose == "in_sample" else 2020, 2024)),
        "holdout_accessed": False, **details,
    })
