"""Nested supervised initialization and the fully trained, A-transform Ridge control."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np
import pandas as pd

from stockrank.data import _error
from stockrank.features import FEATURES
from stockrank.metrics import build_evaluation_mask, evaluate_predictions
from stockrank.models import _parameters, candidate_grid, fit_model
from stockrank.preprocessing import FoldPreprocessor
from stockrank.splits import validate_panel
from stockrank.validation import select_candidate
from stockrank.posttraining.policy import LinearPolicy
from stockrank.posttraining.rewards import weeks_from_panel
from stockrank.posttraining.splits import PosttrainingSplit, _bounds, _internal_windows, _midnight


class InitializationError(ValueError):
    """A failed internal search retains all eight candidate records for the runner."""

    def __init__(self, message, selection):
        super().__init__(message)
        self.selection = deepcopy(selection)


def transformed_panel(rows: pd.DataFrame, preprocessor: FoldPreprocessor) -> pd.DataFrame:
    """Transform signal-eligible rows only; preserve every input position and index."""
    if (not isinstance(rows, pd.DataFrame) or not rows.columns.is_unique
            or "eligible" not in rows or not set(FEATURES).issubset(rows.columns)):
        raise ValueError("Expected a complete signal panel with F3 columns and eligibility")
    if not isinstance(preprocessor, FoldPreprocessor) or preprocessor.feature_names != FEATURES:
        raise ValueError("Post-training requires the frozen fifteen-feature F3 preprocessor")
    if not rows.eligible.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("eligible must contain explicit boolean signal flags")
    eligible = rows.eligible.to_numpy(dtype=bool)
    values = np.full((len(rows), len(FEATURES)), np.nan, dtype=np.float64)
    if eligible.any():
        values[eligible] = preprocessor.transform(rows.loc[eligible], model="ridge").to_numpy(dtype=np.float64)
    return pd.DataFrame(values, index=rows.index.copy(), columns=list(FEATURES))


def _supervised(rows):
    return rows.loc[rows.eligible & np.isfinite(rows.label)].copy()


def _digest(rows):
    # Keep the established reference fingerprint readable for existing packages.
    columns = ["row_id", "entry_time", "exit_time", "label_available_time", "eligible", "label", *FEATURES]
    return hashlib.sha256(rows.loc[:, columns].to_csv(
        index=False, float_format="%.17g", lineterminator="\n").encode("utf-8")).hexdigest()


def _interval(split, role):
    if not isinstance(split, PosttrainingSplit):
        raise ValueError("Expected a registered PosttrainingSplit")
    expected = _bounds(split.metadata.get("validation_year"))
    if any(split.metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Post-training split boundaries disagree with the registered A/B/V schedule")
    rows = getattr(split, role)
    if rows.empty:
        raise ValueError(f"The {role} interval is empty")
    rows = validate_panel(rows)
    start, end = pd.Timestamp(expected[role + "_start"]), pd.Timestamp(expected[role + "_end"])
    if not (rows.entry_time.ge(start) & rows.entry_time.lt(end)).all():
        raise ValueError(f"Rows fall outside the registered {role} interval")
    available = rows.label_available
    if (available & (rows.exit_time.ge(end) | rows.label_maturity_time.ge(end)
                     | rows.label_available_time.ge(end))).any():
        raise ValueError(f"The {role} interval contains outcomes not mature before its cutoff")
    return rows, expected


def _weekly_signature(weekly, validation_year):
    """Check dates and prediction-independent weekly evidence, without fitting."""
    signature = []
    for row in weekly:
        session = row.get("signal_session")
        if not isinstance(session, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", session) is None:
            raise ValueError("Internal weekly evidence requires ISO signal dates")
        try:
            timestamp = pd.Timestamp(session)
        except ValueError as exc:
            raise ValueError("Invalid internal weekly signal date") from exc
        if timestamp >= pd.Timestamp(f"{validation_year + 1}-01-01"):
            raise ValueError("Internal weekly evidence reaches beyond its validation cutoff")
        counts = [row.get(name) for name in ("source_count", "eligible_count", "labeled_count",
                                             "missing_label_count")]
        if (any(type(value) is not int or value < 0 for value in counts)
                or not 0 <= counts[2] <= counts[1] <= counts[0]
                or counts[3] != counts[1] - counts[2]
                or type(row.get("common_rank_eligible")) is not bool
                or type(row.get("prediction_constant")) is not bool):
            raise ValueError("Invalid internal weekly sample counts or eligibility flags")
        common = row["common_rank_eligible"]
        if common:
            if counts[1] < 40 or counts[2] < 2 or row.get("rank_status") not in {"ok", "constant_prediction"}:
                raise ValueError("Internal rank evidence disagrees with the shared sample gate")
        elif row.get("rank_status") not in {"below_minimum_stocks", "insufficient_labels", "constant_target"}:
            raise ValueError("Invalid prediction-independent rank exclusion")
        if row["rank_status"] == "ok":
            value = row.get("rank_ic")
            if type(value) not in {int, float} or not np.isfinite(value) or not -1 <= value <= 1:
                raise ValueError("Internal Rank IC must be finite and lie in [-1, 1]")
        elif row.get("rank_ic") is not None:
            raise ValueError("Undefined internal Rank IC must remain null")
        signature.append((session, *counts, row["common_rank_eligible"],
                          row.get("missing_label_reasons"), row.get("mse_status")))
    dates = [row[0] for row in signature]
    if len(set(dates)) != len(dates) or dates != sorted(dates):
        raise ValueError("Internal weekly evidence must contain unique chronological weeks")
    return signature


def _validate_selection(selection):
    if (not isinstance(selection, dict) or selection.get("purpose") != "posttraining_internal_selection"
            or selection.get("status") != "completed" or selection.get("tie_tolerance") != 1e-6
            or selection.get("score") != "equal_weight_mean_weekly_rank_ic"):
        raise ValueError("Reference requires a completed registered internal Ridge selection")
    candidates = selection.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 8:
        raise ValueError("Internal selection must retain all eight Ridge candidates")
    year = selection.get("internal_validation_year")
    if type(year) is not int or not 2017 <= year <= 2023:
        raise ValueError("Invalid internal validation year")
    hashes = ("train_inputs_sha256", "validation_inputs_sha256")
    if any(name in selection for name in hashes):
        for name in hashes:
            if not isinstance(selection.get(name), str) or re.fullmatch(r"[0-9a-f]{64}", selection[name]) is None:
                raise ValueError("Internal selection must bind both exact input row hashes")
    signatures = []
    for candidate, registered in zip(candidates, candidate_grid("ridge")):
        if (candidate.get("candidate_id") != registered["candidate_id"]
                or _parameters("ridge", candidate.get("parameters")) != registered["parameters"]
                or candidate.get("status") not in {"valid", "invalid", "failed"}):
            raise ValueError("Internal Ridge candidate differs from the registered grid")
        weekly = candidate.get("weekly_metrics")
        if not isinstance(weekly, list):
            raise ValueError("Internal candidate must retain its weekly metric records")
        signature = _weekly_signature(weekly, year)
        if candidate["status"] in {"valid", "invalid"}:
            if (not signature or sum(row[1] for row in signature) != selection["validation_rows"]
                    or candidate.get("train_rows") != selection["train_rows"]
                    or candidate.get("validation_rows") != selection["validation_rows"]):
                raise ValueError("Internal candidate does not retain the complete validation panel")
            signatures.append(signature)
        if candidate["status"] == "valid":
            valid = [row for row in weekly if row["common_rank_eligible"]]
            if (not valid or any(row["rank_status"] != "ok" or row["rank_ic"] is None for row in valid)
                    or any(row["prediction_constant"] for row in valid)):
                raise ValueError("A selected candidate needs nonconstant predictions on every common week")
            mean = float(np.mean([row["rank_ic"] for row in valid]))
            if (not np.isfinite(mean) or candidate.get("defined_rank_weeks") != len(valid)
                    or not np.isclose(candidate.get("mean_rank_ic"), mean, rtol=1e-12, atol=1e-12)):
                raise ValueError("Internal candidate score disagrees with its weekly metrics")
        elif candidate.get("mean_rank_ic") is not None:
            raise ValueError("An invalid or failed candidate cannot retain a selectable score")
    if not signatures or any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError("Internal candidates must use identical complete weeks and common samples")
    processor = FoldPreprocessor.from_dict(selection["preprocessor"])
    if processor.feature_names != FEATURES:
        raise ValueError("Internal selection preprocessing must retain all fifteen features")
    counts = {"attempted": sum(c["ridge_fit_attempted"] is True for c in candidates),
              "succeeded": sum(c["ridge_fit_succeeded"] is True for c in candidates)}
    if counts != selection.get("ridge_fit_count") or counts["attempted"] != 8:
        raise ValueError("Internal Ridge fitting counts disagree with candidate records")
    for candidate in candidates:
        calls = candidate["validation_rank_ic_calls"]
        if calls is not None and (type(calls) is not int or calls < 0):
            raise ValueError("Internal Rank IC call counts must be nonnegative integers or explicitly unknown")
        if candidate["status"] in {"valid", "invalid"}:
            expected_calls = sum(row["rank_status"] == "ok" for row in candidate["weekly_metrics"])
            if not candidate["ridge_fit_succeeded"] or calls != expected_calls:
                raise ValueError("Internal metric calls or fit status disagree with retained weekly metrics")
    if (selection.get("validation_rank_ic_calls_known") != sum(c["validation_rank_ic_calls"] or 0 for c in candidates)
            or selection.get("validation_rank_ic_calls_unknown_trials") != [c["candidate_id"] for c in candidates
                                                                          if c["validation_rank_ic_calls"] is None]):
        raise ValueError("Internal validation computation ledger disagrees with its candidates")
    winner = select_candidate("ridge", candidates)
    if winner is None or selection.get("selected") != winner:
        raise ValueError("Internal winner disagrees with the registered tie-breaking rule")


@dataclass(frozen=True)
class Reference:
    """Frozen A initialization or C-SUP reference; current trained theta lives separately."""

    preprocessor: FoldPreprocessor
    policy: LinearPolicy
    selection: dict
    metadata: dict

    def __post_init__(self):
        if (not isinstance(self.preprocessor, FoldPreprocessor)
                or self.preprocessor.feature_names != FEATURES or not isinstance(self.policy, LinearPolicy)
                or self.policy.theta.shape != (len(FEATURES),)
                or not np.array_equal(self.policy.theta, self.policy.theta0) or self.policy.sigma != .30):
            raise ValueError("Reference must contain frozen F3 preprocessing and its initial linear policy")
        selection, metadata = deepcopy(self.selection), deepcopy(self.metadata)
        try:
            json.dumps({"selection": selection, "metadata": metadata}, allow_nan=False)
            _validate_selection(selection)
            boundaries = _bounds(metadata["validation_year"])
            if any(metadata.get(key) != value for key, value in boundaries.items()):
                raise ValueError("Reference temporal boundaries differ from the registered A/B/V schedule")
            if (metadata["role"] not in {"A_reference", "C_SUP"}
                    or metadata["feature_names"] != list(FEATURES)
                    or type(metadata["train_rows"]) is not int or metadata["train_rows"] <= 0
                    or metadata["preprocessor_training_rows"] != self.preprocessor.training_rows
                    or metadata["holdout_accessed"] is not False
                    or metadata["d0"] != self.policy.d0 or metadata["b0"] != self.policy.b0
                    or len(metadata["beta0"]) != len(FEATURES)
                    or not np.allclose(metadata["beta0"], self.policy.d0 * self.policy.theta, rtol=1e-12, atol=1e-12)
                    or metadata["effective_params"]["alpha"] != (
                        metadata["train_rows"] * selection["selected"]["parameters"]["lambda_normalized"])):
                raise ValueError("Reference provenance and frozen state disagree")
            if metadata["role"] == "A_reference" and metadata["train_rows"] != self.preprocessor.training_rows:
                raise ValueError("A preprocessing must be fitted on the same mature supervised rows as Ridge")
            internal_processor = FoldPreprocessor.from_dict(selection["preprocessor"])
            expected_year = boundaries[("a" if metadata["role"] == "A_reference" else "c_sup")
                                       + "_internal_validation_year"]
            if (selection["internal_validation_year"] != expected_year
                    or metadata["internal_validation_year"] != expected_year
                    or selection["train_start"] != _midnight(2016).isoformat()
                    or selection["train_cutoff"] != _midnight(expected_year).isoformat()
                    or selection["validation_end"] != _midnight(expected_year + 1).isoformat()):
                raise ValueError("Reference internal selection uses an incompatible time window")
            if metadata["role"] == "A_reference":
                if internal_processor.training_rows != selection["train_rows"]:
                    raise ValueError("A internal preprocessing must use only its internal training rows")
            elif internal_processor != self.preprocessor:
                raise ValueError("C-SUP internal selection must reuse the same frozen A preprocessing")
            expected_fit_count = {key: value + 1 for key, value in selection["ridge_fit_count"].items()}
            unknown = selection["validation_rank_ic_calls_unknown_trials"]
            known = selection["validation_rank_ic_calls_known"]
            if (metadata["ridge_fit_count"] != expected_fit_count
                    or metadata["internal_validation_rank_ic_calls"] != (None if unknown else known)
                    or metadata["internal_validation_rank_ic_calls_known"] != known
                    or metadata["internal_validation_rank_ic_calls_unknown_trials"] != unknown):
                raise ValueError("Reference computation counts disagree with its internal search and final refit")
            scale_rows = metadata["d0_weekly_variances"]
            if (not isinstance(scale_rows, list) or not scale_rows
                    or metadata["d0_weeks"] != len(scale_rows)
                    or len({r["signal_session"] for r in scale_rows}) != len(scale_rows)
                    or any(type(r["n_active"]) is not int or r["n_active"] < 2
                           or type(r["variance"]) not in {float, int} or r["variance"] < 0 for r in scale_rows)
                    or not np.isclose(metadata["d0"], np.sqrt(np.mean([r["variance"] for r in scale_rows])),
                                      atol=1e-15, rtol=1e-12)):
                raise ValueError("Reference d0 disagrees with its equal-week A variance records")
            for name in ("a_inputs_sha256", "fit_inputs_sha256"):
                if not isinstance(metadata[name], str) or re.fullmatch("[0-9a-f]{64}", metadata[name]) is None:
                    raise ValueError("Reference inputs require a retained SHA-256 fingerprint")
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid reference metadata or selection") from exc
        object.__setattr__(self, "selection", selection)
        object.__setattr__(self, "metadata", metadata)

    def to_dict(self):
        return {"schema": "stockrank.posttraining.reference", "schema_version": 1,
                "preprocessor": self.preprocessor.to_dict(), "policy": self.policy.to_dict(),
                "selection": deepcopy(self.selection), "metadata": deepcopy(self.metadata)}

    @classmethod
    def from_dict(cls, state):
        if (not isinstance(state, dict)
                or set(state) != {"schema", "schema_version", "preprocessor", "policy", "selection", "metadata"}
                or state["schema"] != "stockrank.posttraining.reference"
                or type(state["schema_version"]) is not int or state["schema_version"] != 1):
            raise ValueError("Unsupported post-training reference schema")
        return cls(FoldPreprocessor.from_dict(state["preprocessor"]), LinearPolicy.from_dict(state["policy"]),
                   state["selection"], state["metadata"])


def _select(rows, validation_year, *, preprocessor=None):
    start, split_at, end = _midnight(2016), _midnight(validation_year), _midnight(validation_year + 1)
    windows = _internal_windows(rows, validation_year)
    training, validation = windows["train"], windows["validation"]
    supervised = _supervised(training)
    if supervised.empty or validation.empty:
        raise ValueError("Internal Ridge selection requires nonempty training and validation intervals")
    processor = preprocessor or FoldPreprocessor.fit(supervised, FEATURES)
    x_train = processor.transform(supervised, model="ridge")
    x_valid = transformed_panel(validation, processor)
    candidates = []
    for candidate in candidate_grid("ridge"):
        record = {**candidate, "status": "failed", "mean_rank_ic": None,
                  "defined_rank_weeks": 0, "weekly_metrics": [], "reasons": [],
                  "train_rows": len(supervised), "validation_rows": len(validation),
                  "ridge_fit_attempted": True, "ridge_fit_succeeded": False,
                  "validation_rank_ic_calls": 0}
        try:
            fitted = fit_model("ridge", candidate["parameters"], x_train, supervised.label)
            record["ridge_fit_succeeded"] = True
            predictions = np.full(len(validation), np.nan)
            eligible = validation.eligible.to_numpy(dtype=bool)
            predictions[eligible] = fitted.predict(x_valid.loc[eligible])
            # The existing evaluator cannot return a partial count on an exception.
            # Mark that case unknown instead of inventing zero actual computation.
            record["validation_rank_ic_calls"] = None
            metrics = evaluate_predictions(validation, predictions)
            record["validation_rank_ic_calls"] = int(metrics.rank_status.eq("ok").sum())
            record["effective_params"] = fitted.effective_params
            for row in metrics.to_dict(orient="records"):
                row["signal_session"] = pd.Timestamp(row["signal_session"]).date().isoformat()
                row = {key: (None if isinstance(value, float) and not np.isfinite(value) else value)
                       for key, value in row.items()}
                record["weekly_metrics"].append(row)
            common = metrics.loc[metrics.common_rank_eligible]
            if common.empty:
                record["reasons"].append("no_common_rank_weeks")
            if common.prediction_constant.any():
                record["reasons"].append("constant_predictions_in_common_week")
            if common.rank_ic.isna().any():
                record["reasons"].append("undefined_rank_ic")
            record["defined_rank_weeks"] = int(common.rank_ic.notna().sum())
            record["status"] = "invalid" if record["reasons"] else "valid"
            if record["status"] == "valid":
                record["mean_rank_ic"] = float(common.rank_ic.mean())
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = _error(exc)
            record["mean_rank_ic"] = None
        candidates.append(record)
    winner = select_candidate("ridge", candidates)
    result = {
        "purpose": "posttraining_internal_selection", "status": "completed" if winner else "failed",
        "score": "equal_weight_mean_weekly_rank_ic", "tie_tolerance": 1e-6,
        "internal_validation_year": int(validation_year), "train_start": start.isoformat(),
        "train_cutoff": split_at.isoformat(), "validation_end": end.isoformat(),
        "train_rows": len(supervised), "validation_rows": len(validation),
        "train_inputs_sha256": _digest(supervised), "validation_inputs_sha256": _digest(validation),
        "preprocessor": processor.to_dict(), "candidates": candidates,
        "selected": deepcopy(winner),
        "ridge_fit_count": {"attempted": len(candidates),
                            "succeeded": sum(c["ridge_fit_succeeded"] for c in candidates)},
        "validation_rank_ic_calls_known": sum(c["validation_rank_ic_calls"] or 0 for c in candidates),
        "validation_rank_ic_calls_unknown_trials": [c["candidate_id"] for c in candidates
                                                   if c["validation_rank_ic_calls"] is None],
    }
    if winner is None:
        raise InitializationError("No valid internal Ridge candidate; inspect retained eight-candidate selection", result)
    _validate_selection(result)
    return result


def _assemble(rows, boundaries, processor, selection, fitted, d0, d0_records, a_digest, role):
    beta, b0 = fitted.estimator.coef_.copy(), float(fitted.estimator.intercept_)
    policy = LinearPolicy(beta / d0, beta / d0, b0, d0)
    supervised = _supervised(rows)
    transformed = processor.transform(supervised, model="ridge")
    expected = fitted.predict(transformed)
    transferred = policy.predict_returns(transformed.to_numpy())
    if not np.allclose(transferred, expected, atol=1e-10, rtol=1e-8):
        raise ValueError("Ridge coefficient transfer does not reproduce the official fitted predictor")
    metadata = {
        "role": role, **boundaries, "feature_names": list(FEATURES),
        "train_rows": len(supervised), "preprocessor_training_rows": processor.training_rows,
        "internal_validation_year": selection["internal_validation_year"],
        "effective_params": fitted.effective_params, "library_version": fitted.library_version,
        "beta0": beta.tolist(), "b0": b0, "d0": float(d0),
        "d0_source": "A_common_rank_weeks_ddof0_equal_week_rms",
        "d0_weekly_variances": deepcopy(d0_records), "d0_weeks": len(d0_records),
        "max_transfer_prediction_error": float(np.max(np.abs(transferred - expected))),
        "transfer_tolerance": {"atol": 1e-10, "rtol": 1e-8},
        "a_inputs_sha256": a_digest, "fit_inputs_sha256": _digest(supervised),
        "ridge_fit_count": {"attempted": selection["ridge_fit_count"]["attempted"] + 1,
                            "succeeded": selection["ridge_fit_count"]["succeeded"] + 1},
        "internal_validation_rank_ic_calls": (None if selection["validation_rank_ic_calls_unknown_trials"]
                                               else selection["validation_rank_ic_calls_known"]),
        "internal_validation_rank_ic_calls_known": selection["validation_rank_ic_calls_known"],
        "internal_validation_rank_ic_calls_unknown_trials": selection["validation_rank_ic_calls_unknown_trials"],
        "holdout_accessed": False,
    }
    return Reference(processor, policy, selection, metadata)


def fit_reference(split: PosttrainingSplit) -> Reference:
    """Choose lambda inside A, refit all legal A rows and freeze its score scale."""
    rows, boundaries = _interval(split, "a")
    selection = _select(rows, boundaries["a_internal_validation_year"])
    training = _supervised(rows)
    processor = FoldPreprocessor.fit(training, FEATURES)
    fitted = fit_model("ridge", selection["selected"]["parameters"],
                       processor.transform(training, model="ridge"), training.label)
    transformed = transformed_panel(rows, processor)
    weeks = weeks_from_panel(rows, transformed)
    if not weeks:
        raise ValueError("A has no common-evaluable weeks for the frozen reference scale")
    d0_records = []
    for week in weeks:
        scores = fitted.predict(pd.DataFrame(week.x, columns=list(FEATURES)))
        variance = float(np.var(scores, ddof=0))
        d0_records.append({"signal_session": week.key, "n_active": len(week.y), "variance": variance})
    d0 = float(np.sqrt(np.mean([row["variance"] for row in d0_records])))
    if not np.isfinite(d0) or d0 <= 1e-8:
        raise ValueError("Degenerate A initialization: d0 must be finite and exceed 1e-8")
    return _assemble(rows, boundaries, processor, selection, fitted, d0, d0_records,
                     _digest(rows), "A_reference")


def fit_supervised_control(split: PosttrainingSplit, reference: Reference) -> Reference:
    """Fit C-SUP on full mature A+B history, preserving the A transform and scale."""
    if not isinstance(reference, Reference) or reference.metadata.get("role") != "A_reference":
        raise ValueError("C-SUP requires the same fold's A initialization")
    a_rows, boundaries = _interval(split, "a")
    rows, _ = _interval(split, "c_sup")
    if (reference.metadata.get("a_inputs_sha256") != _digest(a_rows)
            or any(reference.metadata.get(key) != value for key, value in boundaries.items())):
        raise ValueError("C-SUP and A reference belong to different data or temporal folds")
    selection = _select(rows, boundaries["c_sup_internal_validation_year"],
                        preprocessor=reference.preprocessor)
    training = _supervised(rows)
    fitted = fit_model("ridge", selection["selected"]["parameters"],
                       reference.preprocessor.transform(training, model="ridge"), training.label)
    return _assemble(rows, boundaries, reference.preprocessor, selection, fitted,
                     reference.policy.d0, reference.metadata["d0_weekly_variances"],
                     reference.metadata["a_inputs_sha256"], "C_SUP")


def verify_reference(reference: Reference, split: PosttrainingSplit, *, role: str,
                     a_reference: Reference | None = None) -> None:
    """Bind a restored reference to its actual fold and complete input evidence.

    No estimator or preprocessor is fitted. Signal dates are checked against the
    entry-time-derived panel, so a valid prior-December signal remains legal.
    """
    if role not in {"A_reference", "C_SUP"} or not isinstance(reference, Reference):
        raise ValueError("Expected an A_reference or C_SUP Reference")
    reference = Reference.from_dict(reference.to_dict())
    a_rows, boundaries = _interval(split, "a")
    rows, _ = _interval(split, "a" if role == "A_reference" else "c_sup")
    supervised = _supervised(rows)
    if (reference.metadata["role"] != role
            or any(reference.metadata.get(key) != value for key, value in boundaries.items())
            or reference.metadata["a_inputs_sha256"] != _digest(a_rows)
            or reference.metadata["fit_inputs_sha256"] != _digest(supervised)
            or reference.metadata["train_rows"] != len(supervised)):
        raise ValueError("Reference does not bind this fold, role and exact training rows")
    if role == "C_SUP":
        if not isinstance(a_reference, Reference):
            raise ValueError("C_SUP verification requires the same fold's A reference")
        verify_reference(a_reference, split, role="A_reference")
        if (reference.preprocessor != a_reference.preprocessor
                or reference.policy.d0 != a_reference.policy.d0
                or reference.metadata["d0_weekly_variances"] != a_reference.metadata["d0_weekly_variances"]):
            raise ValueError("C_SUP changed the same fold's frozen A preprocessing or scale")
    selection = reference.selection
    windows = _internal_windows(rows, selection["internal_validation_year"])
    training, validation = _supervised(windows["train"]), windows["validation"]
    if (selection["train_rows"] != len(training) or selection["validation_rows"] != len(validation)
            or ("train_inputs_sha256" in selection and selection["train_inputs_sha256"] != _digest(training))
            or ("validation_inputs_sha256" in selection and selection["validation_inputs_sha256"] != _digest(validation))):
        raise ValueError("Internal selection does not bind its exact training and validation rows")
    mask = build_evaluation_mask(validation)
    expected = {}
    for session, positions in validation.groupby("signal_session", sort=True).indices.items():
        week = validation.iloc[positions]
        eligible = week.eligible.to_numpy(dtype=bool)
        labeled = eligible & np.isfinite(week.label.to_numpy(dtype=float))
        missing = week.loc[eligible & ~labeled, "label_reason"].value_counts()
        expected[pd.Timestamp(session).date().isoformat()] = {
            "source_count": len(week), "eligible_count": int(eligible.sum()),
            "labeled_count": int(labeled.sum()), "missing_label_count": int((eligible & ~labeled).sum()),
            "common_rank_eligible": bool(mask.iloc[positions].evaluation_eligible.any()),
            "missing_label_reasons": {str(key): int(value) for key, value in missing.items()},
            "mse_status": "ok" if labeled.any() else "no_available_labels",
            "week_status": mask.iloc[positions[0]].week_status,
        }
    for candidate in selection["candidates"]:
        weekly = candidate["weekly_metrics"]
        dates = [row["signal_session"] for row in weekly]
        if candidate["status"] in {"valid", "invalid"} and dates != list(expected):
            raise ValueError("Internal candidate weeks differ from the full source validation interval")
        for row in weekly:
            source = expected.get(row["signal_session"])
            if source is None:
                raise ValueError("Internal weekly evidence references a week outside its actual interval")
            for field, value in source.items():
                if field == "missing_label_reasons":
                    try:
                        actual = json.loads(row[field])
                    except (TypeError, ValueError) as exc:
                        raise ValueError("Invalid internal missing-label audit") from exc
                elif field == "week_status":
                    actual = "ok" if row["common_rank_eligible"] else row["rank_status"]
                else:
                    actual = row.get(field)
                if actual != value:
                    raise ValueError("Internal weekly sample evidence differs from source labels and eligibility")
    if role == "A_reference":
        weeks = weeks_from_panel(a_rows, transformed_panel(a_rows, reference.preprocessor))
        stored = reference.metadata["d0_weekly_variances"]
        if [(row["signal_session"], row["n_active"]) for row in stored] != [
                (week.key, len(week.y)) for week in weeks]:
            raise ValueError("A scale evidence uses different common weeks or active stocks")
        variances = [np.var(reference.policy.predict_returns(week.x), ddof=0) for week in weeks]
        if not np.allclose(variances, [row["variance"] for row in stored], atol=1e-15, rtol=1e-10):
            raise ValueError("A scale evidence differs from restored reference predictions")
