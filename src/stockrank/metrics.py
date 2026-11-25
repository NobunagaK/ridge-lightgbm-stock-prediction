"""Shared weekly evaluation samples and prediction metrics for development folds."""

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

MINIMUM_RANKING_STOCKS = 40
_REQUIRED = {"row_id", "signal_session", "eligible", "ranking_eligible", "label"}
_WEEK_COLUMNS = (
    "signal_session", "source_count", "eligible_count", "labeled_count",
    "missing_label_count", "missing_label_reasons", "common_rank_eligible",
    "prediction_constant", "rank_ic", "mse", "rank_status", "mse_status",
)


def _boolean_values(values: pd.Series, name: str) -> np.ndarray:
    if not values.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError(f"{name} must contain boolean values")
    return values.to_numpy(dtype=bool)


def _validated_rows(validation_rows: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(validation_rows, pd.DataFrame):
        raise ValueError("validation_rows must be a DataFrame")
    if not validation_rows.columns.is_unique:
        raise ValueError("Duplicate evaluation columns")
    missing = _REQUIRED - set(validation_rows.columns)
    if missing:
        raise ValueError(f"Missing evaluation columns: {sorted(missing)}")
    rows = validation_rows.copy().reset_index(drop=True)
    if (not rows["row_id"].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
            or rows["row_id"].duplicated().any()):
        raise ValueError("row_id must contain unique nonempty strings")
    if pd.api.types.is_numeric_dtype(rows["signal_session"].dtype):
        raise ValueError("signal_session must contain daily session dates")
    try:
        sessions = pd.to_datetime(rows["signal_session"], errors="raise", format="mixed")
        if (sessions.isna().any() or sessions.dt.tz is not None
                or not sessions.eq(sessions.dt.normalize()).all()):
            raise ValueError("signal_session must contain timezone-naive daily session dates")
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("signal_session must contain timezone-naive daily session dates") from exc
    rows["signal_session"] = sessions
    for name in ("eligible", "ranking_eligible"):
        rows[name] = _boolean_values(rows[name], name)
    if (not pd.api.types.is_numeric_dtype(rows["label"].dtype)
            or pd.api.types.is_bool_dtype(rows["label"].dtype)
            or pd.api.types.is_complex_dtype(rows["label"].dtype)):
        raise ValueError("label must contain real numeric values or NaN")
    rows["label"] = rows["label"].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(rows["label"]).any():
        raise ValueError("Infinite label")
    available = np.isfinite(rows["label"].to_numpy())
    for name, expected in (
        ("label_available", available),
        ("supervised_eligible", rows["eligible"].to_numpy() & available),
    ):
        if name in rows and not np.array_equal(_boolean_values(rows[name], name), expected):
            raise ValueError(f"{name} disagrees with signal eligibility or finite label")

    grouped = rows.groupby("signal_session", sort=False)
    expected_count = grouped["eligible"].transform("sum")
    if "eligible_count" in rows and not rows["eligible_count"].eq(expected_count).all():
        raise ValueError("eligible_count disagrees with the complete signal cross-section")
    if not rows["ranking_eligible"].eq(expected_count.ge(MINIMUM_RANKING_STOCKS)).all():
        raise ValueError("ranking_eligible must use the signal eligible_count >= 40")
    shared = [name for name in (
        "signal_time", "entry_session", "entry_time", "exit_session", "exit_time",
        "label_maturity_time",
    ) if name in rows]
    if shared and grouped[shared].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Mixed timestamps within one signal week")
    iso = rows["signal_session"].dt.isocalendar()
    if rows.groupby([iso.year, iso.week])["signal_session"].nunique().gt(1).any():
        raise ValueError("Multiple signal sessions within the same ISO week")
    if "ticker" in rows and rows.duplicated(["ticker", "signal_session"]).any():
        raise ValueError("Duplicate ticker within one signal week")
    if "label_reason" not in rows:
        rows["label_reason"] = ""
    rows["label_reason"] = rows["label_reason"].fillna("").astype(str)
    rows.loc[~available & rows["label_reason"].eq(""), "label_reason"] = "label_unavailable"
    return rows


def _common_mask(rows: pd.DataFrame) -> pd.DataFrame:
    mask = rows[["row_id", "signal_session", "label_reason"]].copy()
    mask["evaluation_eligible"] = False
    mask["mse_eligible"] = rows["eligible"] & np.isfinite(rows["label"])
    mask["week_status"] = ""
    mask["row_status"] = ""
    for positions in rows.groupby("signal_session", sort=True).indices.values():
        eligible = rows.loc[positions, "eligible"].to_numpy()
        labeled_positions = positions[mask.loc[positions, "mse_eligible"].to_numpy()]
        labels = rows.loc[labeled_positions, "label"].to_numpy()
        if eligible.sum() < MINIMUM_RANKING_STOCKS:
            status = "below_minimum_stocks"
        elif len(labels) < 2:
            status = "insufficient_labels"
        elif np.all(labels == labels[0]):
            status = "constant_target"
        else:
            status = "ok"
            mask.loc[labeled_positions, "evaluation_eligible"] = True
        mask.loc[positions, "week_status"] = status
        mask.loc[positions, "row_status"] = status
        missing = eligible & ~np.isfinite(rows.loc[positions, "label"].to_numpy())
        mask.loc[positions[missing], "row_status"] = "label_unavailable"
        mask.loc[positions[~eligible], "row_status"] = "signal_ineligible"
    return mask


def build_evaluation_mask(validation_rows: pd.DataFrame) -> pd.DataFrame:
    """Return prediction-independent IC/MSE masks, preserving every row and index.

    The 40-stock gate uses signal eligibility, even when some future labels are
    unavailable. Target-constant weeks are excluded from IC only. Callers supply
    complete signal cross-sections, including signal-ineligible rows.
    """
    mask = _common_mask(_validated_rows(validation_rows))
    mask.index = validation_rows.index.copy()
    return mask


def _scores(rows, predictions):
    scores = np.asarray(predictions)
    if scores.ndim != 1 or len(scores) != len(rows):
        raise ValueError("predictions must be one-dimensional with one value per input row")
    if (not np.issubdtype(scores.dtype, np.number)
            or np.issubdtype(scores.dtype, np.complexfloating)):
        raise ValueError("predictions must contain real numeric values")
    scores = scores.astype(float, copy=False)
    if np.isinf(scores).any() or not np.isfinite(scores[rows["eligible"].to_numpy()]).all():
        raise ValueError("Nonfinite predictions on eligible rows, or infinite predictions")
    return scores


def evaluate_predictions(validation_rows: pd.DataFrame, predictions: np.ndarray, *,
                         return_predictions: np.ndarray | None = None,
                         allowed_metrics: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Evaluate each original week on fixed samples; predictions align by position.

    NaN predictions are allowed only on signal-ineligible rows. An eligible row
    must have a finite prediction even when its label is missing. A candidate
    with ``constant_prediction`` on any common-evaluable week must be rejected
    globally by the selection runner, never scored after dropping that week.
    A separate return-unit vector supplies MSE and MAE for normalized ranking
    models. Existing single-vector callers retain their original output schema.
    Explicit ``allowed_metrics`` gates computation: B0 uses only MSE and B1
    only Rank IC, so an unused numeric channel is neither checked nor scored.
    """
    rows = _validated_rows(validation_rows)
    legacy = allowed_metrics is None
    allowed = ("rank_ic", "mse") + (("mae",) if return_predictions is not None else ()) if legacy else allowed_metrics
    if (not isinstance(allowed, (tuple, list)) or not allowed or len(set(allowed)) != len(allowed)
            or any(name not in {"rank_ic", "mse", "mae"} for name in allowed)):
        raise ValueError("allowed_metrics must contain distinct registered metric names")
    # Baseline policy gates arithmetic, not merely the display of its result.
    scores = _scores(rows, predictions) if "rank_ic" in allowed else None
    returns = (_scores(rows, predictions if return_predictions is None else return_predictions)
               if "mse" in allowed or "mae" in allowed else None)
    mask = _common_mask(rows)
    results = []
    for signal_session, positions in rows.groupby("signal_session", sort=True).indices.items():
        eligible = rows.loc[positions, "eligible"].to_numpy()
        labeled_positions = positions[mask.loc[positions, "mse_eligible"].to_numpy()]
        labels = rows.loc[labeled_positions, "label"].to_numpy()
        predicted = scores[labeled_positions] if scores is not None else np.empty(0)
        common_status = mask.loc[positions[0], "week_status"]
        common_rank_eligible = common_status == "ok"
        constant_prediction = bool(len(predicted) and np.all(predicted == predicted[0]))
        rank_status = common_status if "rank_ic" in allowed else "not_applicable"
        rank_ic = np.nan
        if common_rank_eligible and "rank_ic" in allowed:
            if constant_prediction:
                rank_status = "constant_prediction"
            else:
                # Spearman is Pearson on average ranks, not on raw returns.
                label_ranks, prediction_ranks = rankdata(labels), rankdata(predicted)
                label_ranks -= label_ranks.mean()
                prediction_ranks -= prediction_ranks.mean()
                rank_ic = float(np.clip(
                    np.dot(label_ranks, prediction_ranks)
                    / (np.linalg.norm(label_ranks) * np.linalg.norm(prediction_ranks)), -1, 1,
                ))
        mse = mae = np.nan
        if len(labels) and returns is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                errors = returns[labeled_positions] - labels
                if "mse" in allowed:
                    mse = float(np.mean(np.square(errors)))
                    if not np.isfinite(mse) and np.isfinite(errors).all():
                        # Preserve ordinary historical results; only retry an
                        # overflow. Scale before squaring, then multiply the
                        # mean first so a finite MSE needs no oversized sum.
                        magnitude = np.abs(errors).max()
                        scaled_mean = np.mean(np.square(errors / magnitude))
                        mse = float((scaled_mean * magnitude) * magnitude)
                if "mae" in allowed:
                    absolute = np.abs(errors)
                    magnitude = absolute.max()
                    mae = float(np.mean(absolute / magnitude) * magnitude) if magnitude else 0.
            if ("mse" in allowed and not np.isfinite(mse)) or ("mae" in allowed and not np.isfinite(mae)):
                raise ValueError("MSE overflow from finite predictions or labels")
        missing = positions[eligible & ~np.isfinite(rows.loc[positions, "label"].to_numpy())]
        reasons = {str(key): int(value) for key, value in
                   rows.loc[missing, "label_reason"].value_counts().items()}
        results.append({
            "signal_session": signal_session,
            "source_count": int(len(positions)), "eligible_count": int(eligible.sum()),
            "labeled_count": int(len(labels)), "missing_label_count": int(len(missing)),
            "missing_label_reasons": json.dumps(reasons, sort_keys=True),
            "common_rank_eligible": common_rank_eligible,
            "prediction_constant": constant_prediction,
            "rank_ic": rank_ic, "mse": mse, "mae": mae, "rank_status": rank_status,
            "mse_status": ("ok" if len(labels) else "no_available_labels") if "mse" in allowed else "not_applicable",
        })
    return pd.DataFrame(results, columns=_WEEK_COLUMNS + (("mae",) if "mae" in allowed else ()))
