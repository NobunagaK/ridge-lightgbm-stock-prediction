"""Small deterministic offline model example shared by CLI and stage 3."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockrank.features import FEATURE_GROUPS
from stockrank.metrics import evaluate_predictions
from stockrank.models import candidate_grid, fit_model
from stockrank.preprocessing import FoldPreprocessor


def model_example() -> dict:
    """Fit the two fixed synthetic candidates and return their original evidence.

    The artificial F1 feature matrix and assigned cross-sections exercise the
    production preprocessing, estimators and weekly metrics without market data.
    This is one candidate per model, not a search or a temporal stock study.
    """
    rng = np.random.default_rng(20260303)
    names = FEATURE_GROUPS["F1"]
    values = rng.normal(size=(320, len(names)))
    labels = .01 * (1.3 * values[:, 0] - .6 * values[:, 1]
                    + .8 * (values[:, 2] > 0) + .15 * rng.normal(size=len(values)))
    features = pd.DataFrame(values, columns=names)
    train, valid = features.iloc[:240].copy(), features.iloc[240:].copy()
    y = pd.Series(labels[:240], index=train.index, name="label")
    preprocessing = FoldPreprocessor.fit(train, names)
    predictions, reports, caught, weekly = {}, [], None, []
    # Two assigned synthetic cross-sections demonstrate the weekly API, not a time study.
    evaluation_rows = pd.DataFrame({
        "row_id": [f"SYNTHETIC-V{i:03}" for i in range(len(valid))],
        "signal_session": np.repeat(pd.to_datetime(["2020-01-03", "2020-01-10"]), 40),
        "eligible": True, "ranking_eligible": True, "label": labels[240:],
    })
    for model, index in (("ridge", 5), ("lightgbm", 0)):
        candidate = candidate_grid(model)[index]
        fitted = fit_model(model, candidate["parameters"], preprocessing.transform(train, model=model), y)
        x_valid = preprocessing.transform(valid, model=model)
        predictions[model] = fitted.predict(x_valid)
        evaluated = evaluate_predictions(evaluation_rows, predictions[model])
        evaluated["signal_session"] = evaluated["signal_session"].dt.strftime("%Y-%m-%d")
        weekly.extend({"model": model, **row} for row in evaluated.to_dict("records"))
        reports.append({"model": model, "candidate_id": candidate["candidate_id"],
                        "train_rows": fitted.n_train, "validation_rows": len(valid),
                        "illustration_mse": np.mean((predictions[model] - labels[240:])**2),
                        "library_version": fitted.library_version,
                        "parameters": candidate["parameters"], "effective_params": fitted.effective_params})
        if model == "ridge":
            try:
                fitted.predict(x_valid[list(reversed(names))])
            except ValueError as exc:
                caught = str(exc)
    assert caught is not None
    return {
        "feature_names": names, "n_fits_executed": 2, "n_fits_per_model": 1,
        "preprocessor": preprocessing.to_dict(), "reports": reports, "weekly_metrics": weekly,
        "wrong_feature_order_error": caught,
        "rows": [{"row": i + 240, "target": target, "ridge": r, "lightgbm": l}
                 for i, (target, r, l) in enumerate(zip(labels[240:], predictions["ridge"], predictions["lightgbm"]))],
        "interpretation": "Artificial feature matrix under F1 names, not an OHLCV-derived stock panel; MSE is an interface illustration",
    }


def run_demo(output: Path | None = None) -> None:
    """Print the synthetic two-model example; optionally create a new JSON file."""
    if output is not None and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Demo output already exists: {output}")
    data = {"stage": "stage3", "step": "official_candidates", "synthetic": True,
            "full_search_executed": False, "holdout_accessed": False, **model_example()}
    if output is not None:
        record = {
            "schema_version": 1, "purpose": "synthetic_model_example", "synthetic": True,
            "full_search_executed": False, "holdout_accessed": False,
            "provenance": {"generator": "numpy.random.default_rng; artificial feature matrix",
                           "seed": 20260303},
            "data": data,
        }
        # Serialize before opening: nonfinite evidence must not create a file.
        serialized = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open("x", encoding="utf-8", newline="\n")
        try:
            with stream:
                stream.write(serialized)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    print("SYNTHETIC model demo: offline interface check; not market evidence.")
    weeks = len({row["signal_session"] for row in data["weekly_metrics"]})
    print(f"{data['reports'][0]['train_rows']} training rows; {len(data['rows'])} validation rows "
          f"in {weeks} assigned weeks; exactly {data['n_fits_executed']} model fits.")
    for report in data["reports"]:
        model = report["model"]
        weekly = [row["rank_ic"] for row in data["weekly_metrics"] if row["model"] == model]
        mean_rank_ic = sum(weekly) / len(weekly)
        name = {"ridge": "Ridge", "lightgbm": "LightGBM"}[model]
        print(f"{name}: predictions={report['validation_rows']}; "
              f"MSE={report['illustration_mse']:.10g}; mean weekly Rank IC={mean_rank_ic:.8f}")
    if output is not None:
        print(f"Demo JSON: {output}")
