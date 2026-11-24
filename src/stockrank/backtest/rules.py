"""Signal-time portfolio rules; future prices and labels never select stocks."""

from numbers import Integral, Real

import numpy as np
import pandas as pd


def target_weights(signals: pd.DataFrame, *, specification: str, min_stocks: int = 40) -> dict:
    """Select fixed equal weights, retaining a failure instead of inventing cash.

    The caller verifies full universe coverage. B2 holds every eligible stock;
    other specifications rank by score descending then ticker ascending. A
    below-threshold week is valid cash only when its signals are complete.
    """
    if isinstance(min_stocks, (bool, np.bool_)) or not isinstance(min_stocks, Integral) or min_stocks < 1:
        raise ValueError("min_stocks must be a positive integer")
    if not isinstance(specification, str) or not specification or specification == "B0":
        raise ValueError("A ranking specification or B2 is required; B0 has no portfolio")
    required = {"ticker", "eligible"} | (set() if specification == "B2" else {"score_norm"})
    if not isinstance(signals, pd.DataFrame) or not signals.columns.is_unique or not required.issubset(signals):
        raise ValueError("Signal rows lack the required unique columns")
    if signals.ticker.duplicated().any() or not signals.ticker.map(
        lambda x: isinstance(x, str) and bool(x) and x == x.strip()
    ).all():
        raise ValueError("Signal tickers must be unique nonempty strings")
    if not signals.eligible.map(lambda x: isinstance(x, (bool, np.bool_))).all():
        raise ValueError("eligible must contain booleans")
    eligible = signals.loc[signals.eligible].copy()
    n = len(eligible)
    if specification != "B2":
        valid = eligible.score_norm.map(
            lambda x: isinstance(x, Real) and not isinstance(x, (bool, np.bool_)) and np.isfinite(x)
        )
        if not valid.all():
            return {"status": "invalid", "reason": "missing_eligible_score", "weights": {},
                    "eligible_count": n, "selected_count": 0, "ranked_tickers": []}
        eligible = eligible.sort_values(["score_norm", "ticker"], ascending=[False, True], kind="stable")
    else:
        eligible = eligible.sort_values("ticker", kind="stable")
    if n < min_stocks:
        return {"status": "cash", "reason": "below_minimum_eligible", "weights": {},
                "eligible_count": n, "selected_count": 0, "ranked_tickers": eligible.ticker.tolist()}
    count = n if specification == "B2" else (n + 4) // 5
    selected = eligible.ticker.iloc[:count].tolist()
    return {"status": "ok", "reason": None, "weights": {ticker: 1.0 / count for ticker in selected},
            "eligible_count": n, "selected_count": count, "ranked_tickers": eligible.ticker.tolist()}
