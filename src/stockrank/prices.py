"""Independent, exact-session execution and valuation quote validity."""

import numpy as np
import pandas as pd


ADJUSTED_PRICE_COLUMNS = ("open", "close", "adj_close", "open_adj", "close_adj")


def adjusted_prices(frame: pd.DataFrame) -> pd.DataFrame:
    """Mask inconsistent adjusted prices without borrowing another field's mask.

    An opening execution needs its own once-adjusted identity; a closing
    valuation needs ``close_adj == adj_close``. Neither needs the session's
    volume or high/low, nor the other adjusted quote to be available. Duplicate
    sessions are ambiguous at both times and are never selected arbitrarily.
    """
    missing = set(ADJUSTED_PRICE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing normalized adjustment evidence: {sorted(missing)}")
    unique = ~frame.index.duplicated(keep=False)
    opening = frame[["open", "close", "adj_close", "open_adj"]]
    valid_open = np.isfinite(opening).all(axis=1) & opening.gt(0).all(axis=1) & unique
    closing = frame[["adj_close", "close_adj"]]
    valid_close = np.isfinite(closing).all(axis=1) & closing.gt(0).all(axis=1) & unique
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # Match normalize_history's evaluation order: forming open*adj_close
        # first can overflow even when the adjustment factor and price are finite.
        expected_open = frame["open"] * (frame["adj_close"] / frame["close"])
    valid_open &= np.isclose(frame["open_adj"], expected_open, rtol=1e-10, atol=1e-12)
    valid_close &= np.isclose(frame["close_adj"], frame["adj_close"], rtol=1e-10, atol=1e-12)
    return pd.DataFrame({"open_adj": frame["open_adj"].where(valid_open),
                         "close_adj": frame["close_adj"].where(valid_close)}, index=frame.index)
