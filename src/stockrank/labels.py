"""Exact-session opening-price label primitive used by the weekly panel."""

import numpy as np
import pandas as pd


def opening_returns(adjusted_open: pd.Series, windows: pd.DataFrame) -> pd.DataFrame:
    """Attach exact-session returns from validated openings, without filling.

    Panel builders supply ``prices.adjusted_prices(history).open_adj`` so the
    execution quotes obey the same independent adjustment check as backtests.
    """
    if not adjusted_open.index.is_unique:
        raise ValueError("Duplicate price sessions must be resolved before creating labels")
    result = windows.copy()
    entry = adjusted_open.reindex(windows["entry_session"]).to_numpy(dtype=float)
    exit_ = adjusted_open.reindex(windows["exit_session"]).to_numpy(dtype=float)
    valid = np.isfinite(entry) & np.isfinite(exit_) & (entry > 0) & (exit_ > 0)
    result["label"] = np.divide(exit_, entry, out=np.full(len(entry), np.nan), where=valid) - 1
    result["label_available_time"] = result["exit_time"]
    return result
