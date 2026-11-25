"""Execution and valuation validity share adjustment identities, not masks."""

import numpy as np
import pandas as pd
import pytest

from stockrank.prices import adjusted_prices


@pytest.mark.parametrize("field,value,open_valid,close_valid", [
    (None, None, True, True),
    ("open_adj", 12., False, True),
    ("close_adj", 12., True, False),
    ("open_adj", np.nan, False, True),
    ("close_adj", np.nan, True, False),
    ("open", 0., False, True),
    ("close", 0., False, True),
    ("adj_close", 0., False, False),
    ("high", np.nan, True, True),
    ("low", -1., True, True),
    ("volume", -1., True, True),
])
def test_prices_validate_each_adjusted_field_independently(field, value, open_valid, close_valid):
    frame = pd.DataFrame({"open": [100.], "close": [110.], "adj_close": [55.],
                          "open_adj": [50.], "close_adj": [55.],
                          "high": [111.], "low": [99.], "volume": [1000.]},
                         index=pd.DatetimeIndex(["2023-01-03"]))
    if field is not None:
        frame.loc[:, field] = value
    original = frame.copy(deep=True)
    result = adjusted_prices(frame)
    assert result.open_adj.notna().item() == open_valid
    assert result.close_adj.notna().item() == close_valid
    if open_valid:
        assert result.open_adj.item() == 50.
    if close_valid:
        assert result.close_adj.item() == 55.
    pd.testing.assert_frame_equal(frame, original)


def test_adjustment_evidence_is_required_and_duplicate_sessions_are_ambiguous():
    frame = pd.DataFrame({"open": [100.], "close": [100.], "adj_close": [50.],
                          "open_adj": [50.], "close_adj": [50.]},
                         index=pd.DatetimeIndex(["2023-01-03"]))
    with pytest.raises(ValueError, match="adjustment evidence"):
        adjusted_prices(frame[["open_adj", "close_adj"]])
    assert adjusted_prices(pd.concat([frame, frame])).isna().all().all()


def test_valid_normalized_open_does_not_overflow_an_avoidable_intermediate_product():
    frame = pd.DataFrame({name: [1e200] for name in
                          ("open", "close", "adj_close", "open_adj", "close_adj")},
                         index=pd.DatetimeIndex(["2023-01-03"]))
    # The normalizer computes factor=1 first, not the overflowing 1e200*1e200.
    assert adjusted_prices(frame).iloc[0].tolist() == [1e200, 1e200]
