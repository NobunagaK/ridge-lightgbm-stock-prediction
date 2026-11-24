import os
from pathlib import Path

import pandas as pd
import pytest

from stockrank.config import load_config


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text('''purpose: feasibility
data:
  tickers: [AAPL, MSFT, TSLA]
  start: "2020-08-28"
  end: "2020-09-02"
  calendar: XNYS
  timeout_seconds: 10
storage:
  data_dir: data
audit:
  extreme_return_threshold: 0.5
''')
    return path


@pytest.fixture
def config(config_path):
    return load_config(config_path)


@pytest.fixture
def history():
    # A synthetic split: no market move despite a 4-for-1 change in units.
    # This is a controlled example, not a claim about Yahoo's actual OHLC units.
    return pd.DataFrame({
        "Open": [200., 50., 51.], "High": [204., 51., 52.],
        "Low": [196., 49., 50.], "Close": [200., 50., 51.],
        "Adj Close": [50., 50., 51.], "Volume": [100., 400., 420.],
        "Dividends": [0., 0., 0.], "Stock Splits": [0., 4., 0.],
    }, index=pd.to_datetime(["2020-08-28", "2020-08-31", "2020-09-01"]))

@pytest.fixture(scope="session")
def synthetic_research_root(tmp_path_factory):
    """Share expensive, independently verified native research inputs across integration suites."""
    supplied = os.environ.get("STOCKRANK_STAGE6_TEST_INPUTS")
    return Path(supplied).resolve() if supplied else tmp_path_factory.mktemp("native-research")
