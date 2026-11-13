import json
from types import SimpleNamespace

from curl_cffi import requests
from curl_cffi.requests.exceptions import ProxyError
import pandas as pd
import pytest

from stockrank.data import RecordingSession, download_history


def test_chart_bodies_are_saved_but_authentication_responses_are_not(tmp_path, monkeypatch):
    response = SimpleNamespace(content=b'{"chart":{"result":[]}}', status_code=200)
    monkeypatch.setattr(requests.Session, "request", lambda *a, **kw: response)
    with RecordingSession(tmp_path) as session:
        session.get("https://query1.finance.yahoo.com/v1/test/getcrumb")
        session.get("https://query2.finance.yahoo.com/v8/finance/chart/AAPL?crumb=secret")
        assert len(session.records) == 1
        assert "secret" not in json.dumps(session.records)
        assert "?" not in session.records[0]["path"]
    assert [p.name for p in tmp_path.iterdir()] == ["chart-000.json"]
    assert (tmp_path / "chart-000.json").read_bytes() == response.content


def test_proxy_failure_is_preserved_without_url_secrets(tmp_path, monkeypatch):
    def fail(*a, **kw):
        raise ProxyError("CONNECT denied https://user:pass@query2.finance.yahoo.com/v8/finance/chart/AAPL?crumb=secret")
    monkeypatch.setattr(requests.Session, "request", fail)
    with RecordingSession(tmp_path) as session:
        with pytest.raises(ProxyError):
            session.get("https://query2.finance.yahoo.com/v8/finance/chart/AAPL")
        assert "CONNECT denied" in session.errors[0]
        assert "secret" not in session.errors[0]
        assert "user:pass" not in session.errors[0]


def test_empty_yfinance_download_is_not_success(config, tmp_path, monkeypatch):
    monkeypatch.setattr("stockrank.data.yf.download", lambda **kw: pd.DataFrame())
    with pytest.raises(RuntimeError, match="No daily rows"):
        download_history("AAPL", config, tmp_path)
    assert json.loads((tmp_path / "requests.json").read_text())["chart_responses"] == []


def test_transport_preserves_certificate_verification(tmp_path, monkeypatch):
    for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
    with RecordingSession(tmp_path) as session:
        assert session.verify is True
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "managed-ca.pem"))
    with RecordingSession(tmp_path) as session:
        assert session.verify == str(tmp_path / "managed-ca.pem")
