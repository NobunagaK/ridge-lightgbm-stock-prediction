"""Cost evidence survives interruption and cannot silently become zero or shrink."""

import json

import pytest

from stockrank.posttraining import ledger


def test_empty_read_is_read_only(tmp_path):
    summary = ledger.read_ledger(tmp_path)
    assert summary["events"] == []
    assert summary["validation_rank_ic_calls_known"] == 0
    assert not (tmp_path / ledger.LEDGER_FILENAME).exists()


def test_begin_is_durable_before_work_and_abandonment_remains_unknown(tmp_path):
    first = ledger.begin_event(tmp_path, "validation", "curve1/node8")
    retained = json.loads((tmp_path / ledger.LEDGER_FILENAME).read_text())
    assert retained["events"][0]["event_id"] == first
    assert retained["events"][0]["status"] == "running"
    # A resumed attempt does not replace the unclosed attempt or pretend it cost 0.
    second = ledger.begin_event(tmp_path, "validation", "curve1/node8")
    ledger.end_event(tmp_path, second, 9, {"attempt": 2})
    summary = ledger.read_ledger(tmp_path)
    assert summary["event_count"] == 2
    assert summary["unknown_event_ids"] == [first]
    assert summary["running_events"] == 1
    assert summary["validation_rank_ic_calls_known"] == 9
    assert summary["all_calls_known"] is False


def test_cost_categories_and_known_zero_are_not_conflated(tmp_path):
    for kind, calls in (("internal_validation", 16), ("validation", 7),
                        ("diagnostic", 4), ("retry", 0)):
        event = ledger.begin_event(tmp_path, kind, f"work/{kind}")
        ledger.end_event(tmp_path, event, calls, {"outcome": "ok"})
    summary = ledger.read_ledger(tmp_path)
    assert summary["validation_rank_ic_calls_known"] == 23
    assert summary["diagnostic_rank_ic_calls_known"] == 4
    assert summary["retry_rank_ic_calls_known"] == 0
    assert summary["calls_known_by_kind"]["internal_validation"] == 16
    assert summary["unknown_events"] == 0
    assert summary["all_calls_known"] is True


def test_completed_record_can_honestly_retain_unknown_cost(tmp_path):
    event = ledger.begin_event(tmp_path, "internal_validation", "ridge-search")
    ledger.end_event(tmp_path, event, None, {"outcome": "failed", "known_lower_bound": 3})
    summary = ledger.read_ledger(tmp_path)
    assert summary["completed_events"] == 1
    assert summary["running_events"] == 0
    assert summary["unknown_events_by_kind"]["internal_validation"] == 1
    assert summary["validation_rank_ic_calls_known"] == 0
    assert summary["events"][0]["details"]["known_lower_bound"] == 3


def test_end_cannot_rewrite_a_completed_record(tmp_path):
    event = ledger.begin_event(tmp_path, "validation", "fold2020")
    ledger.end_event(tmp_path, event, 5, {})
    path = tmp_path / ledger.LEDGER_FILENAME
    before = path.read_bytes()
    with pytest.raises(ValueError, match="overwritten"):
        ledger.end_event(tmp_path, event, 0, {})
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="Unknown cost event id"):
        ledger.end_event(tmp_path, "unknown", 0, {})


@pytest.mark.parametrize("calls", [-1, True, 1.5, "4", float("nan")])
def test_invalid_calls_do_not_close_open_event(tmp_path, calls):
    event = ledger.begin_event(tmp_path, "validation", "node")
    with pytest.raises(ValueError, match="nonnegative integer"):
        ledger.end_event(tmp_path, event, calls, {})
    assert ledger.read_ledger(tmp_path)["running_events"] == 1


@pytest.mark.parametrize("details", [[], {"x": float("nan")}, {"x": float("inf")},
                                    {"nested": {1: "bad-key"}}, {"x": (1, 2)}])
def test_invalid_details_do_not_close_event(tmp_path, details):
    event = ledger.begin_event(tmp_path, "retry", "attempt")
    with pytest.raises(ValueError):
        ledger.end_event(tmp_path, event, None, details)
    assert ledger.read_ledger(tmp_path)["running_events"] == 1


def test_failed_atomic_replace_keeps_old_complete_json(tmp_path, monkeypatch):
    event = ledger.begin_event(tmp_path, "validation", "node")
    path = tmp_path / ledger.LEDGER_FILENAME
    before = path.read_bytes()

    def interrupt_replace(*args):
        raise OSError("simulated filesystem interruption")

    monkeypatch.setattr(ledger.os, "replace", interrupt_replace)
    with pytest.raises(OSError, match="interruption"):
        ledger.end_event(tmp_path, event, 6, {})
    assert path.read_bytes() == before
    assert ledger.read_ledger(tmp_path)["unknown_event_ids"] == [event]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("mutation", ["duplicate_id", "running_calls", "completed_no_time",
                                     "negative_calls", "unknown_status", "extra_field",
                                     "wrong_schema", "unknown_kind"])
def test_read_rejects_malformed_records_without_modifying_file(tmp_path, mutation):
    ledger.begin_event(tmp_path, "validation", "node")
    path = tmp_path / ledger.LEDGER_FILENAME
    document = json.loads(path.read_text())
    event = document["events"][0]
    if mutation == "duplicate_id":
        document["events"].append(event.copy())
    elif mutation == "running_calls":
        event["calls"] = 0
    elif mutation == "completed_no_time":
        event["status"] = "completed"
    elif mutation == "negative_calls":
        event["calls"] = -1
    elif mutation == "unknown_status":
        event["status"] = "success"
    elif mutation == "extra_field":
        event["extra"] = 0
    elif mutation == "wrong_schema":
        document["schema_version"] = True
    else:
        event["kind"] = "training"
    path.write_text(json.dumps(document))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        ledger.read_ledger(tmp_path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("content", ['{"schema_version":1,"schema_version":1}',
                                    '{"value":NaN}', '{"value":Infinity}', '{"truncated"'])
def test_bad_json_is_not_accepted_or_repaired(tmp_path, content):
    path = tmp_path / ledger.LEDGER_FILENAME
    path.write_text(content)
    with pytest.raises(ValueError):
        ledger.read_ledger(tmp_path)
    assert path.read_text() == content


def test_ledger_rejects_symbolic_link(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("{}")
    (run / ledger.LEDGER_FILENAME).symlink_to(elsewhere)
    with pytest.raises(ValueError, match="regular retained file"):
        ledger.begin_event(run, "validation", "node")
    assert elsewhere.read_text() == "{}"
