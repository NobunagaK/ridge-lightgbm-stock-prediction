"""Sequential, durable accounting for validation, diagnostic and retry work.

Call ``begin_event`` before the work and ``end_event`` afterwards. A process that
disappears leaves an open event with unknown cost; resuming appends a new event.
This ledger does not count training calls already tracked by the curve trainer.
The caller must serialize writes: this module is not a multi-process journal.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from uuid import uuid4


LEDGER_FILENAME = "cost_ledger.json"
KINDS = ("internal_validation", "validation", "diagnostic", "retry")
_EVENT_FIELDS = {
    "event_id", "kind", "identity", "status", "started_at", "finished_at",
    "calls", "details",
}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _empty():
    return {"schema_version": 1, "purpose": "posttraining_cost_ledger", "events": []}


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON constant in cost ledger: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key in cost ledger: {key}")
        result[key] = value
    return result


def _json_value(value):
    """Reject silently converted object keys and non-JSON values, including NaN."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not (-float("inf") < value < float("inf")):
            raise ValueError("Ledger details must contain finite JSON numbers")
        return
    if type(value) is list:
        for item in value:
            _json_value(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _json_value(item)
        return
    raise ValueError("Ledger details must contain JSON values and string object keys")


def _timestamp(value):
    if type(value) is not str:
        raise ValueError("Ledger timestamps must be timezone-aware strings")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Invalid ledger timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("Ledger timestamps must use UTC")


def _validate(document):
    if (type(document) is not dict
            or set(document) != {"schema_version", "purpose", "events"}
            or type(document["schema_version"]) is not int
            or document["schema_version"] != 1
            or document["purpose"] != "posttraining_cost_ledger"
            or type(document["events"]) is not list):
        raise ValueError("Unsupported or incomplete cost ledger")
    seen = set()
    for event in document["events"]:
        if type(event) is not dict or set(event) != _EVENT_FIELDS:
            raise ValueError("Invalid cost event fields")
        identity = event["event_id"]
        if (type(identity) is not str or re.fullmatch(r"[0-9a-f]{32}", identity) is None
                or identity in seen):
            raise ValueError("Invalid or duplicate cost event id")
        seen.add(identity)
        if event["kind"] not in KINDS:
            raise ValueError("Unknown cost event kind")
        if type(event["identity"]) is not str or not event["identity"].strip():
            raise ValueError("Cost events require a nonempty work identity")
        _timestamp(event["started_at"])
        calls = event["calls"]
        if calls is not None and (type(calls) is not int or calls < 0):
            raise ValueError("Known cost must be a nonnegative integer")
        if type(event["details"]) is not dict:
            raise ValueError("Cost event details must be a JSON object")
        _json_value(event["details"])
        if event["status"] == "running":
            if calls is not None or event["finished_at"] is not None:
                raise ValueError("An unfinished event cannot claim a known final cost")
        elif event["status"] == "completed":
            _timestamp(event["finished_at"])
        else:
            raise ValueError("Unknown cost event status")
    return document


def _path(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("The cost ledger needs an existing run directory")
    path = root / LEDGER_FILENAME
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("The cost ledger must be a regular retained file")
    return path


def _read(root):
    path = _path(root)
    if not path.exists():
        return _empty()
    try:
        document = json.loads(path.read_text(encoding="utf-8"),
                              object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("Invalid cost ledger JSON") from exc
    return _validate(document)


def _write(root, document):
    _validate(document)
    path = _path(root)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(document, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        # Persist the directory entry as well as the new file contents on POSIX.
        descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def begin_event(root, kind, identity):
    """Persist an open event before computation; repeated identities append events."""
    if kind not in KINDS:
        raise ValueError("Unknown cost event kind")
    if type(identity) is not str or not identity.strip():
        raise ValueError("Cost events require a nonempty work identity")
    document = _read(root)
    event_id = uuid4().hex
    document["events"].append({
        "event_id": event_id, "kind": kind, "identity": identity,
        "status": "running", "started_at": _now(), "finished_at": None,
        "calls": None, "details": {},
    })
    _write(root, document)
    return event_id


def end_event(root, event_id, calls: int | None, details: dict) -> None:
    """Close an event once; ``calls=None`` preserves uncertainty about its cost.

    Completion refers to the accounting record, not experimental success. Details
    can record a failed outcome or a known lower bound without inventing a total.
    """
    if calls is not None and (type(calls) is not int or calls < 0):
        raise ValueError("Known cost must be a nonnegative integer")
    if type(details) is not dict:
        raise ValueError("Cost event details must be a JSON object")
    _json_value(details)
    document = _read(root)
    event = next((item for item in document["events"] if item["event_id"] == event_id), None)
    if event is None:
        raise ValueError("Unknown cost event id")
    if event["status"] != "running":
        raise ValueError("A completed cost event cannot be overwritten")
    event.update(status="completed", finished_at=_now(), calls=calls, details=details)
    _write(root, document)


def read_ledger(root) -> dict:
    """Validate records without mutation and return known counts plus unknowns.

    A missing ledger in an existing directory is an empty ledger. An artifact
    verifier that promises retained accounting must separately require the file.
    ``validation_rank_ic_calls_known`` includes internal and external validation;
    diagnostic and retry costs are reported separately, never double-counted.
    """
    document = _read(root)
    totals = {kind: 0 for kind in KINDS}
    unknown_by_kind = {kind: 0 for kind in KINDS}
    unknown = []
    events = document["events"]
    for event in events:
        if event["calls"] is None:
            unknown.append(event["event_id"])
            unknown_by_kind[event["kind"]] += 1
        else:
            totals[event["kind"]] += event["calls"]
    return {
        **document,
        "event_count": len(events),
        "completed_events": sum(event["status"] == "completed" for event in events),
        "running_events": sum(event["status"] == "running" for event in events),
        "unknown_events": len(unknown),
        "unknown_event_ids": unknown,
        "unknown_events_by_kind": unknown_by_kind,
        "calls_known_by_kind": totals,
        "validation_rank_ic_calls_known": totals["internal_validation"] + totals["validation"],
        "diagnostic_rank_ic_calls_known": totals["diagnostic"],
        "retry_rank_ic_calls_known": totals["retry"],
        "all_calls_known": not unknown,
    }
