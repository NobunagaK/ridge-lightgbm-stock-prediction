"""Per-attempt wall time and process peak RSS for registered experiment packages."""

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import time
from uuid import uuid4

from stockrank.posttraining.artifacts import read_json, write_json


def _peak_rss_bytes():
    # getrusage is a process-lifetime high-water mark, including native NumPy.
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import resource
        scale = 1 if sys.platform == "darwin" else 1024
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)
    return None


class RunMeasurement:
    """Persist known phase durations. A killed attempt keeps its unknown tail."""

    def __init__(self):
        self.start = time.perf_counter()
        self.phases = Counter()
        self.path = None
        self.started_utc = datetime.now(timezone.utc).isoformat()

    def attach(self, root):
        self.path = Path(root) / "runtime" / (uuid4().hex + ".json")
        self.save("running")

    @contextmanager
    def phase(self, name):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.phases[name] += time.perf_counter() - started
            if self.path is not None:
                self.save("running")

    def call(self, phase, fn, *args, **kwargs):
        with self.phase(phase):
            return fn(*args, **kwargs)

    def save(self, status):
        write_json(self.path, {"schema_version": 1, "started_utc": self.started_utc,
                               "status": status, "elapsed_seconds": time.perf_counter() - self.start,
                               "phase_seconds": dict(self.phases), "process_peak_rss_bytes": _peak_rss_bytes()})


def runtime_summary(root):
    """Sum attempts, exposing measured lower bounds separately after hard exits."""
    totals, peaks, unknown, count = Counter(), [], 0, 0
    elapsed = 0.
    for path in sorted((Path(root) / "runtime").glob("*.json")):
        item = read_json(path)
        phases = item["phase_seconds"]
        seconds = item["elapsed_seconds"]
        if (item["schema_version"] != 1 or item["status"] not in {"running", "completed", "failed", "interrupted"}
                or not all(math.isfinite(n) and n >= 0 for n in (*phases.values(), seconds))
                or sum(phases.values()) > seconds + 1e-8):
            raise ValueError("Invalid per-attempt runtime measurements")
        peak = item["process_peak_rss_bytes"]
        if peak is not None and (type(peak) is not int or peak < 0):
            raise ValueError("Invalid process RSS measurement")
        peaks.append(peak)
        totals.update(phases)
        elapsed += seconds
        count += 1
        unknown += item["status"] == "running"
    return {"attempt_count": count, "unknown_tail_attempts": unknown, "elapsed_seconds_known": elapsed,
            "elapsed_seconds": None if unknown else elapsed, "phase_seconds_known": dict(totals),
            "process_peak_rss_bytes_observed": max((p for p in peaks if p is not None), default=None),
            "peak_scope": "process lifetime at recorded boundaries; unavailable platforms report null"}
