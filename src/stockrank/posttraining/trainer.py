"""Resumable CPU float64 curves with explicit stochastic streams and cost ledgers."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import time
from uuid import uuid4

import numpy as np
from threadpoolctl import threadpool_info

from stockrank.posttraining.controls import pairwise_loss_gradient
from stockrank.posttraining.optimizers import Adam, clip_gradient
from stockrank.posttraining.policy import LinearPolicy, kl_value_gradient
from stockrank.posttraining.policy_gradient import pg_gradient
from stockrank.posttraining.rewards import Week
from stockrank.posttraining.spsa import spsa_gradient


_SCHEMA = "stockrank.posttraining_checkpoint"
_METHODS = ("C-RANK", "E-PG", "E-SPSA")
_STREAMS = ("weeks", "noise", "directions")
_STATUSES = ("running", "completed", "interrupted", "failed")
_SOURCES = ("trainer.py", "policy.py", "rewards.py", "optimizers.py",
            "policy_gradient.py", "spsa.py", "controls.py")
_THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_DYNAMIC", "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS", "MKL_DYNAMIC", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value, name, minimum=0.):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be finite and >= {minimum}")
    result = float(value)
    if not np.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return result


@dataclass(frozen=True)
class CurveConfig:
    """A curve budget; the runner separately locks the complete search grid."""

    method: str
    learning_rate: float
    beta_kl: float
    max_steps: int
    checkpoints: tuple[int, ...]
    batch_size: int = 8
    samples: int = 8
    directions: int = 4
    baseline: str = "loo"
    purpose: str = "research"

    def __post_init__(self):
        if self.method not in _METHODS or self.purpose not in {"research", "ablation", "teaching"}:
            raise ValueError("Expected C-RANK/E-PG/E-SPSA and research/ablation/teaching purpose")
        for name in ("learning_rate", "beta_kl"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        _integer(self.max_steps, "max_steps")
        for name in ("batch_size", "samples", "directions"):
            _integer(getattr(self, name), name, 1)
        nodes = self.checkpoints
        if (not isinstance(nodes, (tuple, list))
                or any(type(n) is not int or not 1 <= n <= self.max_steps for n in nodes)
                or list(nodes) != sorted(set(nodes))):
            raise ValueError("checkpoints must be unique increasing positive steps within the budget")
        object.__setattr__(self, "checkpoints", tuple(nodes))
        if self.baseline not in {"loo", "zero"} or (self.method != "E-PG" and self.baseline != "loo"):
            raise ValueError("Only PG supports the zero-baseline ablation")
        if self.method == "E-PG" and self.baseline == "loo" and self.samples < 2:
            raise ValueError("LOO requires at least two samples")
        if self.purpose != "teaching":
            allowed = (8, 16, 32, 64) if self.method == "E-SPSA" else (64, 128, 256, 512)
            if (self.max_steps not in allowed or not nodes or self.max_steps not in nodes
                    or any(n not in allowed for n in nodes)
                    or (self.batch_size, self.samples, self.directions) != (8, 8, 4)
                    or self.learning_rate <= 0):
                raise ValueError("Research curves require registered budgets, 8 weeks/K8/q4 and positive rate")

    def to_dict(self):
        result = asdict(self)
        result["checkpoints"] = list(self.checkpoints)
        return result

    @classmethod
    def from_dict(cls, state):
        if not isinstance(state, dict) or set(state) != set(cls.__dataclass_fields__):
            raise ValueError("Incomplete or unexpected curve configuration")
        return cls(**state)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate checkpoint JSON field")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("Nonfinite checkpoint JSON value: " + value)

    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise ValueError("Checkpoint must be a retained regular JSON file")
    with target.open(encoding="utf-8") as stream:
        result = json.load(stream, object_pairs_hook=pairs, parse_constant=nonfinite)
    _json(result)
    return result


def _atomic_json(path, value):
    """Publish a complete local snapshot; a torn temporary file is never a checkpoint."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name("." + target.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(_json(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _versions():
    return {"python": sys.version.split()[0],
            **{name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")}}


def _source_hashes():
    return {name: sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in _SOURCES}


def _runtime_provenance():
    """Record stable execution settings for same-environment training continuation.

    Installation paths and unrelated OpenMP runtimes are excluded. For example,
    loading LightGBM may add OpenMP libraries without changing these NumPy/SciPy
    curves. Actual BLAS thread counts matter even when no environment variable
    was set. This contract does not apply to prediction-only policy packages.
    """
    fields = ("user_api", "internal_api", "prefix", "version", "num_threads",
              "threading_layer", "architecture")
    blas = [{key: pool.get(key) for key in fields}
            for pool in threadpool_info() if pool.get("user_api") == "blas"]
    return {
        "dtype": np.dtype(np.float64).name,
        "platform": {"system": platform.system(), "machine": platform.machine(), "byteorder": sys.byteorder},
        "thread_environment": {name: os.environ.get(name) for name in _THREAD_ENVIRONMENT},
        "blas": sorted(blas, key=_json),
    }


def _fingerprint(policy, weeks, config):
    digest = sha256(_json({"initial_policy": policy.to_dict(), "config": config.to_dict()}).encode())
    for week in weeks:
        digest.update(_json({"key": week.key, "x_shape": list(week.x.shape), "y_shape": list(week.y.shape)}).encode())
        digest.update(np.ascontiguousarray(week.x, dtype="<f8").tobytes())
        digest.update(np.ascontiguousarray(week.y, dtype="<f8").tobytes())
    return digest.hexdigest()


def _budget():
    return {"training_steps": 0, "training_reward_calls": 0, "training_pair_evals": 0,
            "validation_rank_ic_calls": 0, "diagnostic_calls": 0,
            "retry_overhead": {"attempts": 0, "reward_calls": 0, "pair_evals": 0,
                               "unknown_events": 0, "unknown_updates": 0},
            "actual_reward_calls": 0, "actual_pair_evals": 0, "actual_costs_complete": True}


def _calls_per_step(config):
    if config.method == "C-RANK":
        return 0
    return config.batch_size * config.samples * (2 * config.directions if config.method == "E-SPSA" else 1)


def _rngs(seed):
    seeds = np.random.SeedSequence(seed).spawn(len(_STREAMS))
    return {name: np.random.Generator(np.random.PCG64(child)) for name, child in zip(_STREAMS, seeds)}


def _restore_rngs(states):
    if not isinstance(states, dict) or set(states) != set(_STREAMS):
        raise ValueError("Checkpoint needs all three independent RNG streams")
    result = {}
    for name, state in states.items():
        if not isinstance(state, dict) or state.get("bit_generator") != "PCG64":
            raise ValueError("Expected serialized PCG64 state")
        generator = np.random.Generator(np.random.PCG64())
        try:
            generator.bit_generator.state = deepcopy(state)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid RNG state") from exc
        if generator.bit_generator.state != state:
            raise ValueError("RNG state was not restored exactly")
        result[name] = generator
    return result


def _checksum(state):
    return sha256(_json({k: v for k, v in state.items() if k != "payload_sha256"}).encode()).hexdigest()


def _publish(path, state):
    state["payload_sha256"] = _checksum(state)
    _atomic_json(path, state)


def load_checkpoint(path) -> dict:
    """Validate a mutable training snapshot; this is not a deployable model package."""
    state = _read(path)
    required = {"schema", "schema_version", "status", "seed", "step", "policy", "initial_policy",
                "config", "adam", "rng_states", "input_fingerprint", "week_keys", "versions", "runtime_provenance",
                "source_hashes", "budget", "trajectory", "checkpoints", "recovery_snapshots",
                "error", "elapsed_seconds", "resume_count", "updated_utc", "payload_sha256"}
    if (not isinstance(state, dict) or set(state) != required or state["schema"] != _SCHEMA
            or type(state["schema_version"]) is not int or state["schema_version"] != 1
            or state["status"] not in _STATUSES or state["payload_sha256"] != _checksum(state)):
        raise ValueError("Invalid or modified post-training checkpoint")
    config = CurveConfig.from_dict(state["config"])
    current, initial = LinearPolicy.from_dict(state["policy"]), LinearPolicy.from_dict(state["initial_policy"])
    if (not np.array_equal(current.theta0, initial.theta0)
            or any(getattr(current, key) != getattr(initial, key) for key in ("b0", "d0", "sigma"))):
        raise ValueError("Checkpoint changed the frozen reference policy")
    step = _integer(state["step"], "step")
    _integer(state["seed"], "seed")
    _integer(state["resume_count"], "resume_count")
    _number(state["elapsed_seconds"], "elapsed_seconds")
    if step > config.max_steps or (state["status"] == "completed" and step != config.max_steps):
        raise ValueError("Checkpoint step disagrees with configured budget")
    if state["versions"] != _versions() or state["source_hashes"] != _source_hashes():
        raise ValueError("Checkpoint source/runtime version mismatch; restore its original environment")
    if state["runtime_provenance"] != _runtime_provenance():
        raise ValueError("Checkpoint execution environment mismatch; restore dtype, platform and BLAS/thread settings")
    keys = state["week_keys"]
    if (not isinstance(keys, list) or len(keys) < config.batch_size or len(set(keys)) != len(keys)
            or any(not isinstance(k, str) or not k for k in keys)):
        raise ValueError("Invalid checkpoint week identities")
    if config.method == "E-SPSA":
        if state["adam"] is not None:
            raise ValueError("SPSA must not carry Adam moments")
    else:
        optimizer = Adam.from_dict(state["adam"])
        saved = optimizer.to_dict()
        if (saved["dimension"] != len(current.theta) or saved["learning_rate"] != config.learning_rate
                or saved["step"] != step):
            raise ValueError("Adam state disagrees with the curve")
    _restore_rngs(state["rng_states"])
    counts = state["budget"]
    if not isinstance(counts, dict) or set(counts) != set(_budget()):
        raise ValueError("Incomplete budget ledger")
    for key, value in counts.items():
        if key not in {"retry_overhead", "actual_costs_complete"}:
            _integer(value, key)
    retry = counts["retry_overhead"]
    if not isinstance(retry, dict) or set(retry) != {
            "attempts", "reward_calls", "pair_evals", "unknown_events", "unknown_updates"}:
        raise ValueError("Incomplete retry ledger")
    for key, value in retry.items():
        if key != "unknown_updates":
            _integer(value, key)
    expected_unknown = None if retry["unknown_events"] else 0
    if (retry["unknown_updates"] != expected_unknown
            or type(counts["actual_costs_complete"]) is not bool
            or counts["actual_costs_complete"] != (retry["unknown_events"] == 0)):
        raise ValueError("Unrecorded hard-interruption work must remain explicitly unknown")
    if (counts["training_steps"] != step or counts["training_reward_calls"] != step * _calls_per_step(config)
            or counts["validation_rank_ic_calls"] != 0 or counts["diagnostic_calls"] != 0
            or counts["actual_reward_calls"] != counts["training_reward_calls"] + retry["reward_calls"]
            or counts["actual_pair_evals"] != counts["training_pair_evals"] + retry["pair_evals"]):
        raise ValueError("Inconsistent training/retry cost ledger")
    trajectory = state["trajectory"]
    if (not isinstance(trajectory, list) or len(trajectory) != step
            or [r.get("step") for r in trajectory] != list(range(1, step + 1))
            or sum(r.get("pair_evals", 0) for r in trajectory) != counts["training_pair_evals"]):
        raise ValueError("Trajectory disagrees with update counts")
    for record in trajectory:
        batch = record.get("week_keys", [])
        if len(batch) != config.batch_size or len(set(batch)) != len(batch) or not set(batch).issubset(keys):
            raise ValueError("An update batch must sample distinct original weeks")
        if record.get("reward_calls") != _calls_per_step(config):
            raise ValueError("Trajectory reward budget disagrees with method")
    for name, directory in (("checkpoints", "checkpoints"), ("recovery_snapshots", "recovery")):
        nodes = state[name]
        if not isinstance(nodes, list) or len({n.get("step") for n in nodes}) != len(nodes):
            raise ValueError("Duplicate or invalid checkpoint nodes")
        for node in nodes:
            number = _integer(node["step"], "checkpoint step", 1)
            if number > step or node.get("path") != f"{directory}/step_{number:06d}.json":
                raise ValueError("Invalid checkpoint relative path or future node")
            if name == "checkpoints" and number not in config.checkpoints:
                raise ValueError("Unregistered candidate checkpoint")
    return state


def _result(state):
    return deepcopy({key: state[key] for key in (
        "status", "step", "checkpoints", "recovery_snapshots", "trajectory", "budget", "error",
        "elapsed_seconds", "input_fingerprint", "resume_count",
    )}) | {"latest_checkpoint": "latest.json"}


def run_curve(policy, weeks, config, seed, output_dir, *, resume=False, stop_after=None) -> dict:
    """Run or resume one curve, preserving earlier candidate nodes after failure.

    stop_after is an absolute completed-update count and creates a resumable pause.
    latest.json is replaced atomically after each update; archival recovery nodes
    additionally follow the five-minute/ten-percent rule. No validation is run.
    """
    if not isinstance(policy, LinearPolicy) or not isinstance(config, CurveConfig):
        raise ValueError("Expected LinearPolicy and CurveConfig")
    _integer(seed, "seed")
    if type(resume) is not bool:
        raise ValueError("resume must be boolean")
    if stop_after is not None:
        _integer(stop_after, "stop_after")
    data = tuple(weeks)
    if (len(data) < config.batch_size or any(not isinstance(w, Week) for w in data)
            or len({w.key for w in data}) != len(data)
            or any(w.x.shape[1] != len(policy.theta) for w in data)):
        raise ValueError("Need enough unique weeks with policy-matching feature dimensions")
    if config.purpose != "teaching" and (len(policy.theta) != 15 or policy.sigma != .30):
        raise ValueError("Research curves require the F3 linear Gaussian policy with sigma=0.30")
    root = Path(output_dir)
    if root.is_symlink():
        raise ValueError("Curve directory cannot be a symbolic link")
    fingerprint = _fingerprint(policy, data, config)
    if resume:
        state = load_checkpoint(root / "latest.json")
        if (state["input_fingerprint"] != fingerprint or state["config"] != config.to_dict()
                or state["initial_policy"] != policy.to_dict() or state["seed"] != seed
                or state["week_keys"] != [w.key for w in data]):
            raise ValueError("Resume input/configuration/reference/seed fingerprint mismatch")
        for node in state["checkpoints"] + state["recovery_snapshots"]:
            saved = load_checkpoint(root / node["path"])
            if saved["step"] != node["step"] or saved["input_fingerprint"] != fingerprint:
                raise ValueError("Retained checkpoint differs from this curve")
        if state["status"] in {"completed", "failed"}:
            return _result(state)
        if state["status"] == "running":
            # A process died without a final state. Recorded totals are lower
            # bounds: never invent a precise cost for its in-flight update.
            state["budget"]["retry_overhead"]["unknown_events"] += 1
            state["budget"]["retry_overhead"]["unknown_updates"] = None
            state["budget"]["actual_costs_complete"] = False
        state["resume_count"] += 1
    else:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError("A curve directory may only contain one run; use resume=True")
        generators = _rngs(seed)
        state = {
            "schema": _SCHEMA, "schema_version": 1, "status": "running", "seed": seed, "step": 0,
            "policy": policy.to_dict(), "initial_policy": policy.to_dict(), "config": config.to_dict(),
            "adam": None if config.method == "E-SPSA" else Adam(len(policy.theta), config.learning_rate).to_dict(),
            "rng_states": {name: deepcopy(rng.bit_generator.state) for name, rng in generators.items()},
            "input_fingerprint": fingerprint, "week_keys": [w.key for w in data],
            "versions": _versions(), "source_hashes": _source_hashes(),
            "runtime_provenance": _runtime_provenance(), "budget": _budget(),
            "trajectory": [], "checkpoints": [], "recovery_snapshots": [], "error": None,
            "elapsed_seconds": 0., "resume_count": 0, "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
    current = LinearPolicy.from_dict(state["policy"])
    optimizer = None if state["adam"] is None else Adam.from_dict(state["adam"])
    generators = _restore_rngs(state["rng_states"])
    state["status"], state["error"] = "running", None
    start, previous_elapsed = time.monotonic(), state["elapsed_seconds"]
    last_archive = start
    interval = max(1, int(np.ceil(config.max_steps / 10)))

    def persist():
        state["elapsed_seconds"] = previous_elapsed + time.monotonic() - start
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _publish(root / "latest.json", state)

    persist()
    while state["step"] < config.max_steps:
        if stop_after is not None and state["step"] >= stop_after:
            state["status"] = "interrupted"
            persist()
            return _result(state)
        before_rng = deepcopy(state["rng_states"])
        before_adam = deepcopy(state["adam"])
        calls, pair_count, stats = 0, 0, {}
        iteration = state["step"]
        try:
            positions = generators["weeks"].choice(len(data), size=config.batch_size, replace=False)
            batch = [data[int(i)] for i in positions]
            kl_parts = [kl_value_gradient(current, week.x) for week in batch]
            kl = float(np.mean([part[0] for part in kl_parts]))
            kl_gradient = np.mean([part[1] for part in kl_parts], axis=0)
            if config.method == "C-RANK":
                pair_loss, gradient, pair_count = pairwise_loss_gradient(current, batch)
                loss_gradient = gradient + config.beta_kl * kl_gradient
                objective, reward_mean = pair_loss + config.beta_kl * kl, None
            else:
                if config.method == "E-PG":
                    ascent, stats = pg_gradient(current, batch, generators["noise"],
                                                samples=config.samples, baseline=config.baseline)
                else:
                    ascent, stats = spsa_gradient(current, batch, generators["noise"], generators["directions"],
                                                  iteration=iteration, directions=config.directions, samples=config.samples)
                calls = _integer(stats["reward_calls"], "reward_calls")
                if calls != _calls_per_step(config):
                    raise ValueError("Numerical reward count differs from the declared update budget")
                reward_mean = float(stats["reward_mean"])
                loss_gradient = -ascent + config.beta_kl * kl_gradient
                objective, pair_loss = -reward_mean + config.beta_kl * kl, None
            if not np.isfinite([kl, objective]).all():
                raise ValueError("Nonfinite training objective")
            clipped = clip_gradient(loss_gradient)
            effective_rate = config.learning_rate
            if config.method == "E-SPSA":
                effective_rate /= (iteration + 10) ** .602
                theta = current.theta - effective_rate * clipped
            else:
                theta = optimizer.step(current.theta, loss_gradient)
            updated = current.with_theta(theta)
            # This check adds no reward evaluation and is part of update validation.
            for week in batch:
                updated.scores(week.x)
            record = {"step": iteration + 1, "week_keys": [w.key for w in batch],
                      "reward_calls": calls, "pair_evals": int(pair_count), "reward_mean": reward_mean,
                      "pair_loss": pair_loss, "kl_before_update": kl, "objective_before_update": float(objective),
                      "clipped_gradient_norm": float(np.linalg.norm(clipped)),
                      "effective_learning_rate": float(effective_rate), "estimator": stats}
            _json(record)
        except BaseException as exc:
            # Failed attempts consume work but not a successful update's logical budget.
            failed_calls = max(calls, int(getattr(exc, "reward_calls", 0)))
            failed_pairs = max(pair_count, int(getattr(exc, "pair_evaluations", 0)))
            retry = state["budget"]["retry_overhead"]
            retry["attempts"] += 1
            retry["reward_calls"] += failed_calls
            retry["pair_evals"] += failed_pairs
            state["budget"]["actual_reward_calls"] += failed_calls
            state["budget"]["actual_pair_evals"] += failed_pairs
            state["rng_states"], state["adam"] = before_rng, before_adam
            state["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            state["error"] = f"{type(exc).__name__}: {exc}"
            persist()
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            return _result(state)
        current = updated
        state["step"] = iteration + 1
        state["policy"] = current.to_dict()
        state["adam"] = None if optimizer is None else optimizer.to_dict()
        state["rng_states"] = {name: deepcopy(rng.bit_generator.state) for name, rng in generators.items()}
        counts = state["budget"]
        counts["training_steps"] += 1
        counts["training_reward_calls"] += calls
        counts["training_pair_evals"] += int(pair_count)
        counts["actual_reward_calls"] += calls
        counts["actual_pair_evals"] += int(pair_count)
        state["trajectory"].append(record)
        if state["step"] == config.max_steps:
            state["status"] = "completed"
        candidate = state["step"] in config.checkpoints
        periodic = state["step"] % interval == 0 or time.monotonic() - last_archive >= 300
        node = {"step": state["step"], "budget": deepcopy(counts)}
        if candidate:
            state["checkpoints"].append(node | {"path": f"checkpoints/step_{state['step']:06d}.json"})
        if periodic:
            state["recovery_snapshots"].append(node | {"path": f"recovery/step_{state['step']:06d}.json"})
        # Publish referenced archives before latest; interruption leaves the old
        # latest snapshot self-contained, never pointing at an unfinished file.
        state["elapsed_seconds"] = previous_elapsed + time.monotonic() - start
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        if candidate:
            _publish(root / state["checkpoints"][-1]["path"], state)
        if periodic:
            _publish(root / state["recovery_snapshots"][-1]["path"], state)
            last_archive = time.monotonic()
        _publish(root / "latest.json", state)
    state["status"] = "completed"
    persist()
    return _result(state)
