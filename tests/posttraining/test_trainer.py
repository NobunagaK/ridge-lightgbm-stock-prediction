"""Synthetic update signs, fair budgets, exact stochastic continuation and failures."""

from dataclasses import replace
import json

import numpy as np
import pytest

from stockrank.posttraining import trainer
from stockrank.posttraining.policy import LinearPolicy
from stockrank.posttraining.rewards import Week
from stockrank.posttraining.trainer import CurveConfig, load_checkpoint, run_curve


@pytest.fixture
def inputs():
    rng = np.random.default_rng(310)
    theta = np.array([.4, -.2, .1])
    policy = LinearPolicy(theta, theta, .002, .03)
    weeks = []
    for index in range(12):
        x = rng.normal(size=(6, 3))
        y = x @ np.array([.03, .02, -.01]) + rng.normal(0, .001, 6)
        weeks.append(Week(f"synthetic-{index}", x, y))
    return policy, weeks


def config(method="E-PG", steps=5, nodes=(2, 5), **kwargs):
    return CurveConfig(method, .003, .1, steps, nodes, purpose="teaching", **kwargs)


@pytest.mark.parametrize("method", ["E-PG", "E-SPSA", "C-RANK"])
def test_interrupted_curve_restores_every_random_and_optimizer_state(inputs, tmp_path, method):
    policy, weeks = inputs
    setting = config(method)
    uninterrupted = run_curve(policy, weeks, setting, 42, tmp_path / "full")
    partial = run_curve(policy, weeks, setting, 42, tmp_path / "resumed", stop_after=3)
    assert partial["status"] == "interrupted" and partial["step"] == 3
    resumed = run_curve(policy, weeks, setting, 42, tmp_path / "resumed", resume=True)
    assert uninterrupted["status"] == resumed["status"] == "completed"
    before = load_checkpoint(tmp_path / "full/latest.json")
    after = load_checkpoint(tmp_path / "resumed/latest.json")
    for name in ("policy", "adam", "rng_states", "budget", "trajectory", "checkpoints", "recovery_snapshots"):
        assert before[name] == after[name]
    np.testing.assert_allclose(after["policy"]["theta"], before["policy"]["theta"], atol=1e-12, rtol=1e-12)
    assert after["resume_count"] == 1
    assert [node["step"] for node in resumed["checkpoints"]] == [2, 5]
    assert len(resumed["trajectory"]) == 5
    for row in resumed["trajectory"]:
        assert len(row["week_keys"]) == len(set(row["week_keys"])) == 8
    same = run_curve(policy, weeks, setting, 42, tmp_path / "resumed", resume=True)
    assert same == resumed


def test_equal_pg_spsa_reward_budget_and_distinct_pair_cost(inputs, tmp_path):
    policy, weeks = inputs
    pg = run_curve(policy, weeks, config("E-PG", 8, (8,)), 2, tmp_path / "pg")
    spsa = run_curve(policy, weeks, config("E-SPSA", 1, (1,)), 2, tmp_path / "spsa")
    rank = run_curve(policy, weeks, config("C-RANK", 8, (8,)), 2, tmp_path / "rank")
    assert pg["budget"]["training_reward_calls"] == spsa["budget"]["training_reward_calls"] == 512
    assert rank["budget"]["training_reward_calls"] == 0
    assert rank["budget"]["training_pair_evals"] == 8 * 8 * (6 * 5 // 2)
    for result in (pg, spsa, rank):
        assert result["budget"]["validation_rank_ic_calls"] == 0
        assert result["budget"]["diagnostic_calls"] == 0
        assert result["budget"]["retry_overhead"] == {
            "attempts": 0, "reward_calls": 0, "pair_evals": 0, "unknown_events": 0, "unknown_updates": 0}
        assert result["budget"]["actual_costs_complete"] is True


def test_sampling_stream_is_independent_of_action_noise_consumption(inputs, tmp_path):
    policy, weeks = inputs
    first = run_curve(policy, weeks, config(samples=8), 13, tmp_path / "k8")
    second = run_curve(policy, weeks, config(samples=16), 13, tmp_path / "k16")
    assert [r["week_keys"] for r in first["trajectory"]] == [r["week_keys"] for r in second["trajectory"]]
    a, b = (load_checkpoint(tmp_path / name / "latest.json") for name in ("k8", "k16"))
    assert a["rng_states"]["weeks"] == b["rng_states"]["weeks"]
    assert a["rng_states"]["noise"] != b["rng_states"]["noise"]
    assert a["rng_states"]["directions"] == b["rng_states"]["directions"]


@pytest.mark.parametrize("method", ["E-PG", "E-SPSA", "C-RANK"])
def test_update_sign_analytic_kl_and_spsa_schedule(inputs, tmp_path, monkeypatch, method):
    policy, weeks = inputs
    reward_ascent = np.array([1., -2., .5])
    kl_gradient = np.array([.2, .3, -.1])
    monkeypatch.setattr(trainer, "kl_value_gradient", lambda policy, x: (.4, kl_gradient))
    monkeypatch.setattr(trainer, "pg_gradient", lambda *a, **k: (reward_ascent, {"reward_calls": 64, "reward_mean": .1}))
    monkeypatch.setattr(trainer, "spsa_gradient", lambda *a, **k: (reward_ascent, {"reward_calls": 512, "reward_mean": .1}))
    monkeypatch.setattr(trainer, "pairwise_loss_gradient", lambda *a, **k: (.2, -reward_ascent, 120))
    setting = config(method, 1, (1,))
    result = run_curve(policy, weeks, setting, 7, tmp_path / method)
    assert result["status"] == "completed"
    saved = load_checkpoint(tmp_path / method / "latest.json")
    loss_gradient = -reward_ascent + .1 * kl_gradient
    if method == "E-SPSA":
        expected = policy.theta - .003 / 10**.602 * loss_gradient
        assert saved["adam"] is None
    else:
        expected = policy.theta - .003 * loss_gradient / (np.abs(loss_gradient) + 1e-8)
        np.testing.assert_allclose(saved["adam"]["m"], .1 * loss_gradient)
        np.testing.assert_allclose(saved["adam"]["v"], .001 * loss_gradient**2)
    np.testing.assert_allclose(saved["policy"]["theta"], expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_array_equal(saved["policy"]["theta0"], policy.theta0)


def test_total_gradient_is_clipped_before_adam_moments(inputs, tmp_path, monkeypatch):
    policy, weeks = inputs
    monkeypatch.setattr(trainer, "pg_gradient", lambda *a, **k: (np.array([60., 80., 0.]), {"reward_calls": 64, "reward_mean": .2}))
    run_curve(policy, weeks, config(steps=1, nodes=(1,)), 5, tmp_path)
    saved = load_checkpoint(tmp_path / "latest.json")
    np.testing.assert_allclose(saved["adam"]["m"], [-.3, -.4, 0.], atol=1e-14)
    np.testing.assert_allclose(saved["adam"]["v"], [.009, .016, 0.], atol=1e-14)
    assert saved["trajectory"][0]["clipped_gradient_norm"] == pytest.approx(5.)


def test_failure_keeps_prior_nodes_and_cannot_be_automatically_retried(inputs, tmp_path, monkeypatch):
    policy, weeks = inputs
    setting = config(steps=4, nodes=(2, 4))
    original = trainer.pg_gradient
    calls = 0

    def fail_third(policy, batch, noise, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            noise.normal(size=17)
            error = ValueError("synthetic reward failure")
            error.reward_calls = 11
            raise error
        return original(policy, batch, noise, **kwargs)

    monkeypatch.setattr(trainer, "pg_gradient", fail_third)
    failed = run_curve(policy, weeks, setting, 31, tmp_path / "retry")
    assert failed["status"] == "failed" and failed["step"] == 2
    assert [n["step"] for n in failed["checkpoints"]] == [2]
    load_checkpoint(tmp_path / "retry" / failed["checkpoints"][0]["path"])
    assert failed["budget"]["retry_overhead"] == {
        "attempts": 1, "reward_calls": 11, "pair_evals": 0, "unknown_events": 0, "unknown_updates": 0}
    assert failed["budget"]["training_reward_calls"] == 128
    assert failed["budget"]["actual_reward_calls"] == 139
    monkeypatch.setattr(trainer, "pg_gradient", original)
    repeated = run_curve(policy, weeks, setting, 31, tmp_path / "retry", resume=True)
    assert repeated == failed
    assert repeated["budget"]["training_reward_calls"] == 128
    assert repeated["budget"]["actual_reward_calls"] == 139


def test_ungraceful_running_state_resume_reports_unknown_inflight_cost(inputs, tmp_path):
    policy, weeks = inputs
    setting = config()
    run_curve(policy, weeks, setting, 1, tmp_path, stop_after=1)
    path = tmp_path / "latest.json"
    state = load_checkpoint(path)
    # Simulate the durable state left by a process killed during the next update.
    state["status"] = "running"
    trainer._publish(path, state)
    result = run_curve(policy, weeks, setting, 1, tmp_path, resume=True)
    assert result["status"] == "completed"
    assert result["budget"]["retry_overhead"]["unknown_events"] == 1
    assert result["budget"]["retry_overhead"]["unknown_updates"] is None
    assert result["budget"]["actual_costs_complete"] is False
    assert result["budget"]["actual_reward_calls"] == result["budget"]["training_reward_calls"]
    load_checkpoint(path)


@pytest.mark.parametrize("learning_rate,steps,nodes", [(0., 3, (3,)), (.003, 0, ())])
def test_zero_update_controls_preserve_initial_parameters(inputs, tmp_path, learning_rate, steps, nodes):
    policy, weeks = inputs
    setting = replace(config(), learning_rate=learning_rate, max_steps=steps, checkpoints=nodes)
    result = run_curve(policy, weeks, setting, 4, tmp_path)
    assert result["status"] == "completed"
    np.testing.assert_array_equal(load_checkpoint(tmp_path / "latest.json")["policy"]["theta"], policy.theta)


def test_resume_rejects_changed_data_reference_config_seed_and_overwrite(inputs, tmp_path):
    policy, weeks = inputs
    setting = config()
    run_curve(policy, weeks, setting, 1, tmp_path, stop_after=1)
    changed = [Week(weeks[0].key, weeks[0].x + .01, weeks[0].y), *weeks[1:]]
    for new_policy, new_weeks, new_setting, seed in (
        (policy, changed, setting, 1), (policy, weeks, replace(setting, beta_kl=.01), 1),
        (policy, weeks, setting, 2), (policy.with_theta(policy.theta + .01), weeks, setting, 1),
    ):
        with pytest.raises(ValueError, match="fingerprint"):
            run_curve(new_policy, new_weeks, new_setting, seed, tmp_path, resume=True)
    with pytest.raises(FileExistsError):
        run_curve(policy, weeks, setting, 1, tmp_path)


def test_checkpoint_corruption_and_invalid_runtime_rejected(inputs, tmp_path):
    policy, weeks = inputs
    run_curve(policy, weeks, config(), 1, tmp_path, stop_after=1)
    path = tmp_path / "latest.json"
    saved = json.loads(path.read_text())
    saved["policy"]["theta"][0] += 1
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="modified"):
        load_checkpoint(path)
    saved["payload_sha256"] = trainer._checksum(saved)
    saved["versions"]["numpy"] = "0.0.0"
    saved["payload_sha256"] = trainer._checksum(saved)
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="version mismatch"):
        load_checkpoint(path)


def test_checkpoint_records_dtype_platform_and_stable_blas_settings(inputs, tmp_path):
    policy, weeks = inputs
    run_curve(policy, weeks, config(), 3, tmp_path, stop_after=1)
    saved = load_checkpoint(tmp_path / "latest.json")["runtime_provenance"]
    assert saved["dtype"] == "float64"
    assert saved["platform"]["machine"] == trainer.platform.machine()
    assert saved["platform"]["byteorder"] in {"little", "big"}
    assert set(saved["thread_environment"]) == set(trainer._THREAD_ENVIRONMENT)
    for pool in saved["blas"]:
        assert pool["user_api"] == "blas"
        assert type(pool["num_threads"]) is int and pool["num_threads"] > 0
        assert "filepath" not in pool


def test_resume_rejects_changed_thread_environment_or_actual_blas_pool(inputs, tmp_path, monkeypatch):
    policy, weeks = inputs
    setting = config()
    run_curve(policy, weeks, setting, 3, tmp_path, stop_after=1)
    with monkeypatch.context() as patch:
        patch.setenv("OMP_NUM_THREADS", "999999")
        with pytest.raises(ValueError, match="execution environment"):
            run_curve(policy, weeks, setting, 3, tmp_path, resume=True)
    pools = trainer.threadpool_info()
    changed = [dict(pool) for pool in pools]
    blas = next((pool for pool in changed if pool.get("user_api") == "blas"), None)
    if blas is None:
        changed.append({"user_api": "blas", "internal_api": "synthetic", "num_threads": 1})
    else:
        blas["num_threads"] += 1
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "threadpool_info", lambda: changed)
        with pytest.raises(ValueError, match="execution environment"):
            load_checkpoint(tmp_path / "latest.json")
    assert load_checkpoint(tmp_path / "latest.json")["status"] == "interrupted"


def test_checkpoint_ignores_blas_installation_paths_and_unrelated_openmp(inputs, tmp_path, monkeypatch):
    policy, weeks = inputs
    run_curve(policy, weeks, config(), 3, tmp_path, stop_after=1)
    pools = [dict(pool, filepath="/different/installation/library.so") for pool in trainer.threadpool_info()]
    pools.append({"user_api": "openmp", "internal_api": "openmp", "num_threads": 71,
                  "filepath": "/unrelated/runtime.so"})
    monkeypatch.setattr(trainer, "threadpool_info", lambda: pools)
    assert load_checkpoint(tmp_path / "latest.json")["step"] == 1


def test_atomic_replacement_failure_retains_previous_complete_file(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    trainer._atomic_json(path, {"step": 1})
    monkeypatch.setattr(trainer.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("simulated disk issue")))
    with pytest.raises(OSError, match="disk issue"):
        trainer._atomic_json(path, {"step": 2})
    assert json.loads(path.read_text()) == {"step": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_registered_research_terminal_budgets_and_config_roundtrip():
    for method, maximum in (("E-PG", 64), ("C-RANK", 128), ("E-SPSA", 8)):
        setting = CurveConfig(method, .003, .1, maximum, (maximum,))
        assert CurveConfig.from_dict(setting.to_dict()) == setting
    CurveConfig("E-PG", .001, 0., 64, (64,), baseline="zero", purpose="ablation")
    for changes in ({"max_steps": 7, "checkpoints": (7,)}, {"batch_size": 7},
                    {"learning_rate": 0.}, {"checkpoints": (64, 64)}):
        with pytest.raises(ValueError):
            CurveConfig(**({"method": "E-PG", "learning_rate": .001, "beta_kl": .1,
                            "max_steps": 64, "checkpoints": (64,)} | changes))


def test_research_rejects_small_policy_and_too_few_weeks(inputs, tmp_path):
    policy, weeks = inputs
    with pytest.raises(ValueError, match="F3"):
        run_curve(policy, weeks, CurveConfig("E-PG", .001, .1, 64, (64,)), 1, tmp_path)
    with pytest.raises(ValueError, match="enough unique"):
        run_curve(policy, weeks[:7], config(), 1, tmp_path)
