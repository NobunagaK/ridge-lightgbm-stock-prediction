"""Independent mathematical and mask checks; every input is synthetic."""

from itertools import product
import json

import numpy as np
import pandas as pd
import pytest

from stockrank.metrics import evaluate_predictions
from stockrank.posttraining import policy_gradient as pg_module
from stockrank.posttraining import spsa as spsa_module
from stockrank.posttraining import rewards as rewards_module
from stockrank.posttraining.controls import pairwise_loss_gradient
from stockrank.posttraining.optimizers import Adam, clip_gradient
from stockrank.posttraining.policy import (
    LinearPolicy, gaussian_log_prob, gaussian_score_gradient, kl_value_gradient,
)
from stockrank.posttraining.policy_gradient import pg_gradient
from stockrank.posttraining.rewards import Week, rank_ic, weeks_from_panel
from stockrank.posttraining.spsa import spsa_gradient


def finite_difference(function, theta, step=1e-6):
    return np.asarray([(function(theta + step * e) - function(theta - step * e)) / (2 * step)
                       for e in np.eye(len(theta))])


def example():
    x = np.array([[1., 0.], [0., 1.], [1., -1.]])
    y = np.array([.4, -.2, .6])
    policy = LinearPolicy(np.array([.2, -.1]), np.array([.1, -.2]), .02, .5)
    return policy, Week("small", x, y)


def test_policy_owns_frozen_state_and_restores_return_units():
    theta, reference = np.array([.2, -.1]), np.array([.1, -.2])
    policy = LinearPolicy(theta, reference, .02, .5)
    theta[:] = 99
    reference[:] = -99
    with pytest.raises(ValueError):
        policy.theta0[0] = 1
    with pytest.raises(ValueError):
        policy.theta[0] = 1
    with pytest.raises(ValueError):
        policy.theta0.setflags(write=True)
    x = np.array([[1., 2.], [-1., 4.]])
    np.testing.assert_allclose(policy.predict_returns(x), .02 + x @ (np.array([.2, -.1]) * .5))
    changed = policy.with_theta([.3, -.1])
    assert changed.b0 == policy.b0 and changed.d0 == policy.d0
    np.testing.assert_array_equal(changed.theta0, policy.theta0)
    assert not np.array_equal(changed.scores(x), policy.scores(x))
    state = json.loads(json.dumps(policy.to_dict(), allow_nan=False))
    restored = LinearPolicy.from_dict(state)
    np.testing.assert_array_equal(restored.scores(x), policy.scores(x))
    assert restored.scores(np.empty((0, 2))).shape == (0,)
    state["schema_version"] = True
    with pytest.raises(ValueError):
        LinearPolicy.from_dict(state)


@pytest.mark.parametrize("theta,reference,b0,d0,sigma", [
    ([], [], 0., 1., .3), ([1.], [1., 2.], 0., 1., .3),
    ([True], [0.], 0., 1., .3), ([1j], [0.], 0., 1., .3),
    ([np.nan], [0.], 0., 1., .3), ([1.], [0.], True, 1., .3),
    ([1.], [0.], 0., 1e-8, .3), ([1.], [0.], 0., 1., 0.),
])
def test_policy_rejects_invalid_shapes_scales_and_numeric_types(theta, reference, b0, d0, sigma):
    with pytest.raises(ValueError):
        LinearPolicy(theta, reference, b0, d0, sigma)


def test_fixed_action_score_gradient_matches_joint_log_density_finite_difference():
    policy, week = example()
    actions = np.array([[.1, -.4, .7], [.3, -.1, .2]])
    gradients = gaussian_score_gradient(policy, week.x, actions)
    for index in range(len(actions)):
        numerical = finite_difference(
            lambda theta: gaussian_log_prob(policy.with_theta(theta), week.x, actions)[index],
            policy.theta,
        )
        np.testing.assert_allclose(gradients[index], numerical, atol=1e-9, rtol=1e-8)
    mean = policy.scores(week.x)
    expected = ((actions - mean) / policy.sigma ** 2) @ week.x
    np.testing.assert_allclose(gradients, expected)
    # Summing stock log densities is observable, not an untested normalization choice.
    duplicated = gaussian_score_gradient(policy, np.tile(week.x, (2, 1)), np.tile(actions, (1, 2)))
    np.testing.assert_allclose(duplicated, 2 * gradients)
    with pytest.raises(ValueError):
        gaussian_score_gradient(policy, week.x, actions[0])
    with pytest.raises(ValueError):
        policy.scores(np.ones((3, 1)))


def test_kl_is_mean_per_stock_and_analytic_gradient_matches_finite_difference():
    policy, week = example()
    value, gradient = kl_value_gradient(policy, week.x)
    displacement = week.x @ (policy.theta - policy.theta0)
    assert value == pytest.approx(np.mean(displacement ** 2) / (2 * .3 ** 2))
    numerical = finite_difference(lambda theta: kl_value_gradient(policy.with_theta(theta), week.x)[0],
                                  policy.theta)
    np.testing.assert_allclose(gradient, numerical, atol=1e-10, rtol=1e-7)
    duplicated_value, duplicated_gradient = kl_value_gradient(policy, np.tile(week.x, (3, 1)))
    assert duplicated_value == pytest.approx(value)
    np.testing.assert_allclose(duplicated_gradient, gradient)
    initial_value, initial_gradient = kl_value_gradient(policy.with_theta(policy.theta0), week.x)
    assert initial_value == 0
    np.testing.assert_array_equal(initial_gradient, np.zeros(2))


def test_average_tie_rank_ic_matches_hand_calculations_and_batch_shapes():
    assert rank_ic([1, 2, 3], [1, 2, 3]) == pytest.approx(1)
    assert rank_ic([3, 2, 1], [1, 2, 3]) == pytest.approx(-1)
    assert rank_ic([2, 1, 3], [1, 2, 3]) == pytest.approx(.5)
    tied = np.array([[[1, 1, 3], [3, 3, 1]], [[2, 2, 4], [4, 4, 2]]])
    result = rank_ic(tied, [1, 2, 3])
    np.testing.assert_allclose(result, [[np.sqrt(3) / 2, -np.sqrt(3) / 2]] * 2)
    for actions, labels in (([1, 1, 1], [1, 2, 3]), ([1, 2, 3], [0, 0, 0]),
                            ([1, np.nan, 3], [1, 2, 3]), ([1, 2, 3], [1, np.inf, 3]),
                            ([1], [1]), ([True, False], [1, 2])):
        with pytest.raises(ValueError):
            rank_ic(actions, labels)


def test_week_cache_preserves_ties_and_avoids_resorting_targets(monkeypatch):
    policy = LinearPolicy([.2], [.2], 0., 1.)
    week = Week("cached-ties", [[1.], [2.], [3.]], [1., 1., 3.])
    actions = np.array([[1., 3., 2.], [3., 2., 1.]])
    expected = rank_ic(actions, week.y)
    original = rewards_module.rankdata
    calls = []
    def only_sort_actions(values, *args, **kwargs):
        calls.append(np.asarray(values).shape)
        assert np.asarray(values).ndim >= 2, "Cached true labels must not be re-sorted"
        return original(values, *args, **kwargs)
    monkeypatch.setattr(rewards_module, "rankdata", only_sort_actions)
    np.testing.assert_array_equal(rank_ic(actions, week.y, rank_cache=week), expected)
    pg_gradient(policy, [week], np.random.default_rng(11))
    spsa_gradient(policy, [week], np.random.default_rng(29), np.random.default_rng(47), iteration=0)
    assert len(calls) == 1 + 1 + 2 * 4
    with pytest.raises(ValueError):
        week.label_ranks.setflags(write=True)
    with pytest.raises(ValueError, match="exact"):
        rank_ic(actions, [1., 2., 3.], rank_cache=week)


def panel_example():
    frames, features = [], []
    for number, (session, qualified) in enumerate((('2020-01-03', 50), ('2020-01-10', 39), ('2020-01-17', 50))):
        n = 51
        eligible = np.arange(n) < qualified
        labels = np.arange(n, dtype=float)
        labels[:10] = np.nan
        if number == 2:
            labels[10:] = 2.
        frames.append(pd.DataFrame({"row_id": [f"{number}-{i}" for i in range(n)],
                                    "signal_session": session, "eligible": eligible,
                                    "ranking_eligible": qualified >= 40,
                                    "eligible_count": qualified, "label": labels}))
        values = np.column_stack((np.arange(n, dtype=float), np.arange(n, dtype=float) % 7))
        values[~eligible] = np.nan
        features.append(pd.DataFrame(values, columns=["x0", "x1"]))
    return pd.concat(frames, ignore_index=True), pd.concat(features, ignore_index=True)


def test_full_panel_mask_retains_signal_gate_before_missing_label_filter():
    rows, transformed = panel_example()
    before = transformed.copy(deep=True)
    weeks = weeks_from_panel(rows, transformed)
    assert len(weeks) == 1 and weeks[0].key == "2020-01-03" and len(weeks[0].y) == 40
    np.testing.assert_array_equal(weeks[0].y, np.arange(10, 50))
    prediction = transformed["x0"].to_numpy()
    evaluation = evaluate_predictions(rows, prediction)
    assert evaluation["rank_status"].tolist() == ["ok", "below_minimum_stocks", "constant_target"]
    assert evaluation.loc[0, "rank_ic"] == pytest.approx(rank_ic(weeks[0].x[:, 0], weeks[0].y))
    pd.testing.assert_frame_equal(before, transformed)
    with pytest.raises(ValueError):
        weeks[0].y[0] = 7
    with pytest.raises(ValueError):
        weeks[0].x.setflags(write=True)
    changed = transformed.copy()
    changed.loc[0, "x0"] = np.nan  # Eligible but missing-label rows must still have valid features.
    with pytest.raises(ValueError):
        weeks_from_panel(rows, changed)
    with pytest.raises(ValueError):
        weeks_from_panel(rows, transformed.iloc[::-1])


def test_pg_loo_is_per_week_and_matches_fixed_action_surrogate_gradient():
    policy, first = example()
    second = Week("other", [[0., 1.], [1., 2.], [2., 0.], [1., -1.]], [.1, .4, -.2, .3])
    weeks = [first, second]
    actual, stats = pg_gradient(policy, weeks, np.random.default_rng(11))
    rng = np.random.default_rng(11)
    frozen = []
    for week in weeks:
        actions = policy.scores(week.x) + policy.sigma * rng.normal(size=(8, len(week.y)))
        rewards = rank_ic(actions, week.y)
        advantages = rewards - (rewards.sum() - rewards) / 7
        frozen.append((week.x, actions, advantages))
    def objective(theta):
        candidate = policy.with_theta(theta)
        return np.mean([np.mean(advantages * gaussian_log_prob(candidate, x, actions))
                        for x, actions, advantages in frozen])
    expected = finite_difference(objective, policy.theta)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)
    assert stats["reward_calls"] == 16 and stats["weeks"] == 2 and stats["samples"] == 8
    assert len(stats["week_reward_means"]) == 2
    json.dumps(stats, allow_nan=False)


def test_pg_negative_mse_monte_carlo_uses_independent_batches_and_five_se(monkeypatch):
    policy = LinearPolicy([.2, -.1], [.2, -.1], 0., 1.)
    week = Week("independent", [[1., 0.], [0., 1.], [1., -1.]], [.4, -.2, .6])
    monkeypatch.setattr(pg_module, "rank_ic", lambda actions, labels, **kwargs: -np.mean((actions - labels) ** 2, axis=-1))
    rng = np.random.default_rng(42)
    groups = 6000
    estimates = np.array([pg_gradient(policy, [week], rng)[0] for _ in range(groups)])
    exact = -2 / len(week.y) * week.x.T @ (policy.scores(week.x) - week.y)
    standard_error = estimates.std(axis=0, ddof=1) / np.sqrt(groups)
    assert np.all(np.abs(estimates.mean(axis=0) - exact) < 5 * standard_error)


def test_zero_baseline_ablation_and_zero_learning_rate_preserve_contract():
    policy, week = example()
    rng = np.random.default_rng(29)
    gradient, stats = pg_gradient(policy, [week], rng, samples=1, baseline="zero")
    actions = policy.scores(week.x) + .3 * np.random.default_rng(29).normal(size=(1, 3))
    expected = rank_ic(actions, week.y)[0] * gaussian_score_gradient(policy, week.x, actions)[0]
    np.testing.assert_allclose(gradient, expected)
    assert stats["reward_calls"] == 1
    np.testing.assert_array_equal(Adam(2, 0).step(policy.theta, -gradient), policy.theta)
    with pytest.raises(ValueError):
        pg_gradient(policy, [week], rng, samples=1)


def test_spsa_quadratic_gradient_with_enumerated_rademacher_directions(monkeypatch):
    policy = LinearPolicy([.2, -.1], [.2, -.1], 0., 1.)
    week = Week("quadratic", np.eye(2), [1., -2.])
    monkeypatch.setattr(spsa_module, "rank_ic", lambda actions, labels, **kwargs: -np.mean((actions - labels) ** 2, axis=-1))
    class ZeroNoise:
        def normal(self, *, size):
            return np.zeros(size)
    class AllDirections:
        def __init__(self):
            self.values = iter(product((-1., 1.), repeat=2))
        def choice(self, choices, *, size):
            assert size == 2
            return np.array(next(self.values))
    gradient, stats = spsa_gradient(policy, [week], ZeroNoise(), AllDirections(), iteration=0)
    exact = -2 / 2 * (policy.theta - week.y)
    np.testing.assert_allclose(gradient, exact, atol=1e-12, rtol=0)
    assert stats["reward_calls"] == 64 and stats["perturbation_radius"] == .05
    advanced = policy.with_theta(policy.theta + .1 * gradient)
    assert np.mean((advanced.scores(week.x) - week.y) ** 2) < np.mean((policy.scores(week.x) - week.y) ** 2)


def test_spsa_reuses_noise_only_within_each_sign_pair(monkeypatch):
    policy, week = example()
    actions_seen = []
    original = spsa_module.rank_ic
    def capture(actions, labels, **kwargs):
        actions_seen.append(actions.copy())
        return original(actions, labels, **kwargs)
    monkeypatch.setattr(spsa_module, "rank_ic", capture)
    _, stats = spsa_gradient(policy, [week] * 8, np.random.default_rng(47), np.random.default_rng(71), iteration=3)
    assert stats["reward_calls"] == 512
    # A paired action difference is deterministic across its K action samples.
    for positive, negative in zip(actions_seen[::2], actions_seen[1::2]):
        difference = positive - negative
        np.testing.assert_allclose(difference, np.broadcast_to(difference[0], difference.shape), atol=1e-15)
    assert not np.array_equal(actions_seen[0] - actions_seen[0].mean(axis=0),
                              actions_seen[16] - actions_seen[16].mean(axis=0))


def test_failed_reward_attempts_preserve_budget_accounting(monkeypatch):
    policy, week = example()
    def fail(actions, labels, **kwargs):
        raise ValueError("synthetic reward failure")
    monkeypatch.setattr(pg_module, "rank_ic", fail)
    with pytest.raises(ValueError) as failure:
        pg_gradient(policy, [week], np.random.default_rng(11))
    assert failure.value.reward_calls == 8
    monkeypatch.setattr(spsa_module, "rank_ic", fail)
    with pytest.raises(ValueError) as failure:
        spsa_gradient(policy, [week], np.random.default_rng(11), np.random.default_rng(29), iteration=0)
    assert failure.value.reward_calls == 8


def test_adam_clips_complete_gradient_before_moments_and_restores_exactly():
    adam = Adam(2, .01)
    theta = np.array([.4, -.2])
    updated = adam.step(theta, [6., 8.])  # Clipped to [3, 4], with norm five.
    np.testing.assert_allclose(updated, theta - .01 * np.array([3., 4.]) / (np.array([3., 4.]) + 1e-8))
    state = adam.to_dict()
    np.testing.assert_allclose(state["m"], [.3, .4])
    np.testing.assert_allclose(state["v"], [.009, .016])
    restored = Adam.from_dict(json.loads(json.dumps(state, allow_nan=False)))
    first = .9 * np.array([.3, .4]) + .1 * np.array([-5., 0.])
    second = .999 * np.array([.009, .016]) + .001 * np.array([25., 0.])
    expected = updated - .01 * (first / (1 - .9 ** 2)) / (np.sqrt(second / (1 - .999 ** 2)) + 1e-8)
    actual = adam.step(updated, [-5., 0.])
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(restored.step(updated, [-5., 0.]), actual)


def test_adam_failure_is_atomic_and_invalid_saved_states_are_rejected():
    adam = Adam(2, .01)
    before = adam.to_dict()
    with pytest.raises(ValueError):
        adam.step([1., 2.], [np.inf, 1.])
    assert adam.to_dict() == before
    for key, value in (("step", True), ("v", [-1., 0.]), ("m", [1., 0.]), ("beta1", .8)):
        bad = dict(before, **{key: value})
        with pytest.raises(ValueError):
            Adam.from_dict(bad)
    huge = clip_gradient([1e308, 1e308])
    assert np.isfinite(huge).all()
    assert np.linalg.norm(huge) == pytest.approx(5.)


def test_pairwise_hand_loss_and_unequal_unordered_pair_gradient():
    policy = LinearPolicy([1.], [1.], .4, 1.)
    one = Week("two", [[1.], [0.]], [1., 0.])
    loss, gradient, count = pairwise_loss_gradient(policy, [one])
    assert loss == pytest.approx(np.log1p(np.exp(-1))) and count == 1
    np.testing.assert_allclose(gradient, [-1 / (1 + np.e)])
    second = Week("ties", [[-1.], [2.], [4.]], [0., 1., 1.])
    combined, combined_gradient, count = pairwise_loss_gradient(policy, [one, second])
    second_value = pairwise_loss_gradient(policy, [second])[0]
    assert combined == pytest.approx((loss + second_value) / 2) and count == 3
    numerical = finite_difference(lambda theta: pairwise_loss_gradient(policy.with_theta(theta), [one, second])[0],
                                  policy.theta)
    np.testing.assert_allclose(combined_gradient, numerical, atol=1e-10, rtol=1e-7)
    stable, stable_gradient, _ = pairwise_loss_gradient(policy.with_theta([-1000.]), [one])
    assert stable == pytest.approx(1000.) and np.isfinite(stable_gradient).all()
