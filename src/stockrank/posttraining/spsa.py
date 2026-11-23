"""SPSA reward-ascent estimates, with common random numbers on each +/- pair."""

import numpy as np

from stockrank.posttraining.policy import _finite
from stockrank.posttraining.rewards import Week, rank_ic


def spsa_gradient(policy, weeks, noise_rng, direction_rng, *, iteration, directions=4, samples=8):
    """Return reward ASCENT gradient only; the trainer subtracts analytic KL.

    Distinct directions draw independent noise. Both signs of one direction
    use the same week batch and the same action noise, costing 2*q*B*K rewards.
    """
    batch = tuple(weeks)
    if (not batch or any(not isinstance(week, Week) for week in batch)
            or type(iteration) is not int or iteration < 0
            or type(directions) is not int or directions < 1
            or type(samples) is not int or samples < 1):
        raise ValueError("SPSA needs valid weeks, nonnegative iteration and positive integer counts")
    radius = .05 / (iteration + 1) ** .101
    calls, estimates, differences, observed_rewards = 0, [], [], []
    try:
        for _ in range(directions):
            delta = np.asarray(direction_rng.choice((-1., 1.), size=len(policy.theta)), dtype=float)
            if delta.shape != policy.theta.shape or not np.isin(delta, (-1., 1.)).all():
                raise ValueError("SPSA directions must be Rademacher vectors")
            plus, minus = policy.with_theta(policy.theta + radius * delta), policy.with_theta(policy.theta - radius * delta)
            plus_rewards, minus_rewards = [], []
            for week in batch:
                noise = noise_rng.normal(size=(samples, len(week.y)))
                with np.errstate(over="ignore", invalid="ignore"):
                    plus_actions = plus.scores(week.x) + policy.sigma * noise
                    minus_actions = minus.scores(week.x) + policy.sigma * noise
                _finite(plus_actions, "Positive perturbed actions")
                _finite(minus_actions, "Negative perturbed actions")
                calls += samples
                plus_values = rank_ic(plus_actions, week.y, rank_cache=week)
                calls += samples
                minus_values = rank_ic(minus_actions, week.y, rank_cache=week)
                plus_rewards.append(plus_values)
                minus_rewards.append(minus_values)
                observed_rewards.extend((plus_values, minus_values))
            difference = float(np.mean(plus_rewards) - np.mean(minus_rewards))
            differences.append(difference)
            estimates.append(difference / (2 * radius) * delta)
        gradient = _finite(np.mean(estimates, axis=0), "SPSA gradient")
        norm = float(_finite(np.linalg.norm(gradient), "SPSA gradient norm"))
        rewards = np.concatenate(observed_rewards)
        return gradient, {
            "reward_calls": calls, "probe_reward_mean": float(rewards.mean()),
            "probe_reward_min": float(rewards.min()), "probe_reward_max": float(rewards.max()),
            "reward_semantics": "plus_minus_parameter_probes",
            "perturbation_radius": radius,
            "difference_nonzero_fraction": float(np.mean(np.asarray(differences) != 0)),
            "direction_reward_differences": differences,
            "gradient_norm": norm, "samples": samples, "weeks": len(batch), "directions": directions,
        }
    except BaseException as exc:
        exc.reward_calls = calls
        raise
