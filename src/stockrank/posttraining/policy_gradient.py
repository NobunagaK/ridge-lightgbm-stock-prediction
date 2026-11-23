"""Gaussian reward-ascent score gradients with within-week LOO baselines."""

import numpy as np

from stockrank.posttraining.policy import _finite, gaussian_score_gradient
from stockrank.posttraining.rewards import Week, rank_ic


def pg_gradient(policy, weeks, noise_rng, *, samples=8, baseline="loo"):
    """Return reward ASCENT gradient only, plus attempted-reward accounting.

    The trainer composes loss = -reward + beta * KL, then clips and applies
    Adam. Actions/advantages here are frozen sampled values, not reparameterized
    functions of theta. Every call draws fresh independent action vectors.
    """
    batch = tuple(weeks)
    if (not batch or any(not isinstance(week, Week) for week in batch)
            or type(samples) is not int or samples < 1
            or baseline not in ("loo", "zero") or (baseline == "loo" and samples < 2)):
        raise ValueError("PG needs valid weeks, positive samples and loo (K>=2) or zero baseline")
    calls, gradients, weekly_rewards = 0, [], []
    try:
        for week in batch:
            mean = policy.scores(week.x)
            with np.errstate(over="ignore", invalid="ignore"):
                actions = mean + policy.sigma * noise_rng.normal(size=(samples, len(week.y)))
            _finite(actions, "Sampled actions")
            calls += samples
            rewards = rank_ic(actions, week.y, rank_cache=week)
            advantages = rewards.copy()
            if baseline == "loo":
                advantages -= (rewards.sum() - rewards) / (samples - 1)
            score = gaussian_score_gradient(policy, week.x, actions)
            with np.errstate(over="ignore", invalid="ignore"):
                gradients.append(np.mean(advantages[:, None] * score, axis=0))
            weekly_rewards.append(rewards)
        with np.errstate(over="ignore", invalid="ignore"):
            gradient = _finite(np.mean(gradients, axis=0), "PG gradient")
            norm = float(_finite(np.linalg.norm(gradient), "PG gradient norm"))
        rewards = np.concatenate(weekly_rewards)
        return gradient, {
            "reward_calls": calls, "reward_mean": float(rewards.mean()),
            "reward_min": float(rewards.min()), "reward_max": float(rewards.max()),
            "week_reward_means": [float(values.mean()) for values in weekly_rewards],
            "gradient_norm": norm, "samples": samples, "weeks": len(batch), "baseline": baseline,
        }
    except BaseException as exc:
        # Retain attempted vector evaluations even if a batched reward call fails.
        exc.reward_calls = calls
        raise
