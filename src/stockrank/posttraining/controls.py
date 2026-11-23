"""The differentiable ranking control on unique unequal-label stock pairs."""

import numpy as np
from scipy.special import expit

from stockrank.posttraining.policy import _finite
from stockrank.posttraining.rewards import Week


def pairwise_loss_gradient(policy, weeks):
    """Return week-mean pairwise loss/gradient and evaluated unordered pairs.

    This is the ranking loss only; the trainer adds the same mean KL used by
    PG/SPSA. Duplicate directed pairs and equal-label pairs are never counted.
    """
    batch = tuple(weeks)
    if not batch or any(not isinstance(week, Week) for week in batch):
        raise ValueError("Pairwise loss needs at least one valid Week")
    count, losses, gradients = 0, [], []
    try:
        for week in batch:
            scores = policy.scores(week.x)
            left, right = np.triu_indices(len(week.y), k=1)
            unequal = week.y[left] != week.y[right]
            left, right = left[unequal], right[unequal]
            if not len(left):
                raise ValueError("No unequal-label pairs in training week")
            count += len(left)
            # Compare labels instead of subtracting potentially extreme returns.
            signs = np.where(week.y[left] > week.y[right], 1., -1.)
            with np.errstate(over="ignore", invalid="ignore"):
                margins = signs * (scores[left] - scores[right])
                _finite(margins, "Pairwise margins")
                losses.append(float(np.mean(np.logaddexp(0., -margins))))
                gradients.append(np.mean((-signs * expit(-margins))[:, None]
                                         * (week.x[left] - week.x[right]), axis=0))
        value = float(_finite(np.mean(losses), "Pairwise loss"))
        gradient = _finite(np.mean(gradients, axis=0), "Pairwise gradient")
        return value, gradient, int(count)
    except BaseException as exc:
        exc.pair_evaluations = int(count)
        raise
