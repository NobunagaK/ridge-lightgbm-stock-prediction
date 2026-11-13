"""Offline teaching checks for SPSA, Gaussian score gradients, and mean KL.

Run from the repository root with the project's Python environment. These
synthetic checks are explained in ../08_book_labs.md; they are not a stock
training pipeline or a reproduction of the author's companion code.
"""

import json
from itertools import product

import numpy as np


def check_spsa() -> dict:
    """Compare simultaneous perturbations with a known quadratic gradient."""
    target = np.array([1.0, -2.0])
    theta = np.zeros(2)
    radius = 0.1

    def objective(parameters):
        return -float(np.sum((parameters - target) ** 2))

    estimates = []
    for direction in product([-1.0, 1.0], repeat=2):
        delta = np.array(direction)
        difference = objective(theta + radius * delta) - objective(theta - radius * delta)
        estimates.append(difference / (2 * radius * delta))
    mean_gradient = np.mean(estimates, axis=0)
    exact_gradient = -2 * (theta - target)
    np.testing.assert_allclose(mean_gradient, exact_gradient, atol=1e-12, rtol=0)
    initial_value = objective(theta)
    theta = theta + 0.1 * mean_gradient
    assert objective(theta) > initial_value
    return {
        "mean_gradient": mean_gradient.tolist(),
        "exact_gradient": exact_gradient.tolist(),
        "objective_before": initial_value,
        "objective_after": objective(theta),
    }


def check_gaussian_score_gradient() -> dict:
    """Check an iid K=8 leave-one-out estimator against the analytic gradient."""
    rng = np.random.default_rng(42)
    features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    theta = np.array([0.2, -0.1])
    labels = np.array([0.4, -0.2, 0.6])
    sigma = 0.30
    groups, draws = 20_000, 8
    mean = features @ theta
    actions = mean + sigma * rng.normal(size=(groups, draws, len(labels)))
    rewards = -np.mean((actions - labels) ** 2, axis=-1)
    baseline = (rewards.sum(axis=1, keepdims=True) - rewards) / (draws - 1)
    # Joint log density sums over stocks; the reward already averages squared errors.
    score_gradient = ((actions - mean) / sigma**2) @ features
    group_gradients = np.mean((rewards - baseline)[..., None] * score_gradient, axis=1)
    estimate = group_gradients.mean(axis=0)
    exact = -2 / len(labels) * features.T @ (mean - labels)
    # LOO estimates within one group are dependent, so estimate SE across iid groups.
    standard_error = group_gradients.std(axis=0, ddof=1) / np.sqrt(groups)
    standardized_error = np.abs(estimate - exact) / standard_error
    assert np.all(standardized_error < 5.0), (estimate, exact, standard_error)
    return {
        "groups": groups,
        "draws_per_group": draws,
        "estimated_gradient": estimate.tolist(),
        "exact_gradient": exact.tolist(),
        "standard_error": standard_error.tolist(),
        "error_in_standard_errors": standardized_error.tolist(),
    }


def check_mean_kl() -> dict:
    """Check the mean per-stock Gaussian KL gradient by central differences."""
    features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    reference = np.array([0.2, -0.1])
    theta = np.array([0.25, -0.05])
    sigma = 0.30

    def mean_kl(parameters):
        difference = features @ (parameters - reference)
        return float(np.mean(difference**2) / (2 * sigma**2))

    step = 1e-6
    numerical = np.array([
        (mean_kl(theta + step * direction) - mean_kl(theta - step * direction)) / (2 * step)
        for direction in np.eye(len(theta))
    ])
    analytic = features.T @ (features @ (theta - reference)) / (len(features) * sigma**2)
    assert mean_kl(reference) == 0.0
    np.testing.assert_allclose(numerical, analytic, atol=1e-9, rtol=1e-7)
    return {
        "kl_at_reference": mean_kl(reference),
        "kl_at_candidate": mean_kl(theta),
        "maximum_gradient_error": float(np.max(np.abs(numerical - analytic))),
    }


def main() -> None:
    results = {
        "spsa": check_spsa(),
        "gaussian_score_gradient": check_gaussian_score_gradient(),
        "mean_gaussian_kl": check_mean_kl(),
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
