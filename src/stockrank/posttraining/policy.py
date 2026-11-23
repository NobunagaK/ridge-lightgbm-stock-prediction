"""Frozen linear scoring policies and analytic Gaussian derivatives."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


def _array(value, name, *, ndim):
    result = np.asarray(value)
    if result.ndim != ndim or result.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a {ndim}-dimensional real numeric array")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.array(result, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _finite(value, name):
    if not np.isfinite(value).all():
        raise ValueError(f"{name} produced nonfinite values")
    return value


def _readonly(value):
    # An immutable bytes backing prevents callers re-enabling ndarray writes.
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


@dataclass(frozen=True, eq=False)
class LinearPolicy:
    """A linear policy in frozen transformed-feature coordinates, never raw features.

    Small dimensions are allowed for independent teaching checks. The research
    data/runner contract enforces the F3 fifteen-column schema.
    """

    theta: np.ndarray
    theta0: np.ndarray
    b0: float
    d0: float
    sigma: float = 0.30

    def __post_init__(self):
        theta = _array(self.theta, "theta", ndim=1)
        reference = _array(self.theta0, "theta0", ndim=1)
        if not len(theta) or theta.shape != reference.shape:
            raise ValueError("theta and theta0 must have the same nonempty shape")
        b0, d0, sigma = (_scalar(getattr(self, name), name) for name in ("b0", "d0", "sigma"))
        if d0 <= 1e-8 or sigma <= 0:
            raise ValueError("d0 must exceed 1e-8 and sigma must be positive")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            _finite(np.array([b0 / d0, sigma * sigma]), "Policy scale")
        if sigma * sigma == 0:
            raise ValueError("sigma squared must be representable in float64")
        theta, reference = _readonly(theta), _readonly(reference)
        for name, value in (("theta", theta), ("theta0", reference),
                            ("b0", b0), ("d0", d0), ("sigma", sigma)):
            object.__setattr__(self, name, value)

    def _features(self, x):
        result = _array(x, "features", ndim=2)
        if result.shape[1] != len(self.theta):
            raise ValueError("Feature dimension does not match policy coefficients")
        return result

    def scores(self, x):
        """Return normalized deterministic scores from transformed features."""
        features = self._features(x)
        with np.errstate(over="ignore", invalid="ignore"):
            result = features @ self.theta + self.b0 / self.d0
        return _finite(result, "Policy scores")

    def predict_returns(self, x):
        """Restore return units without recalibrating scale or intercept."""
        with np.errstate(over="ignore", invalid="ignore"):
            result = self.d0 * self.scores(x)
        return _finite(result, "Return predictions")

    def with_theta(self, theta):
        return type(self)(theta, self.theta0, self.b0, self.d0, self.sigma)

    def to_dict(self):
        return {"schema": "stockrank.posttraining.linear_policy", "schema_version": 1,
                "theta": self.theta.tolist(), "theta0": self.theta0.tolist(),
                "b0": self.b0, "d0": self.d0, "sigma": self.sigma}

    @classmethod
    def from_dict(cls, state):
        fields = {"schema", "schema_version", "theta", "theta0", "b0", "d0", "sigma"}
        if (not isinstance(state, dict) or set(state) != fields
                or state["schema"] != "stockrank.posttraining.linear_policy"
                or type(state["schema_version"]) is not int or state["schema_version"] != 1):
            raise ValueError("Unsupported linear policy state")
        return cls(*(state[name] for name in ("theta", "theta0", "b0", "d0", "sigma")))


def kl_value_gradient(policy, x):
    """Return mean per-stock Gaussian KL and its coefficient gradient."""
    features = policy._features(x)
    if not len(features):
        raise ValueError("KL requires at least one stock")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        displacement = features @ (policy.theta - policy.theta0)
        value = np.mean(displacement ** 2) / (2 * policy.sigma ** 2)
        gradient = features.T @ displacement / (len(features) * policy.sigma ** 2)
    _finite(np.asarray(value), "KL")
    return float(value), _finite(gradient, "KL gradient")


def _actions(policy, x, actions):
    features = policy._features(x)
    sampled = _array(actions, "actions", ndim=2)
    if not len(features) or not len(sampled) or sampled.shape[1] != len(features):
        raise ValueError("Actions must have shape (positive samples, positive stocks)")
    return features, sampled, policy.scores(features)


def gaussian_score_gradient(policy, x, actions):
    """Joint log-density gradient (K,D), holding sampled actions constant.

    Sum over stocks here; only KL, not this joint score, is divided by N.
    """
    features, sampled, mean = _actions(policy, x, actions)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = ((sampled - mean) / policy.sigma ** 2) @ features
    return _finite(result, "Gaussian score gradient")


def gaussian_log_prob(policy, x, actions):
    """Joint log density of each frozen action vector, summed over stocks."""
    features, sampled, mean = _actions(policy, x, actions)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = (-np.sum(((sampled - mean) / policy.sigma) ** 2, axis=1) / 2
                  - len(features) * (np.log(policy.sigma) + .5 * np.log(2 * np.pi)))
    return _finite(result, "Gaussian log probability")
