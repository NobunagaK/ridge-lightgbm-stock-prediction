"""Stable total-gradient clipping and explicitly serialized CPU float64 Adam."""

import numpy as np

from stockrank.posttraining.policy import _array, _finite, _scalar


def clip_gradient(g, max_norm=5):
    gradient = _array(g, "gradient", ndim=1)
    threshold = _scalar(max_norm, "max_norm")
    if not len(gradient) or threshold <= 0:
        raise ValueError("Gradient must be nonempty and max_norm positive")
    maximum = np.max(np.abs(gradient))
    if maximum:
        unit_norm = np.linalg.norm(gradient / maximum)
        # Computing ||g|| first could overflow for otherwise finite gradients.
        if maximum > threshold / unit_norm:
            gradient *= (threshold / maximum) / unit_norm
    return gradient


class Adam:
    """Minimize a loss; clip its complete gradient before updating both moments."""

    def __init__(self, dimension, learning_rate):
        if type(dimension) is not int or dimension <= 0:
            raise ValueError("Adam dimension must be a positive integer")
        rate = _scalar(learning_rate, "learning_rate")
        if rate < 0:
            raise ValueError("Adam learning_rate cannot be negative")
        self.dimension, self.learning_rate = dimension, rate
        self._step = 0
        self._m = np.zeros(dimension, dtype=np.float64)
        self._v = np.zeros(dimension, dtype=np.float64)

    def step(self, theta, loss_gradient):
        parameters = _array(theta, "theta", ndim=1)
        gradient = clip_gradient(loss_gradient)
        if parameters.shape != (self.dimension,) or gradient.shape != parameters.shape:
            raise ValueError("Adam parameter and gradient dimensions must match")
        count = self._step + 1
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            first = .9 * self._m + .1 * gradient
            second = .999 * self._v + .001 * gradient ** 2
            first_hat = first / (1 - .9 ** count)
            second_hat = second / (1 - .999 ** count)
            result = parameters - self.learning_rate * first_hat / (np.sqrt(second_hat) + 1e-8)
        for value in (first, second, result):
            _finite(value, "Adam update")
        self._step, self._m, self._v = count, first, second
        return result

    def to_dict(self):
        return {"schema": "stockrank.posttraining.adam", "schema_version": 1,
                "dimension": self.dimension, "learning_rate": self.learning_rate,
                "beta1": .9, "beta2": .999, "epsilon": 1e-8, "step": self._step,
                "m": self._m.tolist(), "v": self._v.tolist()}

    @classmethod
    def from_dict(cls, state):
        fields = {"schema", "schema_version", "dimension", "learning_rate", "beta1",
                  "beta2", "epsilon", "step", "m", "v"}
        if (not isinstance(state, dict) or set(state) != fields
                or state["schema"] != "stockrank.posttraining.adam"
                or type(state["schema_version"]) is not int or state["schema_version"] != 1
                or any(_scalar(state[key], key) != value for key, value in
                       (("beta1", .9), ("beta2", .999), ("epsilon", 1e-8)))
                or type(state["step"]) is not int or state["step"] < 0):
            raise ValueError("Unsupported Adam state")
        result = cls(state["dimension"], state["learning_rate"])
        first = _array(state["m"], "first moment", ndim=1)
        second = _array(state["v"], "second moment", ndim=1)
        if (first.shape != (result.dimension,) or second.shape != first.shape
                or np.any(second < 0)
                or (state["step"] == 0 and (np.any(first) or np.any(second)))):
            raise ValueError("Invalid Adam moment state")
        result._step, result._m, result._v = state["step"], first, second
        return result
