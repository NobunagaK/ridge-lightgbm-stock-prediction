"""Complete-week training data and vectorized, average-tie Rank IC."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from stockrank.metrics import build_evaluation_mask
from stockrank.posttraining.policy import _array, _readonly


@dataclass(frozen=True, eq=False)
class Week:
    """One already filtered training cross-section; small teaching weeks are valid."""

    key: str
    x: np.ndarray
    y: np.ndarray
    label_ranks: np.ndarray = field(init=False, repr=False)
    label_rank_norm: float = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("Week key must be a nonempty string")
        features, labels = _array(self.x, "week features", ndim=2), _array(self.y, "week labels", ndim=1)
        if len(labels) < 2 or len(features) != len(labels) or not features.shape[1]:
            raise ValueError("A week requires at least two stocks and matching nonempty features")
        if np.all(labels == labels[0]):
            raise ValueError("A constant target has undefined Rank IC")
        object.__setattr__(self, "x", _readonly(features))
        object.__setattr__(self, "y", _readonly(labels))
        ranks = rankdata(labels, method="average")
        ranks -= ranks.mean()
        object.__setattr__(self, "label_ranks", _readonly(ranks))
        object.__setattr__(self, "label_rank_norm", float(np.linalg.norm(ranks)))


def rank_ic(actions, y, *, rank_cache=None):
    """Return Spearman correlations over the last stock axis; never drop bad rows."""
    labels = _array(y, "labels", ndim=1)
    sampled = np.asarray(actions)
    if sampled.ndim < 1:
        raise ValueError("Actions need a stock dimension")
    sampled = _array(sampled, "actions", ndim=sampled.ndim)
    if len(labels) < 2 or sampled.shape[-1] != len(labels) or sampled.size == 0:
        raise ValueError("Rank IC requires matching nonempty actions and at least two labels")
    if rank_cache is None:
        target_ranks = rankdata(labels, method="average")
        target_ranks -= target_ranks.mean()
        target_norm = np.linalg.norm(target_ranks)
    else:
        if not isinstance(rank_cache, Week) or not np.array_equal(labels, rank_cache.y):
            raise ValueError("Rank cache must belong to the exact immutable target labels")
        target_ranks, target_norm = rank_cache.label_ranks, rank_cache.label_rank_norm
    ranks = rankdata(sampled, method="average", axis=-1)
    ranks -= ranks.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(ranks, axis=-1)
    if target_norm == 0 or np.any(norms == 0):
        raise ValueError("Rank IC is undefined for a constant target or action vector")
    result = np.clip(np.sum(ranks * target_ranks, axis=-1) / (norms * target_norm), -1, 1)
    return float(result) if result.ndim == 0 else result


def weeks_from_panel(rows, transformed_x):
    """Build reward weeks using the shared full-signal mask, never parsing cutoffs.

    The split layer has already blanked labels not mature at its cutoff. Signal
    eligibility is counted before removing missing labels. Ineligible features
    can be NaN; eligible features must be finite even when their label is absent.
    """
    mask = build_evaluation_mask(rows)
    if (not isinstance(transformed_x, pd.DataFrame) or not transformed_x.index.equals(rows.index)
            or len(transformed_x) != len(rows) or not transformed_x.columns.is_unique
            or not len(transformed_x.columns)
            or any(not isinstance(name, str) or not name for name in transformed_x.columns)):
        raise ValueError("Transformed features must preserve panel index and unique feature columns")
    eligible = rows["eligible"].to_numpy(dtype=bool)
    _array(transformed_x.iloc[np.flatnonzero(eligible)].to_numpy(), "eligible features", ndim=2)
    weeks = []
    active = mask["evaluation_eligible"].to_numpy(dtype=bool)
    for session, positions in mask.groupby("signal_session", sort=True).indices.items():
        selected = positions[active[positions]]
        if len(selected):
            weeks.append(Week(pd.Timestamp(session).date().isoformat(),
                              transformed_x.iloc[selected].to_numpy(),
                              rows["label"].iloc[selected].to_numpy(dtype=float)))
    return weeks
