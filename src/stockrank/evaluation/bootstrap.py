"""Paired moving-block intervals with fixed weights for contiguous calendar segments."""

from hashlib import sha256
import math
from numbers import Integral, Real

import numpy as np


def _integer(value, name, *, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _inputs(week_ordinals, values):
    ordinals, deltas = np.asarray(week_ordinals, dtype=object), np.asarray(values, dtype=object)
    if ordinals.ndim != 1 or deltas.ndim != 1 or len(ordinals) != len(deltas):
        raise ValueError("Expected equally sized one-dimensional week positions and paired differences")
    positions = [_integer(value, "week ordinal") for value in ordinals.tolist()]
    if any(value > np.iinfo(np.int64).max for value in positions):
        raise ValueError("Week ordinals must fit signed int64")
    if any(right <= left for left, right in zip(positions, positions[1:])):
        raise ValueError("Week ordinals must be strictly increasing; do not duplicate or reorder paired weeks")
    observed = deltas.tolist()
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in observed):
        raise ValueError("Paired differences must contain finite real numbers")
    try:
        observed = np.asarray(observed, dtype=np.float64)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Paired differences must contain finite float64 numbers") from exc
    if not np.isfinite(observed).all():
        raise ValueError("Paired differences must be finite; missing weeks must be disclosed before pairing")
    return np.asarray(positions, dtype=np.int64), observed


def paired_interval(week_ordinals, values, *, block_length, repetitions, seed, confidence) -> dict:
    """Estimate a percentile interval for already paired weekly mean differences.

    Positions refer to the complete expected calendar, so a difference greater
    than one separates segments. Each segment independently draws overlapping,
    noncircular blocks and retains its original length, including a truncated
    last block. No short segment is discarded or merged across a missing week.

    Repeating this call with identical positions and sampling settings uses
    identical PCG64 draws regardless of values. This supplies common resamples
    for H1/H2 after their caller fixes the shared family support. The returned
    digest binds the actual retained week indices, without a large JSON matrix.
    """
    length = _integer(block_length, "block_length", minimum=1)
    repeats = _integer(repetitions, "repetitions", minimum=2)
    random_seed = _integer(seed, "seed")
    if (isinstance(confidence, (bool, np.bool_)) or not isinstance(confidence, Real)
            or not math.isfinite(float(confidence)) or not 0 < confidence < 1):
        raise ValueError("confidence must be a finite probability strictly between zero and one")
    confidence = float(confidence)
    positions, observed = _inputs(week_ordinals, values)
    count = len(observed)
    boundaries = np.r_[0, np.flatnonzero(np.diff(positions) != 1) + 1, count] if count else np.array([0])
    spans = [(int(start), int(stop)) for start, stop in zip(boundaries[:-1], boundaries[1:])]
    segments = [{"start_ordinal": int(positions[start]), "end_ordinal": int(positions[stop - 1]),
                 "length": stop - start, "candidate_blocks": max(0, stop - start - length + 1),
                 "blocks_per_repetition": math.ceil((stop - start) / length)} for start, stop in spans]
    # Scaling prevents intermediate sums from overflowing for otherwise finite
    # inputs. Ordinary IC differences remain on their original [-2, 2] scale.
    scale = float(np.max(np.abs(observed))) if count else 1.
    scale = scale or 1.
    normalized = observed / scale
    result = {
        "status": "ok", "reason": None,
        "point_estimate": float(np.mean(normalized) * scale) if count else None,
        "lower": None, "upper": None, "confidence": confidence,
        "block_length": length, "repetitions": repeats, "resampled_repetitions": 0,
        "seed": random_seed, "rng": "PCG64", "quantile_method": "linear",
        "paired_week_count": count, "segment_lengths": [row["length"] for row in segments],
        "segments": segments, "distribution_degenerate": None,
        "resampling_indices_sha256": None,
    }
    if not count:
        return result | {"status": "no_pairs", "reason": "No finite paired weeks are available"}
    if any(row["length"] < length for row in segments):
        return result | {"status": "insufficient_contiguous_weeks",
                         "reason": "At least one contiguous segment is shorter than the fixed block length"}
    if sum(row["candidate_blocks"] for row in segments) == 1:
        return result | {"status": "degenerate_single_block",
                         "reason": "The complete paired support supplies only one admissible block"}
    if all(row["candidate_blocks"] == 1 for row in segments):
        return result | {"status": "degenerate_no_resampling_variation",
                         "reason": "Every fixed-weight segment has only one admissible block"}

    generator = np.random.Generator(np.random.PCG64(random_seed))
    totals = np.zeros(repeats, dtype=np.float64)
    digest = sha256(b"stockrank.segmented_moving_block.v1\0")
    digest.update(np.asarray([count, repeats, length], dtype="<i8").tobytes())
    digest.update(np.asarray(positions, dtype="<i8").tobytes())
    for (start, stop), segment in zip(spans, segments):
        starts = generator.integers(0, segment["candidate_blocks"],
                                    size=(repeats, segment["blocks_per_repetition"]))
        indices = (starts[:, :, None] + np.arange(length)).reshape(repeats, -1)[:, :stop - start]
        totals += np.sum(normalized[start:stop][indices], axis=1)
        digest.update(np.asarray(positions[start:stop][indices], dtype="<i8").tobytes())
    means = totals / count * scale
    tail = (1. - confidence) / 2.
    lower, upper = np.quantile(means, [tail, 1. - tail], method="linear")
    return result | {
        "lower": float(lower), "upper": float(upper), "resampled_repetitions": repeats,
        "distribution_degenerate": bool(np.all(means == means[0])),
        "resampling_indices_sha256": digest.hexdigest(),
    }
