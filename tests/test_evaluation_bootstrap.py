"""Hand-enumerated time blocks, missing-week counterexamples and common draws."""

import json

import numpy as np
import pytest

from stockrank.evaluation import bootstrap
from stockrank.evaluation.bootstrap import paired_interval


def interval(positions, values, **changes):
    settings = {"block_length": 4, "repetitions": 2000, "seed": 42, "confidence": .95}
    return paired_interval(positions, values, **(settings | changes))


class ScriptedGenerator:
    def __init__(self, draws):
        self.draws = list(draws)
        self.calls = []

    def integers(self, low, high, *, size):
        self.calls.append((low, high, size))
        values = np.asarray(self.draws.pop(0), dtype=np.int64)
        assert values.shape == size
        assert low == 0 and np.all((values >= low) & (values < high))
        return values


def test_hand_enumeration_of_overlapping_noncircular_blocks_and_linear_quantile(monkeypatch):
    # All four ordered draws from blocks [0,3] and [3,9]. The second block
    # contributes its first observation only: means are exactly 1,2,4,5.
    generator = ScriptedGenerator([[[0, 0], [0, 1], [1, 0], [1, 1]]])
    monkeypatch.setattr(bootstrap.np.random, "Generator", lambda bit_generator: generator)
    result = interval([10, 11, 12], [0., 3., 9.], block_length=2, repetitions=4, confidence=.5)
    assert result["status"] == "ok"
    assert result["point_estimate"] == pytest.approx(4.)
    assert result["lower"] == pytest.approx(1.75)
    assert result["upper"] == pytest.approx(4.25)
    assert generator.calls == [(0, 2, (4, 2))]
    assert result["segment_lengths"] == [3]
    assert result["segments"] == [{"start_ordinal": 10, "end_ordinal": 12,
                                   "length": 3, "candidate_blocks": 2, "blocks_per_repetition": 2}]
    assert result["distribution_degenerate"] is False


def test_independent_segments_keep_original_week_weights_and_truncate_locally(monkeypatch):
    # Segment 1 -> [2,3,1,2], segment 2 -> [20,30,20]. Their joint mean is
    # 78/7, not the equally weighted mean of the two segment means (2+70/3)/2.
    generator = ScriptedGenerator([[[1, 0], [1, 0]], [[1, 1], [1, 1]]])
    monkeypatch.setattr(bootstrap.np.random, "Generator", lambda bit_generator: generator)
    result = interval([0, 1, 2, 3, 6, 7, 8], [1, 2, 3, 4, 10, 20, 30],
                      block_length=2, repetitions=2)
    assert generator.calls == [(0, 3, (2, 2)), (0, 2, (2, 2))]
    assert result["segment_lengths"] == [4, 3]
    assert result["point_estimate"] == pytest.approx(10.)
    assert result["lower"] == result["upper"] == pytest.approx(78 / 7)
    assert result["lower"] != pytest.approx((2 + 70 / 3) / 2)
    assert result["distribution_degenerate"] is True


def test_short_segment_refuses_whole_interval_without_discarding_its_difference():
    positions = [0, 1, 2, *range(10, 21)]
    differences = [100., 100., 100., *([0.] * 11)]
    result = interval(positions, differences)
    assert result["status"] == "insufficient_contiguous_weeks"
    assert result["segment_lengths"] == [3, 11]
    assert result["point_estimate"] == pytest.approx(300 / 14)
    assert result["paired_week_count"] == 14
    assert result["lower"] is result["upper"] is None
    assert result["resampled_repetitions"] == 0
    assert result["resampling_indices_sha256"] is None
    # Erasing the short segment would report a misleading exact-zero interval.
    erased = interval(list(range(10, 21)), [0.] * 11)
    assert erased["status"] == "ok" and erased["lower"] == erased["upper"] == 0.


@pytest.mark.parametrize("block_length", [4, 8, 13])
def test_six_weeks_in_two_short_segments_never_become_an_artificial_long_series(block_length):
    result = interval([0, 1, 2, 8, 9, 10], [.1, .2, .3, -.3, -.2, -.1], block_length=block_length)
    assert result["status"] == "insufficient_contiguous_weeks"
    assert result["segment_lengths"] == [3, 3]
    assert result["lower"] is result["upper"] is None
    assert interval([0, 1, 2, 8, 9, 10], [.1, .2, .3, -.3, -.2, -.1], block_length=2)["status"] == "ok"


def test_single_structural_block_and_multiple_fixed_segments_are_distinct_from_constant_values():
    single = interval(range(4), [0., 1., 2., 3.])
    fixed_segments = interval([0, 1, 2, 3, 8, 9, 10, 11], np.arange(8.))
    constant = interval(range(12), [.125] * 12)
    assert single["status"] == "degenerate_single_block"
    assert fixed_segments["status"] == "degenerate_no_resampling_variation"
    assert constant["status"] == "ok" and constant["distribution_degenerate"] is True
    assert constant["point_estimate"] == constant["lower"] == constant["upper"] == .125
    for result in (single, fixed_segments):
        assert result["lower"] is result["upper"] is result["distribution_degenerate"] is None
        assert result["point_estimate"] is not None and result["resampled_repetitions"] == 0


def test_fixed_segment_and_resampleable_segment_can_coexist():
    result = interval([0, 1, 2, 3, *range(10, 19)], np.arange(13.))
    assert result["status"] == "ok"
    assert result["segment_lengths"] == [4, 9]
    assert [row["candidate_blocks"] for row in result["segments"]] == [1, 6]
    assert result["lower"] < result["upper"]


def test_no_pairs_is_json_safe_without_a_point_estimate_or_rng_draws(monkeypatch):
    monkeypatch.setattr(bootstrap.np.random, "Generator", lambda *args: pytest.fail("empty support must not draw"))
    result = interval([], [])
    assert result["status"] == "no_pairs"
    assert result["point_estimate"] is result["lower"] is result["upper"] is None
    assert result["paired_week_count"] == 0 and result["segment_lengths"] == []
    assert result["segments"] == [] and result["resampled_repetitions"] == 0
    json.dumps(result, allow_nan=False)


def test_common_draws_affine_identity_and_input_immutability():
    positions = np.r_[np.arange(20), np.arange(25, 43)]
    values = np.sin(np.arange(len(positions), dtype=float) / 3)
    original_positions, original_values = positions.copy(), values.copy()
    first = interval(positions, values)
    repeated = interval(positions, values)
    second_hypothesis = interval(positions, values * 2 + 3)
    reflected = interval(positions, -values)
    assert first == repeated
    assert first["resampling_indices_sha256"] == second_hypothesis["resampling_indices_sha256"] == reflected["resampling_indices_sha256"]
    assert second_hypothesis["point_estimate"] == pytest.approx(2 * first["point_estimate"] + 3)
    assert second_hypothesis["lower"] == pytest.approx(2 * first["lower"] + 3)
    assert second_hypothesis["upper"] == pytest.approx(2 * first["upper"] + 3)
    assert reflected["lower"] == pytest.approx(-first["upper"])
    assert reflected["upper"] == pytest.approx(-first["lower"])
    assert first["resampling_indices_sha256"] != interval(positions, values, seed=43)["resampling_indices_sha256"]
    np.testing.assert_array_equal(positions, original_positions)
    np.testing.assert_array_equal(values, original_values)
    json.dumps(first, allow_nan=False)


def test_explicit_pcg64_does_not_consume_numpy_global_random_state():
    before = np.random.get_state()
    result = interval(range(40), np.linspace(-.01, .02, 40), block_length=8,
                      repetitions=5000, seed=20261109, confidence=.975)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
    assert result["status"] == "ok" and result["resampled_repetitions"] == 5000
    assert result["rng"] == "PCG64" and result["confidence"] == .975
    assert result["quantile_method"] == "linear"


@pytest.mark.parametrize("positions,values", [
    ([0, 0], [1., 2.]), ([1, 0], [1., 2.]), ([-1, 0], [1., 2.]),
    ([0., 1.], [1., 2.]), ([False, True], [1., 2.]), ([0, 1], [1.]),
    ([[0, 1]], [[1., 2.]]), ([0, 1], [1., np.nan]), ([0, 1], [1., np.inf]),
    ([0, 1], [True, False]), ([False, 1], [1., 2.]), ([0, 1], [False, .2]),
    ([0, 1], ["1", "2"]), ([0, 1], [1 + 0j, 2 + 0j]),
    ([0, 2**64], [1., 2.]),
])
def test_malformed_pairs_are_rejected_instead_of_silently_repaired(positions, values):
    with pytest.raises(ValueError):
        interval(positions, values)


@pytest.mark.parametrize("change", [
    {"block_length": 0}, {"block_length": True}, {"block_length": 4.},
    {"repetitions": 0}, {"repetitions": 1}, {"repetitions": False},
    {"seed": -1}, {"seed": 42.}, {"seed": True},
    {"confidence": 95}, {"confidence": 0.}, {"confidence": 1.},
    {"confidence": np.nan}, {"confidence": True},
])
def test_invalid_sampling_configuration_rejected_even_for_empty_data(change):
    with pytest.raises(ValueError):
        interval([], [], **change)


def test_finite_large_values_do_not_overflow_intermediate_sums():
    result = interval(range(12), [1e308] * 12)
    assert result["status"] == "ok"
    assert result["point_estimate"] == result["lower"] == result["upper"] == 1e308
    json.dumps(result, allow_nan=False)
