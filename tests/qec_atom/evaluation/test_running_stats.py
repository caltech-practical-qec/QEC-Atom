"""Tests for the `RunningStatistics` counters."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qec_atom.evaluation.metrics import EvalResult
from qec_atom.evaluation.running_stats import RunningStatistics

O = 2


def _make_batch(wrong_shots: list[int], B: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pred, obs)` with observable 0 mispredicted on `wrong_shots` only."""
    obs = np.zeros((B, O), dtype=bool)
    pred = obs.copy()
    for i in wrong_shots:
        pred[i, 0] = True
    return pred, obs


def test_update_no_errors():
    stats = RunningStatistics()
    stats.update(*_make_batch([]))
    assert stats.num_shots == 4
    assert stats.block_errors == 0
    np.testing.assert_array_equal(stats.per_obs_errors, [0, 0])


def test_update_one_error():
    stats = RunningStatistics()
    stats.update(*_make_batch([0]))
    assert stats.block_errors == 1
    np.testing.assert_array_equal(stats.per_obs_errors, [1, 0])


def test_update_accumulates_across_batches():
    stats = RunningStatistics()
    stats.update(*_make_batch([0], B=2))
    stats.update(*_make_batch([1], B=2))
    assert stats.num_shots == 4
    assert stats.block_errors == 2
    np.testing.assert_array_equal(stats.per_obs_errors, [2, 0])


def test_update_per_obs_errors_accumulate_per_column():
    stats = RunningStatistics()
    pred = np.array([[True, False], [False, True]])
    obs = np.zeros((2, O), dtype=bool)
    stats.update(pred, obs)
    stats.update(pred, obs)
    np.testing.assert_array_equal(stats.per_obs_errors, [2, 2])
    assert stats.block_errors == 4


def test_update_empty_batch_is_noop():
    stats = RunningStatistics()
    stats.update(np.zeros((0, O), dtype=bool), np.zeros((0, O), dtype=bool))
    assert stats.num_shots == 0
    assert stats.per_obs_errors is None


def test_reset_zeros_all_fields():
    stats = RunningStatistics()
    stats.update(*_make_batch([0]))
    stats.reset()
    assert stats.num_shots == 0
    assert stats.block_errors == 0
    assert stats.per_obs_errors is None


def test_reduce_returns_ler_result():
    stats = RunningStatistics()
    stats.update(*_make_batch([0]))
    result = stats.reduce(num_rounds=3, elapsed=2.0, dataset_name="ds")
    assert isinstance(result, EvalResult)
    assert result.num_shots == 4
    assert result.ler == 0.25
    assert result.throughput == 2.0
    assert result.dataset_name == "ds"


def test_reduce_after_empty_batches_returns_nan():
    result = RunningStatistics().reduce(num_rounds=3, elapsed=0.0)
    assert math.isnan(result.ler)
    assert math.isnan(result.throughput)


def test_update_refuses_mismatched_shapes_without_counting_shots():
    stats = RunningStatistics()
    stats.update(*_make_batch([0]))
    with pytest.raises(ValueError):
        stats.update(np.zeros((7, O), dtype=bool), np.zeros((7, O + 1), dtype=bool))
    assert stats.num_shots == 4
    assert stats.block_errors == 1


def test_update_refuses_a_batch_with_a_different_observable_count():
    stats = RunningStatistics()
    stats.update(np.zeros((2, 1), dtype=bool), np.zeros((2, 1), dtype=bool))
    with pytest.raises(ValueError, match="observable"):
        stats.update(np.zeros((3, 3), dtype=bool), np.zeros((3, 3), dtype=bool))
    assert stats.num_shots == 2
    np.testing.assert_array_equal(stats.per_obs_errors, [0])
