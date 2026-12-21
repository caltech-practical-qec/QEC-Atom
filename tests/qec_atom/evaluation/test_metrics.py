"""Tests for the block-error metrics, `wilson_interval` and the package exports."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qec_atom.evaluation.metrics import (
    EvalResult,
    compute_block_errors,
    compute_ler_metrics,
    ler_per_round,
    wilson_interval,
)

B, O = 4, 2


def test_compute_block_errors_all_correct():
    pred = np.zeros((B, O), dtype=bool)
    obs = np.zeros((B, O), dtype=bool)
    errors, per_obs = compute_block_errors(pred, obs)
    assert errors == 0
    assert per_obs.shape == (O,)
    assert (per_obs == 0).all()


def test_compute_block_errors_all_wrong():
    pred = np.zeros((B, O), dtype=bool)
    obs = np.ones((B, O), dtype=bool)
    errors, per_obs = compute_block_errors(pred, obs)
    assert errors == B
    assert (per_obs == B).all()


def test_compute_block_errors_mixed():
    pred = np.zeros((B, O), dtype=bool)
    obs = np.zeros((B, O), dtype=bool)
    obs[0, 0] = True
    errors, per_obs = compute_block_errors(pred, obs)
    assert errors == 1
    assert per_obs[0] == 1
    assert per_obs[1] == 0


def test_compute_block_errors_partial_shot_error():
    pred = np.zeros((2, O), dtype=bool)
    obs = np.zeros((2, O), dtype=bool)
    obs[0, 1] = True
    errors, per_obs = compute_block_errors(pred, obs)
    assert errors == 1
    assert per_obs[0] == 0
    assert per_obs[1] == 1


def test_compute_block_errors_empty_batch():
    pred = np.zeros((0, O), dtype=bool)
    obs = np.zeros((0, O), dtype=bool)
    errors, per_obs = compute_block_errors(pred, obs)
    assert errors == 0
    assert per_obs.shape == (O,)
    assert (per_obs == 0).all()


@pytest.mark.parametrize(
    "pred_shape",
    [(B,), (B, O + 1), (B + 1, O), (1, O), (B, O, 1)],
    ids=["squeezed", "extra_obs", "extra_shots", "broadcast_batch", "3d"],
)
def test_compute_block_errors_raises_on_shape_mismatch(pred_shape):
    pred = np.zeros(pred_shape, dtype=bool)
    obs = np.zeros((B, O), dtype=bool)
    with pytest.raises(ValueError, match="shape"):
        compute_block_errors(pred, obs)


def test_compute_block_errors_returns_int64_per_obs():
    pred = np.zeros((B, O), dtype=bool)
    obs = np.ones((B, O), dtype=bool)
    _, per_obs = compute_block_errors(pred, obs)
    assert per_obs.dtype == np.int64


def test_ler_per_round_zero():
    assert ler_per_round(0.0, num_rounds=3) == 0.0


def test_ler_per_round_single_round_is_identity():
    assert ler_per_round(0.5, num_rounds=1) == pytest.approx(0.5)


def test_ler_per_round_full_ler_saturates_at_one():
    assert ler_per_round(1.0, num_rounds=5) == pytest.approx(1.0)


def test_ler_per_round_high_ler_stays_high():
    result = ler_per_round(0.99, num_rounds=5)
    assert 0.5 < result < 1.0


def test_ler_per_round_matches_survival_formula():
    assert ler_per_round(0.1, num_rounds=10) == pytest.approx(1.0 - 0.9**0.1)


def test_ler_per_round_small_ler():
    result = ler_per_round(0.01, num_rounds=3)
    assert 0.0 < result < 0.01


def test_wilson_interval_zero_n():
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0
    assert hi > 0.0


def test_wilson_interval_n_equals_N():
    lo, hi = wilson_interval(100, 100)
    assert hi == 1.0
    assert lo < 1.0


def test_wilson_interval_zero_N():
    lo, hi = wilson_interval(0, 0)
    assert lo == 0.0
    assert hi == 1.0


def test_wilson_interval_bounds_order():
    lo, hi = wilson_interval(30, 100, confidence=0.95)
    assert 0.0 <= lo < hi <= 1.0


@pytest.mark.parametrize(
    ("num_errors", "num_shots", "confidence", "lower", "upper"),
    [
        (30, 100, 0.95, 0.2189489, 0.3958485),
        (30, 100, 0.99, 0.1974607, 0.4274276),
        (0, 100, 0.95, 0.0, 0.0369935),
        (100, 100, 0.95, 0.9630065, 1.0),
        (1, 1_000_000, 0.95, 1.765246e-07, 5.664912e-06),
    ],
)
def test_wilson_interval_values(num_errors, num_shots, confidence, lower, upper):
    # Bounds from scipy.stats.binomtest(num_errors, num_shots).proportion_ci(
    # confidence, method="wilson").
    lo, hi = wilson_interval(num_errors, num_shots, confidence=confidence)
    assert lo == pytest.approx(lower, rel=1e-6)
    assert hi == pytest.approx(upper, rel=1e-6)


def test_compute_ler_metrics_zero_shots():
    result = compute_ler_metrics(
        block_errors=0,
        num_shots=0,
        per_obs_errors=None,
        num_rounds=3,
        dataset_name="test",
    )
    assert math.isnan(result.ler)
    assert math.isnan(result.ler_per_round)
    assert result.num_shots == 0
    assert result.per_obs_error_rates is None
    assert isinstance(result, EvalResult)


def test_compute_ler_metrics_normal():
    result = compute_ler_metrics(
        block_errors=10,
        num_shots=100,
        per_obs_errors=np.array([8, 4], dtype=np.int64),
        num_rounds=3,
        dataset_name="mydata",
        confidence=0.95,
    )
    assert result.ler == pytest.approx(0.1)
    assert result.ler_lower < result.ler < result.ler_upper
    assert result.ler_per_round_lower < result.ler_per_round < result.ler_per_round_upper
    assert result.per_obs_error_rates == pytest.approx([0.08, 0.04])
    assert result.dataset_name == "mydata"
    assert result.confidence == pytest.approx(0.95)


def test_compute_ler_metrics_per_round_matches_formula():
    result = compute_ler_metrics(
        block_errors=19, num_shots=100, per_obs_errors=None, num_rounds=2, dataset_name="t"
    )
    assert result.ler_per_round == pytest.approx(1 - (1 - 0.19) ** 0.5)
    assert result.per_obs_error_rates is None


def test_compute_ler_metrics_bounds_are_the_wilson_bounds_per_round():
    result = compute_ler_metrics(
        block_errors=10,
        num_shots=100,
        per_obs_errors=None,
        num_rounds=3,
        dataset_name="t",
        confidence=0.99,
    )
    # The Wilson score interval of 10 errors in 100 shots at 99% confidence.
    lower, upper = 0.04602581, 0.2037507
    assert result.ler_lower == pytest.approx(lower, rel=1e-6)
    assert result.ler_upper == pytest.approx(upper, rel=1e-6)
    assert result.ler_per_round_lower == pytest.approx(
        1 - (1 - lower) ** (1 / 3), rel=1e-6
    )
    assert result.ler_per_round_upper == pytest.approx(
        1 - (1 - upper) ** (1 / 3), rel=1e-6
    )


def test_ler_per_round_zero_rounds_raises():
    with pytest.raises(ValueError, match="num_rounds"):
        ler_per_round(0.1, num_rounds=0)


def test_ler_per_round_negative_rounds_raises():
    with pytest.raises(ValueError, match="num_rounds"):
        ler_per_round(0.1, num_rounds=-1)


def test_wilson_interval_n_exceeds_N_raises():
    with pytest.raises(ValueError, match="num_errors .* must not exceed num_shots"):
        wilson_interval(110, 100)


def test_wilson_interval_n_equals_N_plus_one_raises():
    with pytest.raises(ValueError):
        wilson_interval(101, 100)


def test_wilson_interval_non_default_confidence():
    lo, hi = wilson_interval(30, 100, confidence=0.99)
    assert 0.0 <= lo < hi <= 1.0
    lo_95, hi_95 = wilson_interval(30, 100, confidence=0.95)
    assert hi - lo > hi_95 - lo_95


class TestPackageExports:

    @pytest.mark.parametrize(
        "name",
        ["compute_block_errors", "compute_ler_metrics", "ler_per_round", "wilson_interval"],
    )
    def test_metrics_helpers_importable_from_package_root(self, name: str) -> None:
        import qec_atom.evaluation as evaluation

        assert hasattr(evaluation, name)
        assert name in evaluation.__all__
