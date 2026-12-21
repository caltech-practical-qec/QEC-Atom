"""Tests for `Evaluator`, `run_evaluation`, and the JSON results output."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from qec_atom.data.data_classes import InputData, TargetData
from qec_atom.evaluation.evaluator import (
    Evaluator,
    collect_hardware_info,
    run_evaluation,
    save_results,
)
from qec_atom.evaluation.metrics import EvalResult

B, O, D, TOTAL_MEAS = 4, 2, 8, 10


def _make_input(B_: int = B) -> InputData:
    return InputData(
        meas_lost=np.zeros((B_, TOTAL_MEAS), dtype=bool),
        det_values=np.zeros((B_, D), dtype=bool),
        det_dirty=np.zeros((B_, D), dtype=bool),
        info=[{} for _ in range(B_)],
    )


def _make_target(obs: np.ndarray) -> TargetData:
    return TargetData(obs=obs, info=[{} for _ in range(obs.shape[0])])


class _PerfectDecoder:
    def predict(self, input: InputData) -> np.ndarray:
        return np.zeros((len(input), O), dtype=bool)


class _AlwaysWrongDecoder:
    def predict(self, input: InputData) -> np.ndarray:
        return np.ones((len(input), O), dtype=bool)


_PERFECT = np.zeros((B, O), dtype=bool)
_WRONG = np.ones((B, O), dtype=bool)
_OBS = np.zeros((B, O), dtype=bool)


def test_evaluator_perfect_predictions():
    ev = Evaluator(num_rounds=3)
    ev.update(_PERFECT, _OBS, elapsed=0.1)
    result = ev.reduce()
    assert result.ler == pytest.approx(0.0)
    assert result.num_shots == B
    assert result.block_errors == 0


def test_evaluator_always_wrong_predictions():
    ev = Evaluator(num_rounds=3)
    ev.update(_WRONG, _OBS, elapsed=0.1)
    result = ev.reduce()
    assert result.ler == pytest.approx(1.0)
    assert result.block_errors == B


def test_evaluator_accumulates_over_updates():
    ev = Evaluator(num_rounds=3)
    ev.update(_PERFECT, _OBS)
    ev.update(_WRONG, _OBS)
    result = ev.reduce()
    assert result.num_shots == 2 * B
    assert result.block_errors == B
    assert result.ler == pytest.approx(0.5)


def test_evaluator_per_observable_rates():
    ev = Evaluator(num_rounds=3)
    pred = np.zeros((B, O), dtype=bool)
    pred[0, 0] = True
    pred[1, 1] = True
    pred[2, 1] = True
    ev.update(pred, _OBS)
    result = ev.reduce()
    assert result.per_obs_error_rates == pytest.approx([1 / B, 2 / B])
    assert result.block_errors == 3


def test_evaluator_reset():
    ev = Evaluator(num_rounds=3)
    ev.update(_PERFECT, _OBS, elapsed=0.1)
    ev.reset()
    result = ev.reduce()
    assert result.num_shots == 0
    assert ev.elapsed == 0.0
    assert math.isnan(result.ler)


def test_evaluator_reduce_before_update():
    result = Evaluator(num_rounds=3).reduce()
    assert result.num_shots == 0
    assert math.isnan(result.ler)
    assert result.per_obs_error_rates is None


def test_evaluator_elapsed_accumulates_increments():
    ev = Evaluator(num_rounds=3)
    ev.update(_PERFECT, _OBS, elapsed=0.25)
    ev.update(_PERFECT, _OBS, elapsed=0.75)
    assert ev.elapsed == pytest.approx(1.0)
    assert ev.reduce().throughput == pytest.approx(2 * B / 1.0)


def test_evaluator_elapsed_is_writable_for_whole_loop_timing():
    ev = Evaluator(num_rounds=3)
    ev.update(_PERFECT, _OBS)
    ev.elapsed = 2.0
    assert ev.reduce().throughput == pytest.approx(B / 2.0)


def test_evaluator_stats_is_public_for_distributed_reduction():
    ev = Evaluator(num_rounds=3)
    ev.update(_WRONG, _OBS)
    ev.stats.block_errors *= 2
    ev.stats.num_shots *= 2
    result = ev.reduce()
    assert result.num_shots == 2 * B
    assert result.ler == pytest.approx(1.0)


def test_evaluator_dataset_name_and_confidence():
    ev = Evaluator(num_rounds=3, dataset_name="bench", confidence=0.9)
    ev.update(_PERFECT, _OBS)
    result = ev.reduce()
    assert result.dataset_name == "bench"
    assert result.confidence == pytest.approx(0.9)


def test_evaluator_reduce_returns_per_round_ler():
    ev = Evaluator(num_rounds=2)
    pred = np.zeros((B, O), dtype=bool)
    pred[0, 0] = True
    ev.update(pred, _OBS)
    result = ev.reduce()
    assert result.ler == pytest.approx(0.25)
    assert result.ler_per_round == pytest.approx(1 - (1 - 0.25) ** 0.5)
    assert result.ler_lower <= result.ler <= result.ler_upper


def test_run_evaluation_perfect_decoder():
    batches = [(_make_input(), _make_target(_OBS))]
    result = run_evaluation(_PerfectDecoder(), batches, num_rounds=3)
    assert result.ler == pytest.approx(0.0)
    assert result.num_shots == B


def test_run_evaluation_always_wrong_decoder():
    batches = [(_make_input(), _make_target(_OBS))]
    result = run_evaluation(_AlwaysWrongDecoder(), batches, num_rounds=3)
    assert result.ler == pytest.approx(1.0)


def test_run_evaluation_empty_batches():
    result = run_evaluation(_PerfectDecoder(), [], num_rounds=3)
    assert math.isnan(result.ler)
    assert result.num_shots == 0


def test_run_evaluation_multiple_batches():
    batches = [
        (_make_input(), _make_target(_OBS)),
        (_make_input(), _make_target(_OBS)),
    ]
    result = run_evaluation(_PerfectDecoder(), batches, num_rounds=3)
    assert result.num_shots == 2 * B
    assert result.block_errors == 0


def test_run_evaluation_dataset_name():
    batches = [(_make_input(), _make_target(_OBS))]
    result = run_evaluation(_PerfectDecoder(), batches, num_rounds=3, dataset_name="bench")
    assert result.dataset_name == "bench"


def test_run_evaluation_throughput_is_positive():
    batches = [(_make_input(), _make_target(_OBS))]
    result = run_evaluation(_PerfectDecoder(), batches, num_rounds=3)
    assert result.throughput > 0


def test_run_evaluation_refuses_a_prediction_of_another_shape_than_obs():
    batches = [(_make_input(), _make_target(np.zeros((B, O + 1), dtype=bool)))]
    with pytest.raises(ValueError, match="equal shape"):
        run_evaluation(_PerfectDecoder(), batches, num_rounds=1)


def test_collect_hardware_info_keys():
    info = collect_hardware_info("cpu")
    assert info["device"] == "cpu"
    for key in ("torch_version", "cuda_available", "gpu_name", "cuda_version"):
        assert key in info
    assert isinstance(info["cuda_available"], bool)


def _make_result(**overrides) -> EvalResult:
    nan = float("nan")
    fields = dict(
        dataset_name="test",
        num_shots=0,
        block_errors=0,
        ler=nan,
        ler_per_round=nan,
        per_obs_error_rates=None,
        ler_lower=nan,
        ler_upper=nan,
        ler_per_round_lower=nan,
        ler_per_round_upper=nan,
        confidence=0.95,
        throughput=nan,
    )
    fields.update(overrides)
    return EvalResult(**fields)


def test_save_results_nan_serialized_as_null():
    with tempfile.TemporaryDirectory() as tmpdir:
        save_results({"test": _make_result()}, tmpdir, hardware={"device": "cpu"})
        raw = (Path(tmpdir) / "results.json").read_text()
        assert "NaN" not in raw
        dataset = json.loads(raw)["datasets"]["test"]
        assert dataset["ler"] is None
        assert dataset["throughput"] is None


def test_save_results_normal_values():
    result = _make_result(
        dataset_name="bench",
        num_shots=100,
        block_errors=5,
        ler=0.05,
        ler_per_round=0.01,
        per_obs_error_rates=np.array([0.03, 0.02]),
        ler_lower=0.02,
        ler_upper=0.10,
        ler_per_round_lower=0.008,
        ler_per_round_upper=0.015,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        save_results({"bench": result}, tmpdir, hardware={"device": "cpu"})
        parsed = json.loads((Path(tmpdir) / "results.json").read_text())
        dataset = parsed["datasets"]["bench"]
        assert dataset["ler"] == pytest.approx(0.05)
        assert dataset["per_obs_error_rates"] == pytest.approx([0.03, 0.02])
        assert dataset["throughput"] is None
        assert parsed["hardware"] == {"device": "cpu"}
