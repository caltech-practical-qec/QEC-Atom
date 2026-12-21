"""Tests for `apply_imprint` and `ObsAccumulator`."""

from __future__ import annotations

import numpy as np
import pytest

from qec_atom.data.window_data import WindowInputData, WindowKind
from qec_atom.simulation.stream_sampler.imprint import ObsAccumulator, apply_imprint


def inputs_of(det_values: np.ndarray, imprint: np.ndarray | None) -> WindowInputData:
    return WindowInputData(
        meas_lost=None,
        det_values=det_values,
        det_dirty=None,
        info=[{} for _ in range(det_values.shape[0])],
        kind=WindowKind.BODY,
        imprint=imprint,
    )


def test_apply_imprint_xors_the_leading_columns() -> None:
    det = np.array([[True, False, True, False], [False, False, False, True]])
    imprint = np.array([[True, True], [False, True]])
    result = apply_imprint(inputs_of(det, imprint), imprint)
    expected = np.array([[False, True, True, False], [False, True, False, True]])
    assert np.array_equal(result.det_values, expected)


def test_apply_imprint_applies_its_argument_not_the_inputs_imprint() -> None:
    det = np.zeros((2, 4), dtype=bool)
    carried = np.ones((2, 2), dtype=bool)
    argument = np.array([[True, False], [False, False]])
    result = apply_imprint(inputs_of(det, carried), argument)
    expected = np.zeros((2, 4), dtype=bool)
    expected[0, 0] = True
    assert np.array_equal(result.det_values, expected)


def test_apply_imprint_consumes_the_imprint() -> None:
    det = np.zeros((2, 4), dtype=bool)
    imprint = np.ones((2, 2), dtype=bool)
    assert apply_imprint(inputs_of(det, imprint), imprint).imprint is None


def test_apply_imprint_keeps_the_other_fields() -> None:
    det = np.zeros((2, 4), dtype=bool)
    imprint = np.ones((2, 2), dtype=bool)
    source = inputs_of(det, imprint)
    result = apply_imprint(source, imprint)
    assert result.kind is source.kind
    assert result.convention is source.convention
    assert result.info is source.info


def test_apply_imprint_leaves_the_input_untouched() -> None:
    det = np.zeros((2, 4), dtype=bool)
    imprint = np.ones((2, 2), dtype=bool)
    source = inputs_of(det, imprint)
    apply_imprint(source, imprint)
    assert not source.det_values.any()
    assert not det.any()


def test_apply_imprint_accepts_a_full_width_imprint() -> None:
    det = np.zeros((3, 4), dtype=bool)
    imprint = np.ones((3, 4), dtype=bool)
    assert apply_imprint(inputs_of(det, imprint), imprint).det_values.all()


def test_apply_imprint_refuses_an_imprint_wider_than_the_detectors() -> None:
    det = np.zeros((2, 3), dtype=bool)
    imprint = np.ones((2, 4), dtype=bool)
    with pytest.raises(ValueError, match="wider"):
        apply_imprint(inputs_of(det, imprint), imprint)


def test_apply_imprint_refuses_a_batch_mismatch() -> None:
    det = np.zeros((2, 4), dtype=bool)
    imprint = np.ones((3, 2), dtype=bool)
    with pytest.raises(ValueError, match="batch"):
        apply_imprint(inputs_of(det, None), imprint)


def test_apply_imprint_works_on_torch_tensors() -> None:
    torch = pytest.importorskip("torch")
    det = torch.zeros((2, 4), dtype=torch.bool)
    imprint = torch.ones((2, 2), dtype=torch.bool)
    result = apply_imprint(inputs_of(det, imprint), imprint)
    assert isinstance(result.det_values, torch.Tensor)
    assert result.det_values.dtype == torch.bool
    assert bool(result.det_values[:, :2].all())
    assert not bool(result.det_values[:, 2:].any())
    assert not bool(det.any())


def test_accumulator_returns_a_single_window_unchanged() -> None:
    only = np.array([[True, False]])
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(only)
    assert np.array_equal(accumulator.reduce_obs(), only)


def test_accumulator_accumulates_the_windows_with_xor() -> None:
    windows = [
        np.array([[True, False]]),
        np.array([[True, True]]),
        np.array([[False, True]]),
    ]
    accumulator = ObsAccumulator()
    for window in windows:
        accumulator.accumulate_window(window)
    assert np.array_equal(accumulator.reduce_obs(), np.array([[False, False]]))


def test_accumulator_reduces_to_the_same_value_twice() -> None:
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(np.array([[True, False]]))
    accumulator.accumulate_window(np.array([[True, True]]))
    expected = np.array([[False, True]])
    assert np.array_equal(accumulator.reduce_obs(), expected)
    assert np.array_equal(accumulator.reduce_obs(), expected)


def test_accumulator_leaves_the_caller_arrays_untouched() -> None:
    first = np.array([[True, False]])
    second = np.array([[True, True]])
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(first)
    accumulator.accumulate_window(second)
    result = accumulator.reduce_obs()
    assert np.array_equal(first, np.array([[True, False]]))
    assert np.array_equal(second, np.array([[True, True]]))
    assert not np.shares_memory(result, first)
    assert not np.shares_memory(result, second)


def test_accumulator_does_not_alias_a_single_window() -> None:
    only = np.array([[True, False]])
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(only)
    result = accumulator.reduce_obs()
    assert not np.shares_memory(result, only)
    only[0, 1] = True
    assert np.array_equal(accumulator.reduce_obs(), np.array([[True, False]]))


def test_accumulator_refuses_a_shape_mismatch() -> None:
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(np.zeros((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="shape"):
        accumulator.accumulate_window(np.zeros((2, 4), dtype=bool))


def test_accumulator_keeps_its_state_after_a_refused_window() -> None:
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(np.ones((2, 3), dtype=bool))
    with pytest.raises(ValueError):
        accumulator.accumulate_window(np.zeros((2, 4), dtype=bool))
    assert accumulator.num_windows == 1
    assert accumulator.reduce_obs().all()


def test_accumulator_refuses_a_kind_mismatch() -> None:
    torch = pytest.importorskip("torch")
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(np.zeros((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="kind"):
        accumulator.accumulate_window(torch.zeros((2, 3), dtype=torch.bool))


def test_reduce_obs_refuses_an_empty_accumulator() -> None:
    with pytest.raises(ValueError, match="no window"):
        ObsAccumulator().reduce_obs()


def test_reset_empties_the_accumulator() -> None:
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(np.ones((2, 3), dtype=bool))
    accumulator.reset()
    assert accumulator.num_windows == 0
    with pytest.raises(ValueError, match="no window"):
        accumulator.reduce_obs()


def test_reset_allows_a_new_shape() -> None:
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(np.ones((2, 3), dtype=bool))
    accumulator.reset()
    accumulator.accumulate_window(np.ones((4, 5), dtype=bool))
    assert accumulator.reduce_obs().shape == (4, 5)


def test_num_windows_counts_the_accumulated_windows() -> None:
    accumulator = ObsAccumulator()
    assert accumulator.num_windows == 0
    for _ in range(3):
        accumulator.accumulate_window(np.zeros((2, 2), dtype=bool))
    assert accumulator.num_windows == 3


def test_accumulator_works_on_torch_tensors() -> None:
    torch = pytest.importorskip("torch")
    first = torch.tensor([[True, False]])
    second = torch.tensor([[True, True]])
    accumulator = ObsAccumulator()
    accumulator.accumulate_window(first)
    accumulator.accumulate_window(second)
    result = accumulator.reduce_obs()
    assert isinstance(result, torch.Tensor)
    assert result.dtype == torch.bool
    assert result.tolist() == [[False, True]]
    assert first.tolist() == [[True, False]]
