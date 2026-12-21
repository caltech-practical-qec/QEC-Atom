"""Tests for the shot containers and their batch and transport operations."""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Callable

import numpy as np
import pytest

from qec_atom.data.data_classes import (
    InputData,
    QECData,
    RecordConvention,
    SimData,
    TargetData,
    _cat_field,
)


def _make_sim_data(B: int = 2, O: int = 4, M: int = 8, D: int = 3) -> SimData:
    rng = np.random.default_rng(0)
    return SimData(
        obs=rng.integers(0, 2, (B, O)).astype(bool),
        meas_lost=rng.integers(0, 2, (B, M)).astype(bool),
        det_values=rng.integers(0, 2, (B, D)).astype(bool),
        det_dirty=rng.integers(0, 2, (B, D)).astype(bool),
        info=[{"shot": i} for i in range(B)],
    )


def _make_input_data(B: int = 2, M: int = 8, D: int = 3) -> InputData:
    rng = np.random.default_rng(1)
    return InputData(
        meas_lost=rng.integers(0, 2, (B, M)).astype(bool),
        det_values=rng.integers(0, 2, (B, D)).astype(bool),
        det_dirty=rng.integers(0, 2, (B, D)).astype(bool),
        info=[{"shot": i} for i in range(B)],
    )


def _make_target_data(B: int = 2, O: int = 2) -> TargetData:
    rng = np.random.default_rng(2)
    return TargetData(
        obs=rng.integers(0, 2, (B, O)).astype(bool),
        info=[{"shot": i} for i in range(B)],
    )


def _make_lossless_sim_data(B: int = 2, O: int = 4, D: int = 3) -> SimData:
    rng = np.random.default_rng(3)
    return SimData(
        obs=rng.integers(0, 2, (B, O)).astype(bool),
        meas_lost=None,
        det_values=rng.integers(0, 2, (B, D)).astype(bool),
        det_dirty=None,
        info=[{"shot": i} for i in range(B)],
    )


class TestQECDataGetItem:
    def test_len(self) -> None:
        sd = _make_sim_data(B=3)
        assert len(sd) == 3

    def test_positive_int_preserves_batch_dim(self) -> None:
        sd = _make_sim_data(B=3)
        s = sd[0]
        assert isinstance(s, SimData)
        assert len(s) == 1
        assert s.obs.shape[0] == 1

    def test_numpy_integer_index_preserves_batch_dim(self) -> None:
        sd = _make_sim_data(B=3)
        s = sd[np.int64(1)]
        assert len(s) == 1
        assert s.obs.shape == (1, sd.obs.shape[1])
        np.testing.assert_array_equal(s.obs[0], sd.obs[1])

    def test_positive_int_selects_correct_shot(self) -> None:
        sd = _make_sim_data(B=3)
        np.testing.assert_array_equal(sd[1].obs[0], sd.obs[1])

    def test_negative_int_returns_last_shot(self) -> None:
        sd = _make_sim_data(B=3)
        last = sd[-1]
        assert len(last) == 1
        np.testing.assert_array_equal(last.obs[0], sd.obs[2])

    def test_negative_int_second_to_last(self) -> None:
        sd = _make_sim_data(B=4)
        np.testing.assert_array_equal(sd[-2].obs[0], sd.obs[2])

    def test_negative_one_equals_last_positive(self) -> None:
        sd = _make_sim_data(B=5)
        np.testing.assert_array_equal(sd[-1].obs, sd[4].obs)

    def test_slice_returns_correct_length(self) -> None:
        sd = _make_sim_data(B=5)
        s = sd[1:4]
        assert len(s) == 3

    def test_slice_selects_correct_shots(self) -> None:
        sd = _make_sim_data(B=5)
        s = sd[1:3]
        np.testing.assert_array_equal(s.obs, sd.obs[1:3])

    @pytest.mark.parametrize("idx", [3, 7, -4])
    def test_out_of_range_int_index_raises(self, idx: int) -> None:
        sd = _make_sim_data(B=3)
        with pytest.raises(IndexError):
            sd[idx]

    def test_iteration_terminates(self) -> None:
        sd = _make_sim_data(B=3)
        assert len(list(sd)) == 3

    def test_info_preserved_by_int_index(self) -> None:
        sd = _make_sim_data(B=3)
        assert sd[1].info == [{"shot": 1}]

    def test_info_preserved_by_slice(self) -> None:
        sd = _make_sim_data(B=3)
        assert sd[0:2].info == [{"shot": 0}, {"shot": 1}]


class TestQECDataCollate:
    def test_empty_list_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="collate requires at least one sample"):
            SimData.collate([])

    def test_collate_concatenates_along_batch(self) -> None:
        a = _make_sim_data(B=2)
        b = _make_sim_data(B=3)
        c = SimData.collate([a, b])
        assert len(c) == 5

    def test_collate_array_fields_concatenated(self) -> None:
        a = _make_sim_data(B=2)
        b = _make_sim_data(B=2)
        c = SimData.collate([a, b])
        np.testing.assert_array_equal(c.obs[:2], a.obs)
        np.testing.assert_array_equal(c.obs[2:], b.obs)

    def test_collate_info_list_merged(self) -> None:
        a = SimData.from_single(
            obs=np.zeros(2, dtype=bool),
            meas_lost=np.zeros(4, dtype=bool),
            det_values=np.zeros(1, dtype=bool),
            det_dirty=np.zeros(1, dtype=bool),
            info={"key": "a"},
        )
        b = SimData.from_single(
            obs=np.zeros(2, dtype=bool),
            meas_lost=np.zeros(4, dtype=bool),
            det_values=np.zeros(1, dtype=bool),
            det_dirty=np.zeros(1, dtype=bool),
            info={"key": "b"},
        )
        c = SimData.collate([a, b])
        assert c.info == [{"key": "a"}, {"key": "b"}]

    def test_collate_single_element(self) -> None:
        a = _make_sim_data(B=3)
        c = SimData.collate([a])
        assert len(c) == 3
        np.testing.assert_array_equal(c.obs, a.obs)


class TestSimDataFromSingle:
    def test_array_shapes_are_batch_one(self) -> None:
        sd = SimData.from_single(
            obs=np.zeros(4, dtype=bool),
            meas_lost=np.zeros(8, dtype=bool),
            det_values=np.zeros(3, dtype=bool),
            det_dirty=np.zeros(3, dtype=bool),
        )
        assert sd.obs.shape == (1, 4)
        assert sd.meas_lost.shape == (1, 8)
        assert sd.det_values.shape == (1, 3)
        assert sd.det_dirty.shape == (1, 3)

    def test_default_info_is_empty_dict_list(self) -> None:
        sd = SimData.from_single(
            obs=np.zeros(2, dtype=bool),
            meas_lost=np.zeros(4, dtype=bool),
            det_values=np.zeros(1, dtype=bool),
            det_dirty=np.zeros(1, dtype=bool),
        )
        assert sd.info == [{}]

    def test_custom_info_stored(self) -> None:
        sd = SimData.from_single(
            obs=np.zeros(2, dtype=bool),
            meas_lost=np.zeros(4, dtype=bool),
            det_values=np.zeros(1, dtype=bool),
            det_dirty=np.zeros(1, dtype=bool),
            info={"p_loss": 0.01},
        )
        assert sd.info == [{"p_loss": 0.01}]

    def test_dtypes_cast_to_bool(self) -> None:
        sd = SimData.from_single(
            obs=np.array([0, 1], dtype=np.int32),
            meas_lost=np.zeros(4, dtype=np.uint8),
            det_values=np.zeros(2, dtype=np.int64),
            det_dirty=np.zeros(2, dtype=np.int64),
        )
        assert sd.obs.dtype == bool


class TestTargetDataFromSingle:
    def test_array_shape_is_batch_one(self) -> None:
        tgt = TargetData.from_single(obs=np.zeros(3, dtype=bool))
        assert tgt.obs.shape == (1, 3)
        assert tgt.obs.dtype == bool

    def test_default_info_is_empty_dict_list(self) -> None:
        assert TargetData.from_single(obs=np.zeros(2, dtype=bool)).info == [{}]

    def test_custom_info(self) -> None:
        tgt = TargetData.from_single(obs=np.zeros(2, dtype=bool), info={"key": "value"})
        assert tgt.info == [{"key": "value"}]


class TestSimDataSplit:
    def test_split_returns_input_and_target_sharing_arrays(self) -> None:
        sd = _make_sim_data(B=3)
        inp, tgt = sd.split()
        assert isinstance(inp, InputData) and isinstance(tgt, TargetData)
        assert inp.det_values is sd.det_values
        assert inp.meas_lost is sd.meas_lost
        assert inp.det_dirty is sd.det_dirty
        assert tgt.obs is sd.obs
        assert inp.info is sd.info and tgt.info is sd.info
        assert len(inp) == len(tgt) == 3

    def test_split_passes_none_loss_fields(self) -> None:
        inp, tgt = _make_lossless_sim_data(B=2).split()
        assert inp.meas_lost is None and inp.det_dirty is None
        assert tgt.obs.shape == (2, 4)

    def test_split_empty_batch(self) -> None:
        sd = SimData(
            obs=np.zeros((0, 2), dtype=bool),
            meas_lost=np.zeros((0, 5), dtype=bool),
            det_values=np.zeros((0, 3), dtype=bool),
            det_dirty=np.zeros((0, 3), dtype=bool),
            info=[],
        )
        inp, tgt = sd.split()
        assert len(inp) == 0 and tgt.obs.shape == (0, 2)


class TestInputDataTorchLifecycle:
    @pytest.fixture(autouse=True)
    def _require_torch(self) -> None:
        pytest.importorskip("torch")

    def test_to_tensor_converts_array_fields(self) -> None:
        import torch

        inp = _make_input_data()
        t = inp.to_tensor()
        assert isinstance(t.det_values, torch.Tensor)
        assert isinstance(t.det_dirty, torch.Tensor)

    def test_to_tensor_leaves_meas_lost_as_numpy(self) -> None:
        inp = _make_input_data()
        t = inp.to_tensor()
        assert isinstance(t.meas_lost, np.ndarray)

    def test_to_numpy_roundtrip_all_array_fields(self) -> None:
        inp = _make_input_data()
        roundtripped = inp.to_tensor().to_numpy()
        assert isinstance(roundtripped.det_values, np.ndarray)
        assert isinstance(roundtripped.det_dirty, np.ndarray)
        assert isinstance(roundtripped.meas_lost, np.ndarray)

    def test_to_numpy_roundtrip_values_preserved(self) -> None:
        inp = _make_input_data()
        roundtripped = inp.to_tensor().to_numpy()
        np.testing.assert_array_equal(roundtripped.det_values, inp.det_values)
        np.testing.assert_array_equal(roundtripped.det_dirty, inp.det_dirty)

    def test_to_numpy_on_numpy_is_noop(self) -> None:
        inp = _make_input_data()
        result = inp.to_numpy()
        assert isinstance(result.det_values, np.ndarray)


class TestTargetDataTorchLifecycle:
    @pytest.fixture(autouse=True)
    def _require_torch(self) -> None:
        pytest.importorskip("torch")

    def test_to_tensor_converts_all_fields(self) -> None:
        import torch

        tgt = _make_target_data()
        t = tgt.to_tensor()
        assert isinstance(t.obs, torch.Tensor)

    def test_to_numpy_roundtrip_all_fields(self) -> None:
        tgt = _make_target_data()
        result = tgt.to_tensor().to_numpy()
        assert isinstance(result.obs, np.ndarray)

    def test_to_numpy_roundtrip_values_preserved(self) -> None:
        tgt = _make_target_data()
        result = tgt.to_tensor().to_numpy()
        np.testing.assert_array_equal(result.obs, tgt.obs)


class TestCatField:
    def test_list_branch_flattens(self) -> None:
        result = _cat_field([[{"a": 1}, {"b": 2}], [{"c": 3}]])
        assert result == [{"a": 1}, {"b": 2}, {"c": 3}]

    def test_numpy_branch_concatenates(self) -> None:
        a = np.array([1, 2])
        b = np.array([3, 4])
        result = _cat_field([a, b])
        np.testing.assert_array_equal(result, np.array([1, 2, 3, 4]))

    def test_empty_inner_lists_handled(self) -> None:
        result = _cat_field([[], [{"x": 1}]])
        assert result == [{"x": 1}]

    def test_none_first_returns_none(self) -> None:
        assert _cat_field([None, None]) is None


class TestNoneLossFields:
    def test_from_single_accepts_none_loss(self) -> None:
        sd = SimData.from_single(
            obs=np.zeros(4, dtype=bool),
            det_values=np.zeros(3, dtype=bool),
        )
        assert sd.meas_lost is None
        assert sd.det_dirty is None
        assert sd.obs.shape == (1, 4)
        assert sd.det_values.shape == (1, 3)

    def test_getitem_passes_none_through(self) -> None:
        sd = _make_lossless_sim_data(B=3)
        s = sd[1]
        assert s.meas_lost is None
        assert s.det_dirty is None
        np.testing.assert_array_equal(s.obs[0], sd.obs[1])

    def test_slice_passes_none_through(self) -> None:
        sd = _make_lossless_sim_data(B=4)
        s = sd[1:3]
        assert s.meas_lost is None
        assert len(s) == 2

    def test_collate_all_none_stays_none(self) -> None:
        a = _make_lossless_sim_data(B=2)
        b = _make_lossless_sim_data(B=3)
        c = SimData.collate([a, b])
        assert c.meas_lost is None
        assert c.det_dirty is None
        assert len(c) == 5

    def test_collate_mixed_none_raises(self) -> None:
        a = _make_lossless_sim_data(B=2)
        b = _make_sim_data(B=2, O=4, D=3)
        with pytest.raises(ValueError, match="None in some samples"):
            SimData.collate([a, b])

    def test_input_data_to_tensor_passes_none(self) -> None:
        pytest.importorskip("torch")
        inp = InputData(
            meas_lost=None,
            det_values=np.zeros((2, 3), dtype=bool),
            det_dirty=None,
            info=[{}, {}],
        )
        t = inp.to_tensor()
        assert t.meas_lost is None
        assert t.det_dirty is None

    @pytest.mark.gpu
    def test_input_data_pin_memory_passes_none(self) -> None:
        pytest.importorskip("torch")
        inp = InputData(
            meas_lost=None,
            det_values=np.zeros((2, 3), dtype=bool),
            det_dirty=None,
            info=[{}, {}],
        )
        pinned = inp.to_tensor().pin_memory()
        assert pinned.det_dirty is None


class TestRecordConvention:
    def test_enum_values_are_raw_and_flip(self) -> None:
        assert RecordConvention.RAW == "raw"
        assert RecordConvention.FLIP == "flip"
        assert RecordConvention("flip") is RecordConvention.FLIP

    def test_default_tag_is_raw_on_every_container(self) -> None:
        assert _make_sim_data().convention is RecordConvention.RAW
        assert _make_input_data().convention is RecordConvention.RAW
        assert _make_target_data().convention is RecordConvention.RAW

    def test_split_propagates_tag_to_input_and_target(self) -> None:
        sd = dataclasses.replace(_make_sim_data(), convention=RecordConvention.FLIP)
        inp, tgt = sd.split()
        assert inp.convention is RecordConvention.FLIP
        assert tgt.convention is RecordConvention.FLIP

    def test_from_single_accepts_tag(self) -> None:
        sd = SimData.from_single(
            obs=np.zeros(2, dtype=bool),
            det_values=np.zeros(1, dtype=bool),
            convention=RecordConvention.FLIP,
        )
        assert sd.convention is RecordConvention.FLIP
        tgt = TargetData.from_single(
            obs=np.zeros(2, dtype=bool), convention=RecordConvention.FLIP
        )
        assert tgt.convention is RecordConvention.FLIP

    @pytest.mark.parametrize(
        "make", [_make_sim_data, _make_input_data, _make_target_data]
    )
    def test_a_string_tag_is_coerced_and_survives_indexing(
        self, make: Callable[[], QECData]
    ) -> None:
        data = dataclasses.replace(make(), convention="flip")  # type: ignore[type-var]
        assert data.convention is RecordConvention.FLIP
        assert data[1].convention is RecordConvention.FLIP
        assert data[0:2].convention is RecordConvention.FLIP

    def test_an_unknown_tag_is_refused(self) -> None:
        with pytest.raises(ValueError, match="neither"):
            dataclasses.replace(_make_input_data(), convention="neither")

    def test_getitem_keeps_tag_intact(self) -> None:
        sd = dataclasses.replace(_make_sim_data(B=3), convention=RecordConvention.FLIP)
        assert sd[1].convention is RecordConvention.FLIP
        assert sd[0:2].convention is RecordConvention.FLIP
        assert sd[0:2].det_values.shape[0] == 2

    def test_collate_keeps_shared_tag(self) -> None:
        a = dataclasses.replace(_make_sim_data(B=2), convention=RecordConvention.FLIP)
        b = dataclasses.replace(_make_sim_data(B=2), convention=RecordConvention.FLIP)
        c = SimData.collate([a, b])
        assert c.convention is RecordConvention.FLIP
        assert len(c) == 4

    def test_collate_refuses_mixed_tags(self) -> None:
        a = _make_sim_data(B=2)
        b = dataclasses.replace(_make_sim_data(B=2), convention=RecordConvention.FLIP)
        with pytest.raises(ValueError, match="convention"):
            SimData.collate([a, b])

    def test_torch_lifecycle_keeps_tag(self) -> None:
        pytest.importorskip("torch")
        inp = dataclasses.replace(_make_input_data(), convention=RecordConvention.FLIP)
        tgt = dataclasses.replace(_make_target_data(), convention=RecordConvention.FLIP)
        for out in (
            inp.to_tensor(),
            inp.to_tensor().to_numpy(),
            inp.to_tensor().to("cpu"),
        ):
            assert out.convention is RecordConvention.FLIP
        for out_t in (
            tgt.to_tensor(),
            tgt.to_tensor().to_numpy(),
            tgt.to_tensor().to("cpu"),
        ):
            assert out_t.convention is RecordConvention.FLIP

    @pytest.mark.gpu
    def test_pin_memory_keeps_tag(self) -> None:
        pytest.importorskip("torch")
        inp = dataclasses.replace(_make_input_data(), convention=RecordConvention.FLIP)
        tgt = dataclasses.replace(_make_target_data(), convention=RecordConvention.FLIP)
        assert inp.to_tensor().pin_memory().convention is RecordConvention.FLIP
        assert tgt.to_tensor().pin_memory().convention is RecordConvention.FLIP


class _Tag(enum.StrEnum):
    A = "a"
    B = "b"


@dataclasses.dataclass(frozen=True)
class _ExtraInputData(InputData):
    """`InputData` subclass with an extra array field and an extra enum field."""

    extra: np.ndarray | None = None
    tag: _Tag = _Tag.A


def _make_extra_input_data(
    B: int = 2, M: int = 8, D: int = 3, E: int = 5
) -> _ExtraInputData:
    rng = np.random.default_rng(4)
    return _ExtraInputData(
        meas_lost=rng.integers(0, 2, (B, M)).astype(bool),
        det_values=rng.integers(0, 2, (B, D)).astype(bool),
        det_dirty=rng.integers(0, 2, (B, D)).astype(bool),
        info=[{"shot": i} for i in range(B)],
        extra=rng.integers(0, 2, (B, E)).astype(bool),
    )


class TestGenericTransport:
    @pytest.fixture(autouse=True)
    def _require_torch(self) -> None:
        pytest.importorskip("torch")

    def test_cpu_only_fields_declared_on_base(self) -> None:
        assert QECData._CPU_ONLY_FIELDS == frozenset({"meas_lost"})

    def test_subclass_extra_array_field_survives_to_tensor(self) -> None:
        import torch

        data = _make_extra_input_data()
        t = data.to_tensor()
        assert isinstance(t, _ExtraInputData)
        assert isinstance(t.extra, torch.Tensor)
        assert isinstance(t.det_values, torch.Tensor)
        assert isinstance(t.meas_lost, np.ndarray)
        assert t.tag is _Tag.A

    def test_subclass_extra_array_field_survives_full_lifecycle(self) -> None:
        import torch

        data = _make_extra_input_data()
        moved = data.to_tensor().to("cpu")
        assert isinstance(moved.extra, torch.Tensor)
        assert isinstance(moved.meas_lost, np.ndarray)
        back = moved.to_numpy()
        np.testing.assert_array_equal(back.extra, data.extra)

    @pytest.mark.gpu
    def test_subclass_extra_array_field_survives_pin_memory(self) -> None:
        import torch

        data = _make_extra_input_data()
        moved = data.to_tensor().pin_memory()
        assert isinstance(moved.extra, torch.Tensor)
        assert isinstance(moved.meas_lost, np.ndarray)
        np.testing.assert_array_equal(moved.to_numpy().extra, data.extra)

    def test_dtype_applies_to_every_moved_field(self) -> None:
        import torch

        data = _make_extra_input_data()
        moved = data.to_tensor().to("cpu", dtype=torch.float32)
        assert moved.det_values.dtype == torch.float32
        assert moved.det_dirty.dtype == torch.float32
        assert moved.extra.dtype == torch.float32
        assert isinstance(moved.meas_lost, np.ndarray)

    def test_sim_data_gains_transport_methods(self) -> None:
        import torch

        sd = _make_sim_data()
        t = sd.to_tensor()
        assert isinstance(t, SimData)
        assert isinstance(t.obs, torch.Tensor)
        assert isinstance(t.det_values, torch.Tensor)
        assert isinstance(t.det_dirty, torch.Tensor)
        assert isinstance(t.meas_lost, np.ndarray)
        back = t.to_numpy()
        np.testing.assert_array_equal(back.obs, sd.obs)
        np.testing.assert_array_equal(back.det_values, sd.det_values)

    def test_sim_data_transport_keeps_info_and_convention(self) -> None:
        sd = dataclasses.replace(_make_sim_data(), convention=RecordConvention.FLIP)
        t = sd.to_tensor()
        assert t.info == sd.info
        assert t.convention is RecordConvention.FLIP

    def test_input_data_to_tensor_returns_input_data(self) -> None:
        inp = _make_input_data()
        assert type(inp.to_tensor()) is InputData


class TestGenericEnumFields:
    def test_getitem_passes_extra_enum_through(self) -> None:
        data = dataclasses.replace(_make_extra_input_data(B=3), tag=_Tag.B)
        assert data[1].tag is _Tag.B
        assert data[0:2].tag is _Tag.B
        assert data[0:2].extra.shape[0] == 2

    def test_collate_keeps_shared_extra_enum(self) -> None:
        a = dataclasses.replace(_make_extra_input_data(B=2), tag=_Tag.B)
        b = dataclasses.replace(_make_extra_input_data(B=2), tag=_Tag.B)
        c = _ExtraInputData.collate([a, b])
        assert c.tag is _Tag.B
        assert len(c) == 4

    def test_collate_refuses_mixed_extra_enum_naming_the_field(self) -> None:
        a = _make_extra_input_data(B=2)
        b = dataclasses.replace(_make_extra_input_data(B=2), tag=_Tag.B)
        with pytest.raises(ValueError, match="tag"):
            _ExtraInputData.collate([a, b])
