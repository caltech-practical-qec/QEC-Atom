"""Tests for the sliding-window shot containers."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from qec_atom.data.data_classes import InputData, RecordConvention, SimData, TargetData
from qec_atom.data.window_data import (
    StreamedWindow,
    WindowInputData,
    WindowKind,
    WindowSimData,
    WindowTargetData,
)

BATCH = 4
N_OBS = 2
N_MEAS = 6
N_DET = 5
N_IMPRINT = 3


def _bits(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.integers(0, 2, shape).astype(bool)


def _make_window_sim_data(
    batch: int = BATCH, kind: WindowKind = WindowKind.BODY
) -> WindowSimData:
    rng = np.random.default_rng(0)
    return WindowSimData(
        obs=_bits(rng, batch, N_OBS),
        meas_lost=_bits(rng, batch, N_MEAS),
        det_values=_bits(rng, batch, N_DET),
        det_dirty=_bits(rng, batch, N_DET),
        info=[{"shot": i} for i in range(batch)],
        kind=kind,
        imprint=_bits(rng, batch, N_IMPRINT),
        next_imprint=_bits(rng, batch, N_IMPRINT),
    )


def _make_window_input_data(
    batch: int = BATCH,
    kind: WindowKind = WindowKind.BODY,
    with_imprint: bool = True,
) -> WindowInputData:
    rng = np.random.default_rng(1)
    return WindowInputData(
        meas_lost=_bits(rng, batch, N_MEAS),
        det_values=_bits(rng, batch, N_DET),
        det_dirty=_bits(rng, batch, N_DET),
        info=[{"shot": i} for i in range(batch)],
        kind=kind,
        imprint=_bits(rng, batch, N_IMPRINT) if with_imprint else None,
    )


def _make_window_target_data(batch: int = BATCH) -> WindowTargetData:
    rng = np.random.default_rng(2)
    return WindowTargetData(
        obs=_bits(rng, batch, N_OBS),
        info=[{"shot": i} for i in range(batch)],
        next_imprint=_bits(rng, batch, N_IMPRINT),
    )


class TestWindowKind:
    def test_members_and_values(self) -> None:
        assert WindowKind.PROLOGUE == "prologue"
        assert WindowKind.BODY == "body"
        assert WindowKind.EPILOGUE == "epilogue"
        assert WindowKind("body") is WindowKind.BODY

    def test_default_kind_is_body(self) -> None:
        rng = np.random.default_rng(3)
        inp = WindowInputData(
            meas_lost=None,
            det_values=_bits(rng, BATCH, N_DET),
            det_dirty=None,
            info=[{} for _ in range(BATCH)],
        )
        assert inp.kind is WindowKind.BODY
        assert inp.imprint is None


class TestStringKind:
    @pytest.mark.parametrize("make", ["sim", "input"])
    def test_a_string_kind_is_coerced_and_survives_indexing(self, make: str) -> None:
        built = _make_window_sim_data() if make == "sim" else _make_window_input_data()
        data = dataclasses.replace(built, kind="epilogue", convention="flip")
        assert data.kind is WindowKind.EPILOGUE
        assert data[1].kind is WindowKind.EPILOGUE
        assert data[1].convention is RecordConvention.FLIP

    def test_an_unknown_kind_is_refused(self) -> None:
        with pytest.raises(ValueError, match="middle"):
            dataclasses.replace(_make_window_input_data(), kind="middle")


class TestInheritance:
    def test_window_containers_subclass_their_bases(self) -> None:
        assert issubclass(WindowInputData, InputData)
        assert issubclass(WindowTargetData, TargetData)
        assert issubclass(WindowSimData, SimData)

    def test_convention_default_preserved(self) -> None:
        assert _make_window_sim_data().convention is RecordConvention.RAW


class TestWindowSimDataSplit:
    def test_split_returns_window_containers(self) -> None:
        inp, tgt = _make_window_sim_data().split()
        assert isinstance(inp, WindowInputData)
        assert isinstance(tgt, WindowTargetData)

    def test_split_routes_kind_and_imprint_to_input(self) -> None:
        sd = _make_window_sim_data(kind=WindowKind.PROLOGUE)
        inp, _ = sd.split()
        assert inp.kind is WindowKind.PROLOGUE
        assert inp.imprint is sd.imprint
        assert np.shares_memory(inp.imprint, sd.imprint)

    def test_split_routes_next_imprint_to_target(self) -> None:
        sd = _make_window_sim_data()
        _, tgt = sd.split()
        assert tgt.next_imprint is sd.next_imprint
        assert np.shares_memory(tgt.next_imprint, sd.next_imprint)

    def test_split_shares_base_arrays(self) -> None:
        sd = _make_window_sim_data()
        inp, tgt = sd.split()
        assert inp.det_values is sd.det_values
        assert inp.det_dirty is sd.det_dirty
        assert inp.meas_lost is sd.meas_lost
        assert tgt.obs is sd.obs
        assert inp.info is sd.info and tgt.info is sd.info

    def test_split_propagates_convention(self) -> None:
        sd = dataclasses.replace(
            _make_window_sim_data(), convention=RecordConvention.FLIP
        )
        inp, tgt = sd.split()
        assert inp.convention is RecordConvention.FLIP
        assert tgt.convention is RecordConvention.FLIP

    def test_split_passes_none_imprints(self) -> None:
        sd = dataclasses.replace(
            _make_window_sim_data(), imprint=None, next_imprint=None
        )
        inp, tgt = sd.split()
        assert inp.imprint is None
        assert tgt.next_imprint is None


class TestWindowIndexing:
    def test_int_index_keeps_kind_and_slices_imprint(self) -> None:
        inp = _make_window_input_data(kind=WindowKind.EPILOGUE)
        one = inp[2]
        assert one.kind is WindowKind.EPILOGUE
        assert one.imprint.shape == (1, N_IMPRINT)
        np.testing.assert_array_equal(one.imprint[0], inp.imprint[2])

    def test_slice_keeps_kind_and_slices_imprint(self) -> None:
        inp = _make_window_input_data(kind=WindowKind.PROLOGUE)
        part = inp[1:3]
        assert part.kind is WindowKind.PROLOGUE
        assert part.imprint.shape == (2, N_IMPRINT)
        np.testing.assert_array_equal(part.imprint, inp.imprint[1:3])

    def test_int_index_passes_none_imprint_through(self) -> None:
        inp = _make_window_input_data(with_imprint=False)
        assert inp[0].imprint is None

    def test_target_index_slices_next_imprint(self) -> None:
        tgt = _make_window_target_data()
        part = tgt[0:2]
        np.testing.assert_array_equal(part.next_imprint, tgt.next_imprint[0:2])

    def test_sim_data_index_slices_both_imprints(self) -> None:
        sd = _make_window_sim_data()
        one = sd[1]
        np.testing.assert_array_equal(one.imprint[0], sd.imprint[1])
        np.testing.assert_array_equal(one.next_imprint[0], sd.next_imprint[1])


class TestWindowCollate:
    def test_collate_concatenates_imprints(self) -> None:
        a = _make_window_input_data(batch=2)
        b = _make_window_input_data(batch=3)
        c = WindowInputData.collate([a, b])
        assert len(c) == 5
        np.testing.assert_array_equal(c.imprint[:2], a.imprint)
        np.testing.assert_array_equal(c.imprint[2:], b.imprint)

    def test_base_collate_of_window_items_returns_the_window_container(self) -> None:
        a = _make_window_input_data(batch=1)
        b = _make_window_input_data(batch=2)
        collated = InputData.collate([a, b])
        assert type(collated) is WindowInputData
        assert collated.kind is a.kind
        assert len(collated) == 3

    def test_collate_keeps_shared_kind(self) -> None:
        a = _make_window_input_data(batch=2, kind=WindowKind.EPILOGUE)
        b = _make_window_input_data(batch=2, kind=WindowKind.EPILOGUE)
        assert WindowInputData.collate([a, b]).kind is WindowKind.EPILOGUE

    def test_collate_refuses_mixed_kinds(self) -> None:
        a = _make_window_input_data(batch=2, kind=WindowKind.BODY)
        b = _make_window_input_data(batch=2, kind=WindowKind.EPILOGUE)
        with pytest.raises(ValueError, match="kind"):
            WindowInputData.collate([a, b])

    def test_collate_refuses_imprint_none_mix(self) -> None:
        a = _make_window_input_data(batch=2, with_imprint=True)
        b = _make_window_input_data(batch=2, with_imprint=False)
        with pytest.raises(ValueError, match="None in some samples"):
            WindowInputData.collate([a, b])

    def test_collate_all_none_imprint_stays_none(self) -> None:
        a = _make_window_input_data(batch=2, with_imprint=False)
        b = _make_window_input_data(batch=3, with_imprint=False)
        c = WindowInputData.collate([a, b])
        assert c.imprint is None
        assert len(c) == 5

    def test_collate_concatenates_next_imprint(self) -> None:
        a = _make_window_target_data(batch=2)
        b = _make_window_target_data(batch=2)
        c = WindowTargetData.collate([a, b])
        np.testing.assert_array_equal(c.next_imprint[:2], a.next_imprint)


class TestWindowTorchLifecycle:
    @pytest.fixture(autouse=True)
    def _require_torch(self) -> None:
        pytest.importorskip("torch")

    def test_to_tensor_converts_imprint_and_keeps_kind(self) -> None:
        import torch

        inp = _make_window_input_data(kind=WindowKind.EPILOGUE)
        t = inp.to_tensor()
        assert isinstance(t, WindowInputData)
        assert isinstance(t.imprint, torch.Tensor)
        assert isinstance(t.det_values, torch.Tensor)
        assert isinstance(t.meas_lost, np.ndarray)
        assert t.kind is WindowKind.EPILOGUE

    def test_to_numpy_roundtrip_preserves_values(self) -> None:
        inp = _make_window_input_data()
        back = inp.to_tensor().to_numpy()
        assert isinstance(back.imprint, np.ndarray)
        np.testing.assert_array_equal(back.imprint, inp.imprint)
        assert back.kind is WindowKind.BODY

    def test_to_device_keeps_imprint_and_kind(self) -> None:
        import torch

        inp = _make_window_input_data(kind=WindowKind.PROLOGUE)
        moved = inp.to_tensor().to("cpu")
        assert isinstance(moved.imprint, torch.Tensor)
        assert moved.kind is WindowKind.PROLOGUE

    @pytest.mark.gpu
    def test_pin_memory_keeps_imprint_and_kind(self) -> None:
        import torch

        inp = _make_window_input_data()
        pinned = inp.to_tensor().pin_memory()
        assert isinstance(pinned.imprint, torch.Tensor)
        assert pinned.kind is WindowKind.BODY
        assert isinstance(pinned.meas_lost, np.ndarray)

    def test_target_next_imprint_rides_the_lifecycle(self) -> None:
        import torch

        tgt = _make_window_target_data()
        t = tgt.to_tensor()
        assert isinstance(t.next_imprint, torch.Tensor)
        assert isinstance(t.obs, torch.Tensor)
        np.testing.assert_array_equal(t.to_numpy().next_imprint, tgt.next_imprint)

    def test_sim_data_lifecycle_keeps_both_imprints(self) -> None:
        import torch

        sd = _make_window_sim_data()
        t = sd.to_tensor()
        assert isinstance(t.imprint, torch.Tensor)
        assert isinstance(t.next_imprint, torch.Tensor)
        assert t.kind is WindowKind.BODY

    def test_to_tensor_passes_none_imprint_through(self) -> None:
        inp = _make_window_input_data(with_imprint=False)
        assert inp.to_tensor().imprint is None


class TestStreamedWindow:
    def test_holds_a_none_target(self) -> None:
        item = StreamedWindow(inputs=_make_window_input_data(), target=None)
        assert item.target is None
        assert item.inputs.kind is WindowKind.BODY

    def test_holds_a_target_on_the_epilogue_item(self) -> None:
        rng = np.random.default_rng(5)
        tgt = TargetData(
            obs=_bits(rng, BATCH, N_OBS), info=[{} for _ in range(BATCH)]
        )
        inputs = _make_window_input_data(kind=WindowKind.EPILOGUE)
        item = StreamedWindow(inputs=inputs, target=tgt)
        assert item.target is tgt
        assert item.inputs.kind is WindowKind.EPILOGUE

    def test_carries_the_decoder_input_and_no_oracle(self) -> None:
        names = {field.name for field in dataclasses.fields(StreamedWindow)}
        assert names == {"inputs", "target"}
        item = StreamedWindow(inputs=_make_window_input_data(), target=None)
        assert isinstance(item.inputs, WindowInputData)

    def test_is_frozen(self) -> None:
        item = StreamedWindow(inputs=_make_window_input_data(), target=None)
        with pytest.raises(dataclasses.FrozenInstanceError):
            item.target = None  # type: ignore[misc]
