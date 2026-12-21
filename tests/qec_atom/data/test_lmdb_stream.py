"""
Tests for `StreamLmdbDataset`: block ranges and windows read from a dataset that a
stream kind of `save_precomputed_dataset` wrote.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import tracemalloc

import numpy as np
import pytest

from qec_atom.codes import steane
from qec_atom.data import LmdbDataset, StreamLmdbDataset, save_precomputed_dataset
from qec_atom.data.data_classes import InputData, RecordConvention
from qec_atom.data.lmdb_stream import PROLOGUE
from qec_atom.data.stream_shots import stream_circuit
from qec_atom.data.window_data import WindowKind
from qec_atom.experiment import (
    WindowContext,
    build_full_shot_context,
    build_window_context,
)
from qec_atom.experiment.noise_model import AtomicNoiseParams
from qec_atom.simulation.stream_sampler import (
    StreamDEMSampler,
    StreamTableauSampler,
    WindowLayout,
)
from qec_atom.simulation.stream_sampler.layout import build_layouts
from qec_atom.unit_structure._parse import tiling

from ..memory_params import memory_params

#: Loss rates high enough that a few shots hold lost measurements.
_LOSSY = AtomicNoiseParams(
    p_reset=1e-3,
    p_meas=1e-3,
    p_dep_single=1e-3,
    p_dep_two=1e-3,
    p_dep_idle=1e-4,
    p_loss_idle=5e-3,
    p_loss_single=5e-3,
    p_loss_two=1e-2,
)
_LOSSLESS = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)
#: Rounds of the streamed experiment: 5 body units on the Knill memory.
_ROUNDS = 21
_TELE_PERIOD = 3
_SHOTS = 10
_SEED = 7


def _context(noise: AtomicNoiseParams) -> WindowContext:
    params = memory_params("Z", _ROUNDS, tele_period=_TELE_PERIOD, tele_gadget="knill")
    return build_window_context(steane(), params, noise)


@pytest.fixture(scope="module")
def lossy_context() -> WindowContext:
    return _context(_LOSSY)


@pytest.fixture(scope="module")
def lossless_context() -> WindowContext:
    return _context(_LOSSLESS)


@pytest.fixture(scope="module")
def lossy_dir(
    lossy_context: WindowContext, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    """A lossy stream dataset of `_SHOTS` shots in two shards."""
    return save_precomputed_dataset(
        lossy_context,
        "lossy",
        _SHOTS,
        tmp_path_factory.mktemp("stream"),
        seed=_SEED,
        num_workers=2,
        sampler_kind="stream_tableau",
    )


@pytest.fixture(scope="module")
def lossless_dir(
    lossless_context: WindowContext, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    """A lossless stream dataset of `_SHOTS` shots in one shard."""
    return save_precomputed_dataset(
        lossless_context,
        "lossless",
        _SHOTS,
        tmp_path_factory.mktemp("stream"),
        seed=_SEED,
        num_workers=1,
        sampler_kind="stream_dem",
    )


def _full_shots(path: pathlib.Path, shots: range) -> InputData:
    """The whole shots of `shots`, read one entry at a time."""
    with LmdbDataset(path) as dataset:
        return InputData.collate([dataset[i][0] for i in shots])


def _columns(pro: int, unit: int, epi: int, units: int, start: int, stop: int) -> slice:
    """The columns of blocks `[start, stop)`, block -1 the prologue."""

    def edge(block: int) -> int:
        if block == -1:
            return 0
        return pro + min(block, units) * unit + (epi if block == units + 1 else 0)

    return slice(edge(start), edge(stop))


def test_the_prologue_block_index_is_the_tilings() -> None:
    assert PROLOGUE == tiling.PROLOGUE == -1


def test_the_meta_holds_the_block_widths(
    lossy_dir: pathlib.Path, lossy_context: WindowContext
) -> None:
    structure, tiling = lossy_context.structure, lossy_context.structure.tiling
    blocks = json.loads((lossy_dir / "meta.json").read_text())["stream"]["blocks"]
    assert blocks == {
        "num_detectors": {
            "prologue": structure.prologue.num_detectors,
            "unit": structure.body.num_detectors,
            "epilogue": structure.epilogue.num_detectors,
        },
        "num_measurements": {
            "prologue": tiling.prologue.num_measurements,
            "unit": tiling.body.num_measurements,
            "epilogue": tiling.epilogue.num_measurements,
        },
    }


def test_the_meta_holds_the_tiling_circuits_and_not_the_full_circuit(
    lossy_dir: pathlib.Path, lossy_context: WindowContext
) -> None:
    tiling = lossy_context.structure.tiling
    meta = json.loads((lossy_dir / "meta.json").read_text())
    assert "circuit" not in meta
    assert meta["stream"]["tiling"] == {
        "prologue": str(tiling.prologue.circuit),
        "body": str(tiling.body.circuit),
        "epilogue": str(tiling.epilogue.circuit),
    }
    full = stream_circuit(lossy_context)
    assert meta["num_measurements"] == full.num_measurements
    assert meta["num_detectors"] == full.num_detectors
    assert meta["num_obs"] == full.num_observables
    assert meta["is_lossy"] is True
    assert (lossy_dir / "meta.json").stat().st_size < len(str(full))


def test_every_block_together_is_the_full_shot(lossy_dir: pathlib.Path) -> None:
    with StreamLmdbDataset(lossy_dir) as dataset:
        assert len(dataset) == _SHOTS
        got = dataset.read_blocks(range(_SHOTS), range(-1, dataset.num_body_units + 1))
    want = _full_shots(lossy_dir, range(_SHOTS))
    assert want.meas_lost is not None and want.meas_lost.any()
    assert np.array_equal(got.det_values, want.det_values)
    assert np.array_equal(got.det_dirty, want.det_dirty)
    assert np.array_equal(got.meas_lost, want.meas_lost)
    assert got.convention is RecordConvention.RAW
    assert len(got) == _SHOTS


@pytest.mark.parametrize(
    ("start", "stop"), [(-1, 0), (-1, 2), (0, 1), (1, 4), (3, 5), (4, 6), (5, 6)]
)
@pytest.mark.parametrize("shots", [range(0, 3), range(4, 9), range(9, 10)])
def test_a_block_range_is_its_columns_of_the_full_shot(
    lossy_dir: pathlib.Path,
    lossy_context: WindowContext,
    start: int,
    stop: int,
    shots: range,
) -> None:
    structure, tiling = lossy_context.structure, lossy_context.structure.tiling
    units = structure.body_units_for(_ROUNDS)
    assert units == 5
    det = _columns(
        structure.prologue.num_detectors,
        structure.body.num_detectors,
        structure.epilogue.num_detectors,
        units,
        start,
        stop,
    )
    meas = _columns(
        tiling.prologue.num_measurements,
        tiling.body.num_measurements,
        tiling.epilogue.num_measurements,
        units,
        start,
        stop,
    )
    want = _full_shots(lossy_dir, shots)
    with StreamLmdbDataset(lossy_dir) as dataset:
        got = dataset.read_blocks(shots, range(start, stop))
    assert want.meas_lost is not None and want.det_dirty is not None
    assert np.array_equal(got.det_values, want.det_values[:, det])
    assert np.array_equal(got.det_dirty, want.det_dirty[:, det])
    assert np.array_equal(got.meas_lost, want.meas_lost[:, meas])
    assert got.det_values.dtype == np.bool_


def test_a_shot_range_may_cross_a_shard_boundary(lossy_dir: pathlib.Path) -> None:
    sizes = json.loads((lossy_dir / "meta.json").read_text())["shard_sizes"]
    assert len(sizes) == 2
    shots = range(sizes[0] - 2, sizes[0] + 2)
    want = _full_shots(lossy_dir, shots)
    with StreamLmdbDataset(lossy_dir) as dataset:
        got = dataset.read_blocks(shots, range(1, 3))
        whole = dataset.read_blocks(shots, range(-1, dataset.num_body_units + 1))
    assert np.array_equal(whole.det_values, want.det_values)
    assert got.det_values.shape[0] == 4


@pytest.mark.parametrize(("commit", "buffer"), [(1, 0), (2, 1), (1, 3), (5, 0)])
def test_windows_are_those_of_the_live_stream_at_the_shard_seed(
    lossy_dir: pathlib.Path, lossy_context: WindowContext, commit: int, buffer: int
) -> None:
    meta = json.loads((lossy_dir / "meta.json").read_text())
    size, seed = meta["shard_sizes"][0], meta["shard_seeds"][0]
    live = StreamTableauSampler(
        lossy_context, commit, buffer, num_shots=size, seed=seed
    )
    with StreamLmdbDataset(lossy_dir) as dataset:
        for layout, item in zip(live.layouts, live, strict=True):
            got = dataset.read_window(range(size), layout)
            assert got.inputs.kind is layout.kind
            assert got.inputs.imprint is None
            assert np.array_equal(got.inputs.det_values, item.inputs.det_values)
            assert np.array_equal(got.inputs.det_dirty, item.inputs.det_dirty)
            assert np.array_equal(got.inputs.meas_lost, item.inputs.meas_lost)
            if layout.kind is WindowKind.EPILOGUE:
                assert got.target is not None and item.target is not None
                assert np.array_equal(got.target.obs, item.target.obs)
            else:
                assert got.target is None


@pytest.mark.parametrize("shots", [range(1, 4), range(3, 8), range(9, 10)])
def test_a_window_of_a_shot_range_is_its_rows_of_the_window_of_every_shot(
    lossy_dir: pathlib.Path, lossy_context: WindowContext, shots: range
) -> None:
    structure = lossy_context.structure
    layouts = build_layouts(
        structure, structure.body_units_for(_ROUNDS), 2, 1, tiling=structure.tiling
    )
    rows = slice(shots.start, shots.stop)
    with StreamLmdbDataset(lossy_dir) as dataset:
        for layout in layouts:
            got = dataset.read_window(shots, layout)
            whole = dataset.read_window(range(_SHOTS), layout)
            for name in ("det_values", "det_dirty", "meas_lost"):
                want = getattr(whole.inputs, name)[rows]
                assert np.array_equal(getattr(got.inputs, name), want)
            if layout.kind is WindowKind.EPILOGUE:
                assert got.target is not None and whole.target is not None
                assert np.array_equal(got.target.obs, whole.target.obs[rows])
    assert len(np.unique(whole.target.obs, axis=0)) > 1


def test_a_lossless_dataset_reads_the_live_dem_windows_without_loss_fields(
    lossless_dir: pathlib.Path, lossless_context: WindowContext
) -> None:
    meta = json.loads((lossless_dir / "meta.json").read_text())
    assert meta["shard_sizes"] == [_SHOTS]
    live = StreamDEMSampler(
        lossless_context, 2, 1, num_shots=_SHOTS, seed=meta["shard_seeds"][0]
    )
    structure = lossless_context.structure
    layouts = build_layouts(
        structure, structure.body_units_for(_ROUNDS), 2, 1, tiling=structure.tiling
    )
    with StreamLmdbDataset(lossless_dir) as dataset:
        for layout, item in zip(layouts, live, strict=True):
            got = dataset.read_window(range(_SHOTS), layout)
            assert got.inputs.meas_lost is None
            assert got.inputs.det_dirty is None
            assert np.array_equal(got.inputs.det_values, item.inputs.det_values)
        assert got.target is not None and item.target is not None
        assert np.array_equal(got.target.obs, item.target.obs)


def test_the_ranges_are_named_arguments(lossy_dir: pathlib.Path) -> None:
    with StreamLmdbDataset(lossy_dir) as dataset:
        by_name = dataset.read_blocks(shots_range=range(1, 4), blocks_range=range(0, 2))
        by_position = dataset.read_blocks(range(1, 4), range(0, 2))
        obs = dataset.read_obs(shots_range=range(1, 4))
    assert np.array_equal(by_name.det_values, by_position.det_values)
    assert obs.obs.shape[0] == 3


def test_a_block_read_copies_only_the_bytes_of_its_blocks(
    tmp_path: pathlib.Path,
) -> None:
    """
    The entry of a long stream is far wider than one block: reading one body unit
    of every shot must not hold the whole entries in memory.
    """
    rounds, shots = 6000, 16
    context = build_window_context(steane(), memory_params("Z", rounds), _LOSSLESS)
    path = save_precomputed_dataset(
        context, "long", shots, tmp_path, seed=1, sampler_kind="stream_dem"
    )
    with StreamLmdbDataset(path) as dataset:
        entry_bytes = (dataset.meta["num_detectors"] + 7) // 8
        assert entry_bytes > 4000
        dataset.read_blocks(range(shots), range(0, 1))
        tracemalloc.start()
        got = dataset.read_blocks(range(shots), range(10, 11))
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert got.det_values.shape == (shots, context.structure.body.num_detectors)
    assert peak < shots * entry_bytes // 4


def test_single_shots_still_read_as_full_shots(lossy_dir: pathlib.Path) -> None:
    with StreamLmdbDataset(lossy_dir) as dataset, LmdbDataset(lossy_dir) as plain:
        got, want = dataset[3], plain[3]
    assert np.array_equal(got[0].det_values, want[0].det_values)
    assert np.array_equal(got[1].obs, want[1].obs)


def test_refuses_a_dataset_a_full_shot_kind_wrote(tmp_path: pathlib.Path) -> None:
    params = memory_params("Z", 4)
    circuit = build_full_shot_context(steane(), params, _LOSSLESS).circuit
    path = save_precomputed_dataset(circuit, "full", 4, tmp_path, seed=1)
    with pytest.raises(ValueError, match="stream"):
        StreamLmdbDataset(path)


def test_refuses_a_stream_dataset_without_block_widths(
    lossless_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    target = tmp_path / "old"
    shutil.copytree(lossless_dir, target)
    meta = json.loads((target / "meta.json").read_text())
    del meta["stream"]["blocks"]
    (target / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="blocks"):
        StreamLmdbDataset(target)


def test_refuses_block_widths_that_do_not_add_up(
    lossless_dir: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    target = tmp_path / "wrong"
    shutil.copytree(lossless_dir, target)
    meta = json.loads((target / "meta.json").read_text())
    meta["stream"]["blocks"]["num_detectors"]["unit"] += 1
    (target / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="add up"):
        StreamLmdbDataset(target)


@pytest.mark.parametrize(
    "blocks", [range(-2, 1), range(2, 2), range(3, 1), range(0, 7), range(0, 4, 2)]
)
def test_refuses_a_block_range_outside_the_stream(
    lossy_dir: pathlib.Path, blocks: range
) -> None:
    with StreamLmdbDataset(lossy_dir) as dataset:
        with pytest.raises(ValueError, match="blocks_range"):
            dataset.read_blocks(range(2), blocks)


@pytest.mark.parametrize(
    "shots", [range(0), range(0, 4, 2), range(8, _SHOTS + 1), range(-1, 2)]
)
def test_refuses_a_shot_range_it_cannot_read(
    lossy_dir: pathlib.Path, shots: range
) -> None:
    with StreamLmdbDataset(lossy_dir) as dataset:
        with pytest.raises((ValueError, IndexError), match="shots_range"):
            dataset.read_blocks(shots, range(0, 1))


def test_refuses_a_layout_of_another_structure(lossy_dir: pathlib.Path) -> None:
    with StreamLmdbDataset(lossy_dir) as dataset:
        wrong = WindowLayout(WindowKind.BODY, 1, 2, num_detectors=5)
        with pytest.raises(ValueError, match="layout"):
            dataset.read_window(range(2), wrong)
        outside = WindowLayout(WindowKind.BODY, 4, 3, num_detectors=5)
        with pytest.raises(ValueError, match="blocks_range"):
            dataset.read_window(range(2), outside)
