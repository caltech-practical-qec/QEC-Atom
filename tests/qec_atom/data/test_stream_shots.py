"""
Tests for the stream kinds of `save_precomputed_dataset` and the full shots of a stream
(`stream_shots`).
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.circuit_maps import (
    baseline_parities,
    detector_coordinates,
    has_loss_instructions,
)
from qec_atom.codes import steane
from qec_atom.data import LmdbDataset, lmdb_writer, save_precomputed_dataset
from qec_atom.data.data_classes import RecordConvention, SimData
from qec_atom.data.lmdb_writer import LMDB_FORMAT_VERSION, _shard_seeds
from qec_atom.data.stream_shots import FullShotsFromStream, stream_circuit
from qec_atom.data.window_data import WindowKind
from qec_atom.experiment import (
    WindowContext,
    build_full_shot_context,
    build_window_context,
)
from qec_atom.experiment.noise_model import AtomicNoiseParams
from qec_atom.simulation.stream_sampler import StreamDEMSampler, StreamTableauSampler

from ..memory_params import memory_params
from ..unit_structure.test_tiling import lead_unit_circuit, lead_unit_window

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


#: Memories the stream circuit is checked on: `(tele_gadget, tele_period, noise)`. The
#: standard memory never reloads its data atoms, so the unit structure refuses it
#: lossy; it is checked lossless.
_GADGETS = [
    ("standard", None, _LOSSLESS),
    ("onebit", _TELE_PERIOD, _LOSSY),
    ("knill", _TELE_PERIOD, _LOSSY),
]


def _context(
    noise: AtomicNoiseParams,
    rounds: int,
    gadget: str = "knill",
    period: int | None = _TELE_PERIOD,
) -> WindowContext:
    """Return the window context of a memory of `rounds` rounds."""
    params = memory_params("Z", rounds, tele_period=period, tele_gadget=gadget)
    return build_window_context(steane(), params, noise)


def _true_circuit(
    noise: AtomicNoiseParams,
    rounds: int,
    gadget: str = "knill",
    period: int | None = _TELE_PERIOD,
) -> stim.Circuit:
    """Return the full noisy circuit that `_context(noise, rounds, ...)` streams."""
    params = memory_params("Z", rounds, tele_period=period, tele_gadget=gadget)
    return build_full_shot_context(steane(), params, noise).circuit


@pytest.fixture(scope="module")
def lossy_context() -> WindowContext:
    return _context(_LOSSY, _ROUNDS)


@pytest.fixture(scope="module")
def lossy_circuit() -> stim.Circuit:
    return _true_circuit(_LOSSY, _ROUNDS)


@pytest.fixture(scope="module")
def lossless_context() -> WindowContext:
    return _context(_LOSSLESS, _ROUNDS)


def _sampler(
    kind: str, context: WindowContext, num_shots: int, seed: int
) -> FullShotsFromStream:
    """Return the writer's sampler of `kind` with the writer's default flags."""
    return FullShotsFromStream(
        kind, context, num_shots, seed, RecordConvention.RAW, True, False
    )


def _detector_meas(circuit: stim.Circuit) -> list[npt.NDArray[np.int64]]:
    """Absolute measurement indices each detector of `circuit` reads."""
    out: list[npt.NDArray[np.int64]] = []
    num_meas = 0
    for inst in circuit.flattened():
        if inst.name == "DETECTOR":
            out.append(
                np.asarray(
                    [num_meas + t.value for t in inst.targets_copy()], dtype=np.int64
                )
            )
        else:
            num_meas += inst.num_measurements
    return out


def _shots(dataset: LmdbDataset) -> list[tuple[npt.NDArray[np.bool_], ...]]:
    """Read every shot as `(meas_lost, det_values, det_dirty, obs)` rows."""
    rows = []
    for i in range(len(dataset)):
        inputs, target = dataset[i]
        assert inputs.meas_lost is not None and inputs.det_dirty is not None
        rows.append(
            (
                np.asarray(inputs.meas_lost[0]),
                np.asarray(inputs.det_values[0]),
                np.asarray(inputs.det_dirty[0]),
                np.asarray(target.obs[0]),
            )
        )
    return rows


@pytest.mark.parametrize(("gadget", "period", "noise"), _GADGETS)
def test_stream_circuit_is_the_full_circuit(
    gadget: str, period: int | None, noise: AtomicNoiseParams
) -> None:
    full = _true_circuit(noise, _ROUNDS, gadget, period)
    built = stream_circuit(_context(noise, _ROUNDS, gadget, period))
    assert built.num_measurements == full.num_measurements
    assert built.num_detectors == full.num_detectors
    assert built.num_observables == full.num_observables
    assert has_loss_instructions(built) == has_loss_instructions(full)
    assert np.array_equal(detector_coordinates(built), detector_coordinates(full))
    for got, want in zip(_detector_meas(built), _detector_meas(full), strict=True):
        assert np.array_equal(np.sort(got), np.sort(want))
    assert built.detector_error_model(
        allow_gauge_detectors=True
    ) == full.detector_error_model(allow_gauge_detectors=True)


def test_stream_circuit_gives_a_leading_body_unit_its_own_detectors() -> None:
    full = lead_unit_circuit(16)
    built = stream_circuit(lead_unit_window().with_rounds(16))
    assert built.num_detectors == full.num_detectors
    for got, want in zip(_detector_meas(built), _detector_meas(full), strict=True):
        assert np.array_equal(np.sort(got), np.sort(want))


@pytest.mark.parametrize(
    ("kind", "lossy"), [("stream_tableau", True), ("stream_dem", False)]
)
def test_round_trip_reads_back_through_the_dataset(
    tmp_path: pathlib.Path,
    lossy_context: WindowContext,
    lossless_context: WindowContext,
    kind: str,
    lossy: bool,
) -> None:
    context = lossy_context if lossy else lossless_context
    full = _true_circuit(_LOSSY if lossy else _LOSSLESS, _ROUNDS)
    out = save_precomputed_dataset(context, "s", 5, tmp_path, seed=3, num_workers=2)
    assert out == tmp_path / "s"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["format_version"] == LMDB_FORMAT_VERSION
    assert meta["sampler_kind"] == kind, "auto picks the kind by the loss"
    assert meta["num_shots"] == 5 == sum(meta["shard_sizes"])
    assert len(meta["shard_sizes"]) == len(meta["shard_seeds"]) == 2
    assert meta["seed"] == 3
    assert meta["is_lossy"] is lossy
    assert meta["convention"] == "raw"
    assert meta["zero_meas_lost"] is True
    assert ("loss_cancel_pauli" in meta) is (kind == "stream_tableau")
    assert meta["num_measurements"] == full.num_measurements
    assert meta["num_detectors"] == full.num_detectors
    assert meta["num_obs"] == full.num_observables
    assert "circuit" not in meta
    assert set(meta["stream"]["tiling"]) == {"prologue", "body", "epilogue"}
    assert meta["stream"]["num_body_units"] == 5
    assert meta["stream"]["params"]["num_rounds"] == _ROUNDS

    dataset = LmdbDataset(out)
    assert len(dataset) == 5
    inputs, target = dataset[0]
    assert inputs.det_values.shape == (1, full.num_detectors)
    assert target.obs.shape == (1, full.num_observables)
    assert inputs.convention is RecordConvention.RAW
    if lossy:
        assert inputs.meas_lost is not None and inputs.det_dirty is not None
        assert inputs.meas_lost.shape == (1, full.num_measurements)
        assert inputs.det_dirty.shape == (1, full.num_detectors)
    else:
        assert inputs.meas_lost is None and inputs.det_dirty is None


def test_stream_tableau_samples_a_lossless_context_without_loss_fields(
    tmp_path: pathlib.Path, lossless_context: WindowContext
) -> None:
    out = save_precomputed_dataset(
        lossless_context, "s", 3, tmp_path, seed=2, sampler_kind="stream_tableau"
    )
    meta = json.loads((out / "meta.json").read_text())
    assert meta["sampler_kind"] == "stream_tableau" and meta["is_lossy"] is False
    inputs, _ = LmdbDataset(out)[0]
    assert inputs.meas_lost is None and inputs.det_dirty is None


def test_detector_is_dirty_iff_a_measurement_it_reads_is_lost(
    tmp_path: pathlib.Path, lossy_context: WindowContext, lossy_circuit: stim.Circuit
) -> None:
    """
    Through the full circuit's own detector-to-measurement map, which holds only if
    detectors and measurements were both put back in circuit order.
    """
    out = save_precomputed_dataset(lossy_context, "s", 6, tmp_path, seed=4)
    shots = _shots(LmdbDataset(out))
    meas_lost = np.stack([s[0] for s in shots])
    dirty = np.stack([s[2] for s in shots])
    assert meas_lost.any(), "loss rates are high enough that some measurements are lost"
    want = np.stack(
        [meas_lost[:, reads].any(axis=1) for reads in _detector_meas(lossy_circuit)],
        axis=1,
    )
    assert np.array_equal(dirty, want)
    assert dirty.any() and not dirty.all()


def test_same_seed_same_dataset_and_shard_k_is_the_stream_of_its_seed(
    tmp_path: pathlib.Path, lossy_context: WindowContext
) -> None:
    def save(name: str, seed: int) -> pathlib.Path:
        return save_precomputed_dataset(
            lossy_context, name, 5, tmp_path, seed=seed, num_workers=2
        )

    first, second, other = save("a", 7), save("b", 7), save("c", 8)
    got, again, different = (_shots(LmdbDataset(p)) for p in (first, second, other))
    assert all(
        np.array_equal(x, y)
        for a, b in zip(got, again, strict=True)
        for x, y in zip(a, b)
    )
    assert any(
        not np.array_equal(x, y)
        for a, b in zip(got, different, strict=True)
        for x, y in zip(a, b)
    )

    meta = json.loads((first / "meta.json").read_text())
    _, shard_seeds = _shard_seeds(7, 2)
    assert meta["shard_seeds"] == shard_seeds
    first_shard = meta["shard_sizes"][0]
    shots = _sampler("stream_tableau", lossy_context, first_shard, shard_seeds[0])
    drawn = shots.sample_batch(first_shard)
    assert drawn.meas_lost is not None and drawn.det_dirty is not None
    for b in range(first_shard):
        assert np.array_equal(got[b][0], drawn.meas_lost[b])
        assert np.array_equal(got[b][1], drawn.det_values[b])
        assert np.array_equal(got[b][2], drawn.det_dirty[b])
        assert np.array_equal(got[b][3], drawn.obs[b])


def test_shards_are_drawn_in_batches_that_continue_one_generator(
    tmp_path: pathlib.Path,
    lossy_context: WindowContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A write size of two entries makes a shard of three shots two streams of two, the
    second cut to one shot.
    """
    circuit = stream_circuit(lossy_context)
    entry_size = lmdb_writer._compute_entry_size(
        circuit.num_measurements, circuit.num_detectors, circuit.num_observables, True
    )
    monkeypatch.setattr(lmdb_writer, "_MAX_WRITE_SIZE", 2 * entry_size)
    out = save_precomputed_dataset(lossy_context, "s", 3, tmp_path, seed=6)
    meta = json.loads((out / "meta.json").read_text())
    sampler = _sampler("stream_tableau", lossy_context, 2, meta["shard_seeds"][0])
    drawn = [sampler.sample_batch(2) for _ in range(2)]
    shots = _shots(LmdbDataset(out))
    assert len(shots) == 3
    for b, shot in enumerate(shots):
        batch, row = divmod(b, 2)
        want = drawn[batch]
        assert want.meas_lost is not None and want.det_dirty is not None
        assert np.array_equal(shot[0], want.meas_lost[row])
        assert np.array_equal(shot[1], want.det_values[row])
        assert np.array_equal(shot[2], want.det_dirty[row])
        assert np.array_equal(shot[3], want.obs[row])
    # The two shots of the cut stream differ in every field, so the dataset's last shot
    # is its first shot in each of them and not its second.
    cut = drawn[1]
    for field in (cut.meas_lost, cut.det_values, cut.det_dirty, cut.obs):
        assert field is not None and not np.array_equal(field[0], field[1])


def _window_columns(
    layout_kind: WindowKind, body_start: int, width: int, prologue: int, unit: int
) -> slice:
    """The columns of a window's values in the full-shot arrays."""
    start = 0 if layout_kind is WindowKind.PROLOGUE else prologue + body_start * unit
    return slice(start, start + width)


@pytest.mark.parametrize("kind", ["stream_tableau", "stream_dem"])
def test_full_shots_hold_every_window_of_a_buffered_stream_of_the_same_seed(
    lossy_context: WindowContext, lossless_context: WindowContext, kind: str
) -> None:
    """
    The full shots of the writer's layout are the windows of any layout the same
    seed draws, overlapping windows included, each at its own columns.
    """
    context = lossy_context if kind == "stream_tableau" else lossless_context
    full = _sampler(kind, context, 6, 41).sample_batch(6)
    buffered: StreamTableauSampler | StreamDEMSampler
    if kind == "stream_tableau":
        buffered = StreamTableauSampler(context, 2, 1, num_shots=6, seed=41)
    else:
        buffered = StreamDEMSampler(context, 2, 1, num_shots=6, seed=41)
    structure, tiling = context.structure, context.structure.tiling
    items = list(buffered)
    for layout, item in zip(buffered.layouts, items, strict=True):
        cols = _window_columns(
            layout.kind,
            layout.body_start,
            layout.num_detectors,
            structure.prologue.num_detectors,
            structure.body.num_detectors,
        )
        assert np.array_equal(item.inputs.det_values, full.det_values[:, cols])
        if kind == "stream_tableau":
            assert layout.num_measurements is not None
            assert full.meas_lost is not None and full.det_dirty is not None
            meas = _window_columns(
                layout.kind,
                layout.body_start,
                layout.num_measurements,
                tiling.prologue.num_measurements,
                tiling.body.num_measurements,
            )
            assert np.array_equal(item.inputs.meas_lost, full.meas_lost[:, meas])
            assert np.array_equal(item.inputs.det_dirty, full.det_dirty[:, cols])
    assert items[-1].target is not None
    assert np.array_equal(items[-1].target.obs, full.obs)
    assert isinstance(full, SimData)


def test_a_batch_is_at_most_one_stream(lossy_context: WindowContext) -> None:
    sampler = _sampler("stream_tableau", lossy_context, 2, 0)
    assert sampler.sample_batch(1).det_values.shape[0] == 1
    with pytest.raises(ValueError, match="a stream holds 2 shots"):
        sampler.sample_batch(3)


def test_dataset_refuses_an_existing_directory(
    tmp_path: pathlib.Path, lossy_context: WindowContext
) -> None:
    save_precomputed_dataset(lossy_context, "s", 2, tmp_path, seed=1)
    with pytest.raises(FileExistsError, match="already holds a dataset"):
        save_precomputed_dataset(lossy_context, "s", 2, tmp_path, seed=1)


def test_flip_convention_is_saved(
    tmp_path: pathlib.Path, lossy_context: WindowContext
) -> None:
    out = save_precomputed_dataset(
        lossy_context, "s", 2, tmp_path, seed=2, convention="flip"
    )
    assert json.loads((out / "meta.json").read_text())["convention"] == "flip"
    inputs, _ = LmdbDataset(out)[0]
    assert inputs.convention is RecordConvention.FLIP


#: Every stream kind on every memory it can sample.
_KINDS_ON_GADGETS = [
    (kind, *gadget)
    for gadget in _GADGETS
    for kind in ("stream_tableau", "stream_dem")
    if kind == "stream_tableau" or gadget[2] is _LOSSLESS
]


@pytest.mark.parametrize(("kind", "gadget", "period", "noise"), _KINDS_ON_GADGETS)
def test_raw_xor_flip_is_the_baseline_parities_of_the_full_circuit(
    tmp_path: pathlib.Path,
    kind: str,
    gadget: str,
    period: int | None,
    noise: AtomicNoiseParams,
) -> None:
    context = _context(noise, _ROUNDS, gadget, period)

    def save(name: str, convention: str) -> LmdbDataset:
        return LmdbDataset(
            save_precomputed_dataset(
                context,
                name,
                4,
                tmp_path,
                seed=3,
                sampler_kind=kind,  # type: ignore[arg-type]
                convention=convention,
            )
        )

    raw, flip = save("raw", "raw"), save("flip", "flip")
    det_base, obs_base = baseline_parities(
        _true_circuit(noise, _ROUNDS, gadget, period)
    )
    for i in range(4):
        (raw_in, raw_t), (flip_in, flip_t) = raw[i], flip[i]
        assert np.array_equal(raw_in.det_values ^ flip_in.det_values, det_base[None])
        assert np.array_equal(raw_t.obs ^ flip_t.obs, obs_base[None])


def test_a_refused_shot_count_makes_no_dataset_directory(
    lossy_context: WindowContext, tmp_path: pathlib.Path
) -> None:
    with pytest.raises(ValueError, match="num_shots"):
        save_precomputed_dataset(lossy_context, "s", 0, tmp_path)
    assert not (tmp_path / "s").exists()


def test_a_refused_circuit_makes_no_precomputed_directory(
    lossy_circuit: stim.Circuit, tmp_path: pathlib.Path
) -> None:
    with pytest.raises(ValueError, match="detector"):
        save_precomputed_dataset(
            lossy_circuit, "s", 2, tmp_path, sampler_kind="detector"
        )
    with pytest.raises(ValueError, match="num_shots"):
        save_precomputed_dataset(lossy_circuit, "s", 0, tmp_path)
    assert not (tmp_path / "s").exists()


def test_stream_dem_refuses_a_lossy_context(
    lossy_context: WindowContext, tmp_path: pathlib.Path
) -> None:
    with pytest.raises(ValueError, match="'stream_dem' cannot sample .* 'stream_tableau'"):
        save_precomputed_dataset(
            lossy_context, "s", 2, tmp_path, sampler_kind="stream_dem"
        )
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize(
    ("kind", "streamed"),
    [
        ("tableau", True),
        ("detector", True),
        ("stream_tableau", False),
        ("stream_dem", False),
    ],
)
def test_a_kind_refuses_the_other_experiment(
    lossless_context: WindowContext, tmp_path: pathlib.Path, kind: str, streamed: bool
) -> None:
    experiment = (
        lossless_context if streamed else _true_circuit(_LOSSLESS, _ROUNDS)
    )
    want = "cannot sample " + ("a WindowContext" if streamed else "a stim.Circuit")
    with pytest.raises(ValueError, match=want):
        save_precomputed_dataset(
            experiment,
            "s",
            2,
            tmp_path,
            sampler_kind=kind,  # type: ignore[arg-type]
        )
    assert not (tmp_path / "s").exists()


def test_a_refused_convention_makes_no_dataset_directory(
    lossy_context: WindowContext, tmp_path: pathlib.Path
) -> None:
    tiling = dataclasses.replace(
        lossy_context.structure.tiling, body_reference_periodic=False
    )
    context = dataclasses.replace(
        lossy_context,
        structure=dataclasses.replace(lossy_context.structure, tiling=tiling),
    )
    with pytest.raises(ValueError, match="reference record"):
        save_precomputed_dataset(
            context, "s", 2, tmp_path, seed=2, convention="flip"
        )
    assert not (tmp_path / "s").exists()


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["stream_tableau", "stream_dem"])
def test_lossless_detector_rates_agree_with_the_full_shot_dataset(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """
    On a lossless memory the per-detector firing rates of a stream dataset and of a
    full-shot one agree within sampling error.
    """
    num_shots = 2000
    stream = save_precomputed_dataset(
        _context(_LOSSLESS, _ROUNDS),
        "stream",
        num_shots,
        tmp_path,
        seed=1,
        num_workers=4,
        sampler_kind=kind,  # type: ignore[arg-type]
    )
    full = save_precomputed_dataset(
        _true_circuit(_LOSSLESS, _ROUNDS), "full", num_shots, tmp_path, seed=2
    )
    rates = []
    for path in (stream, full):
        dataset = LmdbDataset(path)
        det = np.concatenate([dataset[i][0].det_values for i in range(len(dataset))])
        rates.append(det.mean(axis=0))
    p, q = rates
    error = np.sqrt(p * (1 - p) / num_shots + q * (1 - q) / num_shots + 1e-12)
    z = np.abs(p - q) / error
    # Hundreds of detectors: a few 3-sigma gaps are chance, a mismatch is not.
    assert z.max() < 4.5
    assert z.mean() < 1.5
