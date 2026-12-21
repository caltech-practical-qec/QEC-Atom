"""Tests for `StreamDEMSampler`, the lossless stream sampler."""

from __future__ import annotations

import dataclasses
import gc
import weakref
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.data.data_classes import RecordConvention
from qec_atom.data.window_data import StreamedWindow, WindowInputData, WindowKind
from qec_atom.simulation.stream_sampler import WindowLayout, StreamDEMSampler
from qec_atom.unit_structure import compose_unit_structure
from qec_atom.unit_structure import UnitStructure

from ...lossy_fixtures import lossy_window
from .conftest import stream_context


@pytest.fixture(params=["flat_structure", "tele_structure"], scope="module")
def structure(request: pytest.FixtureRequest) -> UnitStructure:
    return request.getfixturevalue(request.param)


def unit_block(
    item: StreamedWindow, layout: WindowLayout, structure: UnitStructure, unit: int
) -> npt.NDArray[np.bool_]:
    """Return the detector values of body unit `unit` within one stream item."""
    offset = (
        structure.prologue.num_detectors if layout.kind is WindowKind.PROLOGUE else 0
    )
    width = structure.body.num_detectors
    start = offset + (unit - layout.body_start) * width
    return np.asarray(item.inputs.det_values[:, start : start + width])


def committed_columns(
    item: StreamedWindow, layout: WindowLayout, structure: UnitStructure, commit: int
) -> npt.NDArray[np.bool_]:
    """Return the detector values a stream item commits."""
    if layout.kind is WindowKind.PROLOGUE:
        width = structure.prologue.num_detectors
    elif layout.kind is WindowKind.BODY:
        width = commit * structure.body.num_detectors
    else:
        width = int(item.inputs.det_values.shape[1])
    return np.asarray(item.inputs.det_values[:, :width])


def record_samples(
    sampler: StreamDEMSampler, monkeypatch: pytest.MonkeyPatch
) -> list[npt.NDArray[np.bool_]]:
    """
    Record the mechanism indicators of every compiled-sampler call, in call order:
    the prologue, every unit chunk, then the epilogue.
    """
    recorded: list[npt.NDArray[np.bool_]] = []

    def hook(
        compiled: stim.CompiledDemSampler,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        det, obs, errors = compiled.sample(sampler.num_shots, return_errors=True)
        recorded.append(errors)
        return det, obs

    monkeypatch.setattr(sampler, "_sample", hook)
    return recorded


def dense_apply(matrix, errors: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:  # noqa: ANN001
    """Return `errors @ matrix.T` over GF(2), a dense reference implementation."""
    dense = np.asarray(matrix.toarray(), dtype=np.int64)
    return np.asarray((dense @ errors.T.astype(np.int64)) % 2, dtype=bool).T


def split_samples(
    recorded: Sequence[npt.NDArray[np.bool_]], structure: UnitStructure
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Split indicators into prologue, body `[n_shots, k, n_mech]` and epilogue."""
    prologue, *chunks, epilogue = recorded
    batch, n_mech = prologue.shape[0], structure.body.num_mech
    assert prologue.shape[1] == structure.prologue.num_mech
    assert epilogue.shape[1] == structure.epilogue.num_mech
    body = np.concatenate(
        [np.zeros((batch, 0, n_mech), dtype=bool)]
        + [chunk.reshape(batch, -1, n_mech) for chunk in chunks],
        axis=1,
    )
    return prologue, body, epilogue


def concatenated_draw(
    recorded: Sequence[npt.NDArray[np.bool_]], structure: UnitStructure
) -> npt.NDArray[np.bool_]:
    """Concatenate indicators in the mechanism order of `compose_unit_structure`."""
    prologue, body, epilogue = split_samples(recorded, structure)
    batch = prologue.shape[0]
    return np.concatenate((prologue, body.reshape(batch, -1), epilogue), axis=1)


def check_layouts(
    structure: UnitStructure,
    rounds: int,
    commit: int,
    buffer: int,
    starts: Sequence[int],
    leftover: int,
) -> tuple[WindowLayout, ...]:
    """Assert the sampler's window layout for the expected BODY starts and leftover."""
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=2,
    )
    units = structure.body_units_for(rounds)
    n_det = structure.body.num_detectors
    layouts = sampler.layouts
    assert sampler.num_body_units == units
    assert [layout.kind for layout in layouts] == (
        [WindowKind.PROLOGUE] + [WindowKind.BODY] * len(starts) + [WindowKind.EPILOGUE]
    )

    lead = min(buffer, units)
    assert layouts[0] == WindowLayout(
        kind=WindowKind.PROLOGUE,
        body_start=0,
        body_units=lead,
        num_detectors=structure.prologue.num_detectors + lead * n_det,
    )
    for layout, start in zip(layouts[1:-1], starts, strict=True):
        assert layout == WindowLayout(
            kind=WindowKind.BODY,
            body_start=start,
            body_units=commit + buffer,
            num_detectors=(commit + buffer) * n_det,
        )
    assert layouts[-1] == WindowLayout(
        kind=WindowKind.EPILOGUE,
        body_start=units - leftover,
        body_units=leftover,
        num_detectors=leftover * n_det + structure.epilogue.num_detectors,
    )
    return layouts


@pytest.mark.parametrize(
    ("rounds", "commit", "buffer", "starts", "leftover"),
    [
        (12, 2, 1, [0, 2, 4, 6], 1),
        (12, 3, 0, [0, 3, 6], 0),
        (12, 4, 2, [0], 5),
        (6, 3, 2, [], 3),
        (6, 2, 0, [0], 1),
    ],
)
def test_the_flat_layout_tiles_the_body_units(
    flat_structure: UnitStructure,
    rounds: int,
    commit: int,
    buffer: int,
    starts: list[int],
    leftover: int,
) -> None:
    check_layouts(flat_structure, rounds, commit, buffer, starts, leftover)


@pytest.mark.parametrize(
    ("rounds", "commit", "buffer", "starts", "leftover"),
    [
        (20, 2, 1, [0, 2, 4], 2),
        (20, 2, 0, [0, 2, 4, 6], 0),
        (12, 3, 1, [0], 1),
        (8, 2, 1, [], 2),
    ],
)
def test_the_teleportation_layout_tiles_the_body_units(
    tele_structure: UnitStructure,
    rounds: int,
    commit: int,
    buffer: int,
    starts: list[int],
    leftover: int,
) -> None:
    check_layouts(tele_structure, rounds, commit, buffer, starts, leftover)


def test_every_body_unit_is_committed_exactly_once(structure: UnitStructure) -> None:
    rounds, commit, buffer = (
        (12, 2, 1) if structure.imprint_span == 1 else (20, 2, 1)
    )
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=1,
    )
    committed = [0] * sampler.num_body_units
    for layout in sampler.layouts:
        if layout.kind is WindowKind.BODY:
            covered = range(layout.body_start, layout.body_start + commit)
        elif layout.kind is WindowKind.EPILOGUE:
            covered = range(layout.body_start, layout.body_start + layout.body_units)
        else:
            covered = range(0)
        for unit in covered:
            committed[unit] += 1
    assert committed == [1] * sampler.num_body_units


def test_the_properties_report_the_stream_layout(structure: UnitStructure) -> None:
    rounds = 12 if structure.imprint_span == 1 else 20
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=2,
        buffer_units=1,
        num_shots=7,
        seed=3,
    )
    assert sampler.commit_units == 2
    assert sampler.buffer_units == 1
    assert sampler.num_shots == 7
    assert sampler.imprint_span == structure.imprint_span
    assert sampler.num_body_units == structure.body_units_for(rounds)
    assert sampler.convention is RecordConvention.RAW
    assert sampler.layouts is sampler.layouts



def test_the_layouts_count_no_measurements(structure: UnitStructure) -> None:
    rounds = 12 if structure.imprint_span == 1 else 20
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=2,
        buffer_units=1,
        num_shots=2,
        seed=3,
    )
    assert all(layout.num_measurements is None for layout in sampler.layouts)

def test_the_layout_summary_is_logged(
    flat_structure: UnitStructure, caplog: pytest.LogCaptureFixture
) -> None:
    """Building the sampler logs a summary of the window layout."""
    with caplog.at_level("INFO", logger="qec_atom.simulation.stream_sampler.dem_sampler"):
        StreamDEMSampler(
            stream_context(flat_structure, 12),
            commit_units=2,
            buffer_units=1,
            num_shots=1,
        )
    assert "windows" in caplog.text


def test_refuses_a_lossy_window_context() -> None:
    with pytest.raises(ValueError, match="lossless"):
        StreamDEMSampler(lossy_window(12, 2), commit_units=2, buffer_units=1, num_shots=4)


def test_refuses_commit_units_below_one(structure: UnitStructure) -> None:
    with pytest.raises(ValueError, match="commit_units"):
        StreamDEMSampler(
            stream_context(structure, 12),
            commit_units=0,
            buffer_units=1,
            num_shots=1,
        )


def test_refuses_a_commit_region_below_the_imprint_span(
    tele_structure: UnitStructure,
) -> None:
    # The imprint of a memory circuit reaches one unit; widen the declared span.
    span = tele_structure.imprint_span
    wide = dataclasses.replace(tele_structure, imprint_span=span + 1)
    with pytest.raises(ValueError, match="imprint_span"):
        StreamDEMSampler(
            stream_context(wide, 20),
            commit_units=span,
            buffer_units=1,
            num_shots=1,
        )


def test_refuses_a_negative_buffer(structure: UnitStructure) -> None:
    with pytest.raises(ValueError, match="buffer_units"):
        StreamDEMSampler(
            stream_context(structure, 12),
            commit_units=2,
            buffer_units=-1,
            num_shots=1,
        )


def test_refuses_a_batch_size_below_one(structure: UnitStructure) -> None:
    with pytest.raises(ValueError, match="num_shots"):
        StreamDEMSampler(
            stream_context(structure, 12),
            commit_units=2,
            buffer_units=1,
            num_shots=0,
        )


def test_refuses_an_inadmissible_round_count(tele_structure: UnitStructure) -> None:
    """A number of rounds the unit structure cannot tile raises `ValueError`."""
    with pytest.raises(ValueError, match="admissible round counts"):
        StreamDEMSampler(
            stream_context(tele_structure, 13),
            commit_units=2,
            buffer_units=1,
            num_shots=1,
        )


def test_refuses_an_unknown_convention(structure: UnitStructure) -> None:
    with pytest.raises(ValueError):
        StreamDEMSampler(
            stream_context(structure, 12),
            commit_units=2,
            buffer_units=1,
            num_shots=1,
            convention="events",
        )


def test_refuses_raw_when_the_body_baseline_is_not_periodic(
    structure: UnitStructure,
) -> None:
    aperiodic = dataclasses.replace(structure, body_baseline_periodic=False)
    with pytest.raises(ValueError, match="baseline"):
        StreamDEMSampler(
            stream_context(aperiodic, 12),
            commit_units=2,
            buffer_units=1,
            num_shots=1,
            convention="raw",
        )


def test_flip_is_allowed_when_the_body_baseline_is_not_periodic(
    structure: UnitStructure,
) -> None:
    aperiodic = dataclasses.replace(structure, body_baseline_periodic=False)
    sampler = StreamDEMSampler(
        stream_context(aperiodic, 12),
        commit_units=2,
        buffer_units=1,
        num_shots=3,
        convention="flip",
    )
    assert next(iter(sampler)).inputs.convention is RecordConvention.FLIP


def test_refuses_an_epilogue_with_fewer_units_than_the_imprint_span(
    tele_structure: UnitStructure,
) -> None:
    coords = tele_structure.epilogue.det_coords.copy()
    coords[:, 2] = 0.0
    # One epilogue unit, against a declared span of two.
    broken = dataclasses.replace(
        tele_structure,
        imprint_span=2,
        epilogue=dataclasses.replace(tele_structure.epilogue, det_coords=coords),
    )
    with pytest.raises(ValueError, match="epilogue"):
        StreamDEMSampler(
            stream_context(broken, 20),
            commit_units=2,
            buffer_units=1,
            num_shots=1,
        )


@pytest.mark.parametrize(("commit", "buffer"), [(2, 1), (3, 0)])
def test_the_items_follow_the_layout(
    structure: UnitStructure, commit: int, buffer: int
) -> None:
    rounds = 12 if structure.imprint_span == 1 else 20
    batch = 5
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=batch,
        seed=11,
    )
    items = list(iter(sampler))
    assert len(items) == len(sampler.layouts)
    for position, (item, layout) in enumerate(zip(items, sampler.layouts, strict=True)):
        inputs = item.inputs
        assert isinstance(inputs, WindowInputData)
        assert inputs.kind is layout.kind
        assert inputs.det_values.shape == (batch, layout.num_detectors)
        assert inputs.det_values.dtype == np.bool_
        assert inputs.meas_lost is None
        assert inputs.det_dirty is None
        assert inputs.imprint is None
        assert inputs.convention is sampler.convention
        assert len(inputs.info) == batch
        is_last = position == len(items) - 1
        assert (item.target is None) is not is_last
    target = items[-1].target
    assert target is not None
    assert target.obs.shape == (batch, structure.num_observables)
    assert target.obs.dtype == np.bool_
    assert target.convention is sampler.convention
    assert len(target.info) == batch


@pytest.mark.parametrize(
    ("fixture", "rounds", "commit", "buffer"),
    [
        ("flat_structure", 12, 2, 1),
        ("flat_structure", 12, 4, 2),
        ("tele_structure", 20, 2, 1),
        ("tele_structure", 20, 2, 0),
        ("tele_structure", 12, 3, 1),
        ("tele_structure", 8, 2, 1),
    ],
)
def test_the_stream_is_exactly_the_composed_check_matrix_of_the_draw(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    fixture: str,
    rounds: int,
    commit: int,
    buffer: int,
) -> None:
    """Committed detectors and target equal the composed H and L on the draws."""
    structure: UnitStructure = request.getfixturevalue(fixture)
    batch = 8
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=batch,
        seed=7,
        convention="flip",
    )
    recorded = record_samples(sampler, monkeypatch)
    items = list(iter(sampler))
    errors = concatenated_draw(recorded, structure)

    matrix_h, matrix_l, _ = compose_unit_structure(structure, rounds)
    assert errors.shape == (batch, matrix_h.shape[1])

    committed = np.concatenate(
        [
            committed_columns(item, layout, structure, commit)
            for item, layout in zip(items, sampler.layouts, strict=True)
        ],
        axis=1,
    )
    assert committed.shape == (batch, matrix_h.shape[0])
    assert np.array_equal(committed, dense_apply(matrix_h, errors))

    target = items[-1].target
    assert target is not None
    assert np.array_equal(np.asarray(target.obs), dense_apply(matrix_l, errors))


@pytest.mark.parametrize(
    ("fixture", "rounds", "commit", "buffer"),
    [("flat_structure", 12, 2, 1), ("tele_structure", 20, 2, 1)],
)
def test_overlapping_windows_report_identical_detectors(
    request: pytest.FixtureRequest,
    fixture: str,
    rounds: int,
    commit: int,
    buffer: int,
) -> None:
    structure: UnitStructure = request.getfixturevalue(fixture)
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=6,
        seed=13,
    )
    items = list(iter(sampler))
    layouts = sampler.layouts
    overlaps = 0
    for index in range(len(items) - 1):
        left, right = layouts[index], layouts[index + 1]
        first = max(left.body_start, right.body_start)
        last = min(
            left.body_start + left.body_units, right.body_start + right.body_units
        )
        for unit in range(first, last):
            overlaps += 1
            assert np.array_equal(
                unit_block(items[index], left, structure, unit),
                unit_block(items[index + 1], right, structure, unit),
            )
    assert overlaps > 0


def streams_equal(left: list[StreamedWindow], right: list[StreamedWindow]) -> bool:
    """Return whether two streams hold bit-identical `det_values` item by item."""
    return all(
        np.array_equal(one.inputs.det_values, other.inputs.det_values)
        for one, other in zip(left, right, strict=True)
    )


def test_the_same_seed_reproduces_the_first_stream(structure: UnitStructure) -> None:
    make: Callable[[], StreamDEMSampler] = lambda: StreamDEMSampler(
        stream_context(structure, 12),
        commit_units=2,
        buffer_units=1,
        num_shots=4,
        seed=23,
    )
    first, second = list(iter(make())), list(iter(make()))
    assert streams_equal(first, second)
    left, right = first[-1].target, second[-1].target
    assert left is not None and right is not None
    assert np.array_equal(np.asarray(left.obs), np.asarray(right.obs))


def test_successive_streams_of_one_sampler_differ(structure: UnitStructure) -> None:
    sampler = StreamDEMSampler(
        stream_context(structure, 12),
        commit_units=2,
        buffer_units=1,
        num_shots=64,
        seed=23,
    )
    assert not streams_equal(list(iter(sampler)), list(iter(sampler)))


def test_raw_and_flip_agree_when_every_baseline_is_zero(
    structure: UnitStructure,
) -> None:
    assert not structure.body.det_baseline.any()
    raw = StreamDEMSampler(
        stream_context(structure, 12),
        commit_units=2,
        buffer_units=1,
        num_shots=8,
        seed=5,
    )
    flip = StreamDEMSampler(
        stream_context(structure, 12),
        commit_units=2,
        buffer_units=1,
        num_shots=8,
        seed=5,
        convention="flip",
    )
    assert streams_equal(list(iter(raw)), list(iter(flip)))


def test_raw_baselines_every_block_by_its_own_baseline(
    flat_structure: UnitStructure,
) -> None:
    def marked(size: int) -> npt.NDArray[np.bool_]:
        return np.arange(size) % 2 == 0

    shifted = dataclasses.replace(
        flat_structure,
        prologue=dataclasses.replace(
            flat_structure.prologue,
            det_baseline=marked(flat_structure.prologue.num_detectors),
            obs_baseline=np.ones(flat_structure.num_observables, dtype=bool),
        ),
        body=dataclasses.replace(
            flat_structure.body,
            det_baseline=marked(flat_structure.body.num_detectors),
            obs_baseline=np.ones(flat_structure.num_observables, dtype=bool),
        ),
        epilogue=dataclasses.replace(
            flat_structure.epilogue,
            det_baseline=marked(flat_structure.epilogue.num_detectors),
        ),
    )
    raw_sampler = StreamDEMSampler(
        stream_context(shifted, 12),
        commit_units=2,
        buffer_units=1,
        num_shots=4,
        seed=5,
    )
    flip_sampler = StreamDEMSampler(
        stream_context(shifted, 12),
        commit_units=2,
        buffer_units=1,
        num_shots=4,
        seed=5,
        convention="flip",
    )
    raw = list(iter(raw_sampler))
    flip = list(iter(flip_sampler))

    n_det = shifted.body.num_detectors
    for item, other, layout in zip(raw, flip, raw_sampler.layouts, strict=True):
        body_tile = np.tile(marked(n_det), layout.body_units)
        if layout.kind is WindowKind.PROLOGUE:
            expected = np.concatenate(
                (marked(shifted.prologue.num_detectors), body_tile)
            )
        elif layout.kind is WindowKind.EPILOGUE:
            expected = np.concatenate(
                (body_tile, marked(shifted.epilogue.num_detectors))
            )
        else:
            expected = body_tile
        difference = item.inputs.det_values ^ other.inputs.det_values
        assert np.array_equal(difference, np.broadcast_to(expected, difference.shape))
    raw_target, flip_target = raw[-1].target, flip[-1].target
    assert raw_target is not None and flip_target is not None
    assert np.array_equal(
        np.asarray(raw_target.obs) ^ np.asarray(flip_target.obs),
        np.broadcast_to(
            shifted.obs_baseline_for(raw_sampler.num_body_units),
            np.asarray(raw_target.obs).shape,
        ),
    )
    # Twelve rounds give an odd number of body units, so the body share cancels the
    # prologue's and the observable baseline is zero; eleven rounds keep the prologue's.
    assert raw_sampler.num_body_units % 2 == 1
    assert not shifted.obs_baseline_for(raw_sampler.num_body_units).any()
    assert shifted.obs_baseline_for(raw_sampler.num_body_units - 1).all()


@pytest.mark.parametrize("chunk", [1, 3, 32])
def test_body_units_are_sampled_lazily_and_exactly_once(
    flat_structure: UnitStructure, monkeypatch: pytest.MonkeyPatch, chunk: int
) -> None:
    rounds, commit, buffer = 52, 2, 1
    sampler = StreamDEMSampler(
        stream_context(flat_structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=2,
        seed=3,
        chunk_units=chunk,
    )
    units = sampler.num_body_units
    assert units > commit + buffer
    recorded = record_samples(sampler, monkeypatch)
    n_mech = flat_structure.body.num_mech
    seen: list[int] = []
    for item, layout in zip(iter(sampler), sampler.layouts, strict=True):
        assert item is not None
        chunks = recorded[1:-1] if layout.kind is WindowKind.EPILOGUE else recorded[1:]
        seen.append(sum(int(errors.shape[1]) // n_mech for errors in chunks))
        stop = layout.body_start + layout.body_units
        assert seen[-1] == min(units, -(-stop // chunk) * chunk)
    assert seen[-1] == units


def test_compiled_samplers_are_built_once_per_chunk_length(
    flat_structure: UnitStructure, monkeypatch: pytest.MonkeyPatch
) -> None:
    sampler = StreamDEMSampler(
        stream_context(flat_structure, 52),
        commit_units=2,
        buffer_units=1,
        num_shots=2,
        seed=3,
        chunk_units=10,
    )
    used: list[stim.CompiledDemSampler] = []

    def hook(
        compiled: stim.CompiledDemSampler,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        used.append(compiled)
        det, obs, _ = compiled.sample(sampler.num_shots)
        return det, obs

    monkeypatch.setattr(sampler, "_sample", hook)
    list(iter(sampler))
    first = list(used)
    list(iter(sampler))
    assert sampler.num_body_units % 10 != 0
    assert len(first) == 2 + -(-sampler.num_body_units // 10)
    assert len({id(compiled) for compiled in first}) == 4
    assert [id(c) for c in used[len(first) :]] == [id(c) for c in first]


def test_refuses_chunk_units_below_one(structure: UnitStructure) -> None:
    with pytest.raises(ValueError, match="chunk_units"):
        StreamDEMSampler(
            stream_context(structure, 12),
            commit_units=2,
            buffer_units=1,
            num_shots=1,
            chunk_units=0,
        )


# At chunk_units <= imprint_span every held unit row is an XOR copy, so weakrefs on
# the unit chunk samples cannot see whether held units are released; chunk starts at 2.
@pytest.mark.parametrize("rounds", [24, 52])
@pytest.mark.parametrize(("commit", "buffer"), [(2, 1), (3, 2), (2, 0), (1, 0)])
@pytest.mark.parametrize("chunk", [2, 3, 8])
def test_live_unit_chunks_stay_within_one_window_span(
    flat_structure: UnitStructure,
    monkeypatch: pytest.MonkeyPatch,
    rounds: int,
    commit: int,
    buffer: int,
    chunk: int,
) -> None:
    """
    At most `max(2, ceil((commit + buffer - 1) / chunk) + 1)` unit chunk samples are
    alive at any sample; the prologue sample lives until the body units its imprint
    reaches are sampled.
    """
    assert flat_structure.imprint_span < 2
    sampler = StreamDEMSampler(
        stream_context(flat_structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=2,
        seed=3,
        chunk_units=chunk,
    )
    unit_chunk_refs: list[weakref.ref[npt.NDArray[np.bool_]]] = []
    prologue_refs: list[weakref.ref[npt.NDArray[np.bool_]]] = []
    peaks: list[int] = []

    def hook(
        compiled: stim.CompiledDemSampler,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        det, obs, _ = compiled.sample(sampler.num_shots)
        if compiled is sampler._prologue_sampler:
            prologue_refs.append(weakref.ref(det))
        elif compiled is not sampler._epilogue_sampler:
            gc.collect()
            unit_chunk_refs.append(weakref.ref(det))
            peaks.append(sum(reference() is not None for reference in unit_chunk_refs))
        return det, obs

    monkeypatch.setattr(sampler, "_sample", hook)
    bound = max(2, -(-(commit + buffer - 1) // chunk) + 1)
    reach = len(flat_structure.prologue.h_sub)
    for item, layout in zip(iter(sampler), sampler.layouts, strict=True):
        del item
        gc.collect()
        sampled = min(
            sampler.num_body_units,
            -(-(layout.body_start + layout.body_units) // chunk) * chunk,
        )
        if layout.kind is not WindowKind.PROLOGUE:
            assert (prologue_refs[0]() is not None) is (sampled < reach)
    assert len(peaks) == -(-sampler.num_body_units // chunk)
    assert max(peaks) <= bound
