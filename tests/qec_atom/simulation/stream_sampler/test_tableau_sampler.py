"""
Tests of `StreamTableauSampler`: layouts, refusals, bit-identity and marginals.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.data.data_classes import RecordConvention
from qec_atom.data.window_data import StreamedWindow, WindowInputData, WindowKind
from qec_atom.simulation.full_shot_sampler import TableauSampler
from qec_atom.simulation.stream_sampler import StreamTableauSampler
from qec_atom.circuit_maps import (
    build_m2d_matrix,
    build_obs_supp_matrix,
)

from qec_atom.experiment import WindowContext

from ...lossy_fixtures import (
    lossy_circuit,
    lossy_flipped_circuit,
    lossy_flipped_window,
    lossy_window,
    period_four_circuit,
    period_four_window,
)
from ...unit_structure.test_tiling import lead_unit_circuit, lead_unit_window
from .conftest import (
    detector_sampler_marginals,
    flipped_circuit,
    flipped_window,
    marginal_gap,
    noisy_circuit,
    noisy_window,
)

MARGINAL_SHOTS = 20_000
BlockRecord = tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]


def make_sampler(
    template: WindowContext,
    rounds: int,
    commit: int = 2,
    buffer: int = 1,
    batch: int = 6,
    seed: int | None = 5,
    **kwargs: object,
) -> StreamTableauSampler:
    """
    Build a sampler of the template's window context at `rounds` rounds with small
    test defaults; `batch` is its `num_shots`.
    """
    return StreamTableauSampler(
        template.with_rounds(rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=batch,
        seed=seed,
        **kwargs,  # type: ignore[arg-type]
    )


def meas_blocks(
    sampler: StreamTableauSampler, monkeypatch: pytest.MonkeyPatch
) -> list[BlockRecord]:
    """
    Record the measurement outcomes and lost flags of every block simulated.

    Returns:
        A list that fills, in stream order, as the sampler is iterated.

    """
    seen: list[BlockRecord] = []
    original = sampler._simulate

    def hook(segment: int, *state: object) -> tuple[object, ...]:
        out = original(segment, *state)  # type: ignore[arg-type]
        seen.append(out[:2])
        return out

    monkeypatch.setattr(sampler, "_simulate", hook)
    return seen


def row_order(circuit: stim.Circuit) -> npt.NDArray[np.int64]:
    """
    Detector indices of `circuit` in `(round, id)` order, the order of the stream.
    """
    coords = circuit.get_detector_coordinates()
    return np.array(
        sorted(range(circuit.num_detectors), key=lambda d: (int(coords[d][2]), d)),
        dtype=np.int64,
    )


def committed(
    items: Sequence[StreamedWindow], sampler: StreamTableauSampler, name: str
) -> npt.NDArray[np.bool_]:
    """
    Concatenate the committed columns of field `name` over a stream.

    A PROLOGUE commits the prologue's columns, a BODY window its first `commit_units`
    units and the EPILOGUE everything it holds, so the result covers the full circuit
    once, in stream order.
    """
    parts = []
    tiling = sampler.tiling
    for item, layout in zip(items, sampler.layouts, strict=True):
        array = np.asarray(getattr(item.inputs, name))
        if name == "meas_lost":
            unit = tiling.body.num_measurements
            pro = tiling.prologue.num_measurements
        else:
            unit = tiling.body.num_detectors
            pro = tiling.prologue.num_detectors
        if layout.kind is WindowKind.PROLOGUE:
            width = pro
        elif layout.kind is WindowKind.BODY:
            width = sampler.commit_units * unit
        else:
            width = array.shape[1]
        parts.append(array[:, :width])
    return np.concatenate(parts, axis=1)


@pytest.mark.parametrize(("rounds", "tele_period"), [(12, 2), (6, 1)])
def test_the_items_follow_the_layout(rounds: int, tele_period: int | None) -> None:
    circuit = lossy_circuit(rounds, tele_period)
    sampler = make_sampler(lossy_window(rounds, tele_period), rounds + 4, batch=4)
    items = list(sampler)
    tiling = sampler.tiling
    assert len(items) == len(sampler.layouts)
    for position, (item, layout) in enumerate(zip(items, sampler.layouts, strict=True)):
        inputs = item.inputs
        assert isinstance(inputs, WindowInputData)
        assert inputs.kind is layout.kind
        assert inputs.imprint is None
        assert inputs.det_values.shape == (4, layout.num_detectors)
        assert inputs.det_dirty is not None
        assert inputs.det_dirty.shape == (4, layout.num_detectors)
        records = layout.body_units * tiling.body.num_measurements
        if layout.kind is WindowKind.PROLOGUE:
            records += tiling.prologue.num_measurements
        if layout.kind is WindowKind.EPILOGUE:
            records += tiling.epilogue.num_measurements
        assert inputs.meas_lost is not None
        assert inputs.meas_lost.shape == (4, records)
        for array in (inputs.det_values, inputs.det_dirty, inputs.meas_lost):
            assert array.dtype == np.bool_
        assert inputs.convention is RecordConvention.RAW
        assert len(inputs.info) == 4
        assert (item.target is None) is (position < len(items) - 1)
    target = items[-1].target
    assert target is not None
    assert target.obs.shape == (4, circuit.num_observables)
    assert target.obs.dtype == np.bool_



@pytest.mark.parametrize(("rounds", "tele_period"), [(12, 2), (6, 1)])
def test_the_layouts_count_the_measurements_of_every_window(
    rounds: int, tele_period: int | None
) -> None:
    streamed = rounds + 4
    sampler = make_sampler(
        lossy_window(rounds, tele_period),
        streamed,
        batch=2,
    )
    tiling = sampler.tiling
    blocks = {
        WindowKind.PROLOGUE: tiling.prologue.num_measurements,
        WindowKind.BODY: 0,
        WindowKind.EPILOGUE: tiling.epilogue.num_measurements,
    }
    per_unit = tiling.body.num_measurements
    full = lossy_circuit(streamed, tele_period)
    assert (
        tiling.prologue.num_measurements
        + sampler.num_body_units * per_unit
        + tiling.epilogue.num_measurements
        == full.num_measurements
    )
    for item, layout in zip(sampler, sampler.layouts, strict=True):
        assert item.inputs.meas_lost is not None
        assert layout.num_measurements == item.inputs.meas_lost.shape[1]
        assert layout.num_measurements == (
            blocks[layout.kind] + layout.body_units * per_unit
        )

def test_the_properties_report_the_stream() -> None:
    sampler = make_sampler(
        lossy_window(12, 2),
        20,
        commit=3,
        buffer=2,
        batch=7,
        convention="flip",
        zero_meas_lost=False,
        loss_cancel_pauli=True,
    )
    assert sampler.commit_units == 3
    assert sampler.buffer_units == 2
    assert sampler.num_shots == 7
    assert sampler.num_body_units == 7
    assert sampler.imprint_span == 1
    assert sampler.convention is RecordConvention.FLIP
    assert sampler.zero_meas_lost is False
    assert sampler.loss_cancel_pauli is True


def test_the_stream_summary_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        make_sampler(lossy_window(12, 2), 16)
    assert "tableau window stream" in caplog.text


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"commit": 0}, "commit_units"),
        ({"buffer": -1}, "buffer_units"),
        ({"batch": 0}, "num_shots"),
    ],
)
def test_refuses_an_out_of_range_layout(kwargs: dict[str, int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_sampler(lossy_window(12, 2), 16, **kwargs)  # type: ignore[arg-type]


def test_refuses_an_inadmissible_round_count() -> None:
    with pytest.raises(ValueError, match="admissible"):
        make_sampler(lossy_window(12, 2), 15)


def test_refuses_a_round_count_below_the_tiling_minimum() -> None:
    # 6 rounds leave no body unit; the epilogue needs the last one.
    with pytest.raises(ValueError, match="TableauSampler"):
        make_sampler(lossy_window(12, 2), 6)


def test_refuses_an_unknown_convention() -> None:
    with pytest.raises(ValueError):
        make_sampler(lossy_window(12, 2), 16, convention="neither")


def stream_against_circuit(
    monkeypatch: pytest.MonkeyPatch,
    sampler: StreamTableauSampler,
    truth: stim.Circuit,
) -> npt.NDArray[np.bool_]:
    """
    Stream once and check every committed column and the EPILOGUE target against
    `truth`, the circuit at the streamed round count, applied to the measurement
    records the sampler simulated.

    Returns:
        bool `[n_shots, n_meas]`, True where the stream lost the measurement.

    """
    blocks = meas_blocks(sampler, monkeypatch)
    items = list(sampler)
    m2d = build_m2d_matrix(truth)[row_order(truth)]
    obs_supp = build_obs_supp_matrix(truth)

    records = np.concatenate([r for r, _ in blocks], axis=1)
    lost = np.concatenate([m for _, m in blocks], axis=1)
    assert records.shape == (sampler.num_shots, truth.num_measurements)
    assert lost.any()
    values = records.copy()
    if sampler.convention is RecordConvention.FLIP:
        values ^= np.asarray(truth.reference_sample(), dtype=np.uint8)
    if sampler.zero_meas_lost:
        values[lost.astype(bool)] = 0

    want_det = (np.asarray(m2d.dot(values.T.astype(np.int64))).T % 2).astype(bool)
    want_dirty = np.asarray(m2d.dot(lost.T.astype(np.int64))).T > 0
    want_obs = (np.asarray(obs_supp.dot(values.T.astype(np.int64))).T % 2).astype(bool)

    assert np.array_equal(committed(items, sampler, "det_values"), want_det)
    assert np.array_equal(committed(items, sampler, "det_dirty"), want_dirty)
    assert np.array_equal(committed(items, sampler, "meas_lost"), lost.astype(bool))
    target = items[-1].target
    assert target is not None
    assert np.array_equal(target.obs, want_obs)
    return lost.astype(bool)


@pytest.mark.parametrize(
    ("reference", "tele_period", "rounds_at", "commit", "buffer", "convention"),
    [
        (12, 2, 16, 2, 1, "raw"),
        (12, 2, 18, 2, 0, "flip"),
        (12, 2, 20, 3, 2, "raw"),
        (6, 1, 9, 2, 1, "flip"),
        (6, 1, 11, 2, 1, "raw"),
    ],
)
@pytest.mark.parametrize("zero_meas_lost", [True, False])
def test_the_stream_is_the_builder_circuit_of_its_records(
    monkeypatch: pytest.MonkeyPatch,
    reference: int,
    tele_period: int | None,
    rounds_at: int,
    commit: int,
    buffer: int,
    convention: str,
    zero_meas_lost: bool,
) -> None:
    sampler = make_sampler(
        lossy_window(reference, tele_period),
        rounds_at,
        commit=commit,
        buffer=buffer,
        batch=8,
        convention=convention,
        zero_meas_lost=zero_meas_lost,
    )
    stream_against_circuit(monkeypatch, sampler, lossy_circuit(rounds_at, tele_period))


@pytest.mark.parametrize(
    ("code_name", "basis", "rounds", "convention"),
    [
        ("steane", "X", 24, "raw"),
        ("steane", "X", 25, "flip"),
        ("steane", "X", 26, "raw"),
        ("steane", "X", 27, "flip"),
        ("steane", "Z", 24, "flip"),
        ("steane", "Z", 25, "raw"),
        ("steane", "Z", 26, "flip"),
        ("steane", "Z", 27, "raw"),
        pytest.param("gross", "X", 24, "raw", marks=pytest.mark.slow),
        pytest.param("gross", "Z", 24, "raw", marks=pytest.mark.slow),
    ],
)
def test_a_lossy_period_four_stream_is_the_builder_circuit_of_its_records(
    monkeypatch: pytest.MonkeyPatch,
    code_name: str,
    basis: str,
    rounds: int,
    convention: str,
) -> None:
    """
    The lossy one-bit memory at teleportation period 4 has a two-unit prologue.
    """
    sampler = make_sampler(
        period_four_window(code_name, basis, rounds),
        rounds,
        batch=8,
        convention=convention,
    )
    truth = period_four_circuit(code_name, basis, rounds)
    stream_against_circuit(monkeypatch, sampler, truth)


def test_a_leading_body_unit_is_read_through_its_own_m2d(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler = make_sampler(lead_unit_window(), 16, batch=8)
    tiling = sampler.tiling
    blocks = meas_blocks(sampler, monkeypatch)
    lost = stream_against_circuit(monkeypatch, sampler, lead_unit_circuit(16))
    # The measurement only the leading unit's m2d holds is 1 in some shot and lost in
    # some shot, so the steady m2d would give those shots another detector value and
    # another dirty flag.
    (column,) = (tiling.body_lead[0] != tiling.body.m2d).tocoo().col
    meas = tiling.prologue.num_measurements - tiling.lookback + int(column)
    prologue_records, _ = blocks[0]
    assert (prologue_records[:, meas].astype(bool) & ~lost[:, meas]).any()
    assert lost[:, meas].any()


@pytest.mark.parametrize(
    ("reference", "tele_period", "rounds_at"), [(12, 2, 18), (6, 1, 9)]
)
@pytest.mark.parametrize("convention", ["raw", "flip"])
@pytest.mark.parametrize("zero_meas_lost", [True, False])
def test_the_stream_of_a_nonzero_reference_record_is_the_circuit_of_its_records(
    monkeypatch: pytest.MonkeyPatch,
    reference: int,
    tele_period: int | None,
    rounds_at: int,
    convention: str,
    zero_meas_lost: bool,
) -> None:
    sampler = make_sampler(
        lossy_flipped_window(reference, tele_period),
        rounds_at,
        batch=8,
        convention=convention,
        zero_meas_lost=zero_meas_lost,
    )
    truth = lossy_flipped_circuit(rounds_at, tele_period)
    lost = stream_against_circuit(monkeypatch, sampler, truth)
    flipped = np.asarray(truth.reference_sample(), dtype=bool)
    assert (lost & flipped).any()


def test_overlapping_windows_report_identical_columns() -> None:
    sampler = make_sampler(lossy_window(12, 2), 20, commit=2, buffer=2)
    items = list(sampler)
    tiling = sampler.tiling
    n_det, n_meas = tiling.body.num_detectors, tiling.body.num_measurements
    overlaps = 0
    for left, right, a, b in zip(
        sampler.layouts[:-1], sampler.layouts[1:], items[:-1], items[1:], strict=True
    ):
        first = max(left.body_start, right.body_start)
        last = min(left.body_start + left.body_units, right.body_start + right.body_units)
        for unit in range(first, last):
            overlaps += 1
            for name, width, lead in (
                ("det_values", n_det, tiling.prologue.num_detectors),
                ("meas_lost", n_meas, tiling.prologue.num_measurements),
            ):
                cols = []
                for layout, item in ((left, a), (right, b)):
                    offset = lead if layout.kind is WindowKind.PROLOGUE else 0
                    start = offset + (unit - layout.body_start) * width
                    cols.append(np.asarray(getattr(item.inputs, name))[:, start : start + width])
                assert np.array_equal(cols[0], cols[1])
    assert overlaps > 0


def test_blocks_are_simulated_once_each_and_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampler = make_sampler(lossy_window(12, 2), 30, commit=2, buffer=1, batch=2)
    blocks = meas_blocks(sampler, monkeypatch)
    for _, layout in zip(sampler, sampler.layouts, strict=True):
        is_last = layout.kind is WindowKind.EPILOGUE
        assert len(blocks) == 1 + layout.body_start + layout.body_units + is_last
    assert len(blocks) == sampler.num_body_units + 2


def test_the_same_seed_reproduces_the_first_stream() -> None:
    left = list(make_sampler(lossy_window(12, 2), 16, seed=23))
    right = list(make_sampler(lossy_window(12, 2), 16, seed=23))
    for one, other in zip(left, right, strict=True):
        assert np.array_equal(one.inputs.det_values, other.inputs.det_values)
        assert np.array_equal(one.inputs.meas_lost, other.inputs.meas_lost)


def test_successive_streams_of_one_sampler_differ() -> None:
    sampler = make_sampler(lossy_window(12, 2), 16, batch=32, seed=23)
    first, second = list(sampler), list(sampler)
    assert not all(
        np.array_equal(a.inputs.meas_lost, b.inputs.meas_lost)
        for a, b in zip(first, second, strict=True)
    )


def test_a_lossless_circuit_streams_with_no_losses() -> None:
    items = list(make_sampler(noisy_window(8, None), 11))
    for item in items:
        assert item.inputs.meas_lost is not None
        assert not np.asarray(item.inputs.meas_lost).any()
        assert not np.asarray(item.inputs.det_dirty).any()


@pytest.mark.parametrize(
    ("reference", "tele_period", "rounds_at"),
    [(12, 2, 16), (6, 1, 8), pytest.param(24, 4, 28, marks=pytest.mark.slow)],
)
def test_marginals_match_the_tableau_sampler_at_that_round_count(
    reference: int, tele_period: int, rounds_at: int
) -> None:
    sampler = make_sampler(
        lossy_window(reference, tele_period),
        rounds_at,
        batch=MARGINAL_SHOTS,
        seed=77,
    )
    items = list(sampler)
    truth = lossy_circuit(rounds_at, tele_period)
    whole = TableauSampler(truth, seed=78).sample_batch(MARGINAL_SHOTS)
    order = row_order(truth)
    assert whole.det_dirty is not None
    assert whole.meas_lost is not None
    target = items[-1].target
    assert target is not None
    for got, want in (
        (committed(items, sampler, "det_values"), whole.det_values[:, order]),
        (committed(items, sampler, "det_dirty"), whole.det_dirty[:, order]),
        (committed(items, sampler, "meas_lost"), whole.meas_lost),
        (np.asarray(target.obs), whole.obs),
    ):
        assert np.all(marginal_gap(got, want) < 5)


@pytest.mark.parametrize("convention", ["raw", "flip"])
@pytest.mark.parametrize(
    ("make_window", "make_circuit", "rounds", "stream_rounds", "tele_period"),
    [
        (noisy_window, noisy_circuit, 8, 8, None),
        (noisy_window, noisy_circuit, 12, 12, 2),
        (flipped_window, flipped_circuit, 8, 8, None),
        (flipped_window, flipped_circuit, 8, 9, None),
        (flipped_window, flipped_circuit, 8, 10, None),
    ],
    ids=["standard", "tele2", "measured_flip", "measured_flip_R9", "measured_flip_R10"],
)
def test_marginals_match_stim_detector_sampler(
    make_window: Callable[[int, int | None], WindowContext],
    make_circuit: Callable[[int, int | None], stim.Circuit],
    rounds: int,
    stream_rounds: int,
    tele_period: int | None,
    convention: str,
) -> None:
    """
    A stream of `stream_rounds` rounds from a template of `rounds` rounds has the
    marginals of stim's detector sampler on the circuit built at `stream_rounds`.
    """
    truth = make_circuit(stream_rounds, tele_period)
    sampler = make_sampler(
        make_window(rounds, tele_period),
        stream_rounds,
        batch=MARGINAL_SHOTS,
        seed=81,
        convention=convention,
    )
    items = list(sampler)
    want_det, want_obs = detector_sampler_marginals(
        truth, MARGINAL_SHOTS, convention, seed=82
    )
    target = items[-1].target
    assert target is not None
    assert np.all(marginal_gap(committed(items, sampler, "det_values"), want_det) < 5)
    assert np.all(marginal_gap(np.asarray(target.obs), want_obs) < 5)
