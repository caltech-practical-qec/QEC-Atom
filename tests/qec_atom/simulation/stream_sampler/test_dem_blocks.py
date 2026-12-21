"""Tests for `dem_blocks`, the stim DEMs of the unit blocks of a `UnitStructure`."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
import stim
from scipy.sparse import csr_matrix

from qec_atom.simulation.stream_sampler.dem_blocks import (
    block_dem_lines,
    chunk_dem,
    epilogue_dem,
    prologue_dem,
)
from qec_atom.unit_structure import UnitBlock, UnitStructure
from qec_atom.unit_structure.types import COORD_DIM

from . import single_offset_dem_blocks as reference
from .dense_replay import synthetic_structure


def hand_block() -> UnitBlock:
    """Three mechanisms, two own detectors, one imprint map, two observables."""
    h_diag = csr_matrix(np.array([[1, 0, 1], [0, 1, 1]], dtype=np.uint8))
    h_sub = (csr_matrix(np.array([[0, 0, 1], [1, 0, 0]], dtype=np.uint8)),)
    l_seg = csr_matrix(np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8))
    return UnitBlock(
        h_diag=h_diag,
        h_sub=h_sub,
        l_seg=l_seg,
        p=np.array([0.125, 0.25, 1e-3]),
        det_baseline=np.zeros(2, dtype=bool),
        obs_baseline=np.zeros(2, dtype=bool),
        det_coords=np.zeros((2, COORD_DIM)),
    )


def test_lines_place_the_own_imprint_and_observable_rows() -> None:
    lines = block_dem_lines(hand_block(), ((10,), (20,)))
    assert lines == [
        "error(0.125) D10 D21 L1",
        "error(0.25) D11 L0",
        "error(0.001) D10 D11 D20 L1",
    ]


def test_lines_leave_out_the_maps_past_the_supplied_offsets() -> None:
    lines = block_dem_lines(hand_block(), ((4,),))
    assert lines == [
        "error(0.125) D4 L1",
        "error(0.25) D5 L0",
        "error(0.001) D4 D5 L1",
    ]


def test_lines_place_a_map_at_every_offset_of_its_list() -> None:
    lines = block_dem_lines(hand_block(), ((0,), (10, 20)))
    assert lines == [
        "error(0.125) D0 D11 D21 L1",
        "error(0.25) D1 L0",
        "error(0.001) D0 D1 D10 D20 L1",
    ]


def test_lines_cancel_a_map_placed_twice_at_one_offset() -> None:
    lines = block_dem_lines(hand_block(), ((0, 0), (10,)))
    assert lines == ["error(0.125) D11 L1", "error(0.25) L0", "error(0.001) D10 L1"]


def test_an_empty_offset_list_leaves_its_map_out() -> None:
    lines = block_dem_lines(hand_block(), ((), (7,)))
    assert lines == ["error(0.125) D8 L1", "error(0.25) L0", "error(0.001) D7 L1"]


def test_lines_without_observables_list_detectors_only() -> None:
    lines = block_dem_lines(hand_block(), ((0,), (10,)), observables=False)
    assert lines == ["error(0.125) D0 D11", "error(0.25) D1", "error(0.001) D0 D1 D10"]


def test_a_mechanism_that_flips_nothing_keeps_its_line() -> None:
    lines = block_dem_lines(hand_block(), (), observables=False)
    assert lines == ["error(0.125)", "error(0.25)", "error(0.001)"]


def test_lines_keep_the_odd_entries_of_a_map() -> None:
    block = hand_block()
    doubled = csr_matrix(
        (
            np.array([1, 1, 1], dtype=np.uint8),
            (np.array([0, 0, 1]), np.array([0, 0, 2])),
        ),
        shape=(2, 3),
    )
    lines = block_dem_lines(
        UnitBlock(
            h_diag=doubled,
            h_sub=(),
            l_seg=block.l_seg,
            p=block.p,
            det_baseline=block.det_baseline,
            obs_baseline=block.obs_baseline,
            det_coords=block.det_coords,
        ),
        ((0,),),
    )
    assert lines == ["error(0.125) L1", "error(0.25) L0", "error(0.001) D1 L1"]


def test_the_lines_keep_every_probability_exactly() -> None:
    block = hand_block()
    p = np.array([0.1, 1 / 3, 2.0**-40])
    exact = UnitBlock(
        h_diag=block.h_diag,
        h_sub=block.h_sub,
        l_seg=block.l_seg,
        p=p,
        det_baseline=block.det_baseline,
        obs_baseline=block.obs_baseline,
        det_coords=block.det_coords,
    )
    dem = stim.DetectorErrorModel("\n".join(block_dem_lines(exact, ((0,), (2,)))))
    parsed = [instruction.args_copy()[0] for instruction in dem]
    assert parsed == p.tolist()


def test_lines_refuse_more_offset_lists_than_block_maps() -> None:
    with pytest.raises(ValueError, match="row_offsets"):
        block_dem_lines(hand_block(), ((0,), (2,), (4,)))


def dem_matrices(
    dem: stim.DetectorErrorModel,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8], npt.NDArray[np.float64]]:
    """Return a DEM's dense check matrix `[n_det, n_err]`, observable matrix and p."""
    errors = [instruction for instruction in dem.flattened() if instruction.type == "error"]
    h = np.zeros((dem.num_detectors, len(errors)), dtype=np.uint8)
    obs = np.zeros((dem.num_observables, len(errors)), dtype=np.uint8)
    for column, instruction in enumerate(errors):
        for target in instruction.targets_copy():
            if target.is_relative_detector_id():
                h[target.val, column] ^= 1
            elif target.is_logical_observable_id():
                obs[target.val, column] ^= 1
    p = np.array([instruction.args_copy()[0] for instruction in errors])
    return h, obs, p


def place(
    rows: int, cols: int, blocks: list[tuple[int, int, csr_matrix]]
) -> npt.NDArray[np.uint8]:
    """Return a dense `[rows, cols]` matrix with each `(row, col, block)` placed."""
    out = np.zeros((rows, cols), dtype=np.uint8)
    for row, col, block in blocks:
        dense = block.toarray().astype(np.uint8) % 2
        out[row : row + dense.shape[0], col : col + dense.shape[1]] ^= dense
    return out


@pytest.fixture(params=["flat_structure", "tele_structure", "wide"], scope="module")
def any_structure(request: pytest.FixtureRequest) -> UnitStructure:
    if request.param == "wide":
        return synthetic_structure(span=2, seed=4)
    return request.getfixturevalue(request.param)


@pytest.mark.parametrize("units", [1, 3])
def test_the_chunk_dem_is_the_banded_body_map(
    any_structure: UnitStructure, units: int
) -> None:
    body, span = any_structure.body, any_structure.imprint_span
    n, m = body.num_detectors, body.num_mech
    dem = chunk_dem(any_structure, units)
    assert dem.num_detectors == (units + span) * n
    assert dem.num_observables == any_structure.num_observables
    h, obs, p = dem_matrices(dem)
    expected_h = place(
        (units + span) * n,
        units * m,
        [(u * n, u * m, body.h_diag) for u in range(units)]
        + [
            ((u + 1 + i) * n, u * m, matrix)
            for u in range(units)
            for i, matrix in enumerate(body.h_sub)
        ],
    )
    expected_obs = place(
        any_structure.num_observables,
        units * m,
        [(0, u * m, body.l_seg) for u in range(units)],
    )
    assert np.array_equal(h, expected_h)
    assert np.array_equal(obs, expected_obs)
    assert np.array_equal(p, np.tile(body.p, units))


def test_the_prologue_dem_holds_its_own_rows_then_its_imprint(
    any_structure: UnitStructure,
) -> None:
    prologue, n = any_structure.prologue, any_structure.body.num_detectors
    own = prologue.num_detectors
    dem = prologue_dem(any_structure)
    reach = len(prologue.h_sub)
    assert dem.num_detectors == own + reach * n
    assert dem.num_observables == any_structure.num_observables
    h, obs, p = dem_matrices(dem)
    expected = place(
        own + reach * n,
        prologue.num_mech,
        [(0, 0, prologue.h_diag)]
        + [(own + i * n, 0, matrix) for i, matrix in enumerate(prologue.h_sub)],
    )
    assert np.array_equal(h, expected)
    assert np.array_equal(obs, prologue.l_seg.toarray() % 2)
    assert np.array_equal(p, prologue.p)


def test_the_epilogue_dem_holds_its_own_rows(any_structure: UnitStructure) -> None:
    epilogue = any_structure.epilogue
    dem = epilogue_dem(any_structure)
    assert dem.num_detectors == epilogue.num_detectors
    assert dem.num_observables == any_structure.num_observables
    h, obs, p = dem_matrices(dem)
    assert np.array_equal(h, epilogue.h_diag.toarray() % 2)
    assert np.array_equal(obs, epilogue.l_seg.toarray() % 2)
    assert np.array_equal(p, epilogue.p)


def test_the_widths_hold_when_no_mechanism_reaches_the_last_rows(
    flat_structure: UnitStructure,
) -> None:
    body = flat_structure.body
    silent = UnitBlock(
        h_diag=csr_matrix(body.h_diag.shape, dtype=np.uint8),
        h_sub=tuple(csr_matrix(m.shape, dtype=np.uint8) for m in body.h_sub),
        l_seg=csr_matrix(body.l_seg.shape, dtype=np.uint8),
        p=body.p,
        det_baseline=body.det_baseline,
        obs_baseline=body.obs_baseline,
        det_coords=body.det_coords,
    )
    structure = UnitStructure(
        prologue=flat_structure.prologue,
        body=silent,
        epilogue=flat_structure.epilogue,
        unit_rounds=flat_structure.unit_rounds,
        imprint_span=flat_structure.imprint_span,
        prologue_rounds=flat_structure.prologue_rounds,
        epilogue_rounds=flat_structure.epilogue_rounds,
        num_observables=flat_structure.num_observables,
        body_baseline_periodic=True,
        tiling=flat_structure.tiling,
    )
    dem = chunk_dem(structure, 2)
    assert dem.num_detectors == (2 + structure.imprint_span) * body.num_detectors
    assert dem.num_observables == structure.num_observables
    assert dem.num_errors == 2 * body.num_mech


@pytest.mark.parametrize("units", [1, 3, 32])
def test_the_chunk_dem_text_is_the_single_offset_builders(
    any_structure: UnitStructure, units: int
) -> None:
    assert str(chunk_dem(any_structure, units)) == str(
        reference.chunk_dem(any_structure, units)
    )


def test_the_prologue_and_epilogue_dem_texts_are_the_single_offset_builders(
    any_structure: UnitStructure,
) -> None:
    assert str(prologue_dem(any_structure)) == str(reference.prologue_dem(any_structure))
    assert str(epilogue_dem(any_structure)) == str(reference.epilogue_dem(any_structure))
