"""
Build the Pauli layer of a partition (`_Layers`, a `UnitStructure` without its tiling)
from the prologue and epilogue widths.
"""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt

from qec_atom.codes.gf2 import gf2_csr
from qec_atom.unit_structure._parse.boundary import _check_reach
from qec_atom.unit_structure._parse.dem_view import _DemView
from qec_atom.unit_structure._parse.partition import UnitPartition, _SliceView
from qec_atom.unit_structure.types import _Layers, _PauliBlock

logger = logging.getLogger(__name__)


def _detectors_in(
    dem: _DemView, view: _SliceView, slices: range
) -> npt.NDArray[np.int64]:
    """
    Return the detector ids of the slices in `slices`, in `(round, detector id)`
    order.
    """
    mask = np.isin(view.slice_of_det[dem.order], list(slices))
    return dem.order[mask]


def _inverse_index(
    num_detectors: int, ids: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    """
    Map each detector id to its position in `ids`.

    Args:
        num_detectors: Number of detectors `n_det` of the circuit.
        ids: int64 `[n]`, distinct detector ids.

    Returns:
        int64 `[num_detectors]`: the position of each detector in `ids`, and -1 for
        a detector not in it.

    """
    index = np.full(num_detectors, -1, dtype=np.int64)
    index[ids] = np.arange(ids.size, dtype=np.int64)
    return index


def _build_unit_block(
    dem: _DemView,
    view: _SliceView,
    columns: npt.NDArray[np.int64],
    own_ids: npt.NDArray[np.int64],
    imprint_ids: tuple[npt.NDArray[np.int64], ...],
    base_round: int,
) -> _PauliBlock:
    """
    Build the Pauli layer of the mechanisms one block owns: its `UnitBlock` without
    the observable baseline share, which the tiling adds.

    Args:
        dem: The template circuit's DEM.
        view: The partition the block belongs to.
        columns: int64 `[n_mech]`, the DEM indices of the owned mechanisms.
        own_ids: int64 `[n_det_block]`, the block's own detector ids in
            `(round, detector id)` order; the rows of `h_diag`.
        imprint_ids: Per later unit the mechanisms may reach, its detector ids;
            entry `i` is the rows of `h_sub[i]`.
        base_round: First detector round of the block, the origin of the relative
            rounds in `det_coords`.

    Raises:
        ValueError: When a mechanism flips a detector outside the block and the
            units of `imprint_ids`.

    """
    num_detectors = dem.det_round.size
    own_local = _inverse_index(num_detectors, own_ids)
    imprint_local = tuple(_inverse_index(num_detectors, ids) for ids in imprint_ids)

    own_det: list[int] = []
    own_cols: list[int] = []
    imprint_det: list[list[int]] = [[] for _ in imprint_ids]
    imprint_cols: list[list[int]] = [[] for _ in imprint_ids]
    obs_rows: list[int] = []
    obs_cols: list[int] = []
    for column, mechanism in enumerate(columns):
        for detector in dem.det_ids[int(mechanism)]:
            if own_local[detector] >= 0:
                own_det.append(int(own_local[detector]))
                own_cols.append(column)
                continue
            placed = False
            for imprint, local in enumerate(imprint_local):
                if local[detector] >= 0:
                    imprint_det[imprint].append(int(local[detector]))
                    imprint_cols[imprint].append(column)
                    placed = True
                    break
            if not placed:
                raise ValueError(
                    f"detector {detector} of a mechanism owned by unit slice "
                    f"{int(view.owner[int(mechanism)])} falls outside the block "
                    "and its imprint units; the unit decomposition is not valid."
                )
        for observable in dem.obs_ids[int(mechanism)]:
            obs_rows.append(observable)
            obs_cols.append(column)

    shape = (own_ids.size, columns.size)
    coords = dem.det_coords[own_ids].copy()
    coords[:, 2] = dem.det_round[own_ids] - base_round
    return _PauliBlock(
        h_diag=gf2_csr(own_det, own_cols, shape),
        h_sub=tuple(
            gf2_csr(imprint_det[i], imprint_cols[i], (ids.size, columns.size))
            for i, ids in enumerate(imprint_ids)
        ),
        l_seg=gf2_csr(obs_rows, obs_cols, (dem.num_observables, columns.size)),
        p=dem.probs[columns],
        det_baseline=dem.det_baseline[own_ids],
        det_coords=coords,
        dem_columns=np.asarray(columns, dtype=np.int64),
    )


def assemble_unit_structure(
    partition: UnitPartition, prologue_units: int, epilogue_units: int
) -> _Layers:
    """
    Build the Pauli layer of a partition whose first `prologue_units` units form the
    prologue and whose last `epilogue_units` units form the epilogue: every
    `UnitStructure` field but the tiling.

    Args:
        partition: The template circuit's units, from `partition_units`.
        prologue_units: Units merged into the prologue.
        epilogue_units: Units merged into the epilogue, at least 1.

    Raises:
        ValueError: When the widths do not give a valid decomposition, or the blocks
            do not account for every mechanism of the DEM.
        TemplateTooShortError: When the units a body mechanism reaches do not hold
            body-unit detectors.

    """
    dem, view, unit_rounds = partition.dem, partition.view, partition.unit_rounds
    first_body = prologue_units
    last_body = view.num_slices - 1 - epilogue_units
    _check_reach(view, first_body, last_body)

    r_min = int(dem.det_round.min())
    n_det_rounds = int(np.unique(dem.det_round).size)
    prologue_rounds = int(view.first_round[first_body]) - r_min
    body_units = last_body - first_body + 1
    epilogue_rounds = n_det_rounds - prologue_rounds - body_units * unit_rounds

    prologue_slices = range(0, first_body)
    epilogue_slices = range(last_body + 1, view.num_slices)
    unit_ids = tuple(
        _detectors_in(dem, view, range(unit_slice, unit_slice + 1))
        for unit_slice in range(first_body, first_body + view.span + 1)
    )
    # Only the first body unit's mechanisms are kept; `boundary_units` matched the
    # forms of the others, and the count check below confirms it.
    columns_of = {
        "prologue": np.flatnonzero(view.owner < first_body).astype(np.int64),
        "body": np.flatnonzero(view.owner == first_body).astype(np.int64),
        "epilogue": np.flatnonzero(view.owner > last_body).astype(np.int64),
    }

    # A prologue mechanism's owner slice lies before the body and it reaches at most
    # `span` slices past it, so only body units `[0, span)`.
    prologue = _build_unit_block(
        dem,
        view,
        columns_of["prologue"],
        _detectors_in(dem, view, prologue_slices),
        unit_ids[: view.span],
        r_min,
    )
    body = _build_unit_block(
        dem,
        view,
        columns_of["body"],
        unit_ids[0],
        unit_ids[1:],
        int(view.first_round[first_body]),
    )
    epilogue = _build_unit_block(
        dem,
        view,
        columns_of["epilogue"],
        _detectors_in(dem, view, epilogue_slices),
        (),
        int(view.first_round[last_body + 1]),
    )

    total = prologue.num_mech + body_units * body.num_mech + epilogue.num_mech
    if total != dem.probs.size:
        raise ValueError(
            f"the decomposition accounts for {total} mechanisms but the DEM has "
            f"{dem.probs.size}; the body units are not identical."
        )
    baseline_periodic = all(
        np.array_equal(
            dem.det_baseline[
                _detectors_in(dem, view, range(unit_slice, unit_slice + 1))
            ],
            body.det_baseline,
        )
        for unit_slice in range(first_body, last_body + 1)
    )
    logger.info(
        "unit structure: unit_rounds=%d imprint_span=%d prologue_rounds=%d "
        "epilogue_rounds=%d body_units=%d",
        unit_rounds,
        view.span,
        prologue_rounds,
        epilogue_rounds,
        body_units,
    )
    return _Layers(
        prologue=prologue,
        body=body,
        epilogue=epilogue,
        unit_rounds=unit_rounds,
        imprint_span=view.span,
        prologue_rounds=prologue_rounds,
        epilogue_rounds=epilogue_rounds,
        num_observables=dem.num_observables,
        obs_baseline=dem.obs_baseline,
        body_baseline_periodic=baseline_periodic,
        num_dem_mechanisms=int(dem.probs.size),
    )
