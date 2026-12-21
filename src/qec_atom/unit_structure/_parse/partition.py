"""
Split a template circuit's DEM into its declared units: assign every mechanism to its
owner unit and compute each unit's row signature and form.
"""

from __future__ import annotations

import collections
import dataclasses

import numpy as np
import numpy.typing as npt
import stim

from qec_atom.unit_structure._parse.dem_view import _DemView, _extract_dem

#: Decimal digits a mechanism probability is rounded to in a unit's form.
PROBABILITY_DIGITS = 12

#: Key of one mechanism in a unit's form: the `(relative round, x, y, type)` of each
#: detector it flips, the observables it flips, and its rounded probability.
_MechanismKey = tuple[
    tuple[tuple[int, float, float, float], ...], tuple[int, ...], float
]


@dataclasses.dataclass(frozen=True)
class _SliceView:
    """
    A `_DemView` partitioned into unit slices for one candidate `unit_rounds`, with
    the row signature and the form of each slice.

    Attributes:
        slice_of_det: int64 `[n_det]`, the unit slice of each detector.
        num_slices: Number of unit slices.
        first_round: int64 `[num_slices]`, the first detector round of each slice.
        row_signature: Per slice, the `(relative round, x, y, type)` of its
            detectors in `(round, detector id)` order.
        forms: Per slice, its form: the multiset of `_MechanismKey` of the
            mechanisms it owns.
        owner: int64 `[n_mech]`, the owner slice of each mechanism.
        span: Largest distance in slices from a mechanism's owner slice to the slice
            of its latest detector.

    """

    slice_of_det: npt.NDArray[np.int64]
    num_slices: int
    first_round: npt.NDArray[np.int64]
    row_signature: tuple[tuple[tuple[int, float, float, float], ...], ...]
    forms: tuple[collections.Counter[_MechanismKey], ...]
    owner: npt.NDArray[np.int64]
    span: int


def _row_key(
    dem: _DemView, detector: int, base_round: int
) -> tuple[int, float, float, float]:
    """
    Return the `(relative round, x, y, type)` key of one detector, its round taken
    relative to `base_round`.
    """
    coords = dem.det_coords[detector]
    return (
        int(dem.det_round[detector]) - base_round,
        float(coords[0]),
        float(coords[1]),
        float(coords[3]),
    )


def _partition(dem: _DemView, unit_rounds: int, unit_offset: int) -> _SliceView:
    """
    Partition the detectors into unit slices, detector round `r` in slice
    `(r - unit_offset) // unit_rounds` counted from the earliest one, and compute each
    slice's row signature and form.
    """
    unit_of_det = (dem.det_round - unit_offset) // unit_rounds
    first_unit = int(unit_of_det.min())
    slice_of_det = unit_of_det - first_unit
    num_slices = int(slice_of_det.max()) + 1
    first_round = (
        unit_offset + (first_unit + np.arange(num_slices, dtype=np.int64)) * unit_rounds
    )

    signature: list[list[tuple[int, float, float, float]]] = [
        [] for _ in range(num_slices)
    ]
    for detector in dem.order:
        unit_slice = int(slice_of_det[detector])
        signature[unit_slice].append(
            _row_key(dem, int(detector), int(first_round[unit_slice]))
        )

    forms: list[collections.Counter[_MechanismKey]] = [
        collections.Counter() for _ in range(num_slices)
    ]
    owner = np.zeros(len(dem.det_ids), dtype=np.int64)
    span = 0
    for column, dets in enumerate(dem.det_ids):
        slices = slice_of_det[list(dets)]
        first = int(slices.min())
        span = max(span, int(slices.max()) - first)
        owner[column] = first
        key: _MechanismKey = (
            tuple(sorted(_row_key(dem, d, int(first_round[first])) for d in dets)),
            dem.obs_ids[column],
            round(float(dem.probs[column]), PROBABILITY_DIGITS),
        )
        forms[first][key] += 1
    return _SliceView(
        slice_of_det=slice_of_det,
        num_slices=num_slices,
        first_round=first_round,
        row_signature=tuple(tuple(rows) for rows in signature),
        forms=tuple(forms),
        owner=owner,
        span=span,
    )


@dataclasses.dataclass(frozen=True)
class UnitPartition:
    """
    A template circuit's DEM split into its declared units, before the prologue and
    the epilogue are sized.

    Attributes:
        unit_rounds: Detector rounds per unit.
        unit_offset: Detector round `r` lies in unit `(r - unit_offset) //
            unit_rounds`.

    """

    dem: _DemView
    view: _SliceView
    unit_rounds: int
    unit_offset: int

    @property
    def unit_forms(self) -> tuple[object, ...]:
        """
        The Pauli-layer form of each unit: its detectors' `(relative round, x, y,
        type)` and the multiset of `_MechanismKey` of the mechanisms it owns.
        """
        return tuple(zip(self.view.row_signature, self.view.forms, strict=True))


def partition_units(
    circuit: stim.Circuit, *, unit_rounds: int, unit_offset: int
) -> UnitPartition:
    """
    Split a noisy lossless template circuit's DEM into its declared units and assign
    every mechanism to its owner unit.

    Args:
        circuit: Template memory circuit with no `I_ERROR` / `II_ERROR` and an
            integer round as the third coordinate of every detector.
        unit_rounds: Detector rounds per unit.
        unit_offset: Detector round `r` lies in unit `(r - unit_offset) //
            unit_rounds`; `qec_atom.experiment.memory_unit_spec` gives both for the
            memory circuits.

    Raises:
        TypeError: When `circuit` is not a `stim.Circuit`.
        ValueError: When `unit_rounds < 1`, the circuit is lossy, a detector has no
            integer round coordinate, or a mechanism flips no detector.

    """
    if unit_rounds < 1:
        raise ValueError(f"unit_rounds must be at least 1, got {unit_rounds}.")
    dem = _extract_dem(circuit)
    return UnitPartition(
        dem=dem,
        view=_partition(dem, unit_rounds, unit_offset),
        unit_rounds=unit_rounds,
        unit_offset=unit_offset,
    )
