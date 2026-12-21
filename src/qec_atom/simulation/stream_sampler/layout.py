"""
Window layout of a stream: the `WindowLayout` of every window of one experiment,
`window_blocks`, which groups a stream's blocks into those windows, and the split of
the epilogue's detectors by unit.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Iterator, Sequence
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from qec_atom.data.window_data import WindowKind
from qec_atom.unit_structure import CircuitTiling, UnitStructure

BlockT = TypeVar("BlockT")


@dataclasses.dataclass(frozen=True)
class WindowLayout:
    """
    One window of a stream: the body units it holds and the widths of its detector
    values and measurement loss flags.

    Attributes:
        kind: PROLOGUE, BODY or EPILOGUE.
        body_start: index of the first body unit the window holds; 0 on the
            PROLOGUE, and the number of body units on an EPILOGUE with no leftover
            units.
        body_units: number of body units the window holds.
        num_detectors: width of the window's `det_values`: `body_units * n_det_unit`
            plus the prologue's or the epilogue's own detectors.
        num_measurements: width of the window's `meas_lost`: `body_units *
            n_meas_unit` plus the prologue's or the epilogue's own measurements;
            None on a stream that yields no `meas_lost`.

    """

    kind: WindowKind
    body_start: int
    body_units: int
    num_detectors: int
    num_measurements: int | None = None


def epilogue_unit_rows(
    structure: UnitStructure,
) -> tuple[npt.NDArray[np.int64], ...]:
    """
    Split the epilogue's detectors by the unit their round falls in: unit `u` holds
    the detectors whose round, counted from the epilogue's first round, satisfies
    `round // unit_rounds == u`.

    Args:
        structure: parsed structure whose epilogue is split.

    Returns:
        One int64 array of epilogue-local detector indices per unit, in unit order;
        index 0 is the unit right after the last body unit. Empty when the epilogue
        has no detectors.

    """
    unit_of_row = structure.epilogue.det_coords[:, 2].astype(np.int64) // (
        structure.unit_rounds
    )
    return tuple(
        np.flatnonzero(unit_of_row == unit).astype(np.int64)
        for unit in range(int(unit_of_row.max(initial=-1)) + 1)
    )


def _count_measurements(
    tiling: CircuitTiling | None, kind: WindowKind, body_units: int
) -> int | None:
    """
    Return the measurements of a window of `kind` holding `body_units` body units:
    the body units' plus the prologue's on a PROLOGUE or the epilogue's on an
    EPILOGUE; None without a tiling.
    """
    if tiling is None:
        return None
    own = {
        WindowKind.PROLOGUE: tiling.prologue.num_measurements,
        WindowKind.BODY: 0,
        WindowKind.EPILOGUE: tiling.epilogue.num_measurements,
    }[kind]
    return own + body_units * tiling.body.num_measurements


def build_layouts(
    structure: UnitStructure,
    units: int,
    commit_units: int,
    buffer_units: int,
    tiling: CircuitTiling | None = None,
) -> tuple[WindowLayout, ...]:
    """
    Lay out the windows of one stream.

    A PROLOGUE holds the first `min(buffer_units, units)` body units, BODY windows
    of `commit_units + buffer_units` units start every `commit_units` units while
    they fit, and an EPILOGUE holds the leftover units, so every body unit is
    committed once. The window size is not validated here.

    Args:
        structure: parsed structure that sets the detector counts.
        units: number of body units of the experiment,
            `structure.body_units_for(rounds)`.
        commit_units: length of each window's commit region; must be at least 1,
            since the loop never ends otherwise.
        buffer_units: length of each window's buffer.
        tiling: tiling of the template circuit that sets the measurement counts;
            None leaves every `num_measurements` None.

    Returns:
        The windows in stream order, always at least a PROLOGUE and an EPILOGUE.

    """
    n_det = structure.body.num_detectors
    lead = min(buffer_units, units)
    layouts = [
        WindowLayout(
            kind=WindowKind.PROLOGUE,
            body_start=0,
            body_units=lead,
            num_detectors=structure.prologue.num_detectors + lead * n_det,
            num_measurements=_count_measurements(tiling, WindowKind.PROLOGUE, lead),
        )
    ]
    start = 0
    while start + commit_units + buffer_units <= units:
        layouts.append(
            WindowLayout(
                kind=WindowKind.BODY,
                body_start=start,
                body_units=commit_units + buffer_units,
                num_detectors=(commit_units + buffer_units) * n_det,
                num_measurements=_count_measurements(
                    tiling, WindowKind.BODY, commit_units + buffer_units
                ),
            )
        )
        start += commit_units
    leftover = units - start
    layouts.append(
        WindowLayout(
            kind=WindowKind.EPILOGUE,
            body_start=start,
            body_units=leftover,
            num_detectors=leftover * n_det + structure.epilogue.num_detectors,
            num_measurements=_count_measurements(tiling, WindowKind.EPILOGUE, leftover),
        )
    )
    return tuple(layouts)


def _take(blocks: Iterator[BlockT], count: int) -> tuple[BlockT, ...]:
    """
    Pull the next `count` blocks of a stream.

    Raises:
        ValueError: If the stream ends before `count` blocks.

    """
    taken = tuple(itertools.islice(blocks, count))
    if len(taken) < count:
        raise ValueError(
            f"the block stream ended {count - len(taken)} blocks before the "
            "window layout does; it must hold the prologue, every body unit and "
            "the epilogue."
        )
    return taken


def window_blocks(
    layouts: Sequence[WindowLayout], blocks: Iterator[BlockT]
) -> Iterator[tuple[BlockT, ...]]:
    """
    Group the blocks of one stream into its windows.

    Each block is pulled once, when the first window that holds it comes up, so a
    lazy `blocks` samples nothing ahead of the window. A body unit shared by
    consecutive windows is the same object in each, and it is released before the
    first window that no longer holds it pulls new blocks.

    Args:
        layouts: The windows in stream order, as `build_layouts` returns them:
            `body_start` never decreases and each window starts at or before the
            first body unit not yet pulled.
        blocks: The prologue, every body unit in order, then the epilogue.

    Yields:
        Per window, its blocks in stream order: the prologue on the PROLOGUE, the
        window's `body_units` body units, the epilogue on the EPILOGUE.

    Raises:
        ValueError: If `blocks` ends before the last window is filled.

    """
    held: tuple[BlockT, ...] = ()
    first_held = 0
    for layout in layouts:
        held = held[layout.body_start - first_held :]
        first_held = layout.body_start
        head = _take(blocks, int(layout.kind is WindowKind.PROLOGUE))
        held = held + _take(blocks, layout.body_units - len(held))
        yield head + held + _take(blocks, int(layout.kind is WindowKind.EPILOGUE))
