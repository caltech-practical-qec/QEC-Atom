"""
Tests of `window_blocks`: which blocks of a stream each window holds, that they are
pulled lazily, and that a body unit is released once no later window holds it.
"""

from __future__ import annotations

import gc
import weakref
from collections.abc import Iterator

import pytest

from qec_atom.data.window_data import WindowKind
from qec_atom.simulation.stream_sampler.layout import (
    WindowLayout,
    build_layouts,
    window_blocks,
)
from qec_atom.unit_structure import UnitStructure

#: (body units, commit_units, buffer_units); 0 and 1 body units leave no BODY window.
LAYOUT_CASES = [(0, 1, 1), (1, 2, 1), (5, 2, 1), (9, 3, 2), (7, 2, 0), (6, 1, 0)]


class _Block:
    """A block that can be weakly referenced and names its place in the stream."""

    def __init__(self, name: str) -> None:
        self.name = name


def block_names(units: int) -> list[str]:
    return ["prologue", *(f"unit{unit}" for unit in range(units)), "epilogue"]


def expected_names(layout: WindowLayout) -> list[str]:
    stop = layout.body_start + layout.body_units
    names = [f"unit{unit}" for unit in range(layout.body_start, stop)]
    if layout.kind is WindowKind.PROLOGUE:
        return ["prologue", *names]
    if layout.kind is WindowKind.EPILOGUE:
        return [*names, "epilogue"]
    return names


@pytest.mark.parametrize(("units", "commit", "buffer"), LAYOUT_CASES)
def test_every_window_holds_its_blocks_in_stream_order(
    flat_structure: UnitStructure, units: int, commit: int, buffer: int
) -> None:
    # Arrange
    layouts = build_layouts(flat_structure, units, commit, buffer)
    # Act
    windows = list(window_blocks(layouts, iter(block_names(units))))
    # Assert
    assert [list(window) for window in windows] == [
        expected_names(layout) for layout in layouts
    ]


@pytest.mark.parametrize(("units", "commit", "buffer"), LAYOUT_CASES)
def test_blocks_are_pulled_only_when_a_window_holds_them(
    flat_structure: UnitStructure, units: int, commit: int, buffer: int
) -> None:
    # Arrange
    layouts = build_layouts(flat_structure, units, commit, buffer)
    pulled: list[str] = []

    def source() -> Iterator[str]:
        for name in block_names(units):
            pulled.append(name)
            yield name

    # Act and assert
    for layout, _ in zip(layouts, window_blocks(layouts, source()), strict=True):
        is_last = layout.kind is WindowKind.EPILOGUE
        assert len(pulled) == 1 + layout.body_start + layout.body_units + is_last
    assert pulled == block_names(units)


@pytest.mark.parametrize(("units", "commit", "buffer"), LAYOUT_CASES)
def test_a_body_unit_is_released_before_the_next_window_pulls(
    flat_structure: UnitStructure, units: int, commit: int, buffer: int
) -> None:
    """
    When a block is pulled, the only earlier blocks still alive are the body units
    the window being filled holds, provided the caller kept no earlier window.
    """
    # Arrange
    layouts = build_layouts(flat_structure, units, commit, buffer)
    references: list[weakref.ref[_Block]] = []
    alive_at_pull: list[int] = []

    def source() -> Iterator[_Block]:
        for name in block_names(units):
            gc.collect()
            alive_at_pull.append(sum(ref() is not None for ref in references))
            block = _Block(name)
            references.append(weakref.ref(block))
            yield block
            del block

    # Act
    windows = window_blocks(layouts, source())
    for window in windows:
        del window
    # Assert
    assert max(alive_at_pull) <= max(1, commit + buffer - 1)


def test_refuses_a_block_stream_that_ends_early(flat_structure: UnitStructure) -> None:
    layouts = build_layouts(flat_structure, 5, 2, 1)
    with pytest.raises(ValueError, match="ended"):
        list(window_blocks(layouts, iter(block_names(3)[:-1])))
