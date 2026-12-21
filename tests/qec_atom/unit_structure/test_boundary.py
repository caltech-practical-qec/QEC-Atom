"""
Tests of `boundary_units`: the inward walk that sizes the prologue and the epilogue.
"""

from __future__ import annotations

import pytest

from qec_atom.unit_structure._parse.boundary import MIN_BODY_UNITS, boundary_units


def test_the_walk_stops_at_the_first_unit_matching_the_middle_one() -> None:
    forms = ["p0", "p1", "b", "b", "b", "b", "e0", "e1", "e2"]
    assert boundary_units(forms) == (2, 3)


def test_the_reference_is_the_middle_unit_rounded_down() -> None:
    forms = ["p", "b", "b", "e0", "e1", "e2"]
    assert boundary_units(forms) == (1, 3)


def test_a_body_without_boundary_units_has_zero_widths() -> None:
    assert boundary_units(["b"] * 4) == (0, 0)


def test_forms_compare_by_equality_not_identity() -> None:
    forms = [["p"], ["b"], ["b"], ["b"], ["e"]]
    assert boundary_units(forms) == (1, 1)


def test_an_interior_unit_that_differs_is_refused() -> None:
    forms = ["p", "b", "x", "b", "b", "b", "e"]
    with pytest.raises(ValueError, match="unit 2"):
        boundary_units(forms)


def test_a_body_shorter_than_the_minimum_is_refused() -> None:
    forms = ["p", *["b"] * (MIN_BODY_UNITS - 1), "e0", "e1"]
    with pytest.raises(ValueError, match="too shallow"):
        boundary_units(forms)


def test_an_empty_form_list_is_refused() -> None:
    with pytest.raises(ValueError, match="no units"):
        boundary_units([])
