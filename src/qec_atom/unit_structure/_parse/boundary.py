"""
Size the prologue and the epilogue of a unit decomposition: `boundary_units` finds
the units that match the middle unit's form, and `unit_boundaries` grows the epilogue
until the body's imprints reach body-shaped units.
"""

from __future__ import annotations

from collections.abc import Sequence

from qec_atom.unit_structure._parse.partition import UnitPartition, _SliceView
from qec_atom.unit_structure.types import TemplateTooShortError

#: Fewest body units a template circuit must hold.
MIN_BODY_UNITS = 2


def boundary_units(forms: Sequence[object]) -> tuple[int, int]:
    """
    Return how many units at the head and at the tail of a template circuit do not
    repeat.

    The body form is the form of the middle unit, index `(n - 1) // 2`, rounded
    down because a memory's epilogue is wider than its prologue. The units before
    the first and after the last unit equal to it are the prologue and the epilogue;
    every unit between must equal it too.

    Args:
        forms: One form per unit in circuit order, compared with `==`.

    Returns:
        `(prologue_units, epilogue_units)`.

    Raises:
        ValueError: When `forms` is empty, or a unit between the first and the last
            body unit differs from the body form.
        TemplateTooShortError: When fewer than `MIN_BODY_UNITS` units match the
            body form.

    """
    if not forms:
        raise ValueError("the template circuit has no units to decompose.")
    reference = forms[(len(forms) - 1) // 2]
    matches = [index for index, form in enumerate(forms) if form == reference]
    first, last = matches[0], matches[-1]
    for index in range(first, last + 1):
        if forms[index] != reference:
            raise ValueError(
                f"unit {index} lies between body units {first} and {last} but its "
                "detectors, owned mechanisms or loss form are not identical to the "
                "middle unit's; the unit length or offset does not match the "
                "circuit's period."
            )
    if last - first + 1 < MIN_BODY_UNITS:
        raise TemplateTooShortError(
            f"the circuit is too shallow to hold {MIN_BODY_UNITS} body units: only "
            f"{last - first + 1} of its {len(forms)} units match the middle unit; "
            "build the template circuit with more rounds."
        )
    return first, len(forms) - 1 - last


def _check_reach(view: _SliceView, first_body: int, last_body: int) -> None:
    """
    Check that the body's `h_sub` rows are body-unit rows: the circuit has an
    epilogue, some mechanism reaches past its owner unit, and the `span` units after
    the first body unit exist and share its detectors.

    Raises:
        ValueError: When the circuit has no epilogue or no mechanism reaches past
            its owner unit.
        TemplateTooShortError: When the units a body mechanism reaches are not all
            body-shaped.

    """
    if last_body == view.num_slices - 1:
        raise ValueError(
            "the last unit of the circuit repeats the body, so the circuit has no "
            "epilogue; the readout round must end the circuit in a unit of its own "
            "or with the last check rounds."
        )
    if view.span < 1:
        raise ValueError(
            "no mechanism reaches past its owner unit, so consecutive units are "
            "independent; the declared unit_rounds is longer than the circuit's "
            "period allows a window to use."
        )
    reach = range(first_body + 1, first_body + view.span + 1)
    if reach.stop > view.num_slices or any(
        view.row_signature[unit] != view.row_signature[first_body] for unit in reach
    ):
        raise TemplateTooShortError(
            f"a body mechanism reaches {view.span} units past its owner unit, but "
            "those units do not all hold a body unit's detectors; build the "
            "template circuit with more rounds."
        )


def unit_boundaries(
    partition: UnitPartition, loss_forms: Sequence[object] = ()
) -> tuple[int, int]:
    """
    Return `(prologue_units, epilogue_units)`: the widths `boundary_units` gives,
    with the epilogue grown until the `span` units after the last body unit hold a
    body unit's detectors.

    The growth is needed because the last body unit can match the middle unit while
    the unit after it holds the final readout, whose detectors are the basis-type
    checks only. With `loss_forms`, a unit matches the middle unit only if its loss
    form does too.

    Args:
        partition: The template circuit's units, from `partition_units`.
        loss_forms: The loss form of each unit of a lossy template circuit, from
            `loss_form.loss_forms`; empty to size on the Pauli layer alone.

    Raises:
        ValueError: As `boundary_units`.
        TemplateTooShortError: As `boundary_units`, or when growing the epilogue
            would leave fewer than `MIN_BODY_UNITS` body units.

    """
    forms: Sequence[object] = partition.unit_forms
    if loss_forms:
        forms = tuple(zip(forms, loss_forms, strict=True))
    prologue_units, epilogue_units = boundary_units(forms)
    view = partition.view
    body_rows = view.row_signature[prologue_units]
    while True:
        first_epilogue = view.num_slices - epilogue_units
        reached = view.row_signature[first_epilogue : first_epilogue + view.span]
        body_shaped = len(reached) == view.span and all(
            rows == body_rows for rows in reached
        )
        body_units = first_epilogue - prologue_units
        if body_shaped:
            return prologue_units, epilogue_units
        if body_units <= MIN_BODY_UNITS:
            raise TemplateTooShortError(
                f"the epilogue is too short for the body's imprints: the {view.span} "
                "unit(s) after the last body unit do not all hold a body unit's "
                f"detectors, and a longer epilogue would leave fewer than "
                f"{MIN_BODY_UNITS} body units; build the template circuit with "
                "unit_rounds more rounds."
            )
        epilogue_units += 1
