"""
Tests of the loss form: the footprint of a loss site on hand-written circuits, and the
prologue width `parse_unit_structure` gives a lossy template.
"""

from __future__ import annotations

import functools

import pytest
import stim

from qec_atom.codes import steane
from qec_atom.experiment import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from qec_atom.loss_sites import enumerate_loss_sites
from qec_atom.unit_structure import UnitStructure, parse_unit_structure
from qec_atom.unit_structure._parse.loss_form import (
    LossForms,
    has_unreloaded_wire,
    loss_footprints,
    loss_forms,
)
from qec_atom.unit_structure._parse.partition import partition_units
from qec_atom.circuit_maps import strip_loss_instructions

from ..lossy_fixtures import LOSSY_NOISE
from ..memory_params import memory_params, period_unit_spec

PAULI_NOISE = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)


def footprints(text: str) -> list[set[int]]:
    """The footprint of the first atom of every loss site of a circuit."""
    circuit = stim.Circuit(text)
    found = loss_footprints(circuit, enumerate_loss_sites(circuit))
    return [set(footprint) for footprint in found.first]


def test_a_loss_before_a_gate_reaches_the_partner_measurement() -> None:
    # The detector measures Z of atom 1 after CX 0 1, so before the gate its
    # detecting region holds both atoms and after it atom 1 only.
    result = footprints(
        """
        R 0 1
        I_ERROR(0.1) 0
        CX 0 1
        I_ERROR(0.1) 0
        I_ERROR(0.1) 1
        M 1
        DETECTOR(0, 0, 0, 1) rec[-1]
        """
    )
    assert result == [{0}, set(), {0}]


def test_a_loss_in_the_same_tick_layer_is_placed_by_its_position() -> None:
    # No TICK separates the two sites from the gate; only the one before it counts.
    result = footprints(
        """
        R 0 1
        TICK
        I_ERROR(0.1) 0
        CX 0 1
        I_ERROR(0.1) 0
        TICK
        M 1
        DETECTOR(0, 0, 0, 1) rec[-1]
        """
    )
    assert result == [{0}, set()]


def test_a_reload_ends_the_footprint() -> None:
    # Atom 0 is reloaded before the gate, so the first loss changes nothing.
    result = footprints(
        """
        R 0 1
        I_ERROR(0.1) 0
        R 0
        I_ERROR(0.1) 0
        CX 0 1
        M 1
        DETECTOR(0, 0, 0, 1) rec[-1]
        """
    )
    assert result == [set(), {0}]


def test_a_lost_measurement_is_in_the_footprint() -> None:
    result = footprints(
        """
        R 0 1
        I_ERROR(0.1) 0 1
        M 0 1
        DETECTOR(0, 0, 0, 1) rec[-2]
        DETECTOR(1, 0, 0, 1) rec[-1]
        """
    )
    assert result == [{0}, {1}]


def test_a_pair_site_has_one_footprint_per_atom() -> None:
    circuit = stim.Circuit(
        """
        R 0 1
        II_ERROR(0.1) 0 1
        I_ERROR(0.1) 0
        M 0 1
        DETECTOR(0, 0, 0, 1) rec[-2]
        DETECTOR(1, 0, 0, 1) rec[-1]
        """
    )
    found = loss_footprints(circuit, enumerate_loss_sites(circuit))
    assert found.first == (frozenset({0}), frozenset({0}))
    assert found.second == (frozenset({1}), frozenset())


def test_a_loss_follows_its_atom_through_a_swap() -> None:
    # The atom lost at qubit 0 sits at qubit 1 after the SWAP, where it is measured.
    result = footprints(
        """
        R 0 1
        I_ERROR(0.1) 0
        SWAP 0 1
        M 0 1
        DETECTOR(0, 0, 0, 1) rec[-2]
        DETECTOR(1, 0, 0, 1) rec[-1]
        """
    )
    assert result == [{1}]


def round_text(round_index: int, extra_site: bool) -> str:
    """
    One round on one atom: a loss site, a measurement with its detector, then
    optionally a second loss site between the measurement and the reload.
    """
    extra = "I_ERROR(0.2) 0\n" if extra_site else ""
    return (
        "X_ERROR(0.01) 0\nI_ERROR(0.1) 0\nM 0\n"
        f"DETECTOR(0, 0, {round_index}, 1) rec[-1]\n{extra}R 0\n"
    )


def test_a_wire_with_another_loss_site_gives_another_loss_form() -> None:
    """
    The second site of round 1 lies after the measurement, so its footprint is
    empty and it changes no detector. It still shares the wire of the first site,
    whose lost measurement then has two possible causes.
    """
    # Arrange
    circuit = stim.Circuit(
        "R 0\n" + "".join(round_text(index, index == 1) for index in range(4))
    )
    sites = enumerate_loss_sites(circuit)
    partition = partition_units(
        strip_loss_instructions(circuit), unit_rounds=1, unit_offset=0
    )
    # Act
    found = loss_footprints(circuit, sites)
    forms = loss_forms(sites, found, partition)
    # Assert
    assert [set(f) for f in found.first] == [{0}, {1}, set(), {2}, {3}]
    assert forms[0] == forms[2] == forms[3]
    assert forms[1] != forms[0]
    assert sum(forms[1].values()) == 1


def test_a_site_of_probability_zero_is_left_out_of_the_form() -> None:
    # Arrange
    rounds = "".join(round_text(index, False) for index in range(3))
    plain = stim.Circuit("R 0\n" + rounds)
    padded = stim.Circuit("R 0\nI_ERROR(0) 0\n" + rounds)
    partition = partition_units(
        strip_loss_instructions(plain), unit_rounds=1, unit_offset=0
    )
    # Act
    forms = [
        loss_forms(sites, loss_footprints(circuit, sites), partition)
        for circuit in (plain, padded)
        for sites in [enumerate_loss_sites(circuit)]
    ]
    # Assert
    assert forms[0] == forms[1]


def unit_loss_forms(text: str) -> LossForms:
    """The loss form of every one-round unit of a hand-written circuit."""
    circuit = stim.Circuit(text)
    sites = enumerate_loss_sites(circuit)
    partition = partition_units(
        strip_loss_instructions(circuit), unit_rounds=1, unit_offset=0
    )
    return loss_forms(sites, loss_footprints(circuit, sites), partition)


def two_atom_round(round_index: int, loss: str) -> str:
    """
    One round on atoms 0 and 1: the loss sites `loss`, a measurement of each atom
    with its detector, then a reload.
    """
    return (
        f"X_ERROR(0.01) 0 1\n{loss}\nM 0 1\n"
        f"DETECTOR(0, 0, {round_index}, 1) rec[-2]\n"
        f"DETECTOR(1, 0, {round_index}, 1) rec[-1]\nR 0 1\n"
    )


def test_a_site_of_another_probability_gives_another_loss_form() -> None:
    # Arrange
    rounds = "".join(
        f"X_ERROR(0.01) 0\nI_ERROR({0.2 if index == 1 else 0.1}) 0\nM 0\n"
        f"DETECTOR(0, 0, {index}, 1) rec[-1]\nR 0\n"
        for index in range(4)
    )
    # Act
    forms = unit_loss_forms("R 0\n" + rounds)
    # Assert
    assert forms[0] == forms[2] == forms[3]
    assert forms[1] != forms[0]


def test_a_pair_site_gives_another_loss_form_than_two_single_sites() -> None:
    # Arrange
    singles = "I_ERROR(0.1) 0\nI_ERROR(0.1) 1"
    rounds = "".join(
        two_atom_round(index, "II_ERROR(0.1) 0 1" if index == 1 else singles)
        for index in range(4)
    )
    # Act
    forms = unit_loss_forms("R 0 1\n" + rounds)
    # Assert
    assert forms[0] == forms[2] == forms[3]
    assert forms[1] != forms[0]


def test_a_pair_site_is_in_the_wire_of_each_of_its_atoms() -> None:
    # Arrange
    rounds = "".join(
        two_atom_round(index, "II_ERROR(0.1) 0 1" if index == 1 else "")
        for index in range(3)
    )
    # Act
    forms = unit_loss_forms("R 0 1\n" + rounds)
    # Assert
    assert sum(forms[1].values()) == 2
    assert sum(forms[0].values()) == sum(forms[2].values()) == 0


@functools.lru_cache(maxsize=None)
def template(
    rounds: int, tele_period: int | None, gadget: str, lossy: bool
) -> stim.Circuit:
    params = memory_params("Z", rounds, tele_period, tele_gadget=gadget)
    noise = LOSSY_NOISE if lossy else PAULI_NOISE
    return inject_noise_atomic(build_memory_circuit(steane(), params), noise)


def parse(
    rounds: int, tele_period: int | None, gadget: str = "onebit", lossy: bool = True
) -> UnitStructure:
    unit_rounds, unit_offset = period_unit_spec(tele_period)
    return parse_unit_structure(
        template(rounds, tele_period, gadget, lossy),
        unit_rounds=unit_rounds,
        unit_offset=unit_offset,
    )


@pytest.mark.parametrize(("tele_period", "rounds"), [(2, 12), (4, 24)])
def test_a_lossy_onebit_memory_gains_one_prologue_unit(
    tele_period: int, rounds: int
) -> None:
    """
    A loss on the code prepared at the start cancels the gadget CX into the fresh
    code, so its wire reaches the next unit, which joins the lossy prologue.
    """
    lossless = parse(rounds, tele_period, lossy=False)
    lossy = parse(rounds, tele_period)
    assert lossless.prologue_rounds == tele_period
    assert lossy.prologue_rounds == 2 * tele_period
    assert lossy.epilogue_rounds == lossless.epilogue_rounds
    assert lossy.body_units_for(rounds) == lossless.body_units_for(rounds) - 1


@pytest.mark.parametrize(
    ("gadget", "tele_period", "rounds"),
    [("knill", 1, 8), ("knill", 2, 12), ("knill", 4, 24), ("onebit", 1, 8)],
)
def test_the_widths_stay_when_no_boundary_loss_reaches_the_body(
    gadget: str, tele_period: int, rounds: int
) -> None:
    """
    A Knill round measures the incoming code and half the Bell pair, so a loss on
    the code prepared at the start changes no detector past its teleportation. At
    `tele_period` 1 the one-bit prologue already spans the unit such a loss reaches.
    """
    lossless = parse(rounds, tele_period, gadget, lossy=False)
    lossy = parse(rounds, tele_period, gadget)
    assert lossy.prologue_rounds == lossless.prologue_rounds
    assert lossy.epilogue_rounds == lossless.epilogue_rounds


def test_every_body_unit_of_a_parsed_lossy_template_has_one_loss_form() -> None:
    circuit = template(12, 2, "onebit", True)
    structure = parse(12, 2)
    sites = enumerate_loss_sites(circuit)
    partition = partition_units(
        strip_loss_instructions(circuit), unit_rounds=2, unit_offset=1
    )
    forms = loss_forms(sites, loss_footprints(circuit, sites), partition)
    first = structure.prologue_rounds // 2
    body = forms[first : first + structure.body_units_for(12)]
    assert len(body) == 3
    assert all(form == body[0] for form in body)
    assert forms[first - 1] != body[0]


def test_a_lossy_onebit_template_with_one_loss_body_unit_is_refused() -> None:
    """
    Eight rounds hold two Pauli body units; the lossy prologue takes the first, so
    one unit is left to repeat.
    """
    assert parse(8, 2, lossy=False).body_units_for(8) == 2
    with pytest.raises(ValueError, match="more rounds"):
        parse(8, 2)


def test_a_lossy_standard_memory_is_refused() -> None:
    """
    A standard memory never reloads a data atom, so no unit repeats another; without
    loss instructions it parses.
    """
    circuit = template(8, None, "onebit", True)
    sites = enumerate_loss_sites(circuit)
    partition = partition_units(
        strip_loss_instructions(circuit), unit_rounds=1, unit_offset=1
    )
    assert has_unreloaded_wire(circuit, sites, partition)
    with pytest.raises(ValueError, match="never reloaded"):
        parse(8, None)
    assert parse(8, None, lossy=False).prologue_rounds == 2


def test_a_teleportation_memory_reloads_every_wire() -> None:
    circuit = template(12, 2, "onebit", True)
    partition = partition_units(
        strip_loss_instructions(circuit), unit_rounds=2, unit_offset=1
    )
    assert not has_unreloaded_wire(circuit, enumerate_loss_sites(circuit), partition)
