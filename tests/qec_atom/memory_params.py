"""
Positional helpers that build `MemoryCircuitParams` for the tests.
"""

from __future__ import annotations

from qec_atom.experiment import MemoryCircuitParams, memory_unit_spec


def memory_params(
    basis: str,
    rounds: int,
    tele_period: int | None = None,
    native_basis: str = "Z",
    tele_gadget: str = "onebit",
) -> MemoryCircuitParams:
    """
    Return the parameters of a standard memory, or of a teleportation memory through
    `tele_gadget` (a teleportation `CircuitType`) when `tele_period` is set.
    """
    return MemoryCircuitParams(
        memory_basis=basis,  # type: ignore[arg-type]
        num_rounds=rounds,
        circuit_type="standard" if tele_period is None else tele_gadget,  # type: ignore[arg-type]
        tele_period=tele_period,
        native_basis=native_basis,  # type: ignore[arg-type]
    )


def period_unit_spec(tele_period: int | None) -> tuple[int, int]:
    """
    Return `memory_unit_spec` of a Z memory with teleportation period `tele_period`,
    or of a standard one for None; the unit spec depends on nothing else.
    """
    return memory_unit_spec(memory_params("Z", tele_period or 1, tele_period))
