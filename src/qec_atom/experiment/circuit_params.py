"""
`MemoryCircuitParams`: the builder arguments other than the code.
"""

from __future__ import annotations

import dataclasses
from typing import Literal, get_args

from qec_atom.experiment.circuit_builder import Basis, NativeBasis

#: The protocol: no teleportation ("standard"), or a teleportation round every
#: `tele_period` rounds through the one-bit gadget (one spare, reset in X) or the Knill
#: gadget (a Bell pair of two spares). Both gadgets are oriented for rounds that measure
#: the X checks before the Z checks.
CircuitType = Literal["standard", "onebit", "knill"]


@dataclasses.dataclass(frozen=True)
class MemoryCircuitParams:
    """
    The experiment a memory circuit runs, apart from the code.

    Attributes:
        memory_basis: The live block is reset and read out in it, and observable `k`
            is row `k` of `code.lz` ("Z") or `code.lx` ("X").
        num_rounds: Number of rounds `R`; the readout round is `R + 1`.
        circuit_type: The protocol; `"onebit"` and `"knill"` make round `r` a
            teleportation round of that gadget if and only if `r % tele_period == 0`.
        tele_period: The teleportation period: required by `"onebit"` and `"knill"`,
            where 1 makes every round a teleportation round; None for `"standard"`.
        native_basis: Reset and measurement basis the hardware provides. A reset or
            measurement in the other basis is realized through an `H` layer in a time
            step of its own, which receives single-qubit gate noise.

    Raises:
        ValueError: When a field is out of its domain, or `tele_period` does not fit
            `circuit_type` and `num_rounds` (no round would teleport).

    """

    memory_basis: Basis
    num_rounds: int
    circuit_type: CircuitType = "standard"
    tele_period: int | None = None
    native_basis: NativeBasis = "Z"

    def __post_init__(self) -> None:
        if self.memory_basis not in get_args(Basis):
            raise ValueError(
                f"memory_basis must be 'X' or 'Z', got {self.memory_basis!r}"
            )
        if self.num_rounds < 1:
            raise ValueError(f"num_rounds must be at least 1, got {self.num_rounds}")
        if self.circuit_type not in get_args(CircuitType):
            raise ValueError(
                f"circuit_type must be one of {get_args(CircuitType)}, got "
                f"{self.circuit_type!r}"
            )
        if self.native_basis not in get_args(NativeBasis):
            raise ValueError(
                f"native_basis must be 'X', 'Z' or 'both', got {self.native_basis!r}"
            )
        self._check_tele_period()

    def _check_tele_period(self) -> None:
        """Refuse a `tele_period` that does not fit `circuit_type` and `num_rounds`."""
        period = self.tele_period
        if self.circuit_type == "standard":
            if period is not None:
                raise ValueError(
                    f"tele_period={period} is supplied for a standard memory, which "
                    "never teleports; use circuit_type='onebit' or 'knill'"
                )
            return
        if period is None:
            raise ValueError(f"circuit_type={self.circuit_type!r} needs a tele_period")
        if period < 1:
            raise ValueError(f"tele_period must be at least 1, got {period}")
        if period > self.num_rounds:
            raise ValueError(
                f"tele_period={period} exceeds num_rounds={self.num_rounds}: no "
                f"round r satisfies r % {period} == 0, so none teleports; use "
                "circuit_type='standard'"
            )
