"""
Type stub of the Cython loss writer extension.
"""

from collections.abc import Sequence
from typing import Optional

import numpy as np
import numpy.typing as npt
import stim

class SegmentWriter:
    """
    Loss writer over a circuit split into consecutive segments.

    Args:
        segments: The distinct segment circuits.
        num_qubits: Length of the loss state, shared by all segments.
        seed: Seed of the `mt19937_64`; None draws a nondeterministic seed.
        loss_cancel_pauli: Cancel a two-qubit error channel on a pair with one lost
            atom, instead of emitting it whole.

    Raises:
        TypeError: If a segment is not a `stim.Circuit`.
        ValueError: If a segment uses more than `num_qubits` qubits, for an unknown
            instruction, or a structural gate with parenthesized arguments.
        NotImplementedError: For an instruction or target the loss writer cannot
            represent.

    """

    def __init__(
        self,
        segments: Sequence[stim.Circuit],
        num_qubits: int,
        *,
        seed: Optional[int] = None,
        loss_cancel_pauli: bool = False,
    ) -> None: ...
    @property
    def num_segments(self) -> int:
        """
        Number of segments.
        """
        ...
    @property
    def num_qubits(self) -> int:
        """
        Length of the per-atom loss state.
        """
        ...
    def num_measurements(self, index: int) -> int:
        """
        Number of measurements of segment `index`.
        """
        ...
    def write(
        self,
        index: int,
        atom_lost: npt.NDArray[np.uint8] | npt.NDArray[np.bool_],
    ) -> tuple[str, npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """
        Write one loss-applied copy of segment `index`.

        Args:
            index: Segment index into `segments`.
            atom_lost: bool or uint8 `[num_qubits]`, nonzero where the atom
                arrives lost. Not modified.

        Returns:
            `(text, meas_lost, atom_lost)`: the stim text, uint8 `[n_meas]` with 1
            where the segment's measurement is of a lost atom, and uint8
            `[num_qubits]`, the loss state the atoms leave with.

        Raises:
            ValueError: If `atom_lost` does not have shape `[num_qubits]`.

        """
        ...
    def next_seed(self) -> int:
        """
        Draw a `TableauSimulator` seed from the writer's generator.
        """
        ...
