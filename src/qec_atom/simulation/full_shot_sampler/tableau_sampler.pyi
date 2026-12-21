"""
Type stub of the Cython full-shot tableau sampler extension.
"""

from typing import Optional

import numpy as np
import numpy.typing as npt
import stim

from qec_atom.data.data_classes import RecordConvention, SimData

class TableauSampler:
    """
    Exact sampler for lossy and lossless circuits, one tableau simulation per shot.

    Args:
        circuit: Lossy or lossless circuit; `REPEAT` blocks are flattened.
        zero_meas_lost: Set lost measurement outcomes to 0 before taking parities
            (under FLIP, their deviation from the reference record).
        seed: Seed of the `mt19937_64`; None draws a nondeterministic seed.
        loss_cancel_pauli: Cancel a two-qubit error channel on a pair with one lost
            atom, instead of emitting it whole.
        convention: Record convention of `obs` and `det_values`.

    Raises:
        TypeError: If `circuit` is not a `stim.Circuit`.
        ValueError: If `convention` is not a record convention, for an unknown
            instruction or a structural gate with parenthesized arguments, and for
            an observable with empty support.
        NotImplementedError: For an instruction or target the loss writer cannot
            represent.

    """

    def __init__(
        self,
        circuit: stim.Circuit,
        *,
        zero_meas_lost: bool = True,
        seed: Optional[int] = None,
        loss_cancel_pauli: bool = False,
        convention: RecordConvention | str = RecordConvention.RAW,
    ) -> None: ...
    def sample(self) -> SimData:
        """
        Sample one shot as a `SimData` with a leading dimension of 1.
        """
        ...
    def _write(self) -> tuple[str, npt.NDArray[np.uint8], int]:
        """
        Write one shot's loss-applied circuit and draw its simulator seed.

        Returns:
            `(text, meas_lost, sim_seed)`: the stim text, uint8 `[n_meas]` with 1
            where the measured atom is lost, and the `TableauSimulator` seed.

        """
        ...
    def sample_batch(self, num_shots: int) -> SimData:
        """
        Sample `num_shots` shots and collate them into one `SimData`.

        Returns:
            `SimData` with `obs` bool `[num_shots, n_obs]`, `meas_lost` bool
            `[num_shots, n_meas]`, `det_values` and `det_dirty` bool
            `[num_shots, n_det]`; empty arrays when `num_shots <= 0`.

        """
        ...
