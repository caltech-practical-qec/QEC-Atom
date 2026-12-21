"""
`DetectorSampler`: full shots of a lossless circuit from stim's detector sampler.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import stim

from qec_atom.circuit_maps import (
    baseline_parities,
    has_loss_instructions,
)
from qec_atom.data.data_classes import RecordConvention, SimData


class DetectorSampler:
    """
    Exact vectorized sampler for lossless circuits.

    Stim's detector sampler returns detection events (FLIP values); under RAW the
    baseline `(D M_0, O M_0)` is XORed onto every shot. `meas_lost` and `det_dirty`
    are always `None`.

    Args:
        circuit: Noisy lossless circuit, with no `I_ERROR` or `II_ERROR` instruction.
        seed: Seed of stim's detector sampler; `None` lets stim draw a nondeterministic
            seed.
        convention: Record convention of the returned `det_values` and `obs`; a
            `RecordConvention` member or the string `"raw"` or `"flip"`.

    Raises:
        TypeError: If `circuit` is not a `stim.Circuit`.
        ValueError: If `circuit` holds an `I_ERROR` or `II_ERROR` instruction, including
            inside a `REPEAT` block, if `convention` is not a record convention, or,
            under RAW, if `baseline_parities` refuses it.

    """

    def __init__(
        self,
        circuit: stim.Circuit,
        *,
        seed: int | None = None,
        convention: RecordConvention | str = RecordConvention.RAW,
    ) -> None:
        if not isinstance(circuit, stim.Circuit):
            raise TypeError(
                f"circuit must be a stim.Circuit, got {type(circuit).__name__}"
            )
        if has_loss_instructions(circuit):
            raise ValueError(
                "DetectorSampler samples only lossless circuits, but the circuit holds "
                "I_ERROR / II_ERROR instructions. Use TableauSampler for lossy "
                "circuits."
            )
        self._convention = RecordConvention(convention)
        self._num_detectors = circuit.num_detectors
        self._num_observables = circuit.num_observables
        self._det_sampler = circuit.compile_detector_sampler(seed=seed)
        # RAW is stim's FLIP output XOR the baseline.
        self._is_raw = self._convention is RecordConvention.RAW
        if self._is_raw:
            self._det_baseline, self._obs_baseline = baseline_parities(circuit)

    def _sample_arrays(
        self, num_shots: int
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """
        Draw `num_shots` shots and return `(obs, det_values)` in the record convention.

        Returns:
            bool `[num_shots, n_obs]` observable values and bool `[num_shots, n_det]`
            detector values.

        """
        det, obs = self._det_sampler.sample(shots=num_shots, separate_observables=True)
        obs = np.asarray(obs, dtype=bool)
        det = np.asarray(det, dtype=bool)
        if not self._is_raw:
            return obs, det
        return obs ^ self._obs_baseline, det ^ self._det_baseline

    def sample_batch(self, num_shots: int) -> SimData:
        """
        Sample `num_shots` shots.

        A fixed seed replays the same sequence of calls, but the shots depend on how
        they are split into calls.

        Returns:
            A `SimData` with `obs` bool `[num_shots, n_obs]`, `det_values` bool
            `[num_shots, n_det]`, `meas_lost` and `det_dirty` set to `None`, one empty
            `info` dict per shot, tagged with the sampler's record convention.

        """
        obs, det_values = self._sample_arrays(num_shots)
        return SimData(
            obs=obs,
            meas_lost=None,
            det_values=det_values,
            det_dirty=None,
            info=[{} for _ in range(num_shots)],
            convention=self._convention,
        )

    def sample(self) -> SimData:
        """
        Sample one shot.

        Returns:
            A `SimData` whose arrays keep a leading axis of length 1: `obs` bool
            `[1, n_obs]` and `det_values` bool `[1, n_det]`.

        """
        obs, det_values = self._sample_arrays(1)
        return SimData.from_single(
            obs=obs[0],
            det_values=det_values[0],
            meas_lost=None,
            det_dirty=None,
            convention=self._convention,
        )
