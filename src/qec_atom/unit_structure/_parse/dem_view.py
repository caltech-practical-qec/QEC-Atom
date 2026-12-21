"""
The flattened DEM of a lossless template circuit, with the rounds, coordinates and
baselines of its detectors: the input of every later parse stage.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt
import stim

from qec_atom.circuit_maps import (
    baseline_parities,
    detector_coordinates,
    has_loss_instructions,
)


@dataclasses.dataclass(frozen=True)
class _DemView:
    """
    The flattened DEM of a template circuit with the rounds, coordinates and
    baselines of its detectors.

    Attributes:
        probs: float64 `[n_mech]`, the probability of each mechanism in DEM order.
        det_ids: The sorted detector ids each mechanism flips.
        obs_ids: The sorted observable ids each mechanism flips.
        det_round: int64 `[n_det]`, the round coordinate of each detector.
        det_coords: float64 `[n_det, COORD_DIM]`, detector coordinates
            `(x, y, round, type)`, as `detector_coordinates` returns them.
        order: int64 `[n_det]`, the detector ids sorted by `(round, detector id)`.
        det_baseline: bool `[n_det]`, the detector baseline.
        obs_baseline: bool `[num_observables]`, the observable baseline.

    """

    probs: npt.NDArray[np.float64]
    det_ids: tuple[tuple[int, ...], ...]
    obs_ids: tuple[tuple[int, ...], ...]
    det_round: npt.NDArray[np.int64]
    det_coords: npt.NDArray[np.float64]
    order: npt.NDArray[np.int64]
    det_baseline: npt.NDArray[np.bool_]
    obs_baseline: npt.NDArray[np.bool_]
    num_observables: int


def _extract_dem(circuit: stim.Circuit) -> _DemView:
    """
    Flatten the DEM of a lossless circuit into a `_DemView`.

    Raises:
        TypeError: When `circuit` is not a `stim.Circuit`.
        ValueError: When the circuit is lossy, `detector_coordinates` refuses its
            detector coordinates, or a mechanism flips no detector.

    """
    if not isinstance(circuit, stim.Circuit):
        raise TypeError(f"expected a stim.Circuit, got {type(circuit).__name__}")
    if has_loss_instructions(circuit):
        raise ValueError(
            "the circuit contains atom-loss instructions (I_ERROR / II_ERROR); "
            "a lossy circuit has no detector error model to decompose."
        )
    dem = circuit.detector_error_model(decompose_errors=False, flatten_loops=True)
    if dem.num_detectors != circuit.num_detectors:
        raise ValueError(
            f"the DEM has {dem.num_detectors} detectors but the circuit "
            f"declares {circuit.num_detectors}."
        )
    num_detectors = circuit.num_detectors
    det_coords = detector_coordinates(circuit)
    det_round = det_coords[:, 2].astype(np.int64)

    probs: list[float] = []
    det_ids: list[tuple[int, ...]] = []
    obs_ids: list[tuple[int, ...]] = []
    for instruction in dem.flattened():
        if instruction.type != "error":
            continue
        targets = instruction.targets_copy()
        dets = tuple(sorted(t.val for t in targets if t.is_relative_detector_id()))
        if not dets:
            raise ValueError(
                "an error mechanism flips no detector, so no unit owns it; "
                "check the circuit's observables."
            )
        probs.append(float(instruction.args_copy()[0]))
        det_ids.append(dets)
        obs_ids.append(
            tuple(sorted(t.val for t in targets if t.is_logical_observable_id()))
        )
    det_baseline, obs_baseline = baseline_parities(circuit)
    order = np.asarray(
        sorted(range(num_detectors), key=lambda d: (int(det_round[d]), d)),
        dtype=np.int64,
    )
    return _DemView(
        probs=np.asarray(probs, dtype=np.float64),
        det_ids=tuple(det_ids),
        obs_ids=tuple(obs_ids),
        det_round=det_round,
        det_coords=det_coords,
        order=order,
        det_baseline=det_baseline,
        obs_baseline=obs_baseline,
        num_observables=dem.num_observables,
    )
