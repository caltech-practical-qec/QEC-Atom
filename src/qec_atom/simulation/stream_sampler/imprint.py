"""
Decoder side of a stream: apply an imprint to a window's detector values and accumulate
the per-window logical flips, for numpy arrays and torch tensors alike.
"""

from __future__ import annotations

import dataclasses
import operator
from typing import Any

import numpy as np

from qec_atom.data.data_classes import Array
from qec_atom.data.window_data import WindowInputData


def _concatenate(head: Any, tail: Any) -> Any:
    """
    Concatenate two numpy arrays or two torch tensors along the column axis.
    """
    if isinstance(head, np.ndarray):
        return np.concatenate((head, tail), axis=1)
    # Imported here so that the module has no torch dependency at import time.
    import torch

    return torch.cat((head, tail), dim=1)


def apply_imprint(inputs: WindowInputData, imprint: Array) -> WindowInputData:
    """
    Return a copy of `inputs` with `imprint` XORed onto the leading columns of
    `det_values` and `imprint=None`.

    The `imprint` argument is applied, not `inputs.imprint`; neither argument is
    modified.

    Args:
        inputs: The window's inputs, `det_values` bool `[n_shots, n_det_window]`.
        imprint: bool `[n_shots, imprint_span * n_det_unit]`, of the same array kind
            (numpy or torch) as `inputs.det_values` and at most as wide.

    Returns:
        A new `WindowInputData` whose other fields are those of `inputs`.

    Raises:
        ValueError: When the imprint is wider than `det_values` or the two differ in
            their number of shots.

    """
    det_values = inputs.det_values
    width = int(imprint.shape[1])
    if width > int(det_values.shape[1]):
        raise ValueError(
            f"the imprint is wider than the window: {width} columns against "
            f"{int(det_values.shape[1])} detector columns."
        )
    if int(imprint.shape[0]) != int(det_values.shape[0]):
        raise ValueError(
            f"batch sizes differ: the imprint has {int(imprint.shape[0])} shots "
            f"and the window has {int(det_values.shape[0])}."
        )
    accumulated = _concatenate(
        operator.xor(det_values[:, :width], imprint), det_values[:, width:]
    )
    return dataclasses.replace(inputs, det_values=accumulated, imprint=None)


def _copy(obs: Any) -> Any:
    """
    Return a copy of a numpy array or torch tensor that shares no memory with it.
    """
    if isinstance(obs, np.ndarray):
        return obs.copy()
    return obs.clone()


class ObsAccumulator:
    """
    Running XOR of the per-window logical flips of one stream.

    The first window accumulated after `__init__` or `reset` fixes the shape and the
    array kind (numpy or torch); the caller's arrays are never modified or aliased.
    """

    def __init__(self) -> None:
        self._obs: Array | None = None
        self._num_windows = 0

    @property
    def num_windows(self) -> int:
        """
        Number of windows accumulated since `__init__` or the last `reset`.
        """
        return self._num_windows

    def reset(self) -> None:
        """
        Clear the accumulated logical flips, the window count, the shape and the
        array kind.
        """
        self._obs = None
        self._num_windows = 0

    def accumulate_window(self, obs: Array) -> None:
        """
        XOR one window's logical flips into the running value.

        Args:
            obs: bool `[n_shots, n_obs]`, the window's logical flips.

        Raises:
            ValueError: When `obs` differs from the first window in array kind or
                shape; the accumulator is then unchanged.

        """
        seen = self._obs
        if seen is None:
            self._obs = _copy(obs)
            self._num_windows += 1
            return
        if isinstance(seen, np.ndarray) is not isinstance(obs, np.ndarray):
            raise ValueError(
                f"window {self._num_windows} is a {type(obs).__name__} but the "
                f"accumulator holds a {type(seen).__name__}; the array kind is "
                "fixed by the first window."
            )
        if tuple(seen.shape) != tuple(obs.shape):
            raise ValueError(
                f"window {self._num_windows} has shape {tuple(obs.shape)} but "
                f"the accumulator has shape {tuple(seen.shape)}."
            )
        self._obs = operator.xor(seen, obs)
        self._num_windows += 1

    def reduce_obs(self) -> Array:
        """
        Return the cumulative logical flip so far, bool `[n_shots, n_obs]`.

        This is the accumulator's own array; the next `accumulate_window` replaces
        it rather than modifying it.

        Raises:
            ValueError: When no window has been accumulated.

        """
        if self._obs is None:
            raise ValueError(
                "no window has been accumulated; an empty accumulator has no "
                "shot count or observable count to return."
            )
        return self._obs
