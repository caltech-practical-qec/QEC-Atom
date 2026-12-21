"""
The structural contract a decoder satisfies to be scored by `qec_atom.evaluation`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from ..data.data_classes import InputData


@runtime_checkable
class Decoder(Protocol):
    """
    Any object with a `predict(InputData)` method; no subclassing is needed.
    `isinstance(obj, Decoder)` checks only that `predict` exists, not its signature or
    the returned shape.
    """

    def predict(self, input: InputData) -> npt.NDArray[np.bool_]:
        """
        Predict the observable values of a batch.

        Args:
            input: One batch of `n_shots` shots.

        Returns:
            bool `[n_shots, n_obs]`, column `k` for `OBSERVABLE_INCLUDE(k)`, in the
            record convention tagged on the matching `TargetData`.

        """
        ...
