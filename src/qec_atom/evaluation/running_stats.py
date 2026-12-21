"""
`RunningStatistics`, the integer block-error counters accumulated over batches.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt

from .metrics import EvalResult, compute_block_errors, compute_ler_metrics


@dataclasses.dataclass
class RunningStatistics:
    """
    Mutable block-error counters for one dataset, updated one batch at a time. The
    counters are plain integers, so a distributed run can sum them across ranks before
    calling `reduce`.

    Attributes:
        block_errors: Number of shots with at least one wrong observable.
        per_obs_errors: int64 `[n_obs]`, wrong predictions per observable; `None`
            until the first non-empty batch.
        num_shots: Number of shots counted so far.

    """

    block_errors: int = 0
    per_obs_errors: npt.NDArray[np.int64] | None = None
    num_shots: int = 0

    def reset(self) -> None:
        """
        Clear every counter.
        """
        self.block_errors = 0
        self.per_obs_errors = None
        self.num_shots = 0

    def update(self, pred: npt.NDArray[np.bool_], obs: npt.NDArray[np.bool_]) -> None:
        """
        Count the block errors of one batch. Validation precedes any counter change,
        so a caught error leaves the totals consistent.

        Args:
            pred: bool `[n_shots, n_obs]`, predicted observable values.
            obs: bool `[n_shots, n_obs]`, true observable values in the same record
                convention.

        Raises:
            ValueError: When `pred` and `obs` are not 2-D with equal shapes, or when
                `n_obs` differs from earlier batches.

        """
        errors, per_obs = compute_block_errors(pred, obs)
        seen = self.per_obs_errors
        if seen is not None and per_obs.shape != seen.shape:
            raise ValueError(
                f"batch has {per_obs.shape[0]} observables but earlier batches "
                f"had {seen.shape[0]}; per-observable counts would broadcast"
            )
        self.num_shots += len(pred)
        if len(pred) == 0:
            return
        self.block_errors += errors
        self.per_obs_errors = (
            per_obs if self.per_obs_errors is None else self.per_obs_errors + per_obs
        )

    def reduce(
        self,
        num_rounds: int,
        elapsed: float,
        dataset_name: str = "",
        confidence: float = 0.95,
    ) -> EvalResult:
        """
        Compute the result from the current counters without changing them.

        Args:
            num_rounds: Rounds per shot, for the per-round block error rate.
            elapsed: Seconds attributed to the counted shots; `throughput` is `nan`
                when `elapsed <= 0`.
            dataset_name: Name copied into the result.
            confidence: Confidence level of the Wilson score interval.

        Returns:
            The `EvalResult`; every rate is `nan` when no shot was counted.

        Raises:
            ValueError: When shots were counted and the counts or `num_rounds` are
                invalid.

        """
        throughput = self.num_shots / elapsed if elapsed > 0 else float("nan")
        return compute_ler_metrics(
            block_errors=self.block_errors,
            num_shots=self.num_shots,
            per_obs_errors=self.per_obs_errors,
            num_rounds=num_rounds,
            dataset_name=dataset_name,
            confidence=confidence,
            throughput=throughput,
        )
