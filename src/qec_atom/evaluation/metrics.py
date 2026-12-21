"""
Pure functions from block-error counts to rates and Wilson score intervals, and the
`EvalResult` they fill.
"""

from __future__ import annotations

import dataclasses
import math
from statistics import NormalDist

import numpy as np
import numpy.typing as npt


def ler_per_round(ler: float, num_rounds: int) -> float:
    """
    Convert a block error rate into a per-round rate under the survival model. Computes
    `1 - (1 - ler) ** (1 / num_rounds)`, clamped to `[0, 1]`: a shot fails if any of its
    rounds fails, so the rate saturates at 1, not 1/2. A `nan` input returns `nan`.

    Args:
        ler: Block error rate of shots with `num_rounds` rounds.
        num_rounds: Rounds per shot.

    Returns:
        The per-round block error rate.

    Raises:
        ValueError: When `num_rounds < 1`.

    """
    if num_rounds < 1:
        raise ValueError(f"num_rounds must be >= 1, got {num_rounds}")
    if ler <= 0.0:
        return 0.0
    if ler >= 1.0:
        return 1.0
    return float(1.0 - (1.0 - ler) ** (1.0 / num_rounds))


def compute_block_errors(
    pred: npt.NDArray[np.bool_],
    obs: npt.NDArray[np.bool_],
) -> tuple[int, npt.NDArray[np.int64]]:
    """
    Count the block errors and the per-observable errors of one batch.

    Args:
        pred: bool `[n_shots, n_obs]`, predicted observable values.
        obs: bool `[n_shots, n_obs]`, true observable values.

    Returns:
        `(block_errors, per_obs_errors)`: the number of shots with at least one wrong
        observable, and int64 `[n_obs]` wrong predictions per observable. An empty
        batch returns `(0, zeros)`.

    Raises:
        ValueError: When `pred` is not 2-D or its shape differs from `obs`.

    """
    if pred.ndim != 2 or pred.shape != obs.shape:
        raise ValueError(
            f"pred and obs must both be [n_shots, n_obs] with equal shape, got pred "
            f"{pred.shape} and obs {obs.shape}"
        )
    o = pred.shape[1]
    if pred.shape[0] == 0:
        return 0, np.zeros(o, dtype=np.int64)
    errors = pred != obs
    block_errors = int(errors.any(axis=1).sum())
    per_obs_errors = errors.sum(axis=0).astype(np.int64)
    return block_errors, per_obs_errors


@dataclasses.dataclass(frozen=True)
class EvalResult:
    """
    Block error rates of one dataset with their confidence intervals. Every rate and
    bound is `nan`, and `per_obs_error_rates` is `None`, when `num_shots == 0`.

    Attributes:
        dataset_name: Label of the evaluated dataset; the key in `results.json`.
        num_shots: Number of shots evaluated.
        block_errors: Number of shots with at least one wrong observable.
        ler: Block error rate, `block_errors / num_shots`.
        ler_per_round: Per-round block error rate from `ler_per_round`.
        per_obs_error_rates: float64 `[n_obs]`, error rate of each observable, or
            `None` when no per-observable counts were supplied.
        ler_lower: Lower Wilson score bound on `ler`.
        ler_upper: Upper Wilson score bound on `ler`.
        ler_per_round_lower: `ler_lower` mapped through `ler_per_round`.
        ler_per_round_upper: `ler_upper` mapped through `ler_per_round`.
        confidence: Confidence level of the intervals, in `(0, 1)`.
        throughput: Shots per second, or `nan` when no time was recorded.

    """

    dataset_name: str
    num_shots: int
    block_errors: int
    ler: float
    ler_per_round: float
    per_obs_error_rates: npt.NDArray[np.float64] | None
    ler_lower: float
    ler_upper: float
    ler_per_round_lower: float
    ler_per_round_upper: float
    confidence: float
    throughput: float


def wilson_interval(
    num_errors: int, num_shots: int, confidence: float = 0.95
) -> tuple[float, float]:
    """
    Return the Wilson score interval for the proportion `num_errors / num_shots`. The
    bounds are clipped to `[0, 1]`; the lower bound is pinned to 0 when
    `num_errors == 0` and the upper bound to 1 when `num_errors == num_shots`.

    Args:
        num_errors: Number of successes (here, block errors).
        num_shots: Number of shots.
        confidence: Two-sided confidence level, in `(0, 1)`.

    Returns:
        `(lower, upper)`; `(0.0, 1.0)` when `num_shots == 0`.

    Raises:
        ValueError: When `num_errors > num_shots`.

    """
    if num_shots == 0:
        return 0.0, 1.0
    if num_errors > num_shots:
        raise ValueError(
            f"num_errors ({num_errors}) must not exceed num_shots ({num_shots}): "
            "the success count cannot exceed the number of shots"
        )

    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    p_hat = num_errors / num_shots
    denom = 1.0 + z * z / num_shots
    center = (p_hat + z * z / (2 * num_shots)) / denom
    half_width = (
        z
        * math.sqrt(
            p_hat * (1.0 - p_hat) / num_shots + z * z / (4 * num_shots * num_shots)
        )
        / denom
    )
    lower = 0.0 if num_errors == 0 else float(max(0.0, center - half_width))
    upper = 1.0 if num_errors == num_shots else float(min(1.0, center + half_width))
    return lower, upper


def compute_ler_metrics(
    block_errors: int,
    num_shots: int,
    per_obs_errors: npt.NDArray[np.int64] | None,
    num_rounds: int,
    dataset_name: str,
    confidence: float = 0.95,
    throughput: float = float("nan"),
) -> EvalResult:
    """
    Build an `EvalResult` from block-error counts.

    Args:
        block_errors: Number of shots with at least one wrong observable.
        num_shots: Number of shots evaluated.
        per_obs_errors: int64 `[n_obs]`, wrong predictions per observable, or `None`
            to leave `per_obs_error_rates` unset.
        num_rounds: Rounds per shot, for the per-round rates.
        dataset_name: Name copied into the result.
        confidence: Confidence level of the Wilson score interval.
        throughput: Shots per second, copied into the result.

    Returns:
        The `EvalResult`; every rate and bound is `nan` when `num_shots == 0`.

    Raises:
        ValueError: When `num_shots > 0` and `num_rounds < 1` or
            `block_errors > num_shots`.

    """
    nan = float("nan")
    if num_shots == 0:
        return EvalResult(
            dataset_name=dataset_name,
            num_shots=0,
            block_errors=0,
            ler=nan,
            ler_per_round=nan,
            per_obs_error_rates=None,
            ler_lower=nan,
            ler_upper=nan,
            ler_per_round_lower=nan,
            ler_per_round_upper=nan,
            confidence=confidence,
            throughput=throughput,
        )
    ler = block_errors / num_shots
    per_obs_rates = None if per_obs_errors is None else per_obs_errors / num_shots
    ci_lo, ci_hi = wilson_interval(block_errors, num_shots, confidence)
    return EvalResult(
        dataset_name=dataset_name,
        num_shots=num_shots,
        block_errors=block_errors,
        ler=ler,
        ler_per_round=ler_per_round(ler, num_rounds),
        per_obs_error_rates=per_obs_rates,
        ler_lower=ci_lo,
        ler_upper=ci_hi,
        ler_per_round_lower=ler_per_round(ci_lo, num_rounds),
        ler_per_round_upper=ler_per_round(ci_hi, num_rounds),
        confidence=confidence,
        throughput=throughput,
    )
