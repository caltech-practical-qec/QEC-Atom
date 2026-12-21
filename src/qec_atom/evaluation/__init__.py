"""
Block-error-rate evaluation of decoders: the `Decoder` protocol, batch accumulators,
Wilson score intervals, and JSON output of the results.
"""

from .evaluator import Evaluator, collect_hardware_info, run_evaluation, save_results
from .metrics import (
    EvalResult,
    compute_block_errors,
    compute_ler_metrics,
    ler_per_round,
    wilson_interval,
)
from .protocol import Decoder
from .running_stats import RunningStatistics

__all__ = [
    "Decoder",
    "EvalResult",
    "Evaluator",
    "RunningStatistics",
    "run_evaluation",
    "collect_hardware_info",
    "save_results",
    "compute_block_errors",
    "compute_ler_metrics",
    "ler_per_round",
    "wilson_interval",
]
