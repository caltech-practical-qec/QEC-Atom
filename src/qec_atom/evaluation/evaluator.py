"""
`Evaluator`, the per-dataset accumulator with timing, the `run_evaluation` driver for a
`Decoder`, and JSON output of the results with hardware provenance.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import numpy.typing as npt

from .metrics import EvalResult
from .protocol import Decoder
from .running_stats import RunningStatistics

log = logging.getLogger(__name__)


class Evaluator:
    """
    Block-error accumulator for one dataset, with timing. The caller runs the decoder
    and passes its predictions to `update`, so it decides what counts against
    throughput. `stats` is public so a distributed run can sum the counters across
    ranks before `reduce`; `elapsed` is writable so a caller can time its whole loop.

    Args:
        num_rounds: Rounds per shot, for the per-round block error rate.
        dataset_name: Name copied into the result.
        confidence: Confidence level of the Wilson score interval.

    """

    def __init__(
        self,
        num_rounds: int,
        dataset_name: str = "",
        confidence: float = 0.95,
    ) -> None:
        self._num_rounds = num_rounds
        self.dataset_name = dataset_name
        self.confidence = confidence
        self.stats = RunningStatistics()
        self.elapsed: float = 0.0

    def update(
        self,
        pred: npt.NDArray[np.bool_],
        obs: npt.NDArray[np.bool_],
        elapsed: float = 0.0,
    ) -> None:
        """
        Count the block errors of one batch and add its time.

        Args:
            pred: bool `[n_shots, n_obs]`, predicted observable values; converted
                to bool.
            obs: bool `[n_shots, n_obs]`, true observable values in the record
                convention the decoder predicts in; converted to bool.
            elapsed: Seconds to attribute to this batch.

        Raises:
            ValueError: When `pred` and `obs` are not 2-D with equal shapes, or when
                `n_obs` differs from earlier batches.

        """
        self.stats.update(np.asarray(pred, dtype=bool), np.asarray(obs, dtype=bool))
        self.elapsed += float(elapsed)

    def reduce(self) -> EvalResult:
        """
        Compute the result so far without changing the counters or logging.

        Returns:
            The `EvalResult` of the shots counted so far; every rate is `nan` when
            none was counted.

        Raises:
            ValueError: When shots were counted and the counts or `num_rounds` are
                invalid.

        """
        return self.stats.reduce(
            self._num_rounds,
            self.elapsed,
            self.dataset_name,
            self.confidence,
        )

    def reset(self) -> None:
        """
        Clear the counters and the elapsed time.
        """
        self.stats.reset()
        self.elapsed = 0.0


def run_evaluation(
    decoder: Decoder,
    batches: Iterable[tuple[Any, Any]],
    num_rounds: int,
    dataset_name: str = "",
    confidence: float = 0.95,
) -> EvalResult:
    """
    Score `decoder` over `batches`, log the result, and return it. The whole loop is
    timed, so batch iteration counts against throughput alongside the decode.

    Args:
        decoder: Decoder whose `predict` is called on each `InputData`.
        batches: `(InputData, TargetData)` pairs; only `TargetData.obs` is read.
        num_rounds: Rounds per shot, for the per-round block error rate.
        dataset_name: Name copied into the result and the log line.
        confidence: Confidence level of the Wilson score interval.

    Returns:
        The `EvalResult` over all batches.

    Raises:
        ValueError: On a mis-shaped prediction or when `num_rounds < 1`.

    """
    evaluator = Evaluator(num_rounds, dataset_name, confidence)
    start = time.perf_counter()
    for input_data, target_data in batches:
        evaluator.update(
            decoder.predict(input_data),
            target_data.obs,
        )
    evaluator.elapsed = time.perf_counter() - start

    result = evaluator.reduce()
    log.info(
        "[%s] ler=%.3e  LER/round=%.3e  shots=%d",
        dataset_name,
        result.ler,
        result.ler_per_round,
        result.num_shots,
    )
    return result


def collect_hardware_info(device_str: str) -> dict[str, str | bool | None]:
    """
    Return device, torch and CUDA versions, and the GPU name for provenance. torch is
    imported lazily; without it the versions and GPU name are `None` and
    `cuda_available` is False.

    Args:
        device_str: Device label copied into the `device` key.

    Returns:
        A dictionary with keys `device`, `torch_version`, `cuda_available`,
        `gpu_name`, `cuda_version`.

    """
    try:
        import torch

        info: dict[str, str | bool | None] = {
            "device": device_str,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": None,
            "cuda_version": None,
        }
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
    except ImportError:
        info = {
            "device": device_str,
            "torch_version": None,
            "cuda_available": False,
            "gpu_name": None,
            "cuda_version": None,
        }
    return info


def save_results(
    results: dict[str, EvalResult],
    output_dir: str | Path,
    hardware: dict[str, str | bool | None],
) -> None:
    """
    Write `results.json` with keys `hardware` and `datasets` (the `EvalResult` fields
    per dataset name). `per_obs_error_rates` is written as a list and every
    top-level float `nan` as `null`, so the file is valid JSON.

    Args:
        results: `EvalResult` per dataset name.
        output_dir: Directory to write into; it and its parents need not exist.
        hardware: Provenance dictionary, usually from `collect_hardware_info`.

    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, dict[str, Any]] = {}
    for name, r in results.items():
        d = asdict(r)
        if d.get("per_obs_error_rates") is not None:
            d["per_obs_error_rates"] = d["per_obs_error_rates"].tolist()
        d = {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in d.items()
        }
        datasets[name] = d
    payload = {"hardware": hardware, "datasets": datasets}
    json_path = out / "results.json"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    log.info("Results written to %s", json_path)
