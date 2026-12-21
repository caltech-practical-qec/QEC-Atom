"""Shared lossy circuits and window contexts for the tableau and tiling tests."""

from __future__ import annotations

import functools
import pathlib

import stim

from qec_atom.codes import CSSCode, steane
from qec_atom.experiment import (
    FullShotContext,
    MemoryCircuitParams,
    QubitRole,
    WindowContext,
    build_full_shot_context,
    build_memory_circuit,
    build_window_context,
)
from qec_atom.experiment.full_shot_context import NO_CODE
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from .memory_params import memory_params, period_unit_spec
from .round_insertions import insert_per_round

#: Loss probability of the spare qubit of `lossy_flipped_circuit` before each of its
#: measurements.
SPARE_LOSS = 0.25

#: `p_loss_two` at the default `loss_two_corr` of 0.5 writes `I_ERROR(5e-3)` and
#: `II_ERROR(5e-3)` after each two-qubit gate; pinned writer hashes depend on it.
LOSSY_NOISE = AtomicNoiseParams(
    p_reset=1e-3,
    p_meas=1e-3,
    p_dep_single=1e-3,
    p_dep_two=1e-3,
    p_dep_idle=1e-4,
    p_loss_idle=5e-3,
    p_loss_single=5e-3,
    p_loss_two=1e-2,
)

#: The shipped gross code.
GROSS_CODE_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "data"
    / "codes"
    / "gross_144_12_12.npz"
)

#: Noise of the gross-code memory of `period_four_circuit`: every channel at 2e-3 and
#: the idle channels at a tenth of it.
GROSS_NOISE = AtomicNoiseParams(
    p_reset=2e-3,
    p_meas=2e-3,
    p_data_meas=2e-3,
    p_dep_single=2e-3,
    p_dep_two=2e-3,
    p_dep_idle=2e-4,
    p_loss_idle=2e-4,
    p_loss_single=2e-3,
    p_loss_two=2e-3,
)


@functools.lru_cache(maxsize=None)
def lossy_circuit(
    rounds: int, tele_period: int | None, tele_gadget: str = "onebit"
) -> stim.Circuit:
    """
    Return a Steane Z memory with `LOSSY_NOISE` injected; with `tele_period`, it
    teleports through `tele_gadget`.
    """
    params = memory_params("Z", rounds, tele_period=tele_period, tele_gadget=tele_gadget)
    clean = build_memory_circuit(steane(), params)
    return inject_noise_atomic(clean, LOSSY_NOISE)


@functools.lru_cache(maxsize=None)
def lossy_window(
    rounds: int, tele_period: int | None, tele_gadget: str = "onebit"
) -> WindowContext:
    """
    Return the window context of `lossy_circuit(rounds, tele_period, tele_gadget)` at
    its own round count; `with_rounds` streams it at another.
    """
    params = memory_params("Z", rounds, tele_period=tele_period, tele_gadget=tele_gadget)
    full_shot = build_full_shot_context(steane(), params, LOSSY_NOISE)
    return WindowContext.build(full_shot, num_rounds=rounds, **unit_spec(tele_period))


def unit_spec(tele_period: int | None) -> dict[str, int]:
    """Return `period_unit_spec(tele_period)` as parser keywords."""
    unit_rounds, unit_offset = period_unit_spec(tele_period)
    return {"unit_rounds": unit_rounds, "unit_offset": unit_offset}


@functools.lru_cache(maxsize=None)
def lossy_flipped_circuit(rounds: int, tele_period: int | None) -> stim.Circuit:
    """
    Return `lossy_circuit(rounds, tele_period)` with a spare qubit that is reset,
    flipped to 1, lost with probability `SPARE_LOSS` and measured after every round,
    the outcome alone forming one detector and joining observable 0. Its reference
    record is nonzero in every unit, at measurements that can be lost; every builder
    circuit has an all-zero reference record.
    """
    circuit = lossy_circuit(rounds, tele_period)
    spare = circuit.num_qubits

    def extra(out: stim.Circuit, round_: float) -> None:
        out.append("R", [spare])
        out.append("X", [spare])
        out.append("I_ERROR", [spare], SPARE_LOSS)
        out.append("M", [spare])
        out.append("DETECTOR", [stim.target_rec(-1)], [-1.0, -1.0, round_, 1.0])
        out.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)

    return insert_per_round(circuit, extra)


@functools.lru_cache(maxsize=None)
def lossy_flipped_window(rounds: int, tele_period: int | None) -> WindowContext:
    """
    Return the window context of `lossy_flipped_circuit(rounds, tele_period)`,
    bootstrapped with `FullShotContext.from_circuit` and its spare qubit as an
    `"other"` qubit.
    """
    params = memory_params("Z", rounds, tele_period=tele_period)
    template = build_full_shot_context(steane(), params, LOSSY_NOISE)
    spare = QubitRole(kind="other", index=-1, code_index=NO_CODE)
    full_shot = FullShotContext.from_circuit(
        lossy_flipped_circuit(rounds, tele_period),
        template.code,
        template.params,
        qubit_roles=(*template.qubit_roles, spare),
    )
    return WindowContext.build(full_shot, num_rounds=rounds, **unit_spec(tele_period))


def _period_four_memory(
    code_name: str, basis: str, rounds: int
) -> tuple[CSSCode, MemoryCircuitParams, AtomicNoiseParams]:
    """
    Return the builder inputs of the lossy one-bit memory of `rounds` rounds with
    teleportation period 4: the gross code with `GROSS_NOISE` for `"gross"`, the Steane
    code with `LOSSY_NOISE` for `"steane"`.
    """
    params = memory_params(basis, rounds, tele_period=4)
    if code_name == "gross":
        return CSSCode.load(GROSS_CODE_PATH), params, GROSS_NOISE
    if code_name == "steane":
        return steane(), params, LOSSY_NOISE
    raise ValueError(f"unknown code name {code_name!r}")


@functools.lru_cache(maxsize=None)
def period_four_circuit(code_name: str, basis: str, rounds: int) -> stim.Circuit:
    """
    Return the lossy one-bit memory in `basis` with teleportation period 4, built at
    `rounds` rounds on the `"steane"` or the `"gross"` code.
    """
    inputs = _period_four_memory(code_name, basis, rounds)
    return build_full_shot_context(*inputs).circuit


@functools.lru_cache(maxsize=None)
def period_four_window(code_name: str, basis: str, rounds: int) -> WindowContext:
    """
    Return the window context `build_window_context` builds for a stream of `rounds`
    rounds of the memory of `period_four_circuit`, whose prologue is two units wide.
    """
    return build_window_context(*_period_four_memory(code_name, basis, rounds))
