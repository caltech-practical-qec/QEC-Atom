"""
Neutral-atom circuit noise: `AtomicNoiseParams`, the per-channel probabilities, and
`inject_noise_atomic`, which injects gate, measurement, idle and atom-loss channels into
a noiseless circuit.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import stim


@dataclass(frozen=True)
class AtomicNoiseParams:
    """
    Probabilities of the neutral-atom noise channels, each in `[0, 1]`; a channel is
    injected only when positive. The default is noiseless.

    Attributes:
        p_reset: `X_ERROR` after a Z-basis reset, `Z_ERROR` after an X-basis reset.
        p_meas: Flip probability of every measurement but the final data readout.
        p_data_meas: Flip probability of the final data readout.
        p_dep_single: `DEPOLARIZE1` after each single-qubit gate.
        p_dep_two: `DEPOLARIZE2` after each two-qubit gate.
        p_dep_idle: `DEPOLARIZE1` per time step on each active qubit no gate acted on.
        p_loss_idle: `I_ERROR` (atom loss) on the same idle qubits.
        p_loss_single: `I_ERROR` on each atom after resets and single-qubit gates.
        p_loss_two: Loss of each atom of a two-qubit gate, to first order: `I_ERROR`
            with `(1 - loss_two_corr) * p_loss_two` per atom, then `II_ERROR` with
            `loss_two_corr * p_loss_two` on the pair.
        loss_two_corr: Fraction of `p_loss_two` drawn as correlated pair loss.

    Raises:
        ValueError: When a field lies outside `[0, 1]`.

    """

    p_reset: float = 0.0
    p_meas: float = 0.0
    p_data_meas: float = 0.0
    p_dep_single: float = 0.0
    p_dep_two: float = 0.0
    p_dep_idle: float = 0.0
    p_loss_idle: float = 0.0
    p_loss_single: float = 0.0
    p_loss_two: float = 0.0
    loss_two_corr: float = 0.5

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field.name} must lie in [0, 1], got {value!r}")


_PLAIN_MEASUREMENTS = frozenset({"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"})


def _check_noiseless_gate(inst: stim.CircuitInstruction, d: stim.GateData) -> None:
    """
    Check that one gate instruction fits the input contract of `inject_noise_atomic`.

    Raises:
        ValueError: When the instruction breaks the contract.

    """
    name = inst.name
    if d.produces_measurements and name not in _PLAIN_MEASUREMENTS:
        raise ValueError(
            f"{name} is not a plain measurement; inject_noise_atomic takes a "
            "noiseless circuit whose measurements are M/MX/MR/MRX-style"
        )
    if d.is_noisy_gate and not d.produces_measurements:
        raise ValueError(
            f"{name} is a noise channel; inject_noise_atomic takes a noiseless "
            "circuit (inject into the circuit before adding other channels)"
        )
    if inst.gate_args_copy():
        raise ValueError(
            f"{name} has gate arguments; inject_noise_atomic takes a noiseless "
            "circuit and sets the measurement flip probability itself"
        )
    if any(
        not t.is_qubit_target or t.is_inverted_result_target
        for t in inst.targets_copy()
    ):
        raise ValueError(
            f"{name} has a non-plain target; inject_noise_atomic takes a noiseless "
            "circuit of plain qubit targets (no rec, sweep, Pauli or inverted targets)"
        )


def _trailing_step_has_work(block: stim.Circuit) -> bool:
    """
    Return whether a gate follows the last `TICK` of `block`, looking into a trailing
    nested `REPEAT` body.
    """
    for inst in reversed(list(block)):
        if isinstance(inst, stim.CircuitRepeatBlock):
            return _trailing_step_has_work(inst.body_copy())
        if inst.name == "TICK":
            return False
        try:
            d = stim.gate_data(inst.name)
        except KeyError:
            continue
        if (
            d.produces_measurements
            or d.is_reset
            or d.is_two_qubit_gate
            or d.is_single_qubit_gate
        ):
            return True
    return False


def _inject_noise_to_block(
    circuit: stim.Circuit,
    params: AtomicNoiseParams,
    active: set[int],
    *,
    is_repeat_block: bool = False,
) -> tuple[stim.Circuit, set[int]]:
    """
    Inject every channel but the final-data-readout noise into one circuit level,
    recursing into `REPEAT` bodies.

    Args:
        circuit: The top-level circuit or a `REPEAT` body.
        params: The channel probabilities.
        active: Qubits active on entry, which hold state and receive idle noise.
        is_repeat_block: True for a `REPEAT` body, which starts at a `TICK` boundary.

    Returns:
        The noisy circuit and the active set on exit.

    Raises:
        ValueError: When an instruction breaks the input contract, or a `REPEAT`
            block cannot replicate idle noise consistently.

    """
    has_idle_noise = params.p_dep_idle > 0 or params.p_loss_idle > 0
    noisy = stim.Circuit()
    active = set(active)
    touched: set[int] = set()
    tick_has_work = False
    at_tick_boundary = is_repeat_block

    def _flush_idle_noise() -> None:
        """
        Emit the idle channels on the active qubits no gate acted on in this time step.
        """
        idle = sorted(active - touched)
        if not idle:
            return
        if params.p_dep_idle > 0:
            noisy.append("DEPOLARIZE1", idle, params.p_dep_idle)
        if params.p_loss_idle > 0:
            noisy.append("I_ERROR", idle, params.p_loss_idle)

    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            if has_idle_noise:
                if not at_tick_boundary or tick_has_work:
                    raise ValueError(
                        "REPEAT block does not directly follow a TICK "
                        "boundary; idle noise cannot be replicated "
                        "consistently. Add a TICK before the REPEAT block "
                        "or flatten the circuit before injection."
                    )
                if _trailing_step_has_work(inst.body_copy()):
                    raise ValueError(
                        "REPEAT block body has gates after "
                        "its last TICK; idle noise cannot be replicated "
                        "consistently. End the body with TICK or flatten "
                        "the circuit before injection."
                    )
            noisy_body, active_after = _inject_noise_to_block(
                inst.body_copy(), params, active, is_repeat_block=True
            )
            if has_idle_noise and active_after != active:
                raise ValueError(
                    "REPEAT block body changes the set of active qubits "
                    "(a qubit is measured without being reset, or reset "
                    "without having been measured); idle noise cannot be "
                    "replicated consistently. Flatten the circuit before "
                    "injection."
                )
            active = active_after
            noisy.append(stim.CircuitRepeatBlock(inst.repeat_count, noisy_body))
            touched = set()
            tick_has_work = False
            at_tick_boundary = True
            continue

        name = inst.name
        targets = inst.targets_copy()

        if name == "TICK":
            if tick_has_work:
                _flush_idle_noise()
            noisy.append(inst)
            touched = set()
            tick_has_work = False
            at_tick_boundary = True
            continue

        try:
            d = stim.gate_data(name)
        except KeyError:
            noisy.append(inst)
            continue
        is_gate = d.produces_measurements or d.is_reset or d.is_two_qubit_gate
        is_gate = is_gate or d.is_single_qubit_gate or d.is_noisy_gate
        if not is_gate:
            noisy.append(inst)
            continue
        _check_noiseless_gate(inst, d)

        # A SWAP is a noiseless relabeling, not activity: the marks move with the
        # states, so the SWAP leaves the DEM unchanged.
        if name == "SWAP":
            noisy.append(inst)
            values = [t.qubit_value for t in targets]
            partner = dict(zip(values[::2], values[1::2], strict=True))
            partner |= {b: a for a, b in partner.items()}
            active = {partner.get(q, q) for q in active}
            touched = {partner.get(q, q) for q in touched}
            continue

        if d.produces_measurements:
            noisy.append(name, targets, [params.p_meas] if params.p_meas > 0 else [])
        else:
            noisy.append(name, targets)

        ordered = [t.qubit_value for t in targets]
        qubits = set(ordered)
        touched |= qubits
        tick_has_work = True
        # A plain measurement leaves no state behind; any other gate, the reset half of
        # MR/MRX included, makes its qubits active.
        if d.produces_measurements and not d.is_reset:
            active -= qubits
        else:
            active |= qubits

        if d.is_reset:
            if params.p_reset > 0:
                reset_err = "Z_ERROR" if name.endswith("X") else "X_ERROR"
                noisy.append(reset_err, ordered, params.p_reset)
            if params.p_loss_single > 0:
                noisy.append("I_ERROR", ordered, params.p_loss_single)

        if not d.is_reset and not d.produces_measurements:
            if d.is_two_qubit_gate:
                if params.p_dep_two > 0:
                    noisy.append("DEPOLARIZE2", ordered, params.p_dep_two)
                p_each_atom = (1.0 - params.loss_two_corr) * params.p_loss_two
                p_pair = params.loss_two_corr * params.p_loss_two
                if p_each_atom > 0:
                    noisy.append("I_ERROR", ordered, p_each_atom)
                if p_pair > 0:
                    noisy.append("II_ERROR", ordered, p_pair)
            elif d.is_single_qubit_gate:
                if params.p_dep_single > 0:
                    noisy.append("DEPOLARIZE1", ordered, params.p_dep_single)
                if params.p_loss_single > 0:
                    noisy.append("I_ERROR", ordered, params.p_loss_single)

    return noisy, active


def _find_last_top_level_meas(circuit: stim.Circuit, p_data_meas: float) -> int:
    """
    Return the position of the last top-level measurement instruction, taken as the
    final data readout, or -1 when there is none.

    Raises:
        ValueError: When a `REPEAT` block holds later measurements and either
            `p_data_meas > 0` or a top-level measurement precedes the block.

    """
    last_meas_pos = -1
    last_repeat_meas_pos = -1
    for pos, inst in enumerate(circuit):
        if isinstance(inst, stim.CircuitRepeatBlock):
            if inst.body_copy().num_measurements:
                last_repeat_meas_pos = pos
            continue
        try:
            if stim.gate_data(inst.name).produces_measurements:
                last_meas_pos = pos
        except KeyError:
            continue
    if last_repeat_meas_pos > last_meas_pos and (p_data_meas > 0 or last_meas_pos >= 0):
        raise ValueError(
            "the final data readout (which takes p_data_meas) must be the last "
            "top-level measurement instruction, but the circuit's last "
            "measurements sit inside a REPEAT block; flatten the circuit or "
            "move the final data readout out of the block"
        )
    return last_meas_pos


def _set_final_readout_noise(circuit: stim.Circuit, p: float) -> stim.Circuit:
    """
    Return a copy of `circuit` whose final data readout has flip probability `p`
    instead of `p_meas`, or no flip argument when `p` is 0.

    Raises:
        ValueError: As `_find_last_top_level_meas`.

    """
    last_meas_pos = _find_last_top_level_meas(circuit, p)
    if last_meas_pos < 0:
        return circuit.copy()

    out = stim.Circuit()
    for pos, inst in enumerate(circuit):
        if pos == last_meas_pos:
            if p > 0:
                out.append(inst.name, inst.targets_copy(), [p])
            else:
                out.append(inst.name, inst.targets_copy())
        else:
            out.append(inst)
    return out


def inject_noise_atomic(
    circuit: stim.Circuit,
    params: AtomicNoiseParams,
) -> stim.Circuit:
    """
    Inject the neutral-atom noise channels of `params` into a noiseless circuit.
    Measurements take `p_meas`, except the final data readout (the last top-level
    measurement instruction), which takes `p_data_meas`. Each `TICK` closing a time
    step with gates adds idle noise on the active qubits no gate acted on. A qubit is
    active from any gate on it until a plain measurement (`M`, `MX`). `SWAP` is a
    noiseless relabeling.

    Args:
        circuit: Noiseless circuit of plain-target resets, plain measurements,
            unitaries, `TICK`, `REPEAT` and annotations.
        params: The channel probabilities.

    Returns:
        A new noisy circuit with the same measurements, detectors and observables.

    Raises:
        ValueError: When `circuit` holds noise, flip arguments, product measurements
            or non-plain targets, or when a `REPEAT` block prevents consistent idle
            or final-readout noise.

    """
    noisy, _ = _inject_noise_to_block(circuit, params, set())
    return _set_final_readout_noise(noisy, params.p_data_meas)
