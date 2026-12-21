"""
The fixed-point check: one body block must map the noiseless state at the end of the
prologue to itself, so that the reference record of a stream repeats per body unit
and the per-block baselines hold at every body count.
"""

from __future__ import annotations

import stim

from qec_atom.unit_structure.types import CircuitTiling

#: Measurement gates the check can force, and the basis each one measures in.
_FORCEABLE = {
    "M": "z",
    "MZ": "z",
    "MR": "z",
    "MRZ": "z",
    "MX": "x",
    "MRX": "x",
    "MY": "y",
    "MRY": "y",
}


def _run_noiseless(simulator: stim.TableauSimulator, circuit: stim.Circuit) -> None:
    """
    Run `circuit` on `simulator` without its noise and loss channels, every random
    measurement outcome forced to 0 as `reference_sample()` does.

    Raises:
        ValueError: For a measurement gate other than the single-qubit ones in
            `_FORCEABLE` (`MPP`, two-qubit measurements), whose outcome the check
            cannot force.

    """
    for inst in circuit.flattened():
        name = inst.name
        basis = _FORCEABLE.get(name)
        if basis is not None:
            peek = getattr(simulator, f"peek_{basis}")
            postselect = getattr(simulator, f"postselect_{basis}")
            targets = inst.targets_copy()
            for target in targets:
                if peek(target.value) == 0:
                    postselect(target.value, desired_value=False)
            simulator.do(stim.CircuitInstruction(name, targets))
            continue
        data = stim.gate_data(name)
        if data.produces_measurements:
            raise ValueError(
                f"the template circuit measures with {name}, whose random outcomes "
                "the fixed-point check cannot force to 0; only single-qubit "
                f"measurements ({', '.join(sorted(_FORCEABLE))}) are supported."
            )
        if data.is_noisy_gate:
            continue
        simulator.do(inst)


def check_fixed_point(tiling: CircuitTiling) -> None:
    """
    Check that one body block maps the noiseless state at the end of the prologue to
    itself, comparing `canonical_stabilizers()` before and after it.

    Every body unit and the epilogue then start from that state, so the reference
    record of a stream with `k` body units is the prologue's slice, `k` copies of
    the body's and the epilogue's. The check is sufficient, not necessary.

    Raises:
        ValueError: When the body changes the noiseless state, or for a measurement
            the check cannot force (see `_run_noiseless`).

    """
    simulator = stim.TableauSimulator()
    simulator.set_num_qubits(tiling.num_qubits)
    _run_noiseless(simulator, tiling.prologue.circuit)
    before = simulator.canonical_stabilizers()
    _run_noiseless(simulator, tiling.body.circuit)
    if simulator.canonical_stabilizers() != before:
        raise ValueError(
            "the body changes the noiseless state, so the reference record depends "
            "on the body count: one body block does not map the noiseless state at "
            "the end of the prologue to itself, and per-block baselines would be "
            "wrong at other round counts."
        )
