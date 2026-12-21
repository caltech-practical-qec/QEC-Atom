"""
Both stream samplers driven by a hand-written `FullShotContext`: a distance-3
repetition-code Z memory whose circuit and tables are written out here, without the
builder or `FullShotContext.from_circuit`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.codes import repetition_code
from qec_atom.data.window_data import StreamedWindow, WindowKind
from qec_atom.experiment import (
    NO_CODE,
    AncillaInfo,
    DetectorInfo,
    FullShotContext,
    MemoryCircuitParams,
    QubitRole,
    ReadoutInfo,
    WindowContext,
)
from qec_atom.simulation.stream_sampler import StreamDEMSampler, StreamTableauSampler

from .conftest import detector_sampler_marginals, marginal_gap

#: Physical error rate of every channel of the hand-written circuit.
P = 0.02
TEMPLATE_ROUNDS = 6
STREAM_ROUNDS = 10
SHOTS = 20_000
DATA = (0, 1, 2)
ANCILLAS = (3, 4)


def repetition_memory(rounds: int) -> stim.Circuit:
    """
    The repetition-code Z memory with ancillas 3 and 4 and observable 0 on data qubit 2.

    The reset noise sets round 1 apart from the later rounds, so the parse gives it its
    own prologue, as it does for the builder circuits.
    """
    qubits = " ".join(map(str, DATA + ANCILLAS))
    circuit = stim.Circuit(f"R {qubits}\nX_ERROR({P}) {qubits}")
    for round_ in range(1, rounds + 1):
        circuit += stim.Circuit(
            f"""
            DEPOLARIZE1({P}) 0 1 2
            CX 0 3 1 4
            CX 1 3 2 4
            X_ERROR({P}) 3 4
            MR 3 4
            """
        )
        for check in (0, 1):
            targets = [stim.target_rec(-2 + check)]
            if round_ > 1:
                targets.append(stim.target_rec(-4 + check))
            circuit.append("DETECTOR", targets, [check + 0.5, 0, round_, 1])
    circuit += stim.Circuit(f"X_ERROR({P}) 0 1 2\nM 0 1 2")
    for check in (0, 1):
        targets = [stim.target_rec(-3 + check), stim.target_rec(-2 + check)]
        targets.append(stim.target_rec(-5 + check))
        circuit.append("DETECTOR", targets, [check + 0.5, 0, rounds + 1, 1])
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return circuit


def repetition_context(rounds: int) -> FullShotContext:
    """The tables of `repetition_memory(rounds)`, written out by hand."""
    readout = tuple(2 * rounds + q for q in DATA)
    detectors = []
    ancillas = []
    for round_ in range(1, rounds + 1):
        for check in (0, 1):
            meas = 2 * (round_ - 1) + check
            previous = (meas - 2,) if round_ > 1 else ()
            detectors.append(DetectorInfo(round_, "Z", check, (*previous, meas)))
            ancillas.append(AncillaInfo(meas, round_, "Z", check))
    for check in (0, 1):
        last = 2 * (rounds - 1) + check
        meas = tuple(sorted((last, readout[check], readout[check + 1])))
        detectors.append(DetectorInfo(rounds + 1, "Z", check, meas))
    roles = [QubitRole(kind="data", index=q, code_index=0) for q in DATA]
    roles += [QubitRole(kind="z_ancilla", index=c, code_index=NO_CODE) for c in (0, 1)]
    return FullShotContext(
        code=repetition_code(3),
        params=MemoryCircuitParams(memory_basis="Z", num_rounds=rounds),
        circuit=repetition_memory(rounds),
        qubit_roles=tuple(roles),
        detectors=tuple(detectors),
        ancillas=tuple(ancillas),
        readouts=(ReadoutInfo("final", rounds + 1, "Z", DATA, readout),),
        observables=((readout[-1],),),
    )


def committed(
    items: list[StreamedWindow], layouts: tuple, width: int, prologue: int
) -> npt.NDArray[np.bool_]:
    """Concatenate the detector columns each window commits, in stream order."""
    parts = []
    for item, layout in zip(items, layouts, strict=True):
        values = np.asarray(item.inputs.det_values)
        if layout.kind is WindowKind.PROLOGUE:
            parts.append(values[:, :prologue])
        elif layout.kind is WindowKind.BODY:
            parts.append(values[:, :width])
        else:
            parts.append(values)
    return np.concatenate(parts, axis=1)


@pytest.fixture(scope="module")
def context() -> WindowContext:
    template = repetition_context(TEMPLATE_ROUNDS)
    template.validate()
    return WindowContext.build(
        template, num_rounds=STREAM_ROUNDS, unit_rounds=1, unit_offset=1
    )


def test_the_hand_written_tables_validate_against_the_circuit() -> None:
    repetition_context(TEMPLATE_ROUNDS).validate()


@pytest.mark.parametrize("sampler_kind", ["dem", "tableau"])
def test_both_stream_samplers_match_stim_on_the_hand_written_memory(
    context: WindowContext, sampler_kind: str
) -> None:
    sampler: StreamDEMSampler | StreamTableauSampler
    if sampler_kind == "dem":
        sampler = StreamDEMSampler(
            context, commit_units=1, buffer_units=1, num_shots=SHOTS, seed=31
        )
    else:
        sampler = StreamTableauSampler(
            context, commit_units=1, buffer_units=1, num_shots=SHOTS, seed=31
        )
    items = list(sampler)
    structure = context.structure
    got = committed(
        items,
        sampler.layouts,
        structure.body.num_detectors,
        structure.prologue.num_detectors,
    )
    truth = repetition_memory(STREAM_ROUNDS)
    want_det, want_obs = detector_sampler_marginals(truth, SHOTS, "raw", seed=32)
    target = items[-1].target
    assert target is not None
    assert got.shape == want_det.shape
    assert np.all(marginal_gap(got, want_det) < 5)
    assert np.all(marginal_gap(np.asarray(target.obs), want_obs) < 5)
