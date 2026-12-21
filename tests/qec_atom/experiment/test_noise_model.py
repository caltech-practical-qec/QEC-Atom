"""
Tests of `AtomicNoiseParams` and `inject_noise_atomic`.
"""

import pathlib

import numpy
import pytest
import stim

from qec_atom.codes import steane
from qec_atom.experiment.memory_circuit import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from ..memory_params import memory_params


def instruction_names(circuit: stim.Circuit) -> list[str]:
    names = []
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            names.extend(instruction_names(inst.body_copy()))
        else:
            names.append(inst.name)
    return names


def noise_channels(circuit: stim.Circuit) -> list[tuple[str, list[float], list[int]]]:
    """
    Return `(name, args, targets)` of every noise channel, measurement flips excluded.
    """
    result = []
    for inst in circuit.flattened():
        if stim.gate_data(inst.name).is_noisy_gate and not inst.name.startswith("M"):
            result.append((
                inst.name,
                inst.gate_args_copy(),
                [t.qubit_value for t in inst.targets_copy()],
            ))
    return result


def find_instructions(circuit: stim.Circuit, name: str) -> list[stim.CircuitInstruction]:
    result = []
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            result.extend(find_instructions(inst.body_copy(), name))
        elif inst.name == name:
            result.append(inst)
    return result


class TestAtomicNoiseParams:
    def test_default_fields_are_zero(self):
        params = AtomicNoiseParams()
        assert params.p_reset == 0.0
        assert params.p_meas == 0.0
        assert params.p_data_meas == 0.0
        assert params.p_dep_single == 0.0
        assert params.p_dep_two == 0.0
        assert params.p_dep_idle == 0.0
        assert params.p_loss_idle == 0.0
        assert params.p_loss_single == 0.0
        assert params.p_loss_two == 0.0

    def test_loss_two_corr_defaults_to_half(self):
        assert AtomicNoiseParams().loss_two_corr == pytest.approx(0.5)

    @pytest.mark.parametrize("value", [-0.1, 1.1])
    def test_loss_two_corr_outside_unit_interval_raises(self, value: float):
        with pytest.raises(ValueError, match="loss_two_corr"):
            AtomicNoiseParams(loss_two_corr=value)

    def test_frozen(self):
        params = AtomicNoiseParams(p_reset=0.01)
        with pytest.raises((AttributeError, TypeError)):
            params.p_reset = 0.02  # type: ignore[misc]

    def test_explicit_construction(self):
        params = AtomicNoiseParams(p_reset=0.1, p_meas=0.2, p_dep_two=0.3)
        assert params.p_reset == pytest.approx(0.1)
        assert params.p_meas == pytest.approx(0.2)
        assert params.p_dep_two == pytest.approx(0.3)


class TestResetNoise:
    def test_R_gets_X_ERROR(self):
        circuit = stim.Circuit("R 0")
        params = AtomicNoiseParams(p_reset=0.01)
        noisy = inject_noise_atomic(circuit, params)
        names = instruction_names(noisy)
        assert names.index("X_ERROR") > names.index("R")

    def test_RZ_gets_X_ERROR(self):
        circuit = stim.Circuit("RZ 0")
        params = AtomicNoiseParams(p_reset=0.01)
        noisy = inject_noise_atomic(circuit, params)
        names = instruction_names(noisy)
        assert "X_ERROR" in names

    def test_RX_gets_Z_ERROR_not_X_ERROR(self):
        circuit = stim.Circuit("RX 0")
        params = AtomicNoiseParams(p_reset=0.01)
        noisy = inject_noise_atomic(circuit, params)
        names = instruction_names(noisy)
        assert "Z_ERROR" in names
        assert "X_ERROR" not in names

    def test_RY_gets_X_ERROR_only(self):
        circuit = stim.Circuit("RY 0")
        params = AtomicNoiseParams(p_reset=0.01)
        noisy = inject_noise_atomic(circuit, params)
        names = instruction_names(noisy)
        assert "X_ERROR" in names
        assert "Z_ERROR" not in names

    @pytest.mark.parametrize("gate", ["R", "RX", "RY", "MR", "MRZ", "MRX", "MRY"])
    def test_reset_gets_I_ERROR_when_p_loss_single_set(self, gate: str):
        circuit = stim.Circuit(f"{gate} 0\nTICK\nM 9")
        params = AtomicNoiseParams(p_loss_single=0.02)
        noisy = inject_noise_atomic(circuit, params)
        i_errs = find_instructions(noisy, "I_ERROR")
        assert len(i_errs) == 1
        assert i_errs[0].gate_args_copy() == pytest.approx([0.02])
        assert [t.qubit_value for t in i_errs[0].targets_copy()] == [0]

    @pytest.mark.parametrize(("split", "fused"), [("M 0\nR 0", "MR 0"), ("MX 0\nRX 0", "MRX 0")])
    def test_measure_then_reset_injects_the_same_noise_as_the_fused_gate(
        self, split: str, fused: str
    ):
        params = AtomicNoiseParams(
            p_reset=0.01,
            p_meas=0.02,
            p_dep_single=0.03,
            p_dep_idle=0.04,
            p_loss_single=0.05,
            p_loss_idle=0.06,
        )
        tail = "\nTICK\nH 1\nTICK\nM 0 1"
        split_noisy = inject_noise_atomic(stim.Circuit(f"R 0 1\nTICK\n{split}{tail}"), params)
        fused_noisy = inject_noise_atomic(stim.Circuit(f"R 0 1\nTICK\n{fused}{tail}"), params)
        assert noise_channels(split_noisy) == noise_channels(fused_noisy)


class TestSingleQubitNoise:
    def test_H_gets_DEPOLARIZE1(self):
        circuit = stim.Circuit("H 0")
        params = AtomicNoiseParams(p_dep_single=0.01)
        noisy = inject_noise_atomic(circuit, params)
        names = instruction_names(noisy)
        assert "DEPOLARIZE1" in names
        assert "DEPOLARIZE2" not in names

    def test_H_no_DEPOLARIZE1_when_p_dep_single_zero(self):
        circuit = stim.Circuit("H 0")
        params = AtomicNoiseParams(p_dep_single=0.0)
        noisy = inject_noise_atomic(circuit, params)
        assert "DEPOLARIZE1" not in instruction_names(noisy)

    def test_H_gets_I_ERROR_when_p_loss_single_set(self):
        circuit = stim.Circuit("H 0")
        params = AtomicNoiseParams(p_loss_single=0.02)
        noisy = inject_noise_atomic(circuit, params)
        assert "I_ERROR" in instruction_names(noisy)


class TestTwoQubitNoise:
    def test_CX_gets_DEPOLARIZE2(self):
        circuit = stim.Circuit("CX 0 1")
        params = AtomicNoiseParams(p_dep_two=0.01)
        noisy = inject_noise_atomic(circuit, params)
        assert "DEPOLARIZE2" in instruction_names(noisy)

    def test_CZ_gets_DEPOLARIZE2(self):
        circuit = stim.Circuit("CZ 0 1")
        params = AtomicNoiseParams(p_dep_two=0.01)
        noisy = inject_noise_atomic(circuit, params)
        assert "DEPOLARIZE2" in instruction_names(noisy)

    def test_CX_has_no_loss_when_only_p_loss_single_set(self):
        circuit = stim.Circuit("CX 0 1")
        params = AtomicNoiseParams(p_loss_single=0.02)
        noisy = inject_noise_atomic(circuit, params)
        assert noise_channels(noisy) == []

    def test_CX_splits_p_loss_two_by_loss_two_corr(self):
        circuit = stim.Circuit("CX 0 1")
        params = AtomicNoiseParams(p_loss_two=0.02, loss_two_corr=0.25)
        noisy = inject_noise_atomic(circuit, params)
        channels = noise_channels(noisy)
        assert [(name, targets) for name, _, targets in channels] == [
            ("I_ERROR", [0, 1]),
            ("II_ERROR", [0, 1]),
        ]
        assert channels[0][1] == pytest.approx([0.015])
        assert channels[1][1] == pytest.approx([0.005])

    def test_CX_default_loss_two_corr_splits_evenly(self):
        circuit = stim.Circuit("CX 0 1")
        params = AtomicNoiseParams(p_loss_two=0.02)
        noisy = inject_noise_atomic(circuit, params)
        assert [args for _, args, _ in noise_channels(noisy)] == [
            pytest.approx([0.01]),
            pytest.approx([0.01]),
        ]

    def test_CX_no_II_ERROR_when_loss_two_corr_zero(self):
        circuit = stim.Circuit("CX 0 1")
        params = AtomicNoiseParams(p_loss_two=0.02, loss_two_corr=0.0)
        noisy = inject_noise_atomic(circuit, params)
        channels = noise_channels(noisy)
        assert [name for name, _, _ in channels] == ["I_ERROR"]
        assert channels[0][1] == pytest.approx([0.02])

    def test_CX_no_I_ERROR_when_loss_two_corr_one(self):
        circuit = stim.Circuit("CX 0 1")
        params = AtomicNoiseParams(p_loss_two=0.02, loss_two_corr=1.0)
        noisy = inject_noise_atomic(circuit, params)
        channels = noise_channels(noisy)
        assert [name for name, _, _ in channels] == ["II_ERROR"]
        assert channels[0][1] == pytest.approx([0.02])

    def test_CX_no_loss_when_p_loss_two_zero(self):
        circuit = stim.Circuit("CX 0 1")
        params = AtomicNoiseParams(p_dep_two=0.01, loss_two_corr=0.5)
        noisy = inject_noise_atomic(circuit, params)
        assert "II_ERROR" not in instruction_names(noisy)
        assert "I_ERROR" not in instruction_names(noisy)

    def test_single_and_two_qubit_loss_are_independent(self):
        circuit = stim.Circuit("R 0 1\nTICK\nH 0\nTICK\nCX 0 1")
        params = AtomicNoiseParams(p_loss_single=0.001, p_loss_two=0.004)
        noisy = inject_noise_atomic(circuit, params)
        assert [(name, args, targets) for name, args, targets in noise_channels(noisy)] == [
            ("I_ERROR", pytest.approx([0.001]), [0, 1]),
            ("I_ERROR", pytest.approx([0.001]), [0]),
            ("I_ERROR", pytest.approx([0.002]), [0, 1]),
            ("II_ERROR", pytest.approx([0.002]), [0, 1]),
        ]


class TestMeasurementNoise:
    @pytest.mark.parametrize("gate", ["M", "MZ", "MX", "MY"])
    def test_measurement_flip_prob_in_gate_args(self, gate: str):
        circuit = stim.Circuit(f"{gate} 0\nTICK\nM 9")
        params = AtomicNoiseParams(p_meas=0.01)
        noisy = inject_noise_atomic(circuit, params)
        meas_instrs = [
            inst for inst in noisy
            if not isinstance(inst, stim.CircuitRepeatBlock) and inst.name.startswith("M")
        ]
        assert len(meas_instrs) == 2
        assert meas_instrs[0].gate_args_copy() == pytest.approx([0.01])
        assert "X_ERROR" not in instruction_names(noisy)

    def test_MR_meas_noise_in_gate_args_reset_noise_after(self):
        circuit = stim.Circuit("MR 0\nTICK\nM 9")
        params = AtomicNoiseParams(p_meas=0.01, p_reset=0.02)
        noisy = inject_noise_atomic(circuit, params)
        names = instruction_names(noisy)
        mr_instrs = [
            inst for inst in noisy
            if not isinstance(inst, stim.CircuitRepeatBlock) and inst.name == "MR"
        ]
        assert len(mr_instrs) == 1
        assert mr_instrs[0].gate_args_copy() == pytest.approx([0.01])
        x_indices = [i for i, n in enumerate(names) if n == "X_ERROR"]
        mr_index = names.index("MR")
        assert x_indices, "MR should get its reset noise"
        assert all(i > mr_index for i in x_indices), "X_ERROR should only appear after MR"

    def test_no_meas_noise_when_p_meas_zero(self):
        circuit = stim.Circuit("M 0")
        params = AtomicNoiseParams(p_meas=0.0)
        noisy = inject_noise_atomic(circuit, params)
        meas_instrs = [
            inst for inst in noisy
            if not isinstance(inst, stim.CircuitRepeatBlock) and inst.name.startswith("M")
        ]
        assert meas_instrs[0].gate_args_copy() == []


def _top_level_meas(circuit: stim.Circuit) -> list[stim.CircuitInstruction]:
    return [
        inst for inst in circuit
        if not isinstance(inst, stim.CircuitRepeatBlock)
        and stim.gate_data(inst.name).produces_measurements
    ]


def _repeat_body_meas(circuit: stim.Circuit) -> list[stim.CircuitInstruction]:
    """
    Return the `MR` instructions inside the top-level `REPEAT` blocks.
    """
    out: list[stim.CircuitInstruction] = []
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            out.extend(find_instructions(inst.body_copy(), "MR"))
    return out


_MEMORY_CIRCUIT = stim.Circuit("""
    R 0 1 2
    REPEAT 2 {
        MR 1
    }
    M 0 1 2
""")


_DET_OBS_CIRCUIT = stim.Circuit("""
    R 0 1 2
    CX 0 1
    M(0.01) 1
    DETECTOR rec[-1]
    M(0.01) 0 2
    DETECTOR(1) rec[-1] rec[-3]
    DETECTOR(2) rec[-2]
    OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]
""")


def _insert_pauli_before_final_readout(
    circuit: stim.Circuit, name: str
) -> stim.Circuit:
    """
    Return a copy of `circuit` with `name(1.0)` on every target of the last top-level
    measurement instruction, just before it.
    """
    positions = [
        pos
        for pos, inst in enumerate(circuit)
        if isinstance(inst, stim.CircuitInstruction)
        and stim.gate_data(inst.name).produces_measurements
    ]
    final = circuit[positions[-1]]
    targets = [t.qubit_value for t in final.targets_copy() if t.is_qubit_target]
    out = stim.Circuit()
    for pos, inst in enumerate(circuit):
        if pos == positions[-1]:
            out.append(name, targets, [1.0])
        out.append(inst)
    return out

def _rec_offsets(inst: stim.CircuitInstruction) -> list[int]:
    return [t.value for t in inst.targets_copy() if t.is_measurement_record_target]


class TestDataMeasNoise:
    def test_default_p_data_meas_gives_single_noiseless_final_block(self):
        """
        With the default `p_data_meas` the final data readout stays one noiseless `M`.
        """
        params = AtomicNoiseParams(p_meas=0.01)
        noisy = inject_noise_atomic(_MEMORY_CIRCUIT, params)
        assert noisy.num_measurements == _MEMORY_CIRCUIT.num_measurements
        meas = _top_level_meas(noisy)
        assert meas[-1].name == "M"
        assert meas[-1].gate_args_copy() == []

    def test_ancilla_meas_keep_p_meas(self):
        params = AtomicNoiseParams(p_meas=0.01)
        noisy = inject_noise_atomic(_MEMORY_CIRCUIT, params)
        for mr in _repeat_body_meas(noisy):
            assert mr.gate_args_copy() == pytest.approx([0.01])

    def test_final_meas_takes_p_data_meas_without_a_new_layer(self):
        params = AtomicNoiseParams(p_meas=0.01, p_data_meas=0.02)
        noisy = inject_noise_atomic(_MEMORY_CIRCUIT, params)
        assert noisy.num_measurements == _MEMORY_CIRCUIT.num_measurements
        meas = _top_level_meas(noisy)
        assert meas[-1].gate_args_copy() == pytest.approx([0.02])

    def test_p_data_meas_independent_of_p_meas(self):
        params = AtomicNoiseParams(p_meas=0.0, p_data_meas=0.02)
        noisy = inject_noise_atomic(_MEMORY_CIRCUIT, params)
        for mr in _repeat_body_meas(noisy):
            assert mr.gate_args_copy() == []
        meas = _top_level_meas(noisy)
        assert meas[-1].gate_args_copy() == pytest.approx([0.02])


class TestIdlingNoise:
    def _idle_circuit(self) -> stim.Circuit:
        return stim.Circuit("""
            H 0 1
            TICK
            H 0
            TICK
        """)

    def test_idle_depolarize1_injected(self):
        circuit = self._idle_circuit()
        params = AtomicNoiseParams(p_dep_single=0.001, p_dep_idle=0.005)
        noisy = inject_noise_atomic(circuit, params)
        depol = find_instructions(noisy, "DEPOLARIZE1")
        idle_targets = [
            t.qubit_value
            for inst in depol
            for t in inst.targets_copy()
        ]
        assert 1 in idle_targets

    def test_idle_I_ERROR_injected(self):
        circuit = self._idle_circuit()
        params = AtomicNoiseParams(p_dep_single=0.001, p_loss_idle=0.003)
        noisy = inject_noise_atomic(circuit, params)
        i_errs = find_instructions(noisy, "I_ERROR")
        idle_targets = [
            t.qubit_value
            for inst in i_errs
            for t in inst.targets_copy()
        ]
        assert 1 in idle_targets

    def test_idle_depol_and_idle_loss_are_independent(self):
        circuit = self._idle_circuit()
        params = AtomicNoiseParams(p_dep_single=0.0, p_loss_idle=0.003, p_dep_idle=0.0)
        noisy = inject_noise_atomic(circuit, params)
        names = instruction_names(noisy)
        assert "I_ERROR" in names
        depol = find_instructions(noisy, "DEPOLARIZE1")
        idle_targets = [
            t.qubit_value
            for inst in depol
            for t in inst.targets_copy()
        ]
        assert 1 not in idle_targets

    def test_no_idle_noise_when_both_zero(self):
        circuit = self._idle_circuit()
        params = AtomicNoiseParams(p_dep_single=0.0, p_dep_idle=0.0, p_loss_idle=0.0)
        noisy = inject_noise_atomic(circuit, params)
        depol = find_instructions(noisy, "DEPOLARIZE1")
        idle_targets = [
            t.qubit_value
            for inst in depol
            for t in inst.targets_copy()
        ]
        assert 1 not in idle_targets


class TestRepeatBlocks:
    def test_noise_in_repeat_body(self):
        """
        Gates inside a `REPEAT` body receive their channels.
        """
        circuit = stim.Circuit("""
            REPEAT 5 {
                CX 0 1
                TICK
                M 0
            }
        """)
        params = AtomicNoiseParams(p_dep_two=0.01, p_meas=0.01)
        noisy = inject_noise_atomic(circuit, params)
        names = instruction_names(noisy)
        assert "DEPOLARIZE2" in names
        assert "I_ERROR" not in names

    def test_repeat_count_preserved(self):
        circuit = stim.Circuit("REPEAT 7 { CX 0 1\nTICK\n }")
        params = AtomicNoiseParams(p_dep_two=0.01)
        noisy = inject_noise_atomic(circuit, params)
        counts = [
            inst.repeat_count
            for inst in noisy
            if isinstance(inst, stim.CircuitRepeatBlock)
        ]
        assert counts == [7]


_UNIFORM_PARAMS = AtomicNoiseParams(
    p_reset=0.01,
    p_meas=0.01,
    p_data_meas=0.01,
    p_dep_single=0.01,
    p_dep_two=0.01,
    p_dep_idle=0.01,
    p_loss_idle=0.01,
    p_loss_single=0.01,
    p_loss_two=0.01,
)

class TestRepeatIdleNoiseAlignment:

    def _repeat_circuit(self) -> stim.Circuit:
        return stim.Circuit("""
            R 0 1 2
            TICK
            REPEAT 3 {
                H 0
                TICK
                CX 0 1
                TICK
                MR 0
                DETECTOR rec[-1]
                TICK
            }
            M 1 2
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)

    def test_repeat_injection_matches_flat_injection(self):
        circuit = self._repeat_circuit()
        from_repeat = inject_noise_atomic(circuit, _UNIFORM_PARAMS).flattened()
        from_flat = inject_noise_atomic(
            circuit.flattened(), _UNIFORM_PARAMS
        ).flattened()
        assert from_repeat == from_flat

    def test_first_body_time_step_gets_idle_noise(self):
        """
        The first time step of a `REPEAT` body receives idle noise on the idle qubits.
        """
        noisy = inject_noise_atomic(
            self._repeat_circuit(), AtomicNoiseParams(p_dep_idle=0.01)
        )
        body = next(
            inst.body_copy()
            for inst in noisy
            if isinstance(inst, stim.CircuitRepeatBlock)
        )
        first_tick = next(
            i for i, inst in enumerate(body) if inst.name == "TICK"
        )
        depol_targets = [
            t.qubit_value
            for inst in list(body)[:first_tick]
            if inst.name == "DEPOLARIZE1"
            for t in inst.targets_copy()
        ]
        assert 1 in depol_targets and 2 in depol_targets

    def test_raises_when_body_has_work_after_last_tick(self):
        circuit = stim.Circuit("""
            R 0
            TICK
            REPEAT 2 {
                H 0
                TICK
                M 0
            }
        """)
        with pytest.raises(ValueError, match="TICK"):
            inject_noise_atomic(circuit, AtomicNoiseParams(p_dep_idle=0.01))

    def test_raises_when_repeat_not_at_tick_boundary(self):
        circuit = stim.Circuit("""
            R 0
            REPEAT 2 {
                H 0
                TICK
            }
            M 0
        """)
        with pytest.raises(ValueError, match="TICK"):
            inject_noise_atomic(circuit, AtomicNoiseParams(p_loss_idle=0.01))

    def test_no_validation_without_idle_noise(self):
        circuit = stim.Circuit("""
            R 0
            REPEAT 2 {
                H 0
                TICK
                M 0
            }
        """)
        noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_dep_single=0.01))
        assert "DEPOLARIZE1" in instruction_names(noisy)

    @pytest.mark.slow
    def test_gross144_memory_circuit_wrapped_in_repeat_matches_flat(self):
        """
        Wrapping two rounds of the gross code memory in a `REPEAT` block leaves the
        flattened noisy circuit unchanged.
        """
        from qec_atom.codes import CSSCode
        from qec_atom.experiment.memory_circuit import build_memory_circuit

        code_path = (
            pathlib.Path(__file__).resolve().parents[3] / "data" / "codes" / "gross_144_12_12.npz"
        )
        if not code_path.exists():
            pytest.skip(f"code file not found: {code_path}")
        built = build_memory_circuit(CSSCode.load(code_path), memory_params("X", rounds=4))
        flat = stim.Circuit()
        for inst in built:
            if inst.name == "DETECTOR":
                flat.append("DETECTOR", inst.targets_copy(), [])
            else:
                flat.append(inst)
        instructions = list(flat)
        ancz = set(range(144 + 72, 144 + 144))
        closing_ticks = []
        for i, inst in enumerate(instructions):
            if (
                isinstance(inst, stim.CircuitInstruction)
                and inst.name == "M"
                and {t.value for t in inst.targets_copy()} >= ancz
            ):
                closing_ticks.append(
                    next(j for j in range(i, len(instructions)) if instructions[j].name == "TICK")
                )
        assert len(closing_ticks) == 4, closing_ticks
        start, mid, end = (k + 1 for k in closing_ticks[:3])
        body = stim.Circuit()
        for inst in instructions[start:mid]:
            body.append(inst)
        repeat = stim.Circuit()
        for inst in instructions[:start]:
            repeat.append(inst)
        repeat.append(stim.CircuitRepeatBlock(2, body))
        for inst in instructions[end:]:
            repeat.append(inst)
        assert repeat.flattened() == flat
        from_repeat = inject_noise_atomic(repeat, _UNIFORM_PARAMS).flattened()
        from_flat = inject_noise_atomic(flat, _UNIFORM_PARAMS).flattened()
        assert from_repeat == from_flat


class TestZeroParams:
    def test_zero_params_no_noise_instructions(self):
        circuit = stim.Circuit("""
            R 0
            H 0 1
            CX 0 1
            TICK
            M 0 1
        """)
        params = AtomicNoiseParams()
        noisy = inject_noise_atomic(circuit, params)
        noise_names = {
            "X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "I_ERROR", "II_ERROR"
        }
        found = set(instruction_names(noisy)) & noise_names
        assert found == set()


def _depolarize_targets(circuit: stim.Circuit) -> list[list[int]]:
    return [
        sorted(t.value for t in inst.targets_copy())
        for inst in find_instructions(circuit, "DEPOLARIZE1")
    ]


class TestMeasuredQubitsAreInactive:
    params = AtomicNoiseParams(p_dep_idle=0.01)

    def test_measured_not_reset_qubit_gets_no_idle_noise_until_reset(self):
        circuit = stim.Circuit(
            "R 0 1\nTICK\nM 0\nTICK\nH 1\nTICK\nH 1\nTICK\nR 0\nTICK\nH 1\nTICK"
        )
        noisy = inject_noise_atomic(circuit, self.params)
        assert _depolarize_targets(noisy) == [[1], [1], [0]]

    def test_cx_on_inactive_qubit_reactivates_it(self):
        circuit = stim.Circuit("R 0 1\nTICK\nM 0\nTICK\nCX 0 1\nTICK\nH 1\nTICK")
        noisy = inject_noise_atomic(circuit, self.params)
        assert _depolarize_targets(noisy) == [[1], [0]]

    def test_measure_reset_keeps_qubit_active(self):
        circuit = stim.Circuit("R 0 1\nTICK\nMR 0\nTICK\nH 1\nTICK")
        noisy = inject_noise_atomic(circuit, self.params)
        assert _depolarize_targets(noisy) == [[1], [0]]

    @pytest.mark.parametrize("gate", ["MR", "MRX"])
    def test_measure_reset_reactivates_an_inactive_qubit(self, gate):
        circuit = stim.Circuit(
            f"R 0 1\nTICK\nM 1\nTICK\nH 0\nTICK\n{gate} 1\nTICK\nH 0\nTICK"
        )
        noisy = inject_noise_atomic(circuit, self.params)
        assert _depolarize_targets(noisy) == [[0], [0], [1]]

    def test_annotations_do_not_count_as_activity(self):
        circuit = stim.Circuit("R 0 1\nTICK\nQUBIT_COORDS(0, 0) 0\nH 1\nTICK")
        noisy = inject_noise_atomic(circuit, self.params)
        assert _depolarize_targets(noisy) == [[0]]

    def test_a_time_step_holding_only_annotations_adds_no_idle_noise(self):
        circuit = stim.Circuit(
            "R 0 1\nTICK\nMR 0\nTICK\nDETECTOR(0, 0, 0) rec[-1]\n"
            "QUBIT_COORDS(1, 0) 1\nTICK\nH 0 1\nTICK"
        )
        noisy = inject_noise_atomic(circuit, self.params)
        assert _depolarize_targets(noisy) == [[1]]

    def test_idle_loss_follows_the_same_rule(self):
        circuit = stim.Circuit("R 0 1\nTICK\nM 0\nTICK\nH 1\nTICK")
        noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_loss_idle=0.01))
        losses = [
            sorted(t.value for t in inst.targets_copy())
            for inst in find_instructions(noisy, "I_ERROR")
        ]
        assert losses == [[1]]

    def test_untouched_qubit_never_idles(self):
        circuit = stim.Circuit("H 0\nTICK\nH 0\nTICK")
        noisy = inject_noise_atomic(stim.Circuit("QUBIT_COORDS(0, 0) 1\n") + circuit, self.params)
        assert _depolarize_targets(noisy) == []

    @pytest.mark.parametrize("gate", ["R", "RX", "H", "MR", "MRX"])
    def test_first_gate_activates_a_qubit(self, gate):
        circuit = stim.Circuit(f"H 0\nTICK\n{gate} 1\nTICK\nH 0\nTICK")
        noisy = inject_noise_atomic(circuit, self.params)
        assert _depolarize_targets(noisy) == [[0], [1]]

    def test_a_first_plain_measurement_leaves_the_qubit_inactive(self):
        circuit = stim.Circuit("H 0\nTICK\nM 1\nTICK\nH 0\nTICK")
        noisy = inject_noise_atomic(circuit, self.params)
        assert _depolarize_targets(noisy) == [[0]]


class TestRepeatActiveSet:
    params = AtomicNoiseParams(p_dep_idle=0.01)

    def test_body_that_measures_and_resets_matches_flattened_injection(self):
        circuit = stim.Circuit(
            "R 0 1\nTICK\nREPEAT 3 {\nM 0\nTICK\nH 1\nTICK\nR 0\nTICK\n}\nH 0\nTICK"
        )
        noisy = inject_noise_atomic(circuit, self.params)
        flat = inject_noise_atomic(circuit.flattened(), self.params)
        assert noisy.flattened() == flat.flattened()

    def test_body_that_changes_the_active_set_raises(self):
        circuit = stim.Circuit("R 0 1\nTICK\nREPEAT 2 {\nM 0\nTICK\nH 1\nTICK\n}\n")
        with pytest.raises(ValueError, match="active"):
            inject_noise_atomic(circuit, self.params)


class TestFinalReadoutNoise:

    @pytest.mark.parametrize("tele_period", [None, 2])
    def test_readout_noise_reaches_the_observables(self, tele_period):
        circuit = build_memory_circuit(steane(), memory_params("Z", rounds=2, tele_period=tele_period))
        noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_data_meas=0.4))
        det, obs = noisy.compile_detector_sampler(seed=5).sample(
            200, separate_observables=True
        )
        assert det.any()
        assert obs.any()

    @pytest.mark.parametrize("tele_period", [None, 2])
    def test_zero_p_data_meas_leaves_the_readout_noiseless(self, tele_period):
        circuit = build_memory_circuit(steane(), memory_params("Z", rounds=2, tele_period=tele_period))
        noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_data_meas=0.0))
        det, obs = noisy.compile_detector_sampler(seed=5).sample(
            200, separate_observables=True
        )
        assert not det.any()
        assert not obs.any()
        assert _top_level_meas(noisy)[-1].gate_args_copy() == []

    @pytest.mark.parametrize("tele_period", [None, 2])
    @pytest.mark.parametrize("basis", ["X", "Z"])
    def test_a_certain_readout_flip_equals_a_pauli_before_the_readout(
        self, basis, tele_period
    ):
        circuit = build_memory_circuit(steane(), memory_params(basis, rounds=2, tele_period=tele_period))
        pauli = "X_ERROR" if _top_level_meas(circuit)[-1].name == "M" else "Z_ERROR"
        certain = inject_noise_atomic(circuit, AtomicNoiseParams(p_data_meas=1.0))
        equivalent = _insert_pauli_before_final_readout(circuit, pauli)
        got = certain.compile_detector_sampler(seed=1).sample(
            64, separate_observables=True
        )
        want = equivalent.compile_detector_sampler(seed=1).sample(
            64, separate_observables=True
        )
        numpy.testing.assert_array_equal(got[0], want[0])
        numpy.testing.assert_array_equal(got[1], want[1])

    def test_the_rewrite_preserves_repeat_blocks(self):
        params = AtomicNoiseParams(p_meas=0.01, p_data_meas=0.02)
        noisy = inject_noise_atomic(_MEMORY_CIRCUIT, params)
        blocks = [i for i in noisy if isinstance(i, stim.CircuitRepeatBlock)]
        assert [b.repeat_count for b in blocks] == [2]
        for mr in _repeat_body_meas(noisy):
            assert mr.gate_args_copy() == pytest.approx([0.01])
        assert noisy.num_measurements == _MEMORY_CIRCUIT.num_measurements


class TestTeleportationIdleNoise:
    def test_spare_codes_receive_no_idle_noise_before_their_first_reset(self):
        """
        The spare codes receive no idle noise before their first gate.
        """
        from qec_atom.codes import steane
        from qec_atom.experiment.memory_circuit import build_memory_circuit

        circuit = build_memory_circuit(steane(), memory_params("Z", rounds=3, tele_period=2))
        noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_dep_idle=0.01))
        loaded: set[int] = set()
        for inst in noisy.flattened():
            qubits = {t.value for t in inst.targets_copy() if t.is_qubit_target}
            if inst.name == "DEPOLARIZE1":
                assert qubits <= loaded, inst
            elif inst.name != "QUBIT_COORDS":
                loaded |= qubits
        assert loaded == set(range(circuit.num_qubits))

    def test_measured_out_code_instances_receive_no_idle_noise(self):
        """
        Qubits measured without reset receive no idle noise until their next gate.
        """
        from qec_atom.codes import steane
        from qec_atom.experiment.memory_circuit import build_memory_circuit

        circuit = build_memory_circuit(steane(), memory_params("Z", rounds=3, tele_period=2))
        noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_dep_idle=0.01))
        inactive: set[int] = set()
        for inst in noisy.flattened():
            name = inst.name
            qubits = {t.value for t in inst.targets_copy() if t.is_qubit_target}
            if name == "DEPOLARIZE1":
                assert not (qubits & inactive), inst
                continue
            try:
                data = stim.gate_data(name)
            except KeyError:
                continue
            if data.produces_measurements and not data.is_reset:
                inactive |= qubits
            elif data.is_reset or data.is_single_qubit_gate or data.is_two_qubit_gate:
                inactive -= qubits


class TestInputContract:

    params = AtomicNoiseParams(p_meas=0.001, p_dep_two=0.001, p_dep_idle=0.001)

    @pytest.mark.parametrize(
        "line",
        [
            "DEPOLARIZE1(0.01) 0",
            "X_ERROR(0.01) 0",
            "I_ERROR(0.01) 0",
            "HERALDED_ERASE(0.02) 0",
            "HERALDED_PAULI_CHANNEL_1(0.01, 0.01, 0.01, 0.01) 0",
            "M(0.01) 0",
            "MPP X0*X1",
            "CX rec[-1] 1",
            "CX sweep[0] 1",
            "M !0",
        ],
        ids=["dep1", "x_error", "loss", "heralded_erase", "heralded_pauli",
             "noisy_meas", "mpp", "rec_target", "sweep_target", "inverted_target"],
    )
    def test_refuses_noise_channels_and_non_plain_instructions(self, line):
        circuit = stim.Circuit(f"R 0 1\nTICK\nM 0\nTICK\n{line}\nTICK\nM 0 1")
        with pytest.raises(ValueError, match="noiseless"):
            inject_noise_atomic(circuit, self.params)

    def test_refuses_inside_repeat_blocks_too(self):
        circuit = stim.Circuit("R 0\nTICK\nREPEAT 2 {\nDEPOLARIZE1(0.01) 0\nTICK\n}\nM 0")
        with pytest.raises(ValueError, match="noiseless"):
            inject_noise_atomic(circuit, self.params)

    def test_accepts_the_builder_gate_set_and_annotations(self):
        circuit = stim.Circuit(
            "QUBIT_COORDS(0, 0) 0\nR 0 1\nRX 2\nTICK\nH 0\nCX 0 1\nTICK\n"
            "MR 1\nMRX 2\nTICK\nM 0\nMX 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
        )
        inject_noise_atomic(circuit, self.params)

    def test_readout_noise_needs_a_top_level_final_measurement(self):
        """
        Final-data-readout noise raises when the last measurements sit in a `REPEAT`
        block, and is accepted once a top-level measurement follows it.
        """
        circuit = stim.Circuit("R 0\nTICK\nREPEAT 2 {\nM 0\nTICK\n}")
        with pytest.raises(ValueError, match="last top-level"):
            inject_noise_atomic(circuit, AtomicNoiseParams(p_data_meas=0.01))
        noisy = inject_noise_atomic(circuit, AtomicNoiseParams(p_meas=0.02, p_data_meas=0.0))
        assert [m.gate_args_copy() for m in find_instructions(noisy, "M")] == [[0.02]]
        inject_noise_atomic(circuit + stim.Circuit("M 0"), AtomicNoiseParams(p_data_meas=0.01))

    def test_zero_p_data_meas_never_strips_a_syndrome_readout(self):
        """
        Even with `p_data_meas` 0, a top-level ancilla measurement before a measuring
        `REPEAT` block raises instead of losing its `p_meas`.
        """
        circuit = stim.Circuit(
            "R 0 1\nTICK\nMR 1\nTICK\nREPEAT 3 {\nCX 0 1\nTICK\nMR 1\nTICK\n}"
        )
        with pytest.raises(ValueError, match="last top-level"):
            inject_noise_atomic(circuit, AtomicNoiseParams(p_meas=0.02, p_data_meas=0.0))


class TestParameterValidation:
    @pytest.mark.parametrize("field", list(AtomicNoiseParams.__dataclass_fields__))
    def test_negative_probability_raises(self, field):
        with pytest.raises(ValueError, match=field):
            AtomicNoiseParams(**{field: -0.1})

    @pytest.mark.parametrize("field", list(AtomicNoiseParams.__dataclass_fields__))
    def test_probability_above_one_raises(self, field):
        with pytest.raises(ValueError, match=field):
            AtomicNoiseParams(**{field: 1.5})

    def test_boundary_values_are_accepted(self):
        AtomicNoiseParams(p_meas=0.0, p_dep_two=1.0)

    def test_numpy_float_probabilities_render_as_plain_floats(self):
        circuit = stim.Circuit("R 0 1\nTICK\nCX 0 1\nTICK\nM 0 1")
        params = AtomicNoiseParams(
            p_dep_two=numpy.float64(0.01), p_reset=numpy.float32(0.02)
        )
        noisy = inject_noise_atomic(circuit, params)
        (dep,) = find_instructions(noisy, "DEPOLARIZE2")
        assert dep.gate_args_copy() == [pytest.approx(0.01)]
        (flip,) = find_instructions(noisy, "X_ERROR")
        assert flip.gate_args_copy() == [pytest.approx(0.02, rel=1e-6)]


ALL_CHANNELS = AtomicNoiseParams(
    p_reset=0.01,
    p_meas=0.02,
    p_dep_single=0.03,
    p_dep_two=0.04,
    p_dep_idle=0.05,
    p_loss_idle=0.06,
    p_loss_single=0.07,
    p_loss_two=0.08,
)


class TestSwap:
    def test_swap_receives_no_noise(self):
        circuit = stim.Circuit("R 0 1\nTICK\nSWAP 0 1\nH 0 1\nTICK\nM 0 1")
        noisy = inject_noise_atomic(circuit, ALL_CHANNELS)
        after_swap = list(noisy)[[i.name for i in noisy].index("SWAP") + 1]
        assert after_swap.name == "H"
        assert not any(name == "DEPOLARIZE2" or name == "II_ERROR" for name, _, _ in noise_channels(noisy))

    def test_a_time_step_holding_only_a_swap_receives_no_idle_noise(self):
        """
        A time step holding only a `SWAP` receives no idle noise.
        """
        circuit = stim.Circuit("R 0 1 2\nTICK\nSWAP 0 1\nTICK\nM 0 1 2")
        noisy = inject_noise_atomic(circuit, ALL_CHANNELS)
        segments = str(noisy).split("TICK")
        assert "DEPOLARIZE1" not in segments[1]
        assert "I_ERROR" not in segments[1]

    def test_idle_noise_follows_the_swapped_state(self):
        circuit = stim.Circuit("R 0 1\nTICK\nM 1\nSWAP 0 1\nTICK\nH 1\nTICK\nM 1")
        noisy = inject_noise_atomic(circuit, ALL_CHANNELS)
        segment = str(noisy).split("TICK")[1]
        assert "DEPOLARIZE1(0.05) 1" in segment
        assert "I_ERROR(0.06) 1" in segment
        assert "DEPOLARIZE1(0.05) 0" not in segment

    def test_a_swapped_circuit_has_the_dem_of_its_relabeled_twin(self):
        """
        A circuit with a `SWAP` has the DEM of the same circuit relabeled without it.
        """
        swapped = stim.Circuit(
            "R 0 1 2\nTICK\nCX 0 2\nTICK\nM 2\nSWAP 0 1\nTICK\nX 1\nTICK\nM 1\n"
            "DETECTOR rec[-1]\nDETECTOR rec[-2]"
        )
        twin = stim.Circuit(
            "R 0 1 2\nTICK\nCX 0 2\nTICK\nM 2\nTICK\nX 0\nTICK\nM 0\n"
            "DETECTOR rec[-1]\nDETECTOR rec[-2]"
        )
        dems = [
            inject_noise_atomic(c, ALL_CHANNELS).detector_error_model()
            for c in (swapped, twin)
        ]
        assert dems[0].approx_equals(dems[1], atol=1e-12)

    @pytest.mark.parametrize("tele_period", [1, 2])
    def test_teleportation_memory_measurement_record_is_unchanged_by_the_swap(self, tele_period):
        """
        Injection keeps every teleportation round's `SWAP`, with no arguments.
        """
        circuit = build_memory_circuit(steane(), memory_params("Z", 4, tele_period))
        noisy = inject_noise_atomic(circuit, ALL_CHANNELS)
        assert find_instructions(circuit, "SWAP")
        assert len(find_instructions(noisy, "SWAP")) == len(find_instructions(circuit, "SWAP"))
        for swap in find_instructions(noisy, "SWAP"):
            assert not swap.gate_args_copy()
