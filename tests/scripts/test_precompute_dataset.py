"""Tests for `scripts/precompute_dataset.py`."""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import stim

from qec_atom.codes import repetition_code, steane
from qec_atom.data.lmdb_dataset import LmdbDataset
from qec_atom.experiment import MemoryCircuitParams
from qec_atom.experiment.memory_circuit import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams
from ..qec_atom.memory_params import memory_params

@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("precompute_dataset")


_BASE = ["--output-dir", "out", "--name", "ds", "--num-shots", "8"]


def test_code_source_requires_rounds(script: ModuleType) -> None:
    with pytest.raises(SystemExit):
        script._parse_args(["--code", "c.npz", *_BASE])


def test_code_and_circuit_are_mutually_exclusive(script: ModuleType) -> None:
    with pytest.raises(SystemExit):
        script._parse_args(["--code", "c.npz", "--circuit", "c.stim", "--rounds", "2", *_BASE])


@pytest.mark.parametrize(
    "extra",
    [
        ["--basis", "X"],
        ["--rounds", "3"],
        ["--circuit-type", "knill"],
        ["--tele-period", "2"],
        ["--native-basis", "X"],
    ],
    ids=["basis", "rounds", "circuit_type", "tele_period", "native_basis"],
)
def test_circuit_source_refuses_code_only_arguments(script: ModuleType, extra: list[str]) -> None:
    with pytest.raises(SystemExit):
        script._parse_args(["--circuit", "c.stim", *extra, *_BASE])


def test_code_source_fills_basis_defaults(script: ModuleType) -> None:
    args = script._parse_args(["--code", "c.npz", "--rounds", "2", *_BASE])
    assert args.basis == "Z" and args.native_basis == "Z"
    assert args.circuit_type == "standard"


def test_a_knill_memory_requires_a_tele_period(script: ModuleType) -> None:
    with pytest.raises(SystemExit):
        script._parse_args(
            ["--code", "c.npz", "--rounds", "4", "--circuit-type", "knill", *_BASE]
        )


def test_a_standard_memory_refuses_a_tele_period(script: ModuleType) -> None:
    with pytest.raises(SystemExit):
        script._parse_args(
            ["--code", "c.npz", "--rounds", "4", "--tele-period", "2", *_BASE]
        )


def test_defaults(script: ModuleType) -> None:
    args = script._parse_args(["--circuit", "c.stim", *_BASE])
    assert args.sampler == "auto"
    assert args.tele_period is None
    assert args.basis is None and args.native_basis is None
    assert args.zero_meas_lost is True
    assert not hasattr(args, "zero_det_dirty")
    assert args.loss_cancel_pauli is False
    assert args.convention == "raw"
    assert script.noise_params_from_args(args) is None


def test_convention_flag_reaches_meta(script: ModuleType, tmp_path: Path) -> None:
    repetition_code(3).save(tmp_path / "rep3.npz")
    out = script.main([
        "--code", str(tmp_path / "rep3.npz"), "--basis", "Z", "--rounds", "2",
        "--output-dir", str(tmp_path), "--name", "flip", "--num-shots", "4",
        "--seed", "2", "--convention", "flip",
    ])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["convention"] == "flip"


def test_refuses_bad_convention(script: ModuleType) -> None:
    with pytest.raises(SystemExit):
        script._parse_args(["--circuit", "c.stim", "--convention", "events", *_BASE])


def test_loss_cancel_pauli_flag_reaches_meta(script: ModuleType, tmp_path: Path) -> None:
    repetition_code(3).save(tmp_path / "rep3.npz")
    out = script.main([
        "--code", str(tmp_path / "rep3.npz"), "--basis", "Z", "--rounds", "2",
        "--output-dir", str(tmp_path), "--name", "cancelled", "--num-shots", "4",
        "--p-loss-single", "0.01", "--p-dep-two", "0.01", "--seed", "2",
        "--loss-cancel-pauli",
    ])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["loss_cancel_pauli"] is True and meta["sampler_kind"] == "tableau"


def test_p_data_meas_lands_on_the_single_final_readout(
    script: ModuleType, tmp_path: Path
) -> None:
    code = repetition_code(3)
    code.save(tmp_path / "rep3.npz")
    out = script.main([
        "--code", str(tmp_path / "rep3.npz"), "--basis", "Z", "--rounds", "2",
        "--output-dir", str(tmp_path), "--name", "noisy", "--num-shots", "4",
        "--p-data-meas", "0.02", "--seed", "3",
    ])
    meta = json.loads((out / "meta.json").read_text())
    baseline = build_memory_circuit(code, memory_params("Z", 2))
    written = stim.Circuit(meta["circuit"])
    assert written.num_measurements == baseline.num_measurements
    assert written.num_detectors == baseline.num_detectors
    final = [
        inst
        for inst in written
        if isinstance(inst, stim.CircuitInstruction)
        and stim.gate_data(inst.name).produces_measurements
    ][-1]
    assert final.gate_args_copy() == pytest.approx([0.02])


def test_refuses_bad_native_basis(script: ModuleType) -> None:
    """An unknown `--native-basis` value is refused."""
    with pytest.raises(SystemExit):
        script._parse_args(["--code", "c.npz", "--rounds", "2", "--native-basis", "Y", *_BASE])


@pytest.mark.parametrize(
    ("native_basis", "present", "absent"),
    [("both", {"RX", "MX"}, {"H"}), ("Z", {"H", "R", "M"}, {"RX", "MX"})],
)
def test_native_basis_selects_the_gate_set(
    script: ModuleType, tmp_path: Path, native_basis: str, present: set[str], absent: set[str]
) -> None:
    """`--native-basis` decides between native X resets/measurements and H layers."""
    repetition_code(3).save(tmp_path / "rep3.npz")
    out = script.main([
        "--code", str(tmp_path / "rep3.npz"), "--basis", "X", "--rounds", "2",
        "--native-basis", native_basis, "--output-dir", str(tmp_path), "--name", native_basis,
        "--num-shots", "4", "--seed", "5",
    ])
    meta = json.loads((out / "meta.json").read_text())
    names = {
        inst.name for inst in stim.Circuit(meta["circuit"]) if isinstance(inst, stim.CircuitInstruction)
    }
    assert present <= names
    assert not (absent & names)


def test_noise_params_from_args(script: ModuleType) -> None:
    args = script._parse_args(["--circuit", "c.stim", "--p-dep-two", "0.01", *_BASE])
    params = script.noise_params_from_args(args)
    assert params.p_dep_two == 0.01 and params.p_meas == 0.0


def test_unset_loss_two_corr_keeps_the_default(script: ModuleType) -> None:
    args = script._parse_args(["--circuit", "c.stim", "--p-loss-two", "0.01", *_BASE])
    params = script.noise_params_from_args(args)
    assert params.loss_two_corr == pytest.approx(0.5)


def test_loss_two_corr_flag_reaches_the_params(script: ModuleType) -> None:
    argv = ["--circuit", "c.stim", "--p-loss-two", "0.01", "--loss-two-corr", "0", *_BASE]
    params = script.noise_params_from_args(script._parse_args(argv))
    assert params.loss_two_corr == 0.0


def test_loss_two_corr_alone_injects_no_noise(script: ModuleType) -> None:
    argv = ["--circuit", "c.stim", "--loss-two-corr", "0.2", *_BASE]
    assert script.noise_params_from_args(script._parse_args(argv)) is None


def _noise_parser(script: ModuleType) -> argparse.ArgumentParser:
    """Return a parser that holds only the noise flags."""
    parser = argparse.ArgumentParser()
    script.add_noise_arguments(parser)
    return parser


def test_the_noise_flags_are_the_fields_of_the_noise_parameters(
    script: ModuleType,
) -> None:
    flags = set(vars(_noise_parser(script).parse_args([])))
    assert flags == {field.name for field in dataclasses.fields(AtomicNoiseParams)}


def test_every_noise_flag_sets_its_own_field(script: ModuleType) -> None:
    names = [field.name for field in dataclasses.fields(AtomicNoiseParams)]
    values = {name: (index + 1) / 100 for index, name in enumerate(names)}
    argv = [
        part
        for name, value in values.items()
        for part in (f"--{name.replace('_', '-')}", str(value))
    ]
    args = script._parse_args(["--circuit", "c.stim", *argv, *_BASE])
    assert script.noise_params_from_args(args) == AtomicNoiseParams(**values)


def test_the_help_states_the_default_of_loss_two_corr(script: ModuleType) -> None:
    text = " ".join(_noise_parser(script).format_help().split())
    assert f"(default {AtomicNoiseParams().loss_two_corr})" in text


def test_code_source_defaults_are_those_of_the_memory_circuit_parameters(
    script: ModuleType,
) -> None:
    args = script._parse_args(["--code", "c.npz", "--rounds", "2", *_BASE])
    defaults = MemoryCircuitParams(memory_basis=args.basis, num_rounds=args.rounds)
    assert args.circuit_type == defaults.circuit_type
    assert args.native_basis == defaults.native_basis


def test_end_to_end_from_circuit_file(script: ModuleType, tmp_path: Path) -> None:
    circuit = build_memory_circuit(repetition_code(3), memory_params("Z", 2))
    circuit.to_file(tmp_path / "mem.stim")
    out = script.main([
        "--circuit", str(tmp_path / "mem.stim"), "--output-dir", str(tmp_path),
        "--name", "ds", "--num-shots", "5", "--p-meas", "0.01", "--seed", "1",
    ])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["format_version"] == 2 and meta["sampler_kind"] == "detector"
    assert "M(0.01)" in meta["circuit"]
    with LmdbDataset(out) as ds:
        assert len(ds) == 5


@pytest.mark.parametrize("tele_gadget", ["onebit", "knill"])
def test_end_to_end_from_code_file_with_tele_period(
    script: ModuleType, tmp_path: Path, tele_gadget: str
) -> None:
    repetition_code(3).save(tmp_path / "rep3.npz")
    out = script.main([
        "--code", str(tmp_path / "rep3.npz"), "--basis", "Z", "--rounds", "3",
        "--circuit-type", tele_gadget, "--tele-period", "2",
        "--output-dir", str(tmp_path), "--name", "tele",
        "--num-shots", "4", "--p-loss-single", "0.01", "--seed", "2",
    ])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["sampler_kind"] == "tableau" and meta["is_lossy"] is True
    expected = build_memory_circuit(
        repetition_code(3), memory_params("Z", 3, 2, tele_gadget=tele_gadget)
    )
    assert stim.Circuit(meta["circuit"]).num_measurements == expected.num_measurements
    with LmdbDataset(out) as ds:
        inp, tgt = ds[0]
        assert inp.meas_lost is not None and tgt.obs.shape == (1, 1)


def test_no_loss_cancel_pauli_flag_reaches_meta(
    script: ModuleType, tmp_path: Path
) -> None:
    repetition_code(3).save(tmp_path / "rep3.npz")
    out = script.main([
        "--code", str(tmp_path / "rep3.npz"), "--basis", "Z", "--rounds", "2",
        "--output-dir", str(tmp_path), "--name", "uncancelled", "--num-shots", "4",
        "--p-loss-single", "0.01", "--p-dep-two", "0.01", "--seed", "2",
        "--no-loss-cancel-pauli",
    ])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["loss_cancel_pauli"] is False


def test_detector_shard_omits_the_loss_flag(script: ModuleType, tmp_path: Path) -> None:
    repetition_code(3).save(tmp_path / "rep3.npz")
    out = script.main([
        "--code", str(tmp_path / "rep3.npz"), "--basis", "Z", "--rounds", "2",
        "--output-dir", str(tmp_path), "--name", "lossless", "--num-shots", "4",
        "--p-dep-two", "0.01", "--seed", "2",
    ])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["sampler_kind"] == "detector" and "loss_cancel_pauli" not in meta


@pytest.mark.parametrize("sampler", ["stream_tableau", "stream_dem"])
def test_a_stream_sampler_refuses_a_circuit_file(script: ModuleType, sampler: str) -> None:
    with pytest.raises(SystemExit):
        script._parse_args(["--circuit", "c.stim", "--sampler", sampler, *_BASE])


@pytest.mark.parametrize(
    ("sampler", "noise", "lossy"),
    [
        ("stream_tableau", ["--p-loss-single", "0.01", "--p-dep-two", "0.01"], True),
        ("stream_dem", ["--p-dep-two", "0.01", "--p-meas", "0.01"], False),
    ],
)
def test_end_to_end_stream_from_code_file(
    script: ModuleType, tmp_path: Path, sampler: str, noise: list[str], lossy: bool
) -> None:
    steane().save(tmp_path / "steane.npz")
    out = script.main([
        "--code", str(tmp_path / "steane.npz"), "--rounds", "13",
        "--circuit-type", "knill", "--tele-period", "3",
        "--output-dir", str(tmp_path), "--name", "stream", "--num-shots", "4",
        "--seed", "2", "--sampler", sampler, *noise,
    ])
    meta = json.loads((out / "meta.json").read_text())
    assert meta["sampler_kind"] == sampler and meta["is_lossy"] is lossy
    assert meta["stream"]["params"]["num_rounds"] == 13
    expected = build_memory_circuit(steane(), memory_params("Z", 13, 3, tele_gadget="knill"))
    assert meta["num_detectors"] == expected.num_detectors
    assert "circuit" not in meta
    with LmdbDataset(out) as ds:
        inp, tgt = ds[0]
        assert (inp.meas_lost is not None) is lossy
        assert tgt.obs.shape == (1, expected.num_observables)


def test_stream_dem_refuses_a_lossy_memory(script: ModuleType, tmp_path: Path) -> None:
    steane().save(tmp_path / "steane.npz")
    with pytest.raises(ValueError, match="stream_dem"):
        script.main([
            "--code", str(tmp_path / "steane.npz"), "--rounds", "13",
            "--circuit-type", "knill", "--tele-period", "3",
            "--output-dir", str(tmp_path), "--name", "stream", "--num-shots", "4",
            "--sampler", "stream_dem", "--p-loss-single", "0.01", "--p-dep-two", "0.01",
        ])
    assert not (tmp_path / "stream").exists()
