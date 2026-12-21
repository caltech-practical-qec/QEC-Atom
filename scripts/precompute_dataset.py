"""
Sample a memory experiment into a precomputed LMDB dataset.

Builds a memory circuit from a saved `CSSCode` or loads a `.stim` circuit, optionally
injects atomic noise, and samples it with `save_precomputed_dataset`. A stream sampler
instead streams the memory's window context, so the long circuit is never compiled.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import stim

from qec_atom.codes import CSSCode
from qec_atom.data.lmdb_writer import save_precomputed_dataset
from qec_atom.experiment import (
    MemoryCircuitParams,
    WindowContext,
    build_window_context,
)
from qec_atom.experiment.memory_circuit import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_NOISE_FIELDS = (
    "p_reset",
    "p_meas",
    "p_data_meas",
    "p_dep_single",
    "p_dep_two",
    "p_dep_idle",
    "p_loss_single",
    "p_loss_two",
    "p_loss_idle",
)
_NOISE_HELP = {
    "p_reset": "Pauli flip probability after reset gates.",
    "p_meas": (
        "Flip probability of every measurement except the final data readout, "
        "the teleportation readouts included."
    ),
    "p_data_meas": (
        "Flip probability of the final data readout, shared by the readout-round "
        "detectors and the observables."
    ),
    "p_dep_single": "DEPOLARIZE1 probability after single-qubit gates.",
    "p_dep_two": "DEPOLARIZE2 probability after two-qubit gates.",
    "p_dep_idle": "DEPOLARIZE1 probability on active idle qubits at each TICK.",
    "p_loss_single": (
        "I_ERROR probability per atom after resets and single-qubit gates; "
        "measurements get none."
    ),
    "p_loss_two": (
        "Loss probability per atom of a two-qubit gate, to first order, split by "
        "--loss-two-corr into I_ERROR on each atom and II_ERROR on the pair."
    ),
    "p_loss_idle": "I_ERROR probability on active idle qubits at each TICK.",
}


def add_noise_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add one `--p-*` flag per `AtomicNoiseParams` probability and `--loss-two-corr`
    to `parser`, in an argument group; every flag defaults to `None`, meaning not
    supplied.
    """
    noise = parser.add_argument_group(
        "noise injection",
        "Per-channel AtomicNoiseParams probabilities. When any flag is supplied, "
        "noise is injected into the (noiseless) circuit; the other channels are 0.",
    )
    for name in _NOISE_FIELDS:
        noise.add_argument(
            f"--{name.replace('_', '-')}",
            type=float,
            default=None,
            metavar="P",
            help=_NOISE_HELP[name],
        )
    noise.add_argument(
        "--loss-two-corr",
        type=float,
        default=None,
        metavar="C",
        help=(
            "Fraction of --p-loss-two drawn as correlated II_ERROR pair loss "
            "(default 0.5); it injects nothing on its own."
        ),
    )


def noise_params_from_args(args: argparse.Namespace) -> AtomicNoiseParams | None:
    """
    Return the noise parameters of the parsed flags, or `None` when no noise flag
    was supplied; when any was, the unsupplied channels are 0 and an unsupplied
    `--loss-two-corr` keeps the `AtomicNoiseParams` default.
    """
    if all(getattr(args, f) is None for f in _NOISE_FIELDS):
        return None
    probabilities = {f: (getattr(args, f) or 0.0) for f in _NOISE_FIELDS}
    if args.loss_two_corr is None:
        return AtomicNoiseParams(**probabilities)
    return AtomicNoiseParams(**probabilities, loss_two_corr=args.loss_two_corr)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse and validate the command line, filling the `--code` basis defaults. On
    an invalid combination (`--code` without `--rounds`, a `--code`-only flag with
    `--circuit`) argparse prints the error and exits.

    Args:
        argv: Arguments without the program name; `None` means `sys.argv[1:]`.

    """
    parser = argparse.ArgumentParser(
        description="Sample a code or a circuit into a precomputed LMDB dataset.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--code", type=Path, metavar="PATH", help="Saved CSSCode .npz file."
    )
    source.add_argument(
        "--circuit", type=Path, metavar="PATH", help="stim circuit file."
    )
    parser.add_argument(
        "--basis",
        choices=("X", "Z"),
        default=None,
        help="Memory basis; --code only, and falls back to Z when omitted.",
    )
    parser.add_argument(
        "--rounds", type=int, default=None, help="Number of rounds (--code only)."
    )
    parser.add_argument(
        "--circuit-type",
        choices=("standard", "onebit", "knill"),
        default=None,
        help="Protocol of the memory; --code only, and falls back to standard.",
    )
    parser.add_argument(
        "--tele-period",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Teleportation period: every N-th round teleports, 1 means every round. "
            "Required with --circuit-type onebit or knill and refused otherwise "
            "(--code only)."
        ),
    )
    parser.add_argument(
        "--native-basis",
        choices=("X", "Z", "both"),
        default=None,
        help=(
            "Native reset/measurement basis; the other basis is reached "
            "through H layers in their own time steps. --code only, and falls back "
            "to Z when omitted."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        metavar="DIR",
        help="Parent directory of the dataset.",
    )
    parser.add_argument(
        "--name", required=True, type=str, help="Dataset directory name."
    )
    parser.add_argument(
        "--num-shots", required=True, type=int, metavar="N", help="Number of shots."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        metavar="W",
        help="Worker processes, and the minimum shard count (default 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="S",
        help="Base seed; drawn from OS entropy when omitted.",
    )
    parser.add_argument(
        "--zero-meas-lost",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Set lost measurements to 0 before detectors are computed (default on).",
    )
    parser.add_argument(
        "--loss-cancel-pauli",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "tableau and stream_tableau only: cancel a two-qubit error channel "
            "whose pair has a lost atom (default off). The default marginalizes it "
            "onto the surviving atom (DEPOLARIZE1(4p/5) for DEPOLARIZE2(p))."
        ),
    )
    parser.add_argument(
        "--sampler",
        choices=("auto", "tableau", "detector", "stream_tableau", "stream_dem"),
        default="auto",
        help=(
            "Sampler (default auto); 'auto' picks tableau if and only if the "
            "circuit has I_ERROR / II_ERROR instructions. stream_tableau and "
            "stream_dem (lossless only) stream the --code memory unit by unit from "
            "its window context, for a memory too long to compile."
        ),
    )
    parser.add_argument(
        "--convention",
        choices=("raw", "flip"),
        default="raw",
        help=(
            "Record convention of det_values and obs (default raw): 'raw' saves "
            "parities of the measurement record; 'flip' saves stim's detection "
            "events and logical flips, RAW XOR the baseline. Saved in meta.json."
        ),
    )
    add_noise_arguments(parser)
    args = parser.parse_args(argv)
    if args.code is not None and args.rounds is None:
        parser.error("--rounds is required with --code")
    code_only = {
        "--basis": args.basis,
        "--rounds": args.rounds,
        "--circuit-type": args.circuit_type,
        "--tele-period": args.tele_period,
        "--native-basis": args.native_basis,
    }
    supplied = [flag for flag, value in code_only.items() if value is not None]
    if args.circuit is not None and supplied:
        parser.error(f"{', '.join(supplied)} only apply with --code, not --circuit")
    if args.circuit is not None and args.sampler.startswith("stream_"):
        parser.error(
            f"--sampler {args.sampler} streams a --code memory; a --circuit file "
            "has no window context"
        )
    if args.code is not None:
        args.basis = args.basis or "Z"
        args.native_basis = args.native_basis or "Z"
        args.circuit_type = args.circuit_type or "standard"
        if args.circuit_type != "standard" and args.tele_period is None:
            parser.error(
                f"--tele-period is required with --circuit-type {args.circuit_type}"
            )
        if args.circuit_type == "standard" and args.tele_period is not None:
            parser.error(
                "--tele-period applies only with --circuit-type onebit or knill"
            )
    return args


def _code_and_params(
    args: argparse.Namespace,
) -> tuple[CSSCode, MemoryCircuitParams]:
    """Load the `--code` file and return it with the memory circuit parameters."""
    code = CSSCode.load(args.code)
    log.info(
        "Loaded code %s (n=%d, k=%d) from %s", code.name, code.n, code.k, args.code
    )
    circuit_params = MemoryCircuitParams(
        memory_basis=args.basis,
        num_rounds=args.rounds,
        circuit_type=args.circuit_type,
        tele_period=args.tele_period,
        native_basis=args.native_basis,
    )
    return code, circuit_params


def resolve_context(args: argparse.Namespace) -> WindowContext:
    """
    Return the window context of the `--code` memory at `--rounds` rounds.

    The noise is that of the noise flags, none when no flag was supplied.

    Raises:
        ValueError: As `build_window_context`, e.g. for a lossy standard memory, which
            never reloads its data atoms.

    """
    code, circuit_params = _code_and_params(args)
    noise = noise_params_from_args(args)
    log.info("Building the window context of %s with noise %s", circuit_params, noise)
    return build_window_context(code, circuit_params, noise or AtomicNoiseParams())


def resolve_circuit(args: argparse.Namespace) -> stim.Circuit:
    """
    Return the circuit the parsed arguments describe: the memory circuit built from
    `--code`, or the `--circuit` file as loaded, with atomic noise injected when any
    noise flag was supplied.
    """
    if args.code is not None:
        code, circuit_params = _code_and_params(args)
        circuit = build_memory_circuit(code, circuit_params)
        log.info("Built memory circuit: %s", circuit_params)
    else:
        circuit = stim.Circuit.from_file(args.circuit)
        log.info("Loaded circuit from %s", args.circuit)
    params = noise_params_from_args(args)
    if params is not None:
        log.info("Injecting atomic noise: %s", params)
        circuit = inject_noise_atomic(circuit, params)
    return circuit


def main(argv: list[str] | None = None) -> Path:
    """
    Run the command line.

    Args:
        argv: Arguments without the program name; `None` means `sys.argv[1:]`.

    Returns:
        The dataset directory `<output-dir>/<name>`.

    """
    args = _parse_args(argv)
    if args.sampler.startswith("stream_"):
        experiment: stim.Circuit | WindowContext = resolve_context(args)
    else:
        experiment = resolve_circuit(args)
    log.info("Sampling %d shots into %s/%s", args.num_shots, args.output_dir, args.name)
    dataset_path = save_precomputed_dataset(
        experiment,
        name=args.name,
        num_shots=args.num_shots,
        output_dir=args.output_dir,
        seed=args.seed,
        zero_meas_lost=args.zero_meas_lost,
        num_workers=args.num_workers,
        sampler_kind=args.sampler,
        loss_cancel_pauli=args.loss_cancel_pauli,
        convention=args.convention,
    )
    log.info("Dataset saved to %s", dataset_path)
    return dataset_path


if __name__ == "__main__":
    main()
