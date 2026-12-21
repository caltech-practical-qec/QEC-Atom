"""
Full shots of a streamed memory experiment, for the stream kinds of
`save_precomputed_dataset`: `stream_circuit` builds the circuit of a `WindowContext`
from its tiling, and `FullShotsFromStream` gives a stream sampler the full-shot
`sample_batch` interface.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import stim

from .data_classes import RecordConvention, SimData

if TYPE_CHECKING:
    from ..experiment import WindowContext
    from ..simulation.stream_sampler import StreamDEMSampler, StreamTableauSampler


def stream_circuit(context: WindowContext) -> stim.Circuit:
    """
    Build the full circuit of `context` at its own round count from the tiling alone,
    without building a DEM or compiling a sampler: the prologue, one body block per
    body unit and the epilogue, each followed by its detectors, then the
    observables. Detectors follow the tiling's `(round, detector id)` row order, the
    order of the stream's detector values; `QUBIT_COORDS` are not emitted. The first
    detector round is taken as the unit offset of `memory_unit_spec`.

    Args:
        context: The window context; its `params.num_rounds` sets the length.

    Returns:
        The circuit, with the measurements and detectors of the full circuit.

    Raises:
        ValueError: When a detector reads a measurement before the first block.

    """
    from ..experiment import memory_unit_spec

    structure = context.structure
    tiling = structure.tiling
    num_units = structure.body_units_for(context.params.num_rounds)
    _, offset = memory_unit_spec(context.params)
    body_first = offset + structure.prologue_rounds
    blocks = [(tiling.prologue, structure.prologue, offset, tiling.prologue.m2d)]
    blocks += [
        (
            tiling.body,
            structure.body,
            body_first + u * structure.unit_rounds,
            tiling.body_m2d(u),
        )
        for u in range(num_units)
    ]
    epilogue_first = body_first + num_units * structure.unit_rounds
    blocks.append(
        (tiling.epilogue, structure.epilogue, epilogue_first, tiling.epilogue.m2d)
    )

    circuit = stim.Circuit()
    num_meas = 0
    obs_meas: list[list[int]] = [[] for _ in range(tiling.num_observables)]
    for block, unit_block, first_round, m2d in blocks:
        circuit += block.circuit
        start = num_meas
        num_meas += block.num_measurements
        coords = unit_block.det_coords.copy()
        coords[:, 2] += first_round
        for row in range(m2d.shape[0]):
            cols = m2d.indices[m2d.indptr[row] : m2d.indptr[row + 1]]
            cols = cols[m2d.data[m2d.indptr[row] : m2d.indptr[row + 1]] % 2 == 1]
            meas = np.sort(start - tiling.lookback + cols)
            if meas.size and meas[0] < 0:
                raise ValueError("a detector reads a measurement before the circuit")
            circuit.append(
                "DETECTOR",
                [stim.target_rec(int(m) - num_meas) for m in meas],
                [float(c) for c in coords[row]],
            )
        supp = block.obs_supp
        for index in range(tiling.num_observables):
            cols = supp.indices[supp.indptr[index] : supp.indptr[index + 1]]
            obs_meas[index].extend(start + int(c) for c in cols)
    for index, meas_list in enumerate(obs_meas):
        circuit.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(m - num_meas) for m in sorted(meas_list)],
            [index],
        )
    return circuit


class FullShotsFromStream:
    """
    A stream sampler behind the full-shot `sample_batch`: each call draws one stream
    and concatenates its windows into full shots of the circuit `stream_circuit`
    builds. With no buffer units every block appears once, in circuit order, and the
    EPILOGUE's target holds `obs`. A seed draws the same shots at any layout.
    """

    def __init__(
        self,
        sampler_kind: str,
        context: WindowContext,
        num_shots: int,
        seed: int,
        convention: RecordConvention,
        zero_meas_lost: bool,
        loss_cancel_pauli: bool,
    ) -> None:
        """
        Build the stream sampler of `sampler_kind`. The simulation package is imported
        here because its samplers import this package.

        Args:
            sampler_kind: `"stream_tableau"` or `"stream_dem"`.
            context: The window context to stream.
            num_shots: Shots per stream, the most one `sample_batch` call returns.
            seed: Sampler seed.
            convention: Record convention of the sampler output.
            zero_meas_lost: `"stream_tableau"` only: set lost measurements to 0
                before detectors are computed.
            loss_cancel_pauli: `"stream_tableau"` only: cancel a two-qubit error
                channel whose pair has a lost atom.

        Raises:
            ValueError: When `sampler_kind` is not one of the two, or as the stream
                sampler (e.g. a convention whose reference record or detector
                baseline the body units do not share).

        """
        from ..simulation.stream_sampler import StreamDEMSampler, StreamTableauSampler

        commit_units = max(1, context.structure.imprint_span)
        self._sampler: StreamTableauSampler | StreamDEMSampler
        if sampler_kind == "stream_tableau":
            self._sampler = StreamTableauSampler(
                context,
                commit_units=commit_units,
                buffer_units=0,
                num_shots=num_shots,
                seed=seed,
                convention=convention,
                zero_meas_lost=zero_meas_lost,
                loss_cancel_pauli=loss_cancel_pauli,
            )
        elif sampler_kind == "stream_dem":
            self._sampler = StreamDEMSampler(
                context,
                commit_units=commit_units,
                buffer_units=0,
                num_shots=num_shots,
                seed=seed,
                convention=convention,
            )
        else:
            raise ValueError(f"Unknown stream sampler_kind '{sampler_kind}'")

    def sample_batch(self, num_shots: int) -> SimData:
        """
        Draw one stream and return its first `num_shots` shots as full shots,
        dropping the rest. Each call continues the sampler's random generator.

        Returns:
            `SimData` of `num_shots` full shots in the sampler's convention.

        Raises:
            ValueError: When `num_shots` exceeds the shots per stream.

        """
        if num_shots > self._sampler.num_shots:
            raise ValueError(
                f"a stream holds {self._sampler.num_shots} shots, asked for {num_shots}"
            )
        windows = list(self._sampler)
        target = windows[-1].target
        assert target is not None, "the EPILOGUE item holds the target"
        parts = [window.inputs for window in windows]

        def joined(field: str) -> npt.NDArray[np.bool_] | None:
            values = [getattr(part, field) for part in parts]
            if values[0] is None:
                return None
            full: npt.NDArray[np.bool_] = np.concatenate(
                [v[:num_shots] for v in values], axis=1
            )
            return full

        det_values = joined("det_values")
        assert det_values is not None
        return SimData(
            obs=np.asarray(target.obs[:num_shots], dtype=bool),
            meas_lost=joined("meas_lost"),
            det_values=det_values,
            det_dirty=joined("det_dirty"),
            info=[{} for _ in range(num_shots)],
            convention=self._sampler.convention,
        )
