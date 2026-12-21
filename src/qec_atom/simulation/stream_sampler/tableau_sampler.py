"""
`StreamTableauSampler`: exact streams of a lossy or lossless memory experiment,
simulated block by block on a stabilizer tableau from a tiled template circuit.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import stim
from scipy.sparse import csr_matrix

from qec_atom.codes.gf2 import or_product, parity_product
from qec_atom.data.data_classes import RecordConvention, TargetData
from qec_atom.data.window_data import (
    StreamedWindow,
    WindowInputData,
    WindowKind,
)
from qec_atom.experiment.window_context import WindowContext
from qec_atom.simulation.loss_writer import SegmentWriter
from qec_atom.simulation.stream_sampler.layout import (
    WindowLayout,
    build_layouts,
    window_blocks,
)
from qec_atom.unit_structure import CircuitBlock, CircuitTiling, UnitStructure

logger = logging.getLogger(__name__)

BoolArray = npt.NDArray[np.bool_]
UInt8Array = npt.NDArray[np.uint8]

#: Segment indices of the prologue, body unit and epilogue in the `SegmentWriter`.
_PROLOGUE, _BODY, _EPILOGUE = range(3)


@dataclasses.dataclass(frozen=True)
class _BlockValues:
    """
    The values of one simulated block for the whole batch.

    Attributes:
        det_values: bool `[num_shots, n_det_block]`, the block's own detector values
            in `(round, id)` order.
        det_dirty: bool `[num_shots, n_det_block]`, True where the detector depends on
            a lost measurement of this block or of the measurement tail.
        meas_lost: bool `[num_shots, n_meas_block]`, True where the block's
            measurement is of a lost atom.
        cumulative_obs: bool `[num_shots, n_obs]`, the observable values of the
            stream's blocks up to and including this one.

    """

    det_values: BoolArray
    det_dirty: BoolArray
    meas_lost: BoolArray
    cumulative_obs: BoolArray


@dataclasses.dataclass(frozen=True)
class _StreamState:
    """
    What one stream carries from a block to the next, for the whole batch.

    Attributes:
        atom_lost: Per shot, uint8 `[num_qubits]`, the per-atom loss state.
        tableaus: Per shot, the inverse tableau at the end of the last block; None
            before the first block.
        tail_values: uint8 `[num_shots, lookback]`, the measurement tail: the last
            `lookback` measurement values of the stream, after the convention and
            `zero_meas_lost` conversions.
        tail_meas_lost: uint8 `[num_shots, lookback]`, the lost-measurement flags
            of the measurement tail.
        cumulative_obs: bool `[num_shots, n_obs]`, the observable values of the
            blocks simulated so far.

    """

    atom_lost: tuple[UInt8Array, ...]
    tableaus: tuple[stim.Tableau | None, ...]
    tail_values: UInt8Array
    tail_meas_lost: UInt8Array
    cumulative_obs: BoolArray


class StreamTableauSampler:
    """
    Exact stream of windows of a memory experiment at `context.params.num_rounds`
    rounds.

    Each iteration simulates `num_shots` fresh shots on `context.structure.tiling`
    and yields one `StreamedWindow` per entry of `layouts`, with `det_values`,
    `det_dirty` and `meas_lost`; only the EPILOGUE item holds a target.

    Args:
        context: Window context of the lossy or lossless template circuit.
        commit_units: Body units a window commits; at least `max(1, imprint_span)`.
        buffer_units: Look-ahead body units after the commit region; at least 0.
        num_shots: Shots per stream; at least 1.
        seed: Seed of the `mt19937_64` that drives the loss writer and seeds every
            block's simulator; None draws a fresh seed.
        convention: Record convention of the values, a `RecordConvention` or its
            string value.
        zero_meas_lost: Set a lost measurement's value to 0 before any parity.
        loss_cancel_pauli: Cancel a two-qubit error channel on a pair with one lost
            atom, instead of emitting it whole.

    Raises:
        ValueError: If the rounds give fewer than `CircuitTiling.min_body_units`
            body units, an argument is out of range, or FLIP is requested without
            `CircuitTiling.body_reference_periodic`.

    """

    def __init__(
        self,
        context: WindowContext,
        commit_units: int,
        buffer_units: int,
        num_shots: int,
        seed: int | None = None,
        convention: RecordConvention | str = RecordConvention.RAW,
        *,
        zero_meas_lost: bool = True,
        loss_cancel_pauli: bool = False,
    ) -> None:
        structure = context.structure
        rounds = context.params.num_rounds
        if commit_units < 1:
            raise ValueError(f"commit_units must be at least 1, got {commit_units}.")
        if commit_units < structure.imprint_span:
            raise ValueError(
                f"commit_units must be at least the imprint_span "
                f"{structure.imprint_span}, got {commit_units}; a shorter commit "
                "region leaves the decoder's outgoing imprint depending on units "
                "an earlier window already committed."
            )
        if buffer_units < 0:
            raise ValueError(f"buffer_units must not be negative, got {buffer_units}.")
        if num_shots < 1:
            raise ValueError(f"num_shots must be at least 1, got {num_shots}.")
        self._convention = RecordConvention(convention)
        tiling = structure.tiling
        num_body_units = structure.body_units_for(rounds)
        tiling.validate_rounds(num_body_units)
        if self._convention is RecordConvention.FLIP and not (
            tiling.body_reference_periodic
        ):
            raise ValueError(
                "RecordConvention.FLIP needs one reference record per body unit, "
                "but the body units of the template circuit do not share one; "
                "stream it with convention='raw'."
            )
        self._context = context
        self._structure = structure
        self._tiling = tiling
        self._num_body_units = num_body_units
        self._commit_units = commit_units
        self._buffer_units = buffer_units
        self._num_shots = num_shots
        self._zero_meas_lost = zero_meas_lost
        self._loss_cancel_pauli = loss_cancel_pauli
        self._layouts = build_layouts(
            structure, num_body_units, commit_units, buffer_units, tiling
        )
        self._writer = SegmentWriter(
            [tiling.prologue.circuit, tiling.body.circuit, tiling.epilogue.circuit],
            tiling.num_qubits,
            seed=seed,
            loss_cancel_pauli=loss_cancel_pauli,
        )
        logger.info(
            "tableau window stream: rounds=%d body_units=%d commit_units=%d "
            "buffer_units=%d windows=%d num_shots=%d lookback=%d "
            "convention=%s",
            rounds,
            num_body_units,
            commit_units,
            buffer_units,
            len(self._layouts),
            num_shots,
            tiling.lookback,
            self._convention.value,
        )

    @property
    def layouts(self) -> tuple[WindowLayout, ...]:
        """
        The windows of one stream in order, one per yielded item.
        """
        return self._layouts

    @property
    def context(self) -> WindowContext:
        """
        The window context the sampler streams.
        """
        return self._context

    @property
    def structure(self) -> UnitStructure:
        """
        The context's unit structure, whose tiling the sampler runs.
        """
        return self._structure

    @property
    def tiling(self) -> CircuitTiling:
        """
        The tiling of the template circuit into prologue, body unit and epilogue.
        """
        return self._tiling

    @property
    def num_body_units(self) -> int:
        """
        Body units of the streamed experiment.
        """
        return self._num_body_units

    @property
    def commit_units(self) -> int:
        """
        Body units in each window's commit region.
        """
        return self._commit_units

    @property
    def buffer_units(self) -> int:
        """
        Body units in each window's buffer.
        """
        return self._buffer_units

    @property
    def num_shots(self) -> int:
        """
        Shots per stream.
        """
        return self._num_shots

    @property
    def imprint_span(self) -> int:
        """
        The Pauli imprint span of the lossless DEM, `structure.imprint_span`.
        """
        return self._structure.imprint_span

    @property
    def convention(self) -> RecordConvention:
        """
        The record convention every item is tagged with.
        """
        return self._convention

    @property
    def zero_meas_lost(self) -> bool:
        """
        Whether a lost measurement's value is set to 0 before any parity.
        """
        return self._zero_meas_lost

    @property
    def loss_cancel_pauli(self) -> bool:
        """
        Whether a two-qubit error channel on a pair with one lost atom is canceled.
        """
        return self._loss_cancel_pauli

    def _initial_state(self) -> _StreamState:
        """
        Return the state of a stream before its first block: no atom lost, no
        tableau, an all-zero measurement tail and all-zero observable values.
        """
        tiling = self._tiling
        shape = (self._num_shots, tiling.lookback)
        return _StreamState(
            atom_lost=tuple(
                np.zeros(tiling.num_qubits, dtype=np.uint8)
                for _ in range(self._num_shots)
            ),
            tableaus=(None,) * self._num_shots,
            tail_values=np.zeros(shape, dtype=np.uint8),
            tail_meas_lost=np.zeros(shape, dtype=np.uint8),
            cumulative_obs=np.zeros(
                (self._num_shots, tiling.num_observables), dtype=bool
            ),
        )

    def _simulate(
        self,
        segment: int,
        atom_lost: tuple[UInt8Array, ...],
        tableaus: tuple[stim.Tableau | None, ...],
    ) -> tuple[
        UInt8Array, UInt8Array, tuple[UInt8Array, ...], tuple[stim.Tableau | None, ...]
    ]:
        """
        Simulate one block for every shot, continuing each shot's state.

        Each shot runs on a fresh simulator started from its previous inverse
        tableau, so no measurement record grows past one block.

        Args:
            segment: `_PROLOGUE`, `_BODY` or `_EPILOGUE`.
            atom_lost: Per shot, the per-atom loss state before the block.
            tableaus: Per shot, the inverse tableau before the block; None before
                the first block.

        Returns:
            `(records, meas_lost, atom_lost, tableaus)`: the block's measurement
            outcomes and its lost-measurement flags, both uint8
            `[num_shots, n_meas_block]`, then each shot's per-atom loss state and
            inverse tableau at the end of the block.

        """
        width = self._writer.num_measurements(segment)
        records = np.zeros((self._num_shots, width), dtype=np.uint8)
        meas_lost = np.zeros((self._num_shots, width), dtype=np.uint8)
        atom_lost_after: list[UInt8Array] = []
        tableaus_after: list[stim.Tableau | None] = []
        for shot in range(self._num_shots):
            text, meas_lost[shot], lost = self._writer.write(segment, atom_lost[shot])
            atom_lost_after.append(lost)
            simulator = stim.TableauSimulator(seed=self._writer.next_seed())
            tableau = tableaus[shot]
            if tableau is not None:
                simulator.set_inverse_tableau(tableau)
            simulator.do(stim.Circuit(text))
            records[shot] = np.asarray(
                simulator.current_measurement_record(), dtype=np.uint8
            )
            tableaus_after.append(simulator.current_inverse_tableau())
        return records, meas_lost, tuple(atom_lost_after), tuple(tableaus_after)

    def _read_block(
        self,
        segment: int,
        block: CircuitBlock,
        m2d: csr_matrix,
        state: _StreamState,
    ) -> tuple[_BlockValues, _StreamState]:
        """
        Simulate one block from `state` and compute its detector values and the
        stream's observable values.

        Args:
            segment: `_PROLOGUE`, `_BODY` or `_EPILOGUE`.
            block: The tiled block, for its reference record and observable support.
            m2d: The block's measurement-to-detector matrix over
                `[tail | own measurements]`; for a body unit, `tiling.body_m2d(unit)`.
            state: The stream's state before the block.

        Returns:
            The block's values and the stream's state after the block: the
            measurement tail advanced to the last `lookback` values and loss flags
            of the stream, and `cumulative_obs` XORed with `obs_supp @ values`.

        """
        records, meas_lost, atom_lost, tableaus = self._simulate(
            segment, state.atom_lost, state.tableaus
        )
        values = records
        if self._convention is RecordConvention.FLIP:
            values = values ^ block.reference
        if self._zero_meas_lost:
            values = np.where(meas_lost.astype(bool), 0, values).astype(np.uint8)
        # The tail holds values after both conversions, so the next block's
        # parities use it as is.
        full_values = np.concatenate((state.tail_values, values), axis=1)
        full_meas_lost = np.concatenate((state.tail_meas_lost, meas_lost), axis=1)
        lookback = self._tiling.lookback
        cumulative_obs = (
            state.cumulative_obs ^ parity_product(block.obs_supp, values.T).T
        )
        block_values = _BlockValues(
            det_values=parity_product(m2d, full_values.T).T,
            det_dirty=or_product(m2d, full_meas_lost.T).T,
            meas_lost=meas_lost.astype(bool),
            cumulative_obs=cumulative_obs,
        )
        after = _StreamState(
            atom_lost=atom_lost,
            tableaus=tableaus,
            tail_values=full_values[:, full_values.shape[1] - lookback :],
            tail_meas_lost=full_meas_lost[:, full_meas_lost.shape[1] - lookback :],
            cumulative_obs=cumulative_obs,
        )
        return block_values, after

    def _blocks(self) -> Iterator[_BlockValues]:
        """
        Simulate `num_shots` fresh shots block by block, each block when it is pulled.

        Yields:
            The prologue, every body unit, then the epilogue.

        """
        tiling = self._tiling
        block, state = self._read_block(
            _PROLOGUE, tiling.prologue, tiling.prologue.m2d, self._initial_state()
        )
        yield block
        for unit in range(self._num_body_units):
            block, state = self._read_block(
                _BODY, tiling.body, tiling.body_m2d(unit), state
            )
            yield block
        block, state = self._read_block(
            _EPILOGUE, tiling.epilogue, tiling.epilogue.m2d, state
        )
        yield block

    def _window(
        self, layout: WindowLayout, blocks: tuple[_BlockValues, ...]
    ) -> StreamedWindow:
        """
        Concatenate the values of a window's blocks, in stream order, into one item.
        """
        target = None
        if layout.kind is WindowKind.EPILOGUE:
            target = TargetData(
                obs=blocks[-1].cumulative_obs,
                info=[{} for _ in range(self._num_shots)],
                convention=self._convention,
            )
        inputs = WindowInputData(
            meas_lost=np.concatenate([b.meas_lost for b in blocks], axis=1),
            det_values=np.concatenate([b.det_values for b in blocks], axis=1),
            det_dirty=np.concatenate([b.det_dirty for b in blocks], axis=1),
            info=[{} for _ in range(self._num_shots)],
            convention=self._convention,
            kind=layout.kind,
            imprint=None,
        )
        return StreamedWindow(inputs=inputs, target=target)

    def __iter__(self) -> Iterator[StreamedWindow]:
        """
        Simulate `num_shots` fresh shots and return one item per window layout.

        Successive iterations continue one generator, so they are independent, and a
        new sampler with the same seed reproduces the first stream.

        Returns:
            One `StreamedWindow` per entry of `layouts`; `target` is None except on
            the EPILOGUE, where `obs` is the observable value of the whole run.

        """
        windows = window_blocks(self._layouts, self._blocks())
        # map keeps no reference to a window after its item is built, so a window's
        # body units are released before the next window's are simulated.
        return map(self._window, self._layouts, windows)
