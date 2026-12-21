"""
`StreamDEMSampler`: streams of a lossless memory experiment sampled window by window
from unit-block DEMs.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import stim

from qec_atom.circuit_maps import has_loss_instructions
from qec_atom.data.data_classes import RecordConvention, TargetData
from qec_atom.data.window_data import StreamedWindow, WindowInputData, WindowKind
from qec_atom.experiment.window_context import WindowContext
from qec_atom.simulation.stream_sampler.dem_blocks import (
    chunk_dem,
    epilogue_dem,
    prologue_dem,
)
from qec_atom.simulation.stream_sampler.layout import (
    WindowLayout,
    build_layouts,
    epilogue_unit_rows,
    window_blocks,
)

logger = logging.getLogger(__name__)

_SEED_BOUND = 2**63

BoolArray = npt.NDArray[np.bool_]
UnitValues = tuple[BoolArray, ...]


def _split_units(values: BoolArray, width: int) -> UnitValues:
    """Split detector values `[n_shots, units * width]` into one view per unit."""
    return tuple(
        values[:, start : start + width] for start in range(0, values.shape[1], width)
    )


@dataclasses.dataclass(frozen=True)
class _Block:
    """
    One block of a stream for the whole batch: the prologue, a body unit or the
    epilogue.

    Attributes:
        det_values: bool `[num_shots, n_det_block]`, the FLIP values of the block's
            own detectors, with the imprint of every earlier block applied.
        cumulative_obs: bool `[num_shots, n_obs]`, the FLIP observable values of the
            blocks sampled when this one was yielded: for a body unit, the stream up
            to and including its unit chunk; for the epilogue, the whole experiment.

    """

    det_values: BoolArray
    cumulative_obs: BoolArray


class StreamDEMSampler:
    """
    Sampler of whole lossless memory experiments, one stream item per window.

    Each iteration samples a new experiment of `num_shots` shots from the unit-block
    DEMs of `context.structure`. Body units are sampled in unit chunks of
    `chunk_units` units, each chunk when the first window holding one of its units
    comes up; the chunk's imprint on the next `imprint_span` units is carried to the
    next chunk, and a unit is released once no later window holds it.
    """

    def __init__(
        self,
        context: WindowContext,
        commit_units: int,
        buffer_units: int,
        num_shots: int,
        seed: int | None = None,
        convention: RecordConvention | str = RecordConvention.RAW,
        chunk_units: int = 32,
    ) -> None:
        """
        Validate the arguments, build the window layout and compile the samplers.

        Args:
            context: Window context of a lossless template circuit; the sampler
                reads its `structure` and streams `params.num_rounds` rounds.
            commit_units: Number of body units in a window's commit region.
            buffer_units: Number of look-ahead body units after the commit region.
            num_shots: Number of shots of every stream.
            seed: Seed of the `numpy` generator that seeds every compiled sampler
                (prologue, epilogue, then chunk lengths longest first); None draws
                fresh entropy.
            convention: Record convention of `det_values` and of the EPILOGUE
                target, a `RecordConvention` or the string `"raw"` or `"flip"`.
            chunk_units: Number of body units sampled per call of the compiled
                sampler; the last unit chunk of a stream holds the remainder.

        Raises:
            ValueError: If the circuit holds loss instructions, an argument is out
                of range, RAW is requested without
                `structure.body_baseline_periodic`, or the epilogue spans fewer than
                `imprint_span` units.

        """
        structure = context.structure
        rounds = context.params.num_rounds
        tiling = structure.tiling
        if any(
            has_loss_instructions(block.circuit)
            for block in (tiling.prologue, tiling.body, tiling.epilogue)
        ):
            raise ValueError(
                "StreamDEMSampler samples only lossless circuits, but the circuit "
                "of the window context holds I_ERROR / II_ERROR instructions. Use "
                "StreamTableauSampler for lossy circuits."
            )
        if commit_units < 1:
            raise ValueError(f"commit_units must be at least 1, got {commit_units}.")
        if commit_units < structure.imprint_span:
            raise ValueError(
                f"commit_units must be at least the imprint_span "
                f"{structure.imprint_span}, got {commit_units}; a shorter commit "
                "region would make the next imprint depend on units an "
                "earlier window already committed."
            )
        if buffer_units < 0:
            raise ValueError(f"buffer_units must not be negative, got {buffer_units}.")
        if num_shots < 1:
            raise ValueError(f"num_shots must be at least 1, got {num_shots}.")
        if chunk_units < 1:
            raise ValueError(f"chunk_units must be at least 1, got {chunk_units}.")
        self._convention = RecordConvention(convention)
        if (
            self._convention is RecordConvention.RAW
            and not structure.body_baseline_periodic
        ):
            raise ValueError(
                "RecordConvention.RAW repeats one detector baseline per window "
                "unit, but the body units of the parsed circuit do not share a "
                "det_baseline; stream this structure with convention='flip'."
            )
        self._context = context
        self._structure = structure
        self._num_body_units = structure.body_units_for(rounds)
        self._epilogue_rows = epilogue_unit_rows(structure)
        if len(self._epilogue_rows) < structure.imprint_span:
            raise ValueError(
                f"the epilogue spans {len(self._epilogue_rows)} units but "
                f"mechanisms reach {structure.imprint_span} units past their "
                "owner unit; the last body units would imprint on detectors the "
                "circuit does not have."
            )
        self._commit_units = commit_units
        self._buffer_units = buffer_units
        self._num_shots = num_shots
        self._chunk_units = chunk_units
        self._layouts = build_layouts(
            structure, self._num_body_units, commit_units, buffer_units
        )
        self._is_raw = self._convention is RecordConvention.RAW
        if self._is_raw:
            self._baselines = tuple(
                self._baseline_for(layout) for layout in self._layouts
            )
            self._obs_baseline = structure.obs_baseline_for(self._num_body_units)
        rng = np.random.default_rng(seed)
        self._prologue_sampler = prologue_dem(structure).compile_sampler(
            seed=int(rng.integers(_SEED_BOUND))
        )
        self._epilogue_sampler = epilogue_dem(structure).compile_sampler(
            seed=int(rng.integers(_SEED_BOUND))
        )
        lengths = {
            min(chunk_units, self._num_body_units - start)
            for start in range(0, self._num_body_units, chunk_units)
        }
        self._unit_chunk_samplers = {
            units: chunk_dem(structure, units).compile_sampler(
                seed=int(rng.integers(_SEED_BOUND))
            )
            for units in sorted(lengths, reverse=True)
        }
        logger.info(
            "window stream: rounds=%d body_units=%d commit_units=%d "
            "buffer_units=%d imprint_span=%d windows=%d num_shots=%d "
            "chunk_units=%d convention=%s",
            rounds,
            self._num_body_units,
            commit_units,
            buffer_units,
            self.imprint_span,
            len(self._layouts),
            num_shots,
            chunk_units,
            self._convention.value,
        )

    @property
    def context(self) -> WindowContext:
        """The window context the sampler streams."""
        return self._context

    @property
    def layouts(self) -> tuple[WindowLayout, ...]:
        """Window layout of every stream, one `WindowLayout` per stream item."""
        return self._layouts

    @property
    def num_body_units(self) -> int:
        """Number of body units of the experiment at the requested rounds."""
        return self._num_body_units

    @property
    def commit_units(self) -> int:
        """Number of body units in a window's commit region."""
        return self._commit_units

    @property
    def buffer_units(self) -> int:
        """Number of look-ahead body units after the commit region."""
        return self._buffer_units

    @property
    def num_shots(self) -> int:
        """Number of shots of every stream."""
        return self._num_shots

    @property
    def chunk_units(self) -> int:
        """Number of body units sampled per call of the compiled sampler."""
        return self._chunk_units

    @property
    def imprint_span(self) -> int:
        """Number of units past its owner unit that a Pauli mechanism reaches."""
        return self._structure.imprint_span

    @property
    def convention(self) -> RecordConvention:
        """Record convention of `det_values` and of the EPILOGUE target."""
        return self._convention

    def _baseline_for(self, layout: WindowLayout) -> BoolArray:
        """
        Return the RAW detector baseline of one window: the body `det_baseline`
        repeated per window unit, preceded by the prologue's baseline on the PROLOGUE
        and followed by the epilogue's on the EPILOGUE. Shape bool
        `[layout.num_detectors]`. Called only under RAW.
        """
        structure = self._structure
        tiled = np.tile(structure.body.det_baseline, layout.body_units)
        parts: list[BoolArray] = [tiled]
        if layout.kind is WindowKind.PROLOGUE:
            parts = [structure.prologue.det_baseline, tiled]
        elif layout.kind is WindowKind.EPILOGUE:
            parts = [tiled, structure.epilogue.det_baseline]
        return np.concatenate(parts)

    def _sample(self, compiled: stim.CompiledDemSampler) -> tuple[BoolArray, BoolArray]:
        """
        Sample `num_shots` shots of one compiled DEM sampler.

        Returns:
            `(det, obs)`: FLIP detector values bool `[num_shots, n_det]` and
            observable values bool `[num_shots, n_obs]`.

        """
        det, obs, _ = compiled.sample(self._num_shots)
        return np.asarray(det, dtype=bool), np.asarray(obs, dtype=bool)

    def _sample_prologue(self) -> tuple[BoolArray, BoolArray, UnitValues]:
        """
        Sample the prologue block.

        Returns:
            `(obs, own, imprint)`: its observable values bool `[num_shots, n_obs]`,
            its own detector values bool `[num_shots, n_det_prologue]`, and its
            imprint on the `imprint_span` units after it, one bool
            `[num_shots, n_det_unit]` per unit.

        """
        det, obs = self._sample(self._prologue_sampler)
        own = self._structure.prologue.num_detectors
        width = self._structure.body.num_detectors
        return obs, det[:, :own], _split_units(det[:, own:], width)

    def _sample_unit_chunk(
        self, units: int, imprint: UnitValues
    ) -> tuple[BoolArray, UnitValues]:
        """
        Sample a unit chunk of `units` body units and apply the imprint of everything
        before it.

        An incoming imprint that reaches past a chunk shorter than `imprint_span`
        lands in the outgoing imprint and is carried on.

        Args:
            units: Number of body units in the unit chunk.
            imprint: Imprint of the prologue and of the body units before the unit
                chunk on the `imprint_span` units from the unit chunk's first unit
                on, one bool `[num_shots, n_det_unit]` per unit.

        Returns:
            `(obs, rows)`: the unit chunk's observable values bool `[num_shots, n_obs]`,
            and one bool `[num_shots, n_det_unit]` per unit: the unit chunk's `units`
            units, complete, then the imprint on the next `imprint_span` units.

        """
        det, obs = self._sample(self._unit_chunk_samplers[units])
        rows = _split_units(det, self._structure.body.num_detectors)
        span = self.imprint_span
        return obs, tuple(
            row ^ imprint[index] if index < span else row
            for index, row in enumerate(rows)
        )

    def _sample_epilogue(self, imprint: UnitValues) -> tuple[BoolArray, BoolArray]:
        """
        Sample the epilogue block and apply the incoming imprint to its first
        `imprint_span` units.

        Args:
            imprint: Imprint of the blocks before the epilogue on the
                `imprint_span` units after the last body unit, one bool
                `[num_shots, n_det_unit]` per unit.

        Returns:
            `(obs, values)`: its observable values bool `[num_shots, n_obs]` and
            the FLIP values of its own detectors bool `[num_shots, n_det_epilogue]`.

        """
        det, obs = self._sample(self._epilogue_sampler)
        columns = np.zeros_like(det)
        # The imprint of a body unit has the body unit's detector layout; the
        # assignment relies on each of the epilogue's first imprint_span units
        # holding n_det_unit detectors in that same order.
        for target, rows in enumerate(self._epilogue_rows[: self.imprint_span]):
            columns[:, rows] = imprint[target]
        return obs, det ^ columns

    def _blocks(self) -> Iterator[_Block]:
        """
        Sample one new experiment block by block: the prologue, every body unit, then
        the epilogue. A unit chunk is sampled when its first body unit is pulled, and
        the imprint on the `imprint_span` units after the last sampled block is
        carried from each block to the next.

        Yields:
            The blocks in stream order, `num_body_units + 2` of them.

        """
        cumulative, own, imprint = self._sample_prologue()
        yield _Block(own, cumulative)
        # own is a view of the prologue sample, which would otherwise live for the
        # whole stream.
        del own
        for start in range(0, self._num_body_units, self._chunk_units):
            units = min(self._chunk_units, self._num_body_units - start)
            obs, rows = self._sample_unit_chunk(units, imprint)
            cumulative = cumulative ^ obs
            imprint = rows[units:]
            for row in rows[:units]:
                yield _Block(row, cumulative)
        obs, values = self._sample_epilogue(imprint)
        yield _Block(values, cumulative ^ obs)

    def _window(self, position: int, blocks: tuple[_Block, ...]) -> StreamedWindow:
        """
        Concatenate the blocks of window `position`, in stream order, into one stream
        item. Under RAW the window's baseline is XORed onto the detector values and
        the observable baseline onto the EPILOGUE target; `imprint`, `meas_lost` and
        `det_dirty` are None.
        """
        layout = self._layouts[position]
        det_values = np.concatenate([block.det_values for block in blocks], axis=1)
        if self._is_raw:
            det_values = det_values ^ self._baselines[position]
        target = None
        if layout.kind is WindowKind.EPILOGUE:
            obs = blocks[-1].cumulative_obs
            target = TargetData(
                obs=obs ^ self._obs_baseline if self._is_raw else obs,
                info=[{} for _ in range(self._num_shots)],
                convention=self._convention,
            )
        inputs = WindowInputData(
            meas_lost=None,
            det_values=det_values,
            det_dirty=None,
            info=[{} for _ in range(self._num_shots)],
            convention=self._convention,
            kind=layout.kind,
            imprint=None,
        )
        return StreamedWindow(inputs=inputs, target=target)

    def __iter__(self) -> Iterator[StreamedWindow]:
        """
        Sample one new experiment and return its windows in stream order.

        Every iteration advances the compiled samplers, so successive streams are
        independent, and a new sampler with the same seed reproduces the first stream.

        Returns:
            One `StreamedWindow` per entry of `layouts`, with the window's full
            detector values, bool `[num_shots, num_detectors]` of the layout.
            `target` is None except on the EPILOGUE, where `obs`, bool
            `[num_shots, n_obs]`, is the observable value of the whole experiment.

        """
        windows = window_blocks(self._layouts, self._blocks())
        # map keeps no reference to a window after its item is built, so a window's
        # body units are released before the next window's are sampled.
        return map(self._window, range(len(self._layouts)), windows)
