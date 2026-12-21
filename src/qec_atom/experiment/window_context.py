"""
`WindowContext`: one memory experiment cut into units for windows: the experiment at
the stream's round count, the noisy `UnitStructure` of a short template circuit, and a
`BlockContext` of roles per block. The circuit at the stream's round count is never
built.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import stim
from scipy.sparse import csr_matrix

from qec_atom.circuit_maps import detector_coordinates
from qec_atom.codes.css_code import CSSCode
from qec_atom.experiment.circuit_params import MemoryCircuitParams
from qec_atom.experiment.full_shot_context import (
    AncillaInfo,
    DetectorInfo,
    FullShotContext,
    QubitRole,
    ReadoutInfo,
)
from qec_atom.experiment.memory_circuit import (
    build_full_shot_context,
    memory_unit_spec,
)
from qec_atom.experiment.noise_model import AtomicNoiseParams
from qec_atom.unit_structure import (
    CircuitBlock,
    CircuitTiling,
    TemplateTooShortError,
    UnitBlock,
    UnitStructure,
    parse_unit_structure,
)

#: Instructions the tiling strips from its block circuits.
_ANNOTATIONS = frozenset(
    {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
)
#: Declared units of the first template `build_window_context` builds: one for the
#: prologue, two body units and one for the epilogue.
_FIRST_TEMPLATE_UNITS = 4
#: Templates `build_window_context` builds before it gives up, each one unit longer.
_TEMPLATE_ATTEMPTS = 8


@dataclasses.dataclass(frozen=True)
class BlockContext:
    """
    The role tables of one block: the prologue, the body unit or the epilogue.

    Attributes:
        detectors: The block's detectors in block row order, each round relative to
            the block's first detector round and each measurement relative to the
            block's first measurement, so a detector that depends on an earlier block
            lists negative indices.
        ancillas: The block's ancilla measurements in measurement order, relative as
            the detectors.
        readouts: The block's readouts in circuit order, relative as the detectors.

    """

    detectors: tuple[DetectorInfo, ...]
    ancillas: tuple[AncillaInfo, ...]
    readouts: tuple[ReadoutInfo, ...]


@dataclasses.dataclass(frozen=True)
class WindowContext:
    """
    One window decoding problem: the experiment and how its shots split into units.

    Attributes:
        code: The code, copied from the template's full-shot context.
        params: The template's parameters with `num_rounds` the stream's round count.
        qubit_roles: One `QubitRole` per stim qubit, copied from the template.
        structure: The noisy `UnitStructure` of the template circuit, with its tiling.
        prologue: The prologue's role tables.
        body: The role tables of every body unit.
        epilogue: The epilogue's role tables.

    Raises:
        ValueError: When `params.num_rounds` is not admissible for `structure`.

    """

    code: CSSCode
    params: MemoryCircuitParams
    qubit_roles: tuple[QubitRole, ...]
    structure: UnitStructure
    prologue: BlockContext
    body: BlockContext
    epilogue: BlockContext

    def __post_init__(self) -> None:
        self.structure.body_units_for(self.params.num_rounds)

    @classmethod
    def from_structure(
        cls, full_shot: FullShotContext, structure: UnitStructure, *, num_rounds: int
    ) -> WindowContext:
        """
        Cut the template's full-shot context at the blocks of `structure`, which must
        be parsed from `full_shot.circuit` itself, noise and loss included.

        Args:
            full_shot: The template's context; used to slice and re-base its roles,
                and not kept.
            structure: The unit structure parsed from `full_shot.circuit`.
            num_rounds: Rounds of the streamed experiment.

        Returns:
            The window context at `num_rounds` rounds.

        Raises:
            ValueError: As `FullShotContext.validate`; when the structure was parsed
                from another circuit, the template's body units have different roles,
                a readout spans two blocks, or `num_rounds` is not admissible.

        """
        full_shot.validate()
        _check_gates(full_shot.circuit, structure.tiling)
        coords = detector_coordinates(full_shot.circuit)
        blocks = []
        for span in _spans(full_shot, structure):
            block = _slice(full_shot, span)
            _check_block(block, span, coords[list(span.detectors)], full_shot)
            blocks.append(block)
        _check_body_roles(blocks[1:-1])
        return cls(
            code=full_shot.code,
            params=dataclasses.replace(full_shot.params, num_rounds=num_rounds),
            qubit_roles=full_shot.qubit_roles,
            structure=structure,
            prologue=blocks[0],
            body=blocks[1 + len(structure.tiling.body_lead)],
            epilogue=blocks[-1],
        )

    @classmethod
    def build(
        cls,
        full_shot: FullShotContext,
        *,
        num_rounds: int,
        unit_rounds: int,
        unit_offset: int,
    ) -> WindowContext:
        """
        Parse `full_shot.circuit` at the given unit spec and cut the context at its
        blocks. Builder circuits take the spec from `memory_unit_spec`; an external
        circuit declares `unit_offset` and may take `unit_rounds` from
        `infer_unit_rounds`.

        Raises:
            ValueError: As `parse_unit_structure` and `from_structure`.

        """
        structure = parse_unit_structure(
            full_shot.circuit, unit_rounds=unit_rounds, unit_offset=unit_offset
        )
        return cls.from_structure(full_shot, structure, num_rounds=num_rounds)

    def with_rounds(self, num_rounds: int) -> WindowContext:
        """
        Return the context of a stream of `num_rounds` rounds, reusing the parse.
        The parse covers one residue class of the round count modulo `unit_rounds`;
        `build_window_context` builds the context of any other round count.

        Raises:
            ValueError: When `num_rounds` is not admissible for the structure.

        """
        params = dataclasses.replace(self.params, num_rounds=num_rounds)
        return dataclasses.replace(self, params=params)


def build_window_context(
    code: CSSCode, params: MemoryCircuitParams, noise: AtomicNoiseParams
) -> WindowContext:
    """
    Build the window context of a memory stream of `params.num_rounds` rounds. The
    template is the same memory built short, with a round count congruent to
    `params.num_rounds` modulo `unit_rounds`, since the rounds past the last whole
    unit lie in the epilogue. Templates grow by one unit until one parses.

    Args:
        code: The code.
        params: The experiment, with `num_rounds` the stream's round count.
        noise: The noise of the stream, injected into the template.

    Raises:
        ValueError: As `build_full_shot_context` and `WindowContext.build`, or when
            every template is too short.

    """
    unit_rounds, unit_offset = memory_unit_spec(params)
    residue = params.num_rounds % unit_rounds
    for units in range(
        _FIRST_TEMPLATE_UNITS, _FIRST_TEMPLATE_UNITS + _TEMPLATE_ATTEMPTS
    ):
        template_rounds = residue + units * unit_rounds
        template = build_full_shot_context(
            code, dataclasses.replace(params, num_rounds=template_rounds), noise
        )
        try:
            return WindowContext.build(
                template,
                num_rounds=params.num_rounds,
                unit_rounds=unit_rounds,
                unit_offset=unit_offset,
            )
        except TemplateTooShortError as error:
            too_short = error
    raise ValueError(
        f"no template of up to {template_rounds} rounds parses for a stream of "
        f"{params.num_rounds} rounds: the parse still finds a template of "
        f"{_FIRST_TEMPLATE_UNITS + _TEMPLATE_ATTEMPTS - 1} units too short."
    ) from too_short


@dataclasses.dataclass(frozen=True)
class _Span:
    """
    One block of a full-shot context and the structure's matching block.

    Attributes:
        first_round: The block's first detector round.
        detectors: Indices of the block's detectors in the context, in block row
            order.
        start: Index of the block's first measurement.
        stop: One past the index of its last measurement.
        unit_block: The structure's Pauli block.
        circuit_block: The tiling's block.
        m2d: The block's measurement-to-detector matrix in the tiling (a leading
            body unit's own, from `body_lead`).
        lookback: The tiling's lookback.

    """

    first_round: int
    detectors: tuple[int, ...]
    start: int
    stop: int
    unit_block: UnitBlock
    circuit_block: CircuitBlock
    m2d: csr_matrix
    lookback: int


def _refuse(detail: str) -> ValueError:
    """Build the `ValueError` for a structure parsed from another circuit."""
    return ValueError(
        f"the unit structure was parsed from another circuit than the full-shot "
        f"context's: {detail}."
    )


def _check_gates(circuit: stim.Circuit, tiling: CircuitTiling) -> None:
    """
    Check that the tiling's block circuits, the body repeated `template_body_units`
    times, are the context circuit without its annotations.
    """
    expected = stim.Circuit()
    for instruction in circuit.flattened():
        if instruction.name not in _ANNOTATIONS:
            expected.append(instruction)
    rebuilt = stim.Circuit()
    body = [tiling.body] * tiling.template_body_units
    for block in [tiling.prologue, *body, tiling.epilogue]:
        for instruction in block.circuit:
            rebuilt.append(instruction)
    if rebuilt != expected:
        raise _refuse("the block circuits differ from the context circuit")


def _spans(full_shot: FullShotContext, structure: UnitStructure) -> list[_Span]:
    """
    Return the span of the prologue, of each template body unit and of the epilogue,
    cut as the tiling cuts: detectors by round, measurements by the block
    measurement counts.
    """
    tiling = structure.tiling
    units = tiling.template_body_units
    rounds = np.array([d.round for d in full_shot.detectors], dtype=np.int64)
    order = np.argsort(rounds, kind="stable")
    first = int(rounds.min())
    starts = [first, first + structure.prologue_rounds]
    starts += [starts[-1] + (j + 1) * structure.unit_rounds for j in range(units)]
    stops = [*starts[1:], None]
    counts = [tiling.prologue.num_measurements]
    counts += [tiling.body.num_measurements] * units
    counts += [tiling.epilogue.num_measurements]
    meas = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    unit_blocks = [structure.prologue, *[structure.body] * units, structure.epilogue]
    circuit_blocks = [tiling.prologue, *[tiling.body] * units, tiling.epilogue]
    m2ds = [tiling.prologue.m2d, *map(tiling.body_m2d, range(units))]
    m2ds.append(tiling.epilogue.m2d)
    spans = []
    for index in range(units + 2):
        stop = stops[index]
        held = rounds[order] >= starts[index]
        if stop is not None:
            held &= rounds[order] < stop
        spans.append(
            _Span(
                first_round=starts[index],
                detectors=tuple(int(i) for i in order[held]),
                start=int(meas[index]),
                stop=int(meas[index + 1]),
                unit_block=unit_blocks[index],
                circuit_block=circuit_blocks[index],
                m2d=m2ds[index],
                lookback=tiling.lookback,
            )
        )
    return spans


def _slice(full_shot: FullShotContext, span: _Span) -> BlockContext:
    """
    Return the roles of one block, re-based on its first detector round and its first
    measurement.

    Raises:
        ValueError: When a readout has measurements both inside and outside the
            block.

    """

    def rebase(meas: Sequence[int]) -> tuple[int, ...]:
        return tuple(m - span.start for m in meas)

    detectors = tuple(
        dataclasses.replace(
            full_shot.detectors[i],
            round=full_shot.detectors[i].round - span.first_round,
            meas=rebase(full_shot.detectors[i].meas),
        )
        for i in span.detectors
    )
    ancillas = tuple(
        dataclasses.replace(
            a, round=a.round - span.first_round, meas=a.meas - span.start
        )
        for a in full_shot.ancillas
        if span.start <= a.meas < span.stop
    )
    readouts = []
    for readout in full_shot.readouts:
        held = [span.start <= m < span.stop for m in readout.meas]
        if any(held) and not all(held):
            raise ValueError(
                f"the {readout.role} readout of round {readout.round} has "
                "measurements in two blocks; a readout must lie in one block."
            )
        if held and all(held):
            readouts.append(
                dataclasses.replace(
                    readout,
                    round=readout.round - span.first_round,
                    meas=rebase(readout.meas),
                )
            )
    return BlockContext(
        detectors=detectors, ancillas=ancillas, readouts=tuple(readouts)
    )


def _check_block(
    block: BlockContext,
    span: _Span,
    coords: npt.NDArray[np.float64],
    full_shot: FullShotContext,
) -> None:
    """
    Check one block's roles against the structure's block: detector count,
    coordinates (rounds relative to the block), measurement sets and observable
    supports.

    Args:
        block: The block's roles.
        span: The block's span and the structure's matching block.
        coords: float64 `[n_det_block, 4]`, the coordinates of the block's detectors
            in the context circuit, in block row order.
        full_shot: The template's context.

    """
    unit_block = span.unit_block
    if len(block.detectors) != unit_block.num_detectors:
        raise _refuse(
            f"a block holds {len(block.detectors)} detectors in the context but "
            f"{unit_block.num_detectors} in the structure"
        )
    relative = coords.copy()
    relative[:, 2] -= span.first_round
    if not np.array_equal(relative, unit_block.det_coords):
        raise _refuse("a block's detector coordinates differ")
    m2d = span.m2d
    for row, detector in enumerate(block.detectors):
        columns = m2d.indices[m2d.indptr[row] : m2d.indptr[row + 1]]
        if tuple(sorted(int(c) - span.lookback for c in columns)) != detector.meas:
            raise _refuse(
                f"the detector of round {detector.round + span.first_round} in block "
                f"row {row} depends on other measurements"
            )
    obs_supp = span.circuit_block.obs_supp
    for index, observable in enumerate(full_shot.observables):
        own = tuple(m - span.start for m in observable if span.start <= m < span.stop)
        columns = obs_supp.indices[obs_supp.indptr[index] : obs_supp.indptr[index + 1]]
        if tuple(sorted(int(c) for c in columns)) != own:
            raise _refuse(f"observable {index} has another support in a block")


def _check_body_roles(units: Sequence[BlockContext]) -> None:
    """
    Check that every body unit of the template has the same roles up to the round
    shift. Detector measurement sets are left out: a leading unit may depend on the
    prologue through its own `m2d`, which `_check_block` checked.

    Raises:
        ValueError: When a body unit's roles differ from body unit 0's.

    """

    def roles(block: BlockContext) -> BlockContext:
        return dataclasses.replace(
            block,
            detectors=tuple(dataclasses.replace(d, meas=()) for d in block.detectors),
        )

    for index, unit in enumerate(units):
        if roles(unit) != roles(units[0]):
            raise ValueError(
                f"body unit {index} of the template has other roles than body "
                "unit 0 (detector checks, ancilla measurements or readouts), so one "
                "body block context cannot describe every unit."
            )
