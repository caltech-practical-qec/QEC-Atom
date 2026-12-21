"""
Reference implementation of a lossless stream: a dense window assembly on the block
maps of `algebra.py`, replayed on given mechanism indicators, and a hand-built
structure whose imprint span is two.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import stim
from scipy.sparse import csr_matrix

from qec_atom.data.data_classes import RecordConvention
from qec_atom.data.window_data import WindowKind
from qec_atom.simulation.stream_sampler.algebra import (
    contributions_onto,
    imprint_det,
    observables,
    own_det,
    window_det,
)
from qec_atom.simulation.stream_sampler.layout import (
    WindowLayout,
    build_layouts,
    epilogue_unit_rows,
)
from qec_atom.unit_structure import (
    CircuitBlock,
    CircuitTiling,
    UnitBlock,
    UnitStructure,
)
from qec_atom.unit_structure.types import COORD_DIM

BoolArray = npt.NDArray[np.bool_]


def _random_map(
    rng: np.random.Generator, rows: int, cols: int, density: float
) -> csr_matrix:
    return csr_matrix((rng.random((rows, cols)) < density).astype(np.uint8))


def _block(
    rng: np.random.Generator,
    n_det: int,
    n_sub: int,
    n_det_unit: int,
    n_mech: int,
    n_obs: int,
    unit_of_row: npt.NDArray[np.int64],
    obs_baseline: npt.NDArray[np.bool_],
) -> UnitBlock:
    coords = np.zeros((n_det, COORD_DIM))
    coords[:, 2] = unit_of_row
    return UnitBlock(
        h_diag=_random_map(rng, n_det, n_mech, 0.3),
        h_sub=tuple(
            _random_map(rng, n_det_unit, n_mech, 0.2) for _ in range(n_sub)
        ),
        l_seg=_random_map(rng, n_obs, n_mech, 0.3),
        p=rng.uniform(0.05, 0.4, n_mech),
        det_baseline=rng.random(n_det) < 0.5,
        obs_baseline=obs_baseline,
        det_coords=coords,
    )


def placeholder_tiling() -> CircuitTiling:
    """
    Return the tiling of an empty circuit, for a hand-built structure that has no
    circuit; the DEM stream path never reads it.
    """
    block = CircuitBlock(
        circuit=stim.Circuit(),
        num_measurements=0,
        m2d=csr_matrix((0, 0), dtype=np.uint8),
        obs_supp=csr_matrix((0, 0), dtype=np.uint8),
        reference=np.zeros(0, dtype=np.uint8),
    )
    return CircuitTiling(
        prologue=block,
        body=block,
        epilogue=block,
        body_lead=(),
        min_body_units=0,
        lookback=0,
        num_qubits=0,
        num_observables=0,
        template_body_units=0,
        body_reference_periodic=True,
    )


def synthetic_structure(span: int, seed: int) -> UnitStructure:
    """
    Return a random structure with `imprint_span = span`.

    Units have one round and four detectors, the prologue one round and the epilogue
    `span + 1` units; `rounds = k + span + 1` gives `k` body units. Baselines are
    nonzero, so RAW differs from FLIP, and the body's observable baseline share is
    nonzero, so the stream's observable baseline depends on the parity of `k`.
    """
    rng = np.random.default_rng(seed)
    n_unit, n_obs = 4, 2
    epilogue_units = span + 1
    return UnitStructure(
        prologue=_block(
            rng, 5, span, n_unit, 7, n_obs, np.zeros(5, dtype=np.int64),
            np.array([True, False]),
        ),
        body=_block(
            rng, n_unit, span, n_unit, 10, n_obs, np.zeros(n_unit, np.int64),
            np.array([False, True]),
        ),
        epilogue=_block(
            rng,
            n_unit * epilogue_units,
            0,
            n_unit,
            9,
            n_obs,
            np.repeat(np.arange(epilogue_units), n_unit),
            np.array([False, False]),
        ),
        unit_rounds=1,
        imprint_span=span,
        prologue_rounds=1,
        epilogue_rounds=epilogue_units,
        num_observables=n_obs,
        body_baseline_periodic=True,
        tiling=placeholder_tiling(),
    )


class DenseReplay:
    """
    Dense window assembly of a lossless stream on recorded mechanism indicators.

    `_draw` serves the given indicators in the order `StreamDEMSampler` draws them.
    """

    def __init__(
        self,
        structure: UnitStructure,
        rounds: int,
        commit_units: int,
        buffer_units: int,
        convention: RecordConvention | str,
        prologue_errors: BoolArray,
        body_errors: BoolArray,
        epilogue_errors: BoolArray,
    ) -> None:
        self._structure = structure
        self._convention = RecordConvention(convention)
        self._num_body_units = structure.body_units_for(rounds)
        self._epilogue_rows = epilogue_unit_rows(structure)
        self._num_shots = prologue_errors.shape[0]
        self._layouts = build_layouts(
            structure, self._num_body_units, commit_units, buffer_units
        )
        self._is_raw = self._convention is RecordConvention.RAW
        if self._is_raw:
            self._baselines = tuple(
                self._baseline_for(layout) for layout in self._layouts
            )
            self._obs_baseline = structure.obs_baseline_for(self._num_body_units)
        assert body_errors.shape[1] == self._num_body_units
        self._recorded = {
            "prologue": prologue_errors[:, None],
            "body": body_errors,
            "epilogue": epilogue_errors[:, None],
        }
        self._served = {"prologue": 0, "body": 0, "epilogue": 0}

    @property
    def imprint_span(self) -> int:
        return self._structure.imprint_span

    def _draw(self, block: str, units: int) -> BoolArray:
        start = self._served[block]
        self._served[block] = start + units
        return self._recorded[block][:, start : start + units]

    def _baseline_for(self, layout: WindowLayout) -> BoolArray:
        structure = self._structure
        tiled = np.tile(structure.body.det_baseline, layout.body_units)
        parts: list[BoolArray] = [tiled]
        if layout.kind is WindowKind.PROLOGUE:
            parts = [structure.prologue.det_baseline, tiled]
        elif layout.kind is WindowKind.EPILOGUE:
            parts = [tiled, structure.epilogue.det_baseline]
        return np.concatenate(parts)

    def _accumulate_observables(self, errors: BoolArray) -> BoolArray:
        batch, units = errors.shape[0], errors.shape[1]
        flat = errors.reshape(batch * units, self._structure.body.num_mech)
        flips = observables(self._structure.body, flat).reshape(
            batch, units, self._structure.num_observables
        )
        return np.asarray(np.bitwise_xor.reduce(flips, axis=1), dtype=bool)

    def _units_before(
        self, held: tuple[BoolArray, ...], first_held: int, start: int
    ) -> BoolArray:
        zero = np.zeros((self._num_shots, self._structure.body.num_mech), dtype=bool)
        return np.stack(
            [
                held[unit - first_held] if unit >= 0 else zero
                for unit in range(start - self.imprint_span, start)
            ],
            axis=1,
        )

    def _body_values(
        self,
        held: tuple[BoolArray, ...],
        first_held: int,
        layout: WindowLayout,
        prologue_errors: BoolArray | None,
    ) -> BoolArray:
        if layout.body_units == 0:
            return np.zeros((self._num_shots, 0), dtype=bool)
        span = self.imprint_span
        width = layout.body_units * self._structure.body.num_detectors
        block_values = window_det(self._structure, np.stack(held, axis=1))[
            :, layout.body_start - first_held :
        ]
        if prologue_errors is None or layout.body_start >= span:
            return np.ascontiguousarray(block_values.reshape(self._num_shots, width))
        stop = layout.body_start + layout.body_units
        rows = [
            block_values[:, index]
            ^ imprint_det(self._structure.prologue, prologue_errors, unit + 1)
            if unit < span
            else block_values[:, index]
            for index, unit in enumerate(range(layout.body_start, stop))
        ]
        return np.stack(rows, axis=1).reshape(self._num_shots, width)

    def _epilogue_values(
        self,
        held: tuple[BoolArray, ...],
        first_held: int,
        epilogue_errors: BoolArray,
        prologue_errors: BoolArray | None,
    ) -> BoolArray:
        span = self.imprint_span
        units = self._num_body_units
        landed = contributions_onto(
            self._structure, self._units_before(held, first_held, units)
        )
        columns = np.zeros(
            (self._num_shots, self._structure.epilogue.num_detectors), dtype=bool
        )
        for target, rows in enumerate(self._epilogue_rows[:span]):
            value = landed[:, target]
            if prologue_errors is not None and units + target < span:
                value = value ^ imprint_det(
                    self._structure.prologue, prologue_errors, units + target + 1
                )
            columns[:, rows] = value
        return own_det(self._structure.epilogue, epilogue_errors) ^ columns

    def _prologue_is_live(self, position: int) -> bool:
        return any(
            layout.body_start < self.imprint_span
            for layout in self._layouts[position + 1 :]
        )

    def stream(self) -> tuple[list[BoolArray], BoolArray]:
        """
        Return the `det_values` of every window, in the replay's convention, and the
        EPILOGUE target `obs`.
        """
        structure = self._structure
        prologue_errors: BoolArray | None = None
        cumulative = np.zeros((self._num_shots, structure.num_observables), dtype=bool)
        held: tuple[BoolArray, ...] = ()
        first_held = 0
        next_unit = 0
        windows: list[BoolArray] = []
        target = cumulative
        for position, layout in enumerate(self._layouts):
            stop = layout.body_start + layout.body_units
            if stop > next_unit:
                fresh = self._draw("body", stop - next_unit)
                cumulative = cumulative ^ self._accumulate_observables(fresh)
                held = held + tuple(
                    np.ascontiguousarray(fresh[:, unit])
                    for unit in range(fresh.shape[1])
                )
                next_unit = stop
            lowest = max(0, layout.body_start - self.imprint_span)
            held = held[lowest - first_held :]
            first_held = lowest

            if layout.kind is WindowKind.PROLOGUE:
                prologue_errors = self._draw("prologue", 1)[:, 0]
                cumulative = cumulative ^ observables(
                    structure.prologue, prologue_errors
                )
                values = np.concatenate(
                    (
                        own_det(structure.prologue, prologue_errors),
                        self._body_values(held, first_held, layout, prologue_errors),
                    ),
                    axis=1,
                )
            elif layout.kind is WindowKind.BODY:
                values = self._body_values(held, first_held, layout, prologue_errors)
            else:
                epilogue_errors = self._draw("epilogue", 1)[:, 0]
                cumulative = cumulative ^ observables(
                    structure.epilogue, epilogue_errors
                )
                values = np.concatenate(
                    (
                        self._body_values(held, first_held, layout, prologue_errors),
                        self._epilogue_values(
                            held, first_held, epilogue_errors, prologue_errors
                        ),
                    ),
                    axis=1,
                )
                target = cumulative ^ self._obs_baseline if self._is_raw else cumulative
            windows.append(values ^ self._baselines[position] if self._is_raw else values)
            if not self._prologue_is_live(position):
                prologue_errors = None
        assert self._served["body"] == self._num_body_units
        return windows, target
