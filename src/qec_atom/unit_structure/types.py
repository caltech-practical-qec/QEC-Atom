"""
The frozen results of parsing a template memory circuit: the Pauli-layer decomposition
(`UnitBlock`, `UnitStructure`) and the circuit tiling it holds (`CircuitBlock`,
`CircuitTiling`). `_Layers` is the structure without its tiling.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt
import stim
from scipy.sparse import csr_matrix

from qec_atom.codes.gf2 import parity_product

#: Detector coordinate width `(x, y, round, type)`, as `detector_coordinates` requires.
COORD_DIM = 4


@dataclasses.dataclass(frozen=True)
class UnitBlock:
    """
    The error mechanisms owned by one block of the Pauli layer.

    Rows of the block maps follow `(round, detector id)` order; columns follow the
    DEM order of the owned mechanisms.

    Attributes:
        h_diag: uint8 CSR `[n_det_block, n_mech]`, the detectors of this block each
            mechanism flips.
        h_sub: One uint8 CSR `[n_det_unit, n_mech]` per later unit a mechanism
            reaches: `h_sub[i]` covers the `(i + 1)`-th unit after the block (body
            unit `i` for the prologue). `imprint_span` entries for the prologue and
            the body, none for the epilogue.
        l_seg: uint8 CSR `[num_observables, n_mech]`, the observables each mechanism
            flips.
        p: float64 `[n_mech]`, the probability of each mechanism.
        det_baseline: bool `[n_det_block]`, the detector baseline of the block's own
            detectors.
        obs_baseline: bool `[num_observables]`, the block's observable baseline share
            `O_b @ M_0b` over its own measurements; `UnitStructure.obs_baseline_for`
            composes the shares.
        det_coords: float64 `[n_det_block, COORD_DIM]`, detector coordinates with the
            round (column 2) relative to the block's first round.
        dem_columns: int64 `[n_mech]`, the index in the template circuit's DEM of
            each mechanism, so that `p` can be rebound to another noise level of the
            same circuit; None on a block built otherwise.

    """

    h_diag: csr_matrix
    h_sub: tuple[csr_matrix, ...]
    l_seg: csr_matrix
    p: npt.NDArray[np.float64]
    det_baseline: npt.NDArray[np.bool_]
    obs_baseline: npt.NDArray[np.bool_]
    det_coords: npt.NDArray[np.float64]
    dem_columns: npt.NDArray[np.int64] | None = None

    @property
    def num_detectors(self) -> int:
        """
        Number of detectors the block owns, `n_det_block`.
        """
        return int(self.h_diag.shape[0])

    @property
    def num_mech(self) -> int:
        """
        Number of error mechanisms the block owns, `n_mech`.
        """
        return int(self.h_diag.shape[1])


class TemplateTooShortError(ValueError):
    """
    A template circuit holds too few units to be decomposed.

    The same memory built with more rounds parses; a `ValueError` of any other kind
    does not go away with more rounds.
    """


def _body_units_for(
    rounds: int, *, unit_rounds: int, prologue_rounds: int, epilogue_rounds: int
) -> int:
    """
    Return the number of body units `k` of a memory with `rounds` rounds.

    Raises:
        ValueError: When no integer `k >= 0` satisfies
            `rounds + 1 = prologue_rounds + k * unit_rounds + epilogue_rounds`.

    """
    n_det_rounds = rounds + 1
    residual = n_det_rounds - prologue_rounds - epilogue_rounds
    if residual < 0 or residual % unit_rounds != 0:
        base = prologue_rounds + epilogue_rounds - 1
        raise ValueError(
            f"{rounds} rounds have {n_det_rounds} detector rounds, which "
            f"a {prologue_rounds}-round prologue, whole "
            f"{unit_rounds}-round units and a {epilogue_rounds}"
            f"-round epilogue cannot tile; the admissible round counts are "
            f"{base} + k * {unit_rounds} for integer k >= 0."
        )
    return residual // unit_rounds


@dataclasses.dataclass(frozen=True)
class UnitStructure:
    """
    The Pauli-layer decomposition of a memory DEM: a prologue, one body unit that
    repeats any admissible number of times, and an epilogue.

    Attributes:
        prologue: The `UnitBlock` of the mechanisms the prologue owns.
        body: The `UnitBlock` of one body unit, repeated per unit.
        epilogue: The `UnitBlock` of the mechanisms the epilogue owns.
        unit_rounds: Detector rounds per body unit.
        imprint_span: Largest number of units past its owner unit that a mechanism
            reaches.
        prologue_rounds: Detector rounds of the prologue.
        epilogue_rounds: Detector rounds of the epilogue, counting the readout round.
        num_observables: Number of observables of the template circuit.
        body_baseline_periodic: True when every body unit of the template circuit
            has the body's `det_baseline`, so that one body baseline, repeated per
            unit, converts between RAW and FLIP at any round count. False when a
            first body unit's detectors depend on prologue measurements with a
            nonzero reference value.
        tiling: The `CircuitTiling` of the template circuit as supplied, loss
            instructions included, cut at the same block boundaries.
        num_dem_mechanisms: Mechanisms of the template circuit's DEM, which a
            probability rebind checks the new circuit against; None on a structure
            built otherwise.

    """

    prologue: UnitBlock
    body: UnitBlock
    epilogue: UnitBlock
    unit_rounds: int
    imprint_span: int
    prologue_rounds: int
    epilogue_rounds: int
    num_observables: int
    body_baseline_periodic: bool
    tiling: CircuitTiling
    num_dem_mechanisms: int | None = None

    def obs_baseline_for(self, body_units: int) -> npt.NDArray[np.bool_]:
        """
        Return the observable baseline of a stream with `body_units` body units.

        The prologue's share XOR the body's when `body_units` is odd XOR the
        epilogue's; this holds because the parse requires the reference record to
        repeat per body unit.

        Returns:
            bool `[num_observables]`.

        """
        odd = bool(body_units % 2)
        return (
            self.prologue.obs_baseline
            ^ (self.body.obs_baseline & odd)
            ^ self.epilogue.obs_baseline
        )

    def body_units_for(self, rounds: int) -> int:
        """
        Return the number of body units `k` of a memory with `rounds` rounds.

        Args:
            rounds: Rounds `R` of the memory, which has `R + 1` detector rounds
                counting the readout round.

        Returns:
            The `k >= 0` with
            `rounds + 1 = prologue_rounds + k * unit_rounds + epilogue_rounds`.

        Raises:
            ValueError: When no integer `k >= 0` satisfies that equation.

        """
        return _body_units_for(
            rounds,
            unit_rounds=self.unit_rounds,
            prologue_rounds=self.prologue_rounds,
            epilogue_rounds=self.epilogue_rounds,
        )


@dataclasses.dataclass(frozen=True)
class _PauliBlock:
    """
    A `UnitBlock` without its observable baseline share, which the tiling gives.
    """

    h_diag: csr_matrix
    h_sub: tuple[csr_matrix, ...]
    l_seg: csr_matrix
    p: npt.NDArray[np.float64]
    det_baseline: npt.NDArray[np.bool_]
    det_coords: npt.NDArray[np.float64]
    dem_columns: npt.NDArray[np.int64] | None = None

    @property
    def num_detectors(self) -> int:
        """Number of detectors the block owns, `n_det_block`."""
        return int(self.h_diag.shape[0])

    @property
    def num_mech(self) -> int:
        """Number of error mechanisms the block owns, `n_mech`."""
        return int(self.h_diag.shape[1])

    def with_obs_baseline(self, share: npt.NDArray[np.bool_]) -> UnitBlock:
        """Return the `UnitBlock` of this block and its observable baseline share."""
        fields = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return UnitBlock(**fields, obs_baseline=share)


@dataclasses.dataclass(frozen=True)
class _Layers:
    """
    A `UnitStructure` without its tiling, as `assemble_unit_structure` returns it.

    The blocks lack their observable baseline shares; `obs_baseline` holds the
    template circuit's whole observable baseline, which the shares must compose to.
    """

    prologue: _PauliBlock
    body: _PauliBlock
    epilogue: _PauliBlock
    unit_rounds: int
    imprint_span: int
    prologue_rounds: int
    epilogue_rounds: int
    num_observables: int
    obs_baseline: npt.NDArray[np.bool_]
    body_baseline_periodic: bool
    num_dem_mechanisms: int | None = None

    def body_units_for(self, rounds: int) -> int:
        """
        Return the number of body units `k` of a memory with `rounds` rounds.
        """
        return _body_units_for(
            rounds,
            unit_rounds=self.unit_rounds,
            prologue_rounds=self.prologue_rounds,
            epilogue_rounds=self.epilogue_rounds,
        )

    def with_tiling(self, tiling: CircuitTiling) -> UnitStructure:
        """
        Return the `UnitStructure` of these layers and `tiling`, each block with its
        observable baseline share `O_b @ M_0b` from the tiling.

        Raises:
            ValueError: When the shares do not compose to the template circuit's
                observable baseline at its own number of body units.

        """
        blocks = {
            name: getattr(self, name).with_obs_baseline(
                parity_product(block.obs_supp, block.reference)
            )
            for name, block in (
                ("prologue", tiling.prologue),
                ("body", tiling.body),
                ("epilogue", tiling.epilogue),
            )
        }
        kept = {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name not in blocks and f.name != "obs_baseline"
        }
        structure = UnitStructure(**blocks, **kept, tiling=tiling)
        composed = structure.obs_baseline_for(tiling.template_body_units)
        if not np.array_equal(composed, self.obs_baseline):
            raise ValueError(
                f"the observable baseline shares of the blocks compose to "
                f"{composed.astype(int).tolist()} at the template's "
                f"{tiling.template_body_units} body units, but the template's "
                f"observable baseline is {self.obs_baseline.astype(int).tolist()}."
            )
        return structure


@dataclasses.dataclass(frozen=True)
class CircuitBlock:
    """
    One block of a tiled circuit: its instructions and its slices of the template's
    matrices and reference record.

    Attributes:
        circuit: The block's gates, noise channels and measurements, without the
            `ANNOTATIONS` instructions.
        num_measurements: Number of measurements the block owns, `n_meas_block`.
        m2d: uint8 CSR `[n_det_block, lookback + n_meas_block]`, the block's
            detectors, ordered by (round, detector id), over the `lookback`
            measurements before the block followed by the block's own.
        obs_supp: uint8 CSR `[n_obs, n_meas_block]`, the observable support over the
            block's own measurements.
        reference: uint8 `[n_meas_block]`, the block's slice of the reference record.

    """

    circuit: stim.Circuit
    num_measurements: int
    m2d: csr_matrix
    obs_supp: csr_matrix
    reference: npt.NDArray[np.uint8]

    @property
    def num_detectors(self) -> int:
        """
        Number of detectors the block owns, `n_det_block`.
        """
        return int(self.m2d.shape[0])


@dataclasses.dataclass(frozen=True)
class CircuitTiling:
    """
    A template memory circuit tiled into a prologue, a repeated body unit and an
    epilogue.

    An experiment of `k` body units runs the prologue, `k` copies of the body and
    the epilogue; body unit `j` takes its measurement-to-detector matrix from
    `body_m2d(j)`.

    Attributes:
        body_lead: The `m2d` of each leading body unit whose detectors depend on
            prologue measurements; every later unit uses `body.m2d`.
        min_body_units: Fewest body units the tiling runs, so that every measurement
            the epilogue depends on lies in a body unit.
        lookback: Most measurements before its block that a detector depends on.
        num_qubits: Number of qubits of the template circuit.
        num_observables: Number of observables of the template circuit.
        template_body_units: Number of body units of the template circuit.
        body_reference_periodic: True if every body unit of the template has the same
            slice of the reference record.

    """

    prologue: CircuitBlock
    body: CircuitBlock
    epilogue: CircuitBlock
    body_lead: tuple[csr_matrix, ...]
    min_body_units: int
    lookback: int
    num_qubits: int
    num_observables: int
    template_body_units: int
    body_reference_periodic: bool

    def body_m2d(self, unit: int) -> csr_matrix:
        """
        Return the measurement-to-detector matrix of 0-based body unit `unit`.
        """
        if unit < len(self.body_lead):
            return self.body_lead[unit]
        return self.body.m2d

    def validate_rounds(self, num_body_units: int) -> None:
        """
        Validate that an experiment of `num_body_units` body units can be tiled.

        Args:
            num_body_units: Body units of the experiment, not its rounds:
                `UnitStructure.body_units_for(rounds)`.

        Raises:
            ValueError: If `num_body_units` is below `min_body_units`.

        """
        if num_body_units < self.min_body_units:
            raise ValueError(
                f"the epilogue depends on measurements {self.min_body_units} body "
                f"unit(s) back, so the tiling runs {self.min_body_units} or more body "
                f"units, not {num_body_units}; sample a shorter experiment whole "
                "with TableauSampler."
            )
