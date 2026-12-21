# distutils: language = c++
# distutils: extra_compile_args = -std=c++17 -O3
# cython: language_level = 3, boundscheck=False, wraparound=False
"""
`TableauSampler`, the exact full-shot sampler for lossy and lossless circuits.
"""

from libcpp.vector cimport vector
from libc.stdint cimport uint8_t, uint64_t

import stim
import numpy as np
cimport numpy as np
from qec_atom.codes.gf2 import or_product, parity_product
from qec_atom.data.data_classes import RecordConvention, SimData
from qec_atom.circuit_maps import (
    build_m2d_matrix,
    build_obs_supp_matrix,
)
from qec_atom.simulation.loss_writer.loss_writer cimport (
    ParsedCircuitCache,
    WrittenSegment,
    _as_uint8,
    _parse_circuit,
    mt19937_64,
    write_segment,
)

np.import_array()


cdef class TableauSampler:
    """
    Exact sampler for lossy and lossless circuits, one tableau simulation per shot.

    Per shot, the loss writer draws the loss events of the `I_ERROR` and `II_ERROR`
    sites and writes the loss-applied circuit, and a `stim.TableauSimulator` seeded
    from the same `mt19937_64` simulates it, so a fixed `seed` fixes every shot.
    `det_dirty` marks detectors that depend on a lost measurement; their values are
    kept.

    Args:
        circuit: Lossy or lossless circuit; `REPEAT` blocks are flattened.
        zero_meas_lost: Set lost measurement outcomes to 0 before taking parities
            (under FLIP, their deviation from the reference record). With False a
            lost outcome is uniformly random.
        seed: Seed of the `mt19937_64`; None draws a nondeterministic seed.
        loss_cancel_pauli: Cancel a two-qubit error channel on a pair with one lost
            atom, instead of emitting it whole.
        convention: Record convention of `obs` and `det_values`; the strings
            `"raw"` and `"flip"` are accepted.

    Raises:
        TypeError: If `circuit` is not a `stim.Circuit`.
        ValueError: If `convention` is not a record convention, for an unknown
            instruction or a structural gate with parenthesized arguments, and for
            an observable with empty support.
        NotImplementedError: For an instruction or target the loss writer cannot
            represent, such as `MY`, `MPP` or a `rec[-k]` target.

    """

    cdef ParsedCircuitCache _parsed_circuit
    cdef int   _num_detectors
    cdef int   _num_observables
    cdef int   _num_qubits
    cdef int   _num_measurements
    cdef bint  _zero_meas_lost
    cdef bint  _loss_cancel_pauli
    cdef object _convention
    cdef object _m2d
    cdef object _obs_supp
    cdef object _reference
    cdef mt19937_64 _rng

    def __init__(self, circuit, *, bint zero_meas_lost=True, seed=None,
                 bint loss_cancel_pauli=False,
                 convention=RecordConvention.RAW):
        if not isinstance(circuit, stim.Circuit):
            raise TypeError(
                f"circuit must be a stim.Circuit, got {type(circuit).__name__}")
        self._convention = RecordConvention(convention)

        cdef uint64_t c_seed = (
            <uint64_t>seed if seed is not None
            else np.random.default_rng().integers(0, 2**63))
        self._rng = mt19937_64(c_seed)

        flat_circuit = circuit.flattened()
        self._num_detectors = circuit.num_detectors
        self._num_observables = circuit.num_observables
        self._num_qubits = circuit.num_qubits
        self._num_measurements = circuit.num_measurements
        self._zero_meas_lost = zero_meas_lost
        self._loss_cancel_pauli = loss_cancel_pauli

        self._parsed_circuit = _parse_circuit(flat_circuit, self._num_qubits)

        self._m2d = build_m2d_matrix(circuit)
        self._obs_supp = build_obs_supp_matrix(circuit)
        # The reference record is needed only under FLIP; it stays None under RAW.
        if self._convention is RecordConvention.FLIP:
            self._reference = np.asarray(
                circuit.reference_sample(), dtype=np.uint8)

    def sample(self):
        """
        Sample one shot.

        Returns:
            `SimData` with a leading dimension of 1: `obs` bool `[1, n_obs]`,
            `meas_lost` bool `[1, n_meas]`, `det_values` and `det_dirty` bool
            `[1, n_det]`, tagged with the sampler's convention.

        """
        cdef int num_measurements = self._num_measurements

        meas = np.zeros(num_measurements, dtype=np.uint8)
        text, meas_lost, sim_seed = self._write()
        sim = stim.TableauSimulator(seed=sim_seed)
        sim.do(stim.Circuit(text))
        meas_record = np.array(sim.current_measurement_record(), dtype=np.uint8)
        meas[:] = meas_record[:num_measurements]

        if self._reference is not None:
            meas ^= self._reference
        _m2d = self._m2d
        det_dirty = or_product(_m2d, meas_lost)
        if self._zero_meas_lost:
            meas = np.where(meas_lost.astype(bool), 0, meas)
        obs = parity_product(self._obs_supp, meas)
        det_values = parity_product(_m2d, meas)
        return SimData.from_single(
            obs=obs.astype(bool),
            meas_lost=meas_lost.astype(bool),
            det_values=det_values.astype(bool),
            det_dirty=det_dirty.astype(bool),
            convention=self._convention,
        )

    def _write(self):
        """
        Write one shot's loss-applied circuit and draw its simulator seed.

        Returns:
            `(text, meas_lost, sim_seed)`: the stim text, uint8 `[n_meas]` with 1
            where the measured atom is lost, and the `TableauSimulator` seed drawn
            from the generator right after the write.

        """
        cdef ParsedCircuitCache cache = self._parsed_circuit
        cdef vector[uint8_t] atom_lost
        atom_lost.assign(cache.c_data.num_qubits, 0)
        cdef WrittenSegment written = write_segment(
            cache, self._rng, atom_lost, self._loss_cancel_pauli,
        )
        cdef uint64_t sim_seed = self._rng()
        return (
            written.text.decode("utf-8"),
            _as_uint8(written.meas_lost, self._num_measurements),
            int(sim_seed),
        )

    def sample_batch(self, num_shots):
        """
        Sample `num_shots` shots and collate them into one `SimData`.

        Row `i` equals the `i`-th of `num_shots` successive `sample()` calls.

        Returns:
            `SimData` with `obs` bool `[num_shots, n_obs]`, `meas_lost` bool
            `[num_shots, n_meas]`, `det_values` and `det_dirty` bool
            `[num_shots, n_det]`; empty arrays with these trailing dimensions when
            `num_shots <= 0`.

        """
        if num_shots <= 0:
            return SimData(
                obs=np.zeros((0, self._num_observables), dtype=bool),
                meas_lost=np.zeros((0, self._num_measurements), dtype=bool),
                det_values=np.zeros((0, self._num_detectors), dtype=bool),
                det_dirty=np.zeros((0, self._num_detectors), dtype=bool),
                info=[],
                convention=self._convention,
            )
        return SimData.collate([self.sample() for _ in range(num_shots)])
