"""Tests for the LMDB dataset writer, entry codec and shard plan."""

from __future__ import annotations

import json
import mmap
import pathlib

import numpy as np
import pytest
import stim

from qec_atom.codes import repetition_code
from qec_atom.data.data_classes import InputData, RecordConvention, TargetData
from qec_atom.data import lmdb_writer
from qec_atom.data.lmdb_dataset import LmdbDataset
from qec_atom.data.lmdb_writer import (
    LMDB_FORMAT_VERSION,
    _MAX_SHARD_BYTES,
    _compute_entry_size,
    _unpack_entry,
    _encode_entry,
    _save_shard,
    estimate_bytes_per_entry,
    plan_shard_shots,
    save_precomputed_dataset,
)
from qec_atom.experiment.memory_circuit import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from ..memory_params import memory_params

_LOSSY = AtomicNoiseParams(
    p_reset=0.001, p_meas=0.001, p_dep_single=0.001, p_dep_two=0.001, p_loss_single=0.01
)
_LOSSLESS = AtomicNoiseParams(p_meas=0.01, p_dep_two=0.01)
#: Rates at which both writer flags change the detector values of a few shots.
_LOSSY_HIGH = AtomicNoiseParams(
    p_meas=0.01, p_dep_two=0.05, p_loss_single=0.05, p_loss_two=0.05
)


def _circuit(params: AtomicNoiseParams) -> stim.Circuit:
    return inject_noise_atomic(build_memory_circuit(repetition_code(3), memory_params("Z", 2)), params)


@pytest.fixture
def lossy_circuit() -> stim.Circuit:
    return _circuit(_LOSSY)


@pytest.fixture
def lossless_circuit() -> stim.Circuit:
    return _circuit(_LOSSLESS)


def _synthetic_pair(M: int, D: int, O: int, is_lossy: bool) -> tuple[InputData, TargetData]:
    rng = np.random.default_rng(42)
    det = rng.random((1, D)) > 0.5
    obs = rng.random((1, O)) > 0.5
    meas_lost = rng.random((1, M)) > 0.9 if is_lossy else None
    det_dirty = rng.random((1, D)) > 0.8 if is_lossy else None
    return (
        InputData(meas_lost=meas_lost, det_values=det, det_dirty=det_dirty, info=[{}]),
        TargetData(obs=obs, info=[{}]),
    )


class TestEncodeDecodeRoundtrip:
    def _roundtrip(self, M: int, D: int, O: int, is_lossy: bool) -> None:
        inp, tgt = _synthetic_pair(M, D, O, is_lossy)
        buf = _encode_entry(inp, tgt, 0, is_lossy)
        assert len(buf) == _compute_entry_size(M, D, O, is_lossy)
        inp2, tgt2 = _unpack_entry(buf, M, D, O, is_lossy)
        np.testing.assert_array_equal(inp2.det_values, inp.det_values)
        np.testing.assert_array_equal(tgt2.obs, tgt.obs)
        if is_lossy:
            np.testing.assert_array_equal(inp2.meas_lost, inp.meas_lost)
            np.testing.assert_array_equal(inp2.det_dirty, inp.det_dirty)
        else:
            assert inp2.meas_lost is None
            assert inp2.det_dirty is None
        assert inp2.det_values.dtype == bool and tgt2.obs.dtype == bool
        assert inp2.info == [{}] and tgt2.info == [{}]

    def test_roundtrip_lossy(self) -> None:
        self._roundtrip(M=20, D=8, O=3, is_lossy=True)

    def test_roundtrip_lossless(self) -> None:
        self._roundtrip(M=20, D=8, O=3, is_lossy=False)

    def test_roundtrip_odd_dimensions(self) -> None:
        self._roundtrip(M=13, D=5, O=1, is_lossy=True)
        self._roundtrip(M=1, D=1, O=9, is_lossy=False)

    def test_decode_returns_batch_one_shapes(self) -> None:
        M, D, O = 20, 8, 3
        inp, tgt = _synthetic_pair(M, D, O, True)
        inp2, tgt2 = _unpack_entry(_encode_entry(inp, tgt, 0, True), M, D, O, True)
        assert inp2.meas_lost.shape == (1, M)
        assert inp2.det_values.shape == (1, D)
        assert inp2.det_dirty.shape == (1, D)
        assert tgt2.obs.shape == (1, O)

    @pytest.mark.parametrize("delta", [-1, 1])
    def test_wrong_length_raises(self, delta: int) -> None:
        M, D, O = 20, 8, 3
        inp, tgt = _synthetic_pair(M, D, O, True)
        buf = _encode_entry(inp, tgt, 0, True)
        bad = buf[:delta] if delta < 0 else buf + b"\x00"
        with pytest.raises(ValueError, match="expected"):
            _unpack_entry(bad, M, D, O, True)


class TestComputeEntrySize:
    """Tests for `_compute_entry_size`."""

    def test_lossy_layout(self) -> None:
        assert _compute_entry_size(20, 8, 3, True) == 3 + 1 + 1 + 1

    def test_lossless_smaller_than_lossy(self) -> None:
        assert _compute_entry_size(20, 8, 3, False) < _compute_entry_size(20, 8, 3, True)


class TestSavePrecomputedDataset:
    def test_lossy_meta_and_shards(self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path) -> None:
        out = save_precomputed_dataset(lossy_circuit, "lossy", 10, tmp_path, seed=1)
        meta = json.loads((out / "meta.json").read_text())
        assert meta["format_version"] == LMDB_FORMAT_VERSION
        assert meta["num_shots"] == 10
        assert meta["is_lossy"] is True
        assert meta["sampler_kind"] == "tableau"
        assert meta["zero_meas_lost"] is True
        assert "zero_lost_meas" not in meta and "zero_dirty_det" not in meta
        assert meta["loss_cancel_pauli"] is False
        assert meta["num_measurements"] == lossy_circuit.num_measurements
        assert meta["num_detectors"] == lossy_circuit.num_detectors
        assert meta["num_obs"] == lossy_circuit.num_observables
        assert meta["shard_sizes"] == [10]
        assert stim.Circuit(meta["circuit"]) == lossy_circuit
        for stale in ("num_checks", "num_data", "total_invalid_shots", "total_attempted_shots"):
            assert stale not in meta
        assert (out / "data_00000.mdb").exists()

    def test_convention_defaults_to_raw_in_meta(
        self, lossless_circuit: stim.Circuit, tmp_path: pathlib.Path
    ) -> None:
        out = save_precomputed_dataset(lossless_circuit, "raw", 4, tmp_path, seed=1)
        meta = json.loads((out / "meta.json").read_text())
        assert meta["convention"] == "raw"

    @pytest.mark.parametrize("kind", ["detector", "tableau"])
    def test_flip_convention_is_recorded_and_applied(
        self, tmp_path: pathlib.Path, kind: str
    ) -> None:
        circuit = stim.Circuit("""
            R 0 1
            X 0
            M 0 1
            DETECTOR rec[-2]
            OBSERVABLE_INCLUDE(0) rec[-2]
        """)
        raw_dir = save_precomputed_dataset(
            circuit, f"raw_{kind}", 3, tmp_path, seed=1, sampler_kind=kind
        )
        flip_dir = save_precomputed_dataset(
            circuit, f"flip_{kind}", 3, tmp_path, seed=1, sampler_kind=kind,
            convention="flip",
        )
        assert json.loads((flip_dir / "meta.json").read_text())["convention"] == "flip"
        with LmdbDataset(raw_dir) as raw, LmdbDataset(flip_dir) as flip:
            for i in range(3):
                r_inp, r_tgt = raw[i]
                f_inp, f_tgt = flip[i]
                assert r_inp.det_values[0, 0] and r_tgt.obs[0, 0]
                assert not f_inp.det_values[0, 0] and not f_tgt.obs[0, 0]
                assert r_inp.convention is RecordConvention.RAW
                assert f_inp.convention is RecordConvention.FLIP
                assert f_tgt.convention is RecordConvention.FLIP

    def test_unknown_convention_raises(
        self, lossless_circuit: stim.Circuit, tmp_path: pathlib.Path
    ) -> None:
        with pytest.raises(ValueError):
            save_precomputed_dataset(
                lossless_circuit, "bad", 4, tmp_path, seed=1, convention="events"
            )

    def test_loss_cancel_pauli_is_recorded(self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path) -> None:
        out = save_precomputed_dataset(
            lossy_circuit, "cancelled", 4, tmp_path, seed=1, loss_cancel_pauli=True
        )
        meta = json.loads((out / "meta.json").read_text())
        assert meta["loss_cancel_pauli"] is True

    @pytest.mark.parametrize(
        ("zero_meas_lost", "loss_cancel_pauli"), [(False, False), (True, True)]
    )
    def test_a_full_shot_shard_is_the_tableau_sampler_with_the_flags_given(
        self, tmp_path: pathlib.Path, zero_meas_lost: bool, loss_cancel_pauli: bool
    ) -> None:
        """
        The shard equals `TableauSampler` built with the given flags at the shard's
        seed, and not the sampler built with the defaults.
        """
        from qec_atom.simulation import TableauSampler

        circuit = _circuit(_LOSSY_HIGH)
        num_shots = 200
        out = save_precomputed_dataset(
            circuit,
            "flags",
            num_shots,
            tmp_path,
            seed=3,
            zero_meas_lost=zero_meas_lost,
            loss_cancel_pauli=loss_cancel_pauli,
        )
        meta = json.loads((out / "meta.json").read_text())
        assert meta["shard_sizes"] == [num_shots]

        def draw(zml: bool, lcp: bool) -> np.ndarray:
            sampler = TableauSampler(
                stim.Circuit(str(circuit)),
                zero_meas_lost=zml,
                seed=meta["shard_seeds"][0],
                loss_cancel_pauli=lcp,
            )
            return sampler.sample_batch(num_shots).det_values

        with LmdbDataset(out) as ds:
            got = np.concatenate([ds[i][0].det_values for i in range(num_shots)])
        assert np.array_equal(got, draw(zero_meas_lost, loss_cancel_pauli))
        assert not np.array_equal(got, draw(True, False))

    def test_lossless_auto_dispatch(self, lossless_circuit: stim.Circuit, tmp_path: pathlib.Path) -> None:
        out = save_precomputed_dataset(lossless_circuit, "lossless", 6, tmp_path, seed=1)
        meta = json.loads((out / "meta.json").read_text())
        assert meta["is_lossy"] is False
        assert meta["sampler_kind"] == "detector"

    def test_tableau_on_lossless_circuit_omits_loss_blocks(
        self, lossless_circuit: stim.Circuit, tmp_path: pathlib.Path
    ) -> None:
        """A lossless circuit sampled by the tableau sampler saves no loss fields."""
        out = save_precomputed_dataset(
            lossless_circuit, "forced", 4, tmp_path, seed=1, sampler_kind="tableau"
        )
        meta = json.loads((out / "meta.json").read_text())
        assert meta["is_lossy"] is False
        assert meta["sampler_kind"] == "tableau"
        with LmdbDataset(out) as ds:
            assert ds[0][0].meas_lost is None

    def test_workers_each_get_a_shard(self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path) -> None:
        out = save_precomputed_dataset(lossy_circuit, "w", 8, tmp_path, seed=1, num_workers=4)
        meta = json.loads((out / "meta.json").read_text())
        assert meta["shard_sizes"] == [2, 2, 2, 2]

    def test_unseeded_runs_draw_fresh_seeds(self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path) -> None:
        a = save_precomputed_dataset(lossy_circuit, "a", 4, tmp_path)
        b = save_precomputed_dataset(lossy_circuit, "b", 4, tmp_path)
        meta_a = json.loads((a / "meta.json").read_text())
        meta_b = json.loads((b / "meta.json").read_text())
        assert meta_a["seed"] != meta_b["seed"]
        assert meta_a["shard_seeds"] != meta_b["shard_seeds"]

    def test_explicit_seed_is_recorded_and_reproducible(
        self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path
    ) -> None:
        a = save_precomputed_dataset(lossy_circuit, "a", 6, tmp_path, seed=7)
        b = save_precomputed_dataset(lossy_circuit, "b", 6, tmp_path, seed=7)
        meta_a = json.loads((a / "meta.json").read_text())
        assert meta_a["seed"] == 7
        assert meta_a["shard_seeds"] == json.loads((b / "meta.json").read_text())["shard_seeds"]
        assert (a / "data_00000.mdb").read_bytes() == (b / "data_00000.mdb").read_bytes()

    def test_adjacent_seeds_share_no_shard_seed(
        self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            lmdb_writer, "plan_shard_shots", lambda n, _size, min_shards=1: [n // 3] * 3
        )
        a = save_precomputed_dataset(lossy_circuit, "a", 6, tmp_path, seed=0)
        b = save_precomputed_dataset(lossy_circuit, "b", 6, tmp_path, seed=1)
        seeds_a = json.loads((a / "meta.json").read_text())["shard_seeds"]
        seeds_b = json.loads((b / "meta.json").read_text())["shard_seeds"]
        assert len(seeds_a) == 3 and len(set(seeds_a)) == 3
        assert not set(seeds_a) & set(seeds_b)

    def test_detector_on_lossy_circuit_raises(self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path) -> None:
        with pytest.raises(ValueError, match="atom-loss"):
            save_precomputed_dataset(lossy_circuit, "bad", 4, tmp_path, sampler_kind="detector")

    def test_unknown_sampler_kind_raises(self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path) -> None:
        with pytest.raises(ValueError, match="sampler_kind"):
            save_precomputed_dataset(lossy_circuit, "bad", 4, tmp_path, sampler_kind="other")  # type: ignore[arg-type]

    def test_returns_path_to_dataset_dir(self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path) -> None:
        out = save_precomputed_dataset(lossy_circuit, "named", 2, tmp_path, seed=1)
        assert out == tmp_path / "named"


class TestSaveShardDirect:
    @pytest.mark.parametrize("kind", ["tableau", "detector"])
    def test_shard_holds_exactly_num_shots(
        self, kind: str, lossless_circuit: stim.Circuit, tmp_path: pathlib.Path
    ) -> None:
        import lmdb

        is_lossy = kind == "tableau"
        entry_size = _compute_entry_size(
            lossless_circuit.num_measurements,
            lossless_circuit.num_detectors,
            lossless_circuit.num_observables,
            is_lossy,
        )
        result = _save_shard(
            str(lossless_circuit), 0, 7, str(tmp_path), 3, True, False, is_lossy, kind, "raw",
            entry_size,
        )
        assert result == {"shard_id": 0, "num_shots": 7}
        env = lmdb.open(str(tmp_path / "data_00000.mdb"), subdir=False, readonly=True, lock=False)
        with env.begin() as txn:
            assert txn.stat()["entries"] == 7
            buf = txn.get(b"00000006")
        env.close()
        M, D, O = (
            lossless_circuit.num_measurements,
            lossless_circuit.num_detectors,
            lossless_circuit.num_observables,
        )
        assert len(buf) == _compute_entry_size(M, D, O, is_lossy)
        inp, tgt = _unpack_entry(bytes(buf), M, D, O, is_lossy)
        assert inp.det_values.shape == (1, D) and tgt.obs.shape == (1, O)


#: The pinned sizes hold for 4 KiB pages; LMDB uses the host's page size, and the
#: bytes per entry depend on it.
_FOUR_KIB_PAGES = pytest.mark.skipif(
    mmap.PAGESIZE != 4096, reason="sizes measured with 4 KiB LMDB pages"
)


class TestEstimateBytesPerEntry:
    """Tests for `estimate_bytes_per_entry`."""

    @_FOUR_KIB_PAGES
    @pytest.mark.parametrize(("entry_size", "measured"), [(218, 257.2), (803, 1371.6)])
    def test_matches_a_real_dataset(self, entry_size: int, measured: float) -> None:
        """The estimate is within 3% of the bytes per entry of a real dataset."""
        got = estimate_bytes_per_entry(entry_size)

        assert got == pytest.approx(measured, rel=0.03)

    @_FOUR_KIB_PAGES
    @pytest.mark.parametrize(("entry_size", "measured"), [(218, 257.2), (803, 1371.6)])
    def test_never_under_estimates(self, entry_size: int, measured: float) -> None:
        assert estimate_bytes_per_entry(entry_size) >= measured

    def test_exceeds_the_payload_it_stores(self) -> None:
        assert estimate_bytes_per_entry(64) > 64

    def test_grows_with_entry_size(self) -> None:
        sizes = [estimate_bytes_per_entry(n) for n in (64, 218, 512, 803)]

        assert sizes == sorted(sizes)

    def test_reclaims_the_probe_directory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import tempfile

        seen: list[pathlib.Path] = []
        real = tempfile.TemporaryDirectory

        def _spy(*args: object, **kwargs: object) -> object:
            handle = real(*args, **kwargs)
            seen.append(pathlib.Path(handle.name))
            return handle

        monkeypatch.setattr(tempfile, "TemporaryDirectory", _spy)
        estimate_bytes_per_entry.cache_clear()
        estimate_bytes_per_entry(128)

        assert seen and not any(p.exists() for p in seen)

    def test_reclaims_the_probe_directory_when_a_write_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        from qec_atom.data import lmdb_writer

        seen: list[pathlib.Path] = []
        real = tempfile.TemporaryDirectory

        def _spy(*args: object, **kwargs: object) -> object:
            handle = real(*args, **kwargs)
            seen.append(pathlib.Path(handle.name))
            return handle

        closed: list[bool] = []

        class _ExplodingEnv:
            def begin(self, **kwargs: object) -> object:
                raise RuntimeError("probe write failed")

            def close(self) -> None:
                closed.append(True)

        monkeypatch.setattr(tempfile, "TemporaryDirectory", _spy)
        monkeypatch.setattr(
            lmdb_writer, "_open_shard", lambda *a, **k: _ExplodingEnv()
        )
        estimate_bytes_per_entry.cache_clear()
        with pytest.raises(RuntimeError, match="probe write failed"):
            estimate_bytes_per_entry(128)

        assert closed == [True], "env must be closed on the raising path"
        assert seen and not any(p.exists() for p in seen)

    @pytest.mark.parametrize("entry_size", [0, -1])
    def test_raises_value_error_on_a_nonpositive_entry(self, entry_size: int) -> None:
        with pytest.raises(ValueError):
            estimate_bytes_per_entry(entry_size)


class TestPlanShardShots:
    def test_the_shots_sum_to_the_request(self) -> None:
        assert sum(plan_shard_shots(500_000, 218)) == 500_000

    def test_a_small_budget_fits_one_shard(self) -> None:
        assert plan_shard_shots(10_000, 218) == (10_000,)

    def test_a_single_shot_is_a_single_shard(self) -> None:
        assert plan_shard_shots(1, 218) == (1,)

    def test_min_shards_splits_a_small_budget_for_the_workers(self) -> None:
        assert plan_shard_shots(10_000, 218, min_shards=4) == (2_500,) * 4

    def test_min_shards_never_exceeds_the_shots(self) -> None:
        assert plan_shard_shots(3, 218, min_shards=8) == (1, 1, 1)

    def test_min_shards_does_not_shrink_a_large_plan(self) -> None:
        assert plan_shard_shots(500_000_000, 218, min_shards=2) == plan_shard_shots(
            500_000_000, 218
        )

    def test_the_remainder_lands_on_the_leading_shards(self) -> None:
        shots = plan_shard_shots(500_000_000, 218)
        base = min(shots)

        assert set(shots) <= {base, base + 1}
        assert shots == tuple(sorted(shots, reverse=True))
        assert sum(shots) == 500_000_000

    def test_every_shard_fits_the_cap(self) -> None:
        for entry_size in (154, 218, 803):
            shots = plan_shard_shots(50_000_000, entry_size)
            widest = max(shots) * estimate_bytes_per_entry(entry_size)

            assert widest <= _MAX_SHARD_BYTES

    @pytest.mark.parametrize(("num_shots", "entry_size"), [(0, 218), (-5, 218), (100, 0)])
    def test_raises_value_error_on_nonpositive_inputs(
        self, num_shots: int, entry_size: int
    ) -> None:
        with pytest.raises(ValueError):
            plan_shard_shots(num_shots, entry_size)


class TestSavePrecomputedDatasetGuards:
    def test_refuses_to_write_into_an_existing_dataset(
        self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path
    ) -> None:
        out = save_precomputed_dataset(lossy_circuit, "same", 30, tmp_path, seed=1, num_workers=3)
        before = {p.name: p.stat().st_size for p in out.iterdir()}
        with pytest.raises(FileExistsError, match="same"):
            save_precomputed_dataset(lossy_circuit, "same", 4, tmp_path, seed=2)
        assert {p.name: p.stat().st_size for p in out.iterdir()} == before
        with LmdbDataset(out) as ds:
            assert len(ds) == 30

    def test_forced_detector_on_a_lossy_circuit_is_refused_before_any_write(
        self, lossy_circuit: stim.Circuit, tmp_path: pathlib.Path
    ) -> None:
        with pytest.raises(ValueError, match="atom-loss"):
            save_precomputed_dataset(lossy_circuit, "bad", 4, tmp_path, seed=1, sampler_kind="detector")
        assert not (tmp_path / "bad").exists()
