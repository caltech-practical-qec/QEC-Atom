"""Tests for `LmdbDataset`."""

from __future__ import annotations

import json
import pathlib
import shutil

import lmdb
import numpy as np
import pytest
import stim

from qec_atom.codes import repetition_code
from qec_atom.data.data_classes import InputData, RecordConvention, TargetData
from qec_atom.data.lmdb_dataset import LmdbDataset
from qec_atom.data.lmdb_writer import LMDB_FORMAT_VERSION, save_precomputed_dataset
from qec_atom.experiment.memory_circuit import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from ..memory_params import memory_params


def _lossy_circuit() -> stim.Circuit:
    params = AtomicNoiseParams(
        p_reset=0.001, p_meas=0.001, p_dep_single=0.001, p_dep_two=0.001, p_loss_single=0.002
    )
    return inject_noise_atomic(build_memory_circuit(repetition_code(3), memory_params("Z", 2)), params)


def _lossless_circuit() -> stim.Circuit:
    params = AtomicNoiseParams(p_meas=0.01, p_dep_two=0.01)
    return inject_noise_atomic(build_memory_circuit(repetition_code(3), memory_params("Z", 2)), params)


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    out = tmp_path_factory.mktemp("datasets")
    return save_precomputed_dataset(_lossy_circuit(), "unit_test", 12, out, seed=7)


@pytest.fixture(scope="module")
def lossless_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    out = tmp_path_factory.mktemp("datasets_lossless")
    return save_precomputed_dataset(_lossless_circuit(), "lossless", 12, out, seed=7)


class TestLmdbDatasetLen:
    def test_len_matches_num_shots(self, dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(dataset_dir) as ds:
            assert len(ds) == 12


class TestLmdbDatasetGetItem:
    def test_getitem_returns_inputdata_and_targetdata(self, dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(dataset_dir) as ds:
            inp, tgt = ds[0]
        assert isinstance(inp, InputData)
        assert isinstance(tgt, TargetData)
        assert isinstance(inp.meas_lost, np.ndarray)
        assert isinstance(inp.det_values, np.ndarray)
        assert isinstance(tgt.obs, np.ndarray)

    def test_getitem_shapes_match_meta(self, dataset_dir: pathlib.Path) -> None:
        meta = json.loads((dataset_dir / "meta.json").read_text())
        M, D, O = meta["num_measurements"], meta["num_detectors"], meta["num_obs"]
        with LmdbDataset(dataset_dir) as ds:
            inp, tgt = ds[0]
        assert inp.meas_lost.shape == (1, M)
        assert inp.det_values.shape == (1, D)
        assert inp.det_dirty.shape == (1, D)
        assert tgt.obs.shape == (1, O)

    def test_getitem_last_index(self, dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(dataset_dir) as ds:
            inp, _ = ds[len(ds) - 1]
        assert inp.det_values.shape[0] == 1

    def test_getitem_raises_index_error_out_of_range(self, dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(dataset_dir) as ds:
            with pytest.raises(IndexError):
                ds[len(ds)]
            with pytest.raises(IndexError):
                ds[-1]


class TestLmdbDatasetLossless:
    def test_meta_and_loss_fields(self, lossless_dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(lossless_dataset_dir) as ds:
            assert ds.meta["is_lossy"] is False
            assert ds.meta["sampler_kind"] == "detector"
            assert len(ds) == 12
            inp, tgt = ds[0]
        assert inp.meas_lost is None
        assert inp.det_dirty is None
        assert isinstance(inp.det_values, np.ndarray)
        assert isinstance(tgt.obs, np.ndarray)


class TestLmdbDatasetContextManager:
    def test_context_manager_closes_cleanly(self, dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(dataset_dir) as ds:
            _ = ds[0]
        with pytest.raises(RuntimeError, match="closed"):
            _ = ds[0]

    def test_close_method(self, dataset_dir: pathlib.Path) -> None:
        ds = LmdbDataset(dataset_dir)
        _ = ds[0]
        ds.close()


class TestLmdbDatasetMeta:
    def test_meta_attribute_accessible(self, dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(dataset_dir) as ds:
            assert ds.meta["num_shots"] == 12
            assert ds.meta["format_version"] == LMDB_FORMAT_VERSION

    def test_accepts_string_path(self, dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(str(dataset_dir)) as ds:
            assert len(ds) == 12


class TestLmdbDatasetConvention:
    def test_entries_hold_the_meta_convention(self, dataset_dir: pathlib.Path) -> None:
        """Every loaded entry is tagged with the `convention` of `meta.json`."""
        with LmdbDataset(dataset_dir) as ds:
            assert ds.meta["convention"] == "raw"
            inp, tgt = ds[0]
            assert inp.convention is RecordConvention.RAW
            assert tgt.convention is RecordConvention.RAW

    def test_refuses_meta_without_convention(self, dataset_dir: pathlib.Path, tmp_path: pathlib.Path) -> None:
        target = tmp_path / "no_convention"
        shutil.copytree(dataset_dir, target)
        meta = json.loads((target / "meta.json").read_text())
        del meta["convention"]
        (target / "meta.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="convention"):
            LmdbDataset(target)

    def test_refuses_tableau_meta_without_loss_cancel_pauli(
        self, dataset_dir: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        target = tmp_path / "no_flag"
        shutil.copytree(dataset_dir, target)
        meta = json.loads((target / "meta.json").read_text())
        assert meta["sampler_kind"] == "tableau"
        del meta["loss_cancel_pauli"]
        (target / "meta.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="loss_cancel_pauli"):
            LmdbDataset(target)

    def test_accepts_detector_meta_without_loss_cancel_pauli(
        self, lossless_dataset_dir: pathlib.Path
    ) -> None:
        with LmdbDataset(lossless_dataset_dir) as ds:
            assert ds.meta["sampler_kind"] == "detector"
            assert "loss_cancel_pauli" not in ds.meta

    def test_loads_a_meta_with_the_frozen_dem_sampler_kind(
        self, lossless_dataset_dir: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        """A `sampler_kind` of "dem", not "tableau", reads as "detector" does."""
        target = tmp_path / "dem_kind"
        shutil.copytree(lossless_dataset_dir, target)
        meta = json.loads((target / "meta.json").read_text())
        meta["sampler_kind"] = "dem"
        (target / "meta.json").write_text(json.dumps(meta))
        with LmdbDataset(lossless_dataset_dir) as new, LmdbDataset(target) as old:
            assert old.meta["sampler_kind"] == "dem"
            assert len(old) == len(new)
            want_inputs, want_target = new[0]
            got_inputs, got_target = old[0]
            assert np.array_equal(got_inputs.det_values, want_inputs.det_values)
            assert np.array_equal(got_target.obs, want_target.obs)

    def test_refuses_unknown_convention(self, dataset_dir: pathlib.Path, tmp_path: pathlib.Path) -> None:
        target = tmp_path / "bad"
        shutil.copytree(dataset_dir, target)
        meta = json.loads((target / "meta.json").read_text())
        meta["convention"] = "events"
        (target / "meta.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="convention"):
            LmdbDataset(target)


class TestLmdbDatasetErrors:
    def test_raises_file_not_found_when_no_meta_json(self, tmp_path: pathlib.Path) -> None:
        with pytest.raises(FileNotFoundError, match="meta.json"):
            LmdbDataset(tmp_path)

    @pytest.mark.parametrize("version", [None, 1, 3])
    def test_refuses_other_format_versions(self, tmp_path: pathlib.Path, version: int | None) -> None:
        meta = {"num_shots": 5}
        if version is not None:
            meta["format_version"] = version
        (tmp_path / "meta.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="format_version"):
            LmdbDataset(tmp_path)

    def test_raises_value_error_on_missing_key(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "meta.json").write_text(
            json.dumps({"format_version": LMDB_FORMAT_VERSION, "num_shots": 5})
        )
        with pytest.raises(ValueError, match="missing required key"):
            LmdbDataset(tmp_path)

    def test_corrupted_key_raises_key_error(self, tmp_path: pathlib.Path) -> None:
        dset_dir = save_precomputed_dataset(_lossy_circuit(), "corrupt", 1, tmp_path, seed=99)
        env_rw = lmdb.open(
            str(dset_dir / "data_00000.mdb"), subdir=False, readonly=False, lock=True, map_size=10_000_000
        )
        with env_rw.begin(write=True) as txn:
            txn.delete(b"00000000")
        env_rw.close()
        with LmdbDataset(dset_dir) as ds:
            with pytest.raises(KeyError, match="corrupted"):
                ds[0]


@pytest.fixture(scope="module")
def sharded_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    source = save_precomputed_dataset(
        _lossy_circuit(), "shard_source", 3, tmp_path_factory.mktemp("shard_source"), seed=11
    )
    meta = json.loads((source / "meta.json").read_text())
    assert len(meta["shard_sizes"]) == 1, "source fixture should be single-shard"

    env = lmdb.open(str(source / "data_00000.mdb"), subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        payloads = [txn.get(f"{i:08d}".encode()) for i in range(3)]
    env.close()

    out = tmp_path_factory.mktemp("datasets_sharded")
    for shard, payload in enumerate(payloads):
        shard_env = lmdb.open(str(out / f"data_{shard:05d}.mdb"), subdir=False, map_size=1 << 20)
        with shard_env.begin(write=True) as txn:
            txn.put(b"00000000", payload)
        shard_env.close()

    (out / "meta.json").write_text(json.dumps({**meta, "num_shots": 3, "shard_sizes": [1, 1, 1]}))
    return out


def _records(ds: LmdbDataset) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return `(det_values, obs)` of every entry of a dataset."""
    return [(ds[i][0].det_values, ds[i][1].obs) for i in range(len(ds))]


class TestLmdbDatasetOpenShardCap:
    def test_fixture_really_has_three_shards(self, sharded_dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(sharded_dataset_dir) as ds:
            assert len(ds.meta["shard_sizes"]) == 3
            assert len(ds) == 3

    def test_caps_open_environments(self, sharded_dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(sharded_dataset_dir, max_open_shards=1) as ds:
            for i in range(len(ds)):
                _ = ds[i]
            assert ds.open_shards == 1

    def test_default_leaves_small_dataset_fully_open(self, sharded_dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(sharded_dataset_dir) as ds:
            for i in range(len(ds)):
                _ = ds[i]
            assert ds.open_shards == 3

    def test_capped_reads_match_uncapped(self, sharded_dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(sharded_dataset_dir) as full:
            expected = _records(full)
        with LmdbDataset(sharded_dataset_dir, max_open_shards=1) as capped:
            got = _records(capped)
        assert len(got) == 3
        for (det_a, obs_a), (det_b, obs_b) in zip(expected, got):
            np.testing.assert_array_equal(det_a, det_b)
            np.testing.assert_array_equal(obs_a, obs_b)

    def test_reread_after_eviction_still_correct(self, sharded_dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(sharded_dataset_dir, max_open_shards=1) as ds:
            first = ds[0][0].det_values
            _ = ds[1]
            _ = ds[2]
            np.testing.assert_array_equal(ds[0][0].det_values, first)

    def test_repeated_shard_access_does_not_reopen(self, sharded_dataset_dir: pathlib.Path) -> None:
        with LmdbDataset(sharded_dataset_dir, max_open_shards=1) as ds:
            _ = ds[0]
            _ = ds[0]
            assert ds.open_shards == 1

    def test_close_releases_cached_environments(self, sharded_dataset_dir: pathlib.Path) -> None:
        ds = LmdbDataset(sharded_dataset_dir, max_open_shards=1)
        _ = ds[0]
        ds.close()
        assert ds.open_shards == 0

    @pytest.mark.parametrize("bad", [0, -1])
    def test_refuses_non_positive_max_open_shards(self, sharded_dataset_dir: pathlib.Path, bad: int) -> None:
        with pytest.raises(ValueError, match="max_open_shards"):
            LmdbDataset(sharded_dataset_dir, max_open_shards=bad)


class TestLmdbDatasetSharedHandles:
    def test_two_handles_on_one_dataset_both_read(self, dataset_dir: pathlib.Path) -> None:
        """Two handles on one dataset share its environment and both load entries."""
        with LmdbDataset(dataset_dir) as train, LmdbDataset(dataset_dir) as val:
            a = train[0][0].det_values
            b = val[0][0].det_values
            np.testing.assert_array_equal(a, b)
            assert train.open_shards == 1 and val.open_shards == 1
        assert train.open_shards == 0

    def test_closing_one_handle_leaves_the_other_readable(self, dataset_dir: pathlib.Path) -> None:
        first = LmdbDataset(dataset_dir)
        second = LmdbDataset(dataset_dir)
        _ = first[0]
        _ = second[0]
        first.close()
        _ = second[1]
        second.close()

    def test_pickle_round_trip_reads_the_same_entries(self, dataset_dir: pathlib.Path) -> None:
        import pickle

        with LmdbDataset(dataset_dir) as ds:
            _ = ds[0]
            clone = pickle.loads(pickle.dumps(ds))
            np.testing.assert_array_equal(clone[3][0].det_values, ds[3][0].det_values)
            assert clone.open_shards == 1
            clone.close()
