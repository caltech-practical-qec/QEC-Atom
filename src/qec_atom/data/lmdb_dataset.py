"""
Map-style loader of a precomputed LMDB dataset, returning one-shot
`(InputData, TargetData)` pairs and keeping a bounded, least-recently-used set of
shard environments open per handle.
"""

from __future__ import annotations

import bisect
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import lmdb

from .data_classes import InputData, RecordConvention, TargetData
from .lmdb_writer import LMDB_FORMAT_VERSION, _unpack_entry

#: Default per-handle cap on open shard environments.
DEFAULT_MAX_OPEN_SHARDS: int = 64

# LMDB refuses to open one file twice in a process, so every handle shares one
# environment per shard path; the int counts the handles that hold it.
_SHARED_ENVS: dict[Path, tuple[lmdb.Environment, int]] = {}
_SHARED_LOCK = threading.Lock()


def _acquire_shard(path: Path) -> lmdb.Environment:
    """
    Return the shared read-only environment of a shard, opening it on first use and
    counting one more holder.
    """
    with _SHARED_LOCK:
        entry = _SHARED_ENVS.get(path)
        if entry is None:
            env = lmdb.open(
                str(path), subdir=False, readonly=True, lock=False, max_readers=256
            )
            _SHARED_ENVS[path] = (env, 1)
            return env
        env, holders = entry
        _SHARED_ENVS[path] = (env, holders + 1)
        return env


def _release_shard(path: Path) -> None:
    """
    Release one hold on a shard environment and close it when no holder remains.
    """
    with _SHARED_LOCK:
        env, holders = _SHARED_ENVS[path]
        if holders == 1:
            del _SHARED_ENVS[path]
            env.close()
        else:
            _SHARED_ENVS[path] = (env, holders - 1)


class _ShardCache:
    """
    Least-recently-used set of at most `max_open` shard environments held by one
    handle. An open shard keeps every page it has accessed memory-mapped, so the cap
    bounds the mapped footprint of a pass over a dataset larger than RAM.
    """

    def __init__(self, max_open: int) -> None:
        self._max_open = max_open
        self._held: OrderedDict[Path, lmdb.Environment] = OrderedDict()

    def __len__(self) -> int:
        return len(self._held)

    def get(self, path: Path) -> lmdb.Environment:
        """
        Return the environment of `path`, marking it most recently used and evicting
        the least recently used shard when the cap is exceeded.
        """
        env = self._held.get(path)
        if env is not None:
            self._held.move_to_end(path)
            return env
        env = _acquire_shard(path)
        self._held[path] = env
        if len(self._held) > self._max_open:
            evicted, _ = self._held.popitem(last=False)
            _release_shard(evicted)
        return env

    def clear(self) -> None:
        """
        Evict every held shard.
        """
        while self._held:
            path, _ = self._held.popitem(last=False)
            _release_shard(path)


class LmdbDataset:
    """
    Map-style dataset over a directory written by `save_precomputed_dataset`. Each
    item is a one-shot `(InputData, TargetData)` pair of numpy arrays tagged with the
    `convention` from `meta.json`. Shard environments open on demand; a pickled
    handle starts with an empty cache, so `DataLoader` workers under `spawn` can
    receive it.

    Attributes:
        meta: The parsed `meta.json`.

    """

    def __init__(
        self,
        dataset_dir: str | Path,
        max_open_shards: int = DEFAULT_MAX_OPEN_SHARDS,
    ) -> None:
        """
        Load and validate `meta.json`; no shard is opened yet.

        Args:
            dataset_dir: The dataset directory, holding `meta.json` and the shards.
            max_open_shards: Cap on the shard environments this handle keeps open.

        Raises:
            ValueError: When `max_open_shards < 1` or `meta.json` has another
                `format_version`, a missing key, or an unknown `convention`.
            FileNotFoundError: When `dataset_dir` holds no `meta.json`.

        """
        if max_open_shards < 1:
            raise ValueError(
                f"max_open_shards must be positive; got {max_open_shards}. "
                "Zero would reopen a shard for every entry."
            )
        self._dir = Path(dataset_dir)
        meta_path = self._dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"meta.json not found in {self._dir}")

        with open(meta_path) as f:
            self.meta: dict[str, Any] = json.load(f)

        version = self.meta.get("format_version")
        if version != LMDB_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported dataset format_version {version!r} (expected "
                f"{LMDB_FORMAT_VERSION}). Only that version of the on-disk "
                "layout can be loaded; resample the dataset with "
                "save_precomputed_dataset."
            )
        for key in (
            "num_shots",
            "num_measurements",
            "num_detectors",
            "num_obs",
            "is_lossy",
            "shard_sizes",
            "convention",
        ):
            if key not in self.meta:
                raise ValueError(
                    f"meta.json is missing required key: {key!r}."
                    + (
                        " Without the key the record convention of the "
                        "dataset's bits is unknown; resample it with "
                        "save_precomputed_dataset."
                        if key == "convention"
                        else ""
                    )
                )
        if (
            self.meta.get("sampler_kind") == "tableau"
            and "loss_cancel_pauli" not in self.meta
        ):
            raise ValueError(
                "meta.json is missing required key: 'loss_cancel_pauli'. "
                "Without the key it is unknown how the dataset's two-qubit "
                "error channels acted on a pair with a lost atom; resample it "
                "with save_precomputed_dataset."
            )

        self._M: int = self.meta["num_measurements"]
        self._D: int = self.meta["num_detectors"]
        self._O: int = self.meta["num_obs"]
        self._is_lossy: bool = self.meta["is_lossy"]
        try:
            self._convention = RecordConvention(self.meta["convention"])
        except ValueError as e:
            raise ValueError(
                f"meta.json has unknown convention {self.meta['convention']!r}; "
                f"expected one of {[c.value for c in RecordConvention]}."
            ) from e

        shard_sizes: list[int] = self.meta["shard_sizes"]
        self._shard_paths = [
            self._dir / f"data_{k:05d}.mdb" for k in range(len(shard_sizes))
        ]

        self._max_open_shards = max_open_shards
        self._cache = _ShardCache(max_open_shards)

        # _offsets[k] is the global index of shard k's first entry.
        self._offsets: list[int] = []
        total = 0
        for size in shard_sizes:
            self._offsets.append(total)
            total += size
        self._total: int = total
        self._closed: bool = False

    def __len__(self) -> int:
        """
        Return the number of shots, the sum of `shard_sizes`.
        """
        return self._total

    def __getitem__(self, idx: int) -> tuple[InputData, TargetData]:
        """
        Load one shot as a one-shot `(InputData, TargetData)` pair.

        Args:
            idx: Global shot index in `[0, len(self))`; negative indices are not
                supported.

        Raises:
            RuntimeError: When the handle has been closed.
            IndexError: When `idx` is outside `[0, len(self))`.
            KeyError: When the shard lacks the entry (a corrupted dataset).
            ValueError: When the entry's length does not match `meta.json`.

        """
        if self._closed:
            raise RuntimeError("LmdbDataset has been closed.")
        if idx < 0 or idx >= self._total:
            raise IndexError(
                f"Index {idx} out of range for dataset of size {self._total}."
            )

        shard = bisect.bisect_right(self._offsets, idx) - 1
        local_idx = idx - self._offsets[shard]
        key = f"{local_idx:08d}".encode()

        with self._cache.get(self._shard_paths[shard]).begin(write=False) as txn:
            buf = txn.get(key)

        if buf is None:
            raise KeyError(
                f"Key {key!r} not found in shard {shard}. The dataset may be corrupted."
            )

        return _unpack_entry(
            bytes(buf), self._M, self._D, self._O, self._is_lossy, self._convention
        )

    @property
    def open_shards(self) -> int:
        """
        Number of shard environments this handle currently holds.
        """
        return len(self._cache)

    def close(self) -> None:
        """
        Release every held shard; later item access raises `RuntimeError`.
        Idempotent.
        """
        if not self._closed:
            self._cache.clear()
            self._closed = True

    def __getstate__(self) -> dict[str, Any]:
        """
        Return the state without the shard cache, since environments cannot be
        pickled.
        """
        state = dict(self.__dict__)
        state["_cache"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """
        Restore the state with an empty shard cache.
        """
        self.__dict__.update(state)
        self._cache = _ShardCache(self._max_open_shards)

    def __enter__(self) -> LmdbDataset:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
