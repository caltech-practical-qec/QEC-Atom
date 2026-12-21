"""
Writer of precomputed LMDB datasets: samples a circuit, or streams the window context
of a memory experiment, in worker processes into sharded LMDB files of bit-packed
entries plus a `meta.json`. Also holds the entry codec and the shard plan.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import json
import logging
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

import lmdb
import numpy as np
import numpy.typing as npt
import stim
from tqdm import tqdm

from ..circuit_maps import has_loss_instructions
from .data_classes import InputData, RecordConvention, TargetData
from .stream_shots import FullShotsFromStream

if TYPE_CHECKING:
    from ..experiment import WindowContext
    from ..simulation import DetectorSampler, TableauSampler

log = logging.getLogger(__name__)

#: On-disk layout version saved in `meta.json` and required by `LmdbDataset`.
LMDB_FORMAT_VERSION: int = 2
#: Values of `sampler_kind`: full-shot kinds take a circuit, `stream_*` kinds a window
#: context; `"auto"` picks a tableau kind when the experiment is lossy.
SamplerKind = Literal["auto", "tableau", "detector", "stream_tableau", "stream_dem"]

#: On-disk size budget of one shard, in bytes.
_MAX_SHARD_BYTES: int = 100_000_000
#: Payload bytes written per LMDB write transaction.
_MAX_WRITE_SIZE: int = 1_000_000

#: Entries written to the throwaway shard that `estimate_bytes_per_entry` measures.
_PROBE_SAMPLES: int = 20_000


@functools.lru_cache(maxsize=None)
def estimate_bytes_per_entry(entry_size: int, samples: int = _PROBE_SAMPLES) -> int:
    """
    Measure the on-disk bytes of one entry by writing `samples` zero entries of
    `entry_size` bytes to a throwaway shard. LMDB packs entries into fixed pages, so
    the overhead depends on the entry size and the host's page size; the result is
    cached.

    Returns:
        The probe file size divided by `samples`, rounded up.

    Raises:
        ValueError: When an argument is less than 1.

    """
    if entry_size < 1:
        raise ValueError(f"entry_size must be positive, got {entry_size}")
    if samples < 1:
        raise ValueError(f"samples must be positive, got {samples}")

    payload = bytes(entry_size)
    txn_batch = max(1, _MAX_WRITE_SIZE // entry_size)
    with tempfile.TemporaryDirectory() as staging:
        probe = Path(staging) / "probe.mdb"
        env = _open_shard(
            probe,
            write=True,
            map_size=_MAX_SHARD_BYTES * 2 + samples * entry_size * 2,
        )
        try:
            for start in range(0, samples, txn_batch):
                stop = min(start + txn_batch, samples)
                with env.begin(write=True) as txn:
                    for i in range(start, stop):
                        txn.put(f"{i:08d}".encode(), payload)
        finally:
            env.close()
        return math.ceil(probe.stat().st_size / samples)


def plan_shard_shots(
    num_shots: int, entry_size: int, min_shards: int = 1
) -> tuple[int, ...]:
    """
    Split a shot budget into shards that each fit `_MAX_SHARD_BYTES` on disk.

    Args:
        num_shots: Total number of shots.
        entry_size: Payload bytes of one entry; its on-disk size is measured with
            `estimate_bytes_per_entry`.
        min_shards: Lower bound on the shard count, capped by `num_shots`.

    Returns:
        Shots per shard, as equal as possible, with the remainder on the leading
        shards.

    Raises:
        ValueError: When an argument is less than 1.

    """
    if num_shots < 1:
        raise ValueError(f"num_shots must be positive, got {num_shots}")
    if min_shards < 1:
        raise ValueError(f"min_shards must be positive, got {min_shards}")

    shots_per_shard = max(1, _MAX_SHARD_BYTES // estimate_bytes_per_entry(entry_size))
    num_shards = max(math.ceil(num_shots / shots_per_shard), min(min_shards, num_shots))
    base, extra = divmod(num_shots, num_shards)
    return tuple(base + (1 if k < extra else 0) for k in range(num_shards))


def _pack(bits: npt.ArrayLike) -> bytes:
    """
    Bit-pack a 1-D bool field in little bit order.
    """
    return np.packbits(np.asarray(bits, dtype=bool), bitorder="little").tobytes()


def _unpack(buf: bytes, count: int) -> npt.NDArray[np.bool_]:
    """
    Unpack the first `count` bits of a little-bit-order buffer to bool `[1, count]`.
    """
    raw = np.frombuffer(buf, dtype=np.uint8)
    return (
        np.unpackbits(raw, count=count, bitorder="little").astype(bool).reshape(1, -1)
    )


def _encode_entry(
    input_data: InputData,
    target: TargetData,
    b: int,
    is_lossy: bool,
) -> bytes:
    """
    Encode shot `b` of a batch as one entry: the bit-packed fields `meas_lost`,
    `det_values`, `det_dirty`, `obs` in that order, the two loss fields only when
    `is_lossy`.
    """
    parts: list[bytes] = []
    if is_lossy:
        assert input_data.meas_lost is not None
        assert input_data.det_dirty is not None
        parts.append(_pack(input_data.meas_lost[b]))
        parts.append(_pack(input_data.det_values[b]))
        parts.append(_pack(input_data.det_dirty[b]))
    else:
        parts.append(_pack(input_data.det_values[b]))
    parts.append(_pack(target.obs[b]))
    return b"".join(parts)


def _unpack_entry(
    buf: bytes,
    num_measurements: int,
    num_detectors: int,
    num_obs: int,
    is_lossy: bool,
    convention: RecordConvention = RecordConvention.RAW,
) -> tuple[InputData, TargetData]:
    """
    Decode one entry into a one-shot `(InputData, TargetData)` pair, the inverse of
    `_encode_entry`. Without `is_lossy`, `meas_lost` and `det_dirty` are `None`.

    Raises:
        ValueError: When `len(buf)` differs from the entry size of these counts.

    """
    m_b = (num_measurements + 7) // 8
    d_b = (num_detectors + 7) // 8
    o_b = (num_obs + 7) // 8
    expected = _compute_entry_size(num_measurements, num_detectors, num_obs, is_lossy)
    if len(buf) != expected:
        raise ValueError(
            f"Entry has {len(buf)} bytes, expected {expected} for "
            f"n_meas={num_measurements}, n_det={num_detectors}, n_obs={num_obs}, "
            f"is_lossy={is_lossy}."
        )
    off = 0
    meas_lost: npt.NDArray[np.bool_] | None = None
    det_dirty: npt.NDArray[np.bool_] | None = None
    if is_lossy:
        meas_lost = _unpack(buf[off : off + m_b], num_measurements)
        off += m_b
    det_values = _unpack(buf[off : off + d_b], num_detectors)
    off += d_b
    if is_lossy:
        det_dirty = _unpack(buf[off : off + d_b], num_detectors)
        off += d_b
    obs = _unpack(buf[off : off + o_b], num_obs)
    input_data = InputData(
        meas_lost=meas_lost,
        det_values=det_values,
        det_dirty=det_dirty,
        info=[{}],
        convention=convention,
    )
    return input_data, TargetData(obs=obs, info=[{}], convention=convention)


def _compute_entry_size(
    num_measurements: int,
    num_detectors: int,
    num_obs: int,
    is_lossy: bool,
) -> int:
    """
    Return the payload bytes of one entry: `ceil(n / 8)` per bit-packed field.
    """
    size = (num_detectors + 7) // 8 + (num_obs + 7) // 8
    if is_lossy:
        size += (num_measurements + 7) // 8 + (num_detectors + 7) // 8
    return size


def _open_shard(
    shard_path: Path,
    write: bool = False,
    map_size: int | None = None,
) -> lmdb.Environment:
    """
    Open a shard as a flat LMDB file (`subdir=False`).

    Args:
        shard_path: The `.mdb` file.
        write: Open for writing with locking, making the parent directory if
            needed; otherwise read-only without locking.
        map_size: Memory-map size in bytes; `None` means twice `_MAX_SHARD_BYTES`.

    """
    if write:
        shard_path.parent.mkdir(parents=True, exist_ok=True)
    return lmdb.open(
        str(shard_path),
        subdir=False,
        map_size=map_size or _MAX_SHARD_BYTES * 2,
        readonly=not write,
        lock=write,
    )


#: Exclusive upper bound of drawn seeds, so every seed fits a signed int64.
_SEED_BOUND = 2**63


def _shard_seeds(seed: int | None, num_shards: int) -> tuple[int, list[int]]:
    """
    Return the base seed (`None` draws one from OS entropy) and one sampler seed per
    shard, drawn from `numpy.random.default_rng(base)` in `[0, 2**63)`.

    """
    base = int(np.random.default_rng().integers(_SEED_BOUND)) if seed is None else seed
    rng = np.random.default_rng(base)
    return base, [int(s) for s in rng.integers(_SEED_BOUND, size=num_shards)]


def _resolve_sampler_kind(sampler_kind: str, is_lossy: bool, streamed: bool) -> str:
    """
    Resolve `"auto"` to the tableau kind when lossy and to `"detector"` or
    `"stream_dem"` otherwise; `streamed` selects the stream kinds.

    Raises:
        ValueError: When `sampler_kind` is unknown or does not match `streamed`.

    """
    if sampler_kind == "auto":
        if is_lossy:
            return "stream_tableau" if streamed else "tableau"
        return "stream_dem" if streamed else "detector"
    if sampler_kind not in get_args(SamplerKind):
        raise ValueError(f"Unknown sampler_kind '{sampler_kind}'")
    if sampler_kind.startswith("stream_") != streamed:
        supplied = "a WindowContext" if streamed else "a stim.Circuit"
        raise ValueError(f"sampler_kind='{sampler_kind}' cannot sample {supplied}")
    return sampler_kind


def _build_sampler(
    sampler_kind: str,
    circuit: stim.Circuit,
    seed: int,
    zero_meas_lost: bool,
    loss_cancel_pauli: bool,
    convention: RecordConvention,
) -> DetectorSampler | TableauSampler:
    """
    Build the sampler of a resolved full-shot `sampler_kind`. The simulation package
    is imported here because its samplers import this package.

    Args:
        sampler_kind: `"detector"` or `"tableau"`.
        circuit: The circuit to sample.
        seed: Sampler seed.
        zero_meas_lost: Set lost measurements to 0 before detectors are computed.
        loss_cancel_pauli: Tableau only: cancel a two-qubit error channel whose
            pair has a lost atom.
        convention: Record convention of the sampler output.

    Raises:
        ValueError: When `sampler_kind` is not one of the two.

    """
    from ..simulation import DetectorSampler, TableauSampler

    if sampler_kind == "detector":
        return DetectorSampler(circuit, seed=seed, convention=convention)
    if sampler_kind == "tableau":
        return TableauSampler(
            circuit,
            zero_meas_lost=zero_meas_lost,
            seed=seed,
            loss_cancel_pauli=loss_cancel_pauli,
            convention=convention,
        )
    raise ValueError(f"Unknown sampler_kind '{sampler_kind}'")


def _save_shard(
    experiment: str | WindowContext,
    shard_id: int,
    num_shots: int,
    output_dir: str,
    sampler_seed: int,
    zero_meas_lost: bool,
    loss_cancel_pauli: bool,
    is_lossy: bool,
    sampler_kind: str,
    convention: str,
    entry_size: int,
) -> dict[str, int]:
    """
    Sample one shard in a worker process and write it to `data_{shard_id:05d}.mdb`.
    A circuit arrives as its stim text, which keeps six significant digits of every
    argument, so the shard samples the circuit at that precision; a window context
    arrives pickled (its block circuits pickle as the same text).

    Args:
        experiment: `str(circuit)` of the circuit to sample, or the window context
            to stream.
        shard_id: Shard index, which names the file.
        num_shots: Shots to write, under local keys `[0, num_shots)`.
        output_dir: The dataset directory.
        sampler_seed: The shard's sampler seed.
        zero_meas_lost: See `_build_sampler`.
        loss_cancel_pauli: See `_build_sampler`.
        is_lossy: Whether entries hold the loss fields.
        sampler_kind: Resolved sampler kind.
        convention: `RecordConvention` value.
        entry_size: Payload bytes of one entry.

    Returns:
        `{"shard_id": shard_id, "num_shots": <entries written>}`.

    """
    shard_path = Path(output_dir) / f"data_{shard_id:05d}.mdb"
    map_size = max(_MAX_SHARD_BYTES * 2, entry_size * num_shots * 2)
    txn_batch = max(1, _MAX_WRITE_SIZE // entry_size)
    record_convention = RecordConvention(convention)
    sampler: DetectorSampler | TableauSampler | FullShotsFromStream
    if isinstance(experiment, str):
        sampler = _build_sampler(
            sampler_kind,
            stim.Circuit(experiment),
            sampler_seed,
            zero_meas_lost,
            loss_cancel_pauli,
            record_convention,
        )
    else:
        sampler = FullShotsFromStream(
            sampler_kind,
            experiment,
            min(txn_batch, num_shots),
            sampler_seed,
            record_convention,
            zero_meas_lost,
            loss_cancel_pauli,
        )

    env = _open_shard(shard_path, write=True, map_size=map_size)
    local_idx = 0
    while local_idx < num_shots:
        batch_target = min(local_idx + txn_batch, num_shots)
        draw = batch_target - local_idx
        input_data, target = sampler.sample_batch(draw).split()
        with env.begin(write=True) as txn:
            for b in range(draw):
                txn.put(
                    f"{local_idx:08d}".encode(),
                    _encode_entry(input_data, target, b, is_lossy),
                )
                local_idx += 1
    env.close()
    return {"shard_id": shard_id, "num_shots": local_idx}


def _stream_meta(context: WindowContext) -> dict[str, object]:
    """
    Return the `stream` section of a stream dataset's `meta.json`: `params`,
    `num_body_units`, `blocks` (detector and measurement widths of the prologue, one
    body unit and the epilogue), and `tiling` (the circuit text of those three
    blocks). The full circuit is not saved because its text grows with the round
    count; `stream_shots.stream_circuit` rebuilds it.
    """
    structure, tiling = context.structure, context.structure.tiling
    return {
        "params": dataclasses.asdict(context.params),
        "num_body_units": structure.body_units_for(context.params.num_rounds),
        "blocks": {
            "num_detectors": {
                "prologue": structure.prologue.num_detectors,
                "unit": structure.body.num_detectors,
                "epilogue": structure.epilogue.num_detectors,
            },
            "num_measurements": {
                "prologue": tiling.prologue.num_measurements,
                "unit": tiling.body.num_measurements,
                "epilogue": tiling.epilogue.num_measurements,
            },
        },
        "tiling": {
            "prologue": str(tiling.prologue.circuit),
            "body": str(tiling.body.circuit),
            "epilogue": str(tiling.epilogue.circuit),
        },
    }


def save_precomputed_dataset(
    circuit: stim.Circuit | WindowContext,
    name: str,
    num_shots: int,
    output_dir: str | Path,
    seed: int | None = None,
    zero_meas_lost: bool = True,
    num_workers: int = 1,
    sampler_kind: SamplerKind = "auto",
    loss_cancel_pauli: bool = False,
    convention: RecordConvention | str = RecordConvention.RAW,
) -> Path:
    """
    Sample `circuit` into a sharded LMDB dataset at `<output_dir>/<name>`.

    Shards are written in `num_workers` processes, one seed per shard, and
    `meta.json` last; entries hold loss fields when the circuit is lossy. A
    `WindowContext` is streamed and written as full shots (`FullShotsFromStream`),
    so a long memory experiment is never compiled.

    Args:
        circuit: The circuit, or the `WindowContext` to stream (length from its
            `params.num_rounds`).
        name: Dataset directory name under `output_dir`.
        num_shots: Total number of shots.
        output_dir: Parent directory of the dataset.
        seed: Base seed (None: OS entropy); reproducible only with the same
            `num_workers` and LMDB page size, which set the shard count.
        zero_meas_lost: Set lost measurements to 0 before detectors are computed.
        num_workers: Worker processes, and the minimum shard count.
        sampler_kind: `"tableau"` or `"detector"` for a circuit, `"stream_tableau"`
            or `"stream_dem"` for a window context (each second kind lossless
            only), or `"auto"`, which picks a tableau kind when lossy.
        loss_cancel_pauli: Tableau kinds only: cancel a two-qubit error channel
            whose pair has a lost atom.
        convention: Record convention of `det_values` and `obs`.

    Returns:
        The dataset directory `<output_dir>/<name>`.

    Raises:
        ValueError: On an invalid argument or argument combination.
        FileExistsError: If the directory already holds `meta.json` or a shard.

    """
    context: WindowContext | None = None
    stream: dict[str, object] | None = None
    experiment: str | WindowContext
    if isinstance(circuit, stim.Circuit):
        experiment = str(circuit)
        is_lossy = has_loss_instructions(circuit)
        n_meas = circuit.num_measurements
        n_det = circuit.num_detectors
        n_obs = circuit.num_observables
    else:
        context = experiment = circuit
        stream = _stream_meta(context)
        structure, tiling = context.structure, context.structure.tiling
        is_lossy = any(
            has_loss_instructions(block.circuit)
            for block in (tiling.prologue, tiling.body, tiling.epilogue)
        )
        units = structure.body_units_for(context.params.num_rounds)
        n_meas = (
            tiling.prologue.num_measurements
            + units * tiling.body.num_measurements
            + tiling.epilogue.num_measurements
        )
        n_det = (
            structure.prologue.num_detectors
            + units * structure.body.num_detectors
            + structure.epilogue.num_detectors
        )
        n_obs = tiling.num_observables
    kind = _resolve_sampler_kind(sampler_kind, is_lossy, context is not None)
    record_convention = RecordConvention(convention)
    if kind in ("detector", "stream_dem") and is_lossy:
        tableau = "stream_tableau" if kind == "stream_dem" else "tableau"
        raise ValueError(
            f"sampler_kind='{kind}' cannot sample a circuit with atom-loss "
            f"instructions (I_ERROR / II_ERROR); use '{tableau}' or 'auto'"
        )
    entry_size = _compute_entry_size(n_meas, n_det, n_obs, is_lossy)
    shard_shots = plan_shard_shots(num_shots, entry_size, min_shards=num_workers)
    if context is not None:
        # Validate the convention against the stream sampler before making the
        # dataset directory.
        FullShotsFromStream(
            kind, context, 1, 0, record_convention, zero_meas_lost, loss_cancel_pauli
        )
    output_dir = Path(output_dir)
    subdir = output_dir / name
    if subdir.exists():
        stale = sorted(
            p.name
            for p in subdir.iterdir()
            if p.name == "meta.json" or p.suffix == ".mdb"
        )
        if stale:
            listed = ", ".join(stale[:3]) + (", ..." if len(stale) > 3 else "")
            raise FileExistsError(
                f"{subdir} already holds a dataset ({listed}); delete it or "
                "choose another name"
            )
    subdir.mkdir(parents=True, exist_ok=True)
    num_shards = len(shard_shots)
    base_seed, shard_seeds = _shard_seeds(seed, num_shards)

    log.info(
        "Precomputing %d shots across %d shard(s) "
        "(~%d entries/shard, ~%d B/entry on disk) with %d worker(s); "
        "is_lossy=%s sampler=%s convention=%s",
        num_shots,
        num_shards,
        shard_shots[0],
        estimate_bytes_per_entry(entry_size),
        num_workers,
        is_lossy,
        kind,
        record_convention.value,
    )

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = [
            pool.submit(
                _save_shard,
                experiment,
                k,
                shard_shots[k],
                str(subdir),
                shard_seeds[k],
                zero_meas_lost,
                loss_cancel_pauli,
                is_lossy,
                kind,
                record_convention.value,
                entry_size,
            )
            for k in range(num_shards)
        ]
        results = [
            f.result()
            for f in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc="precomputing shards",
                unit="shard",
            )
        ]
    results.sort(key=lambda r: r["shard_id"])

    meta = {
        "format_version": LMDB_FORMAT_VERSION,
        "num_shots": sum(r["num_shots"] for r in results),
        "num_measurements": n_meas,
        "num_detectors": n_det,
        "num_obs": n_obs,
        "is_lossy": is_lossy,
        "sampler_kind": kind,
        "seed": base_seed,
        "shard_seeds": shard_seeds,
        "zero_meas_lost": zero_meas_lost,
        "convention": record_convention.value,
        **(
            {"loss_cancel_pauli": loss_cancel_pauli}
            if kind in ("tableau", "stream_tableau")
            else {}
        ),
        "shard_sizes": [r["num_shots"] for r in results],
        **({"circuit": experiment} if stream is None else {"stream": stream}),
    }
    with open(subdir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return subdir
