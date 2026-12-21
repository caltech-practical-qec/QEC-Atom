"""
Block-range and window reader of a stream dataset. An entry holds one full shot in
stream order (the prologue, every body unit, the epilogue), each block of a fixed
width, so a run of blocks is one column range of every field.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .data_classes import InputData, TargetData
from .lmdb_dataset import DEFAULT_MAX_OPEN_SHARDS, LmdbDataset
from .lmdb_writer import _compute_entry_size
from .window_data import StreamedWindow, WindowInputData, WindowKind

if TYPE_CHECKING:
    from ..simulation.stream_sampler import WindowLayout

#: Block index of the prologue; body unit `u` is block `u` and the epilogue is block
#: `num_body_units`.
PROLOGUE = -1


class StreamLmdbDataset(LmdbDataset):
    """
    An `LmdbDataset` over a stream dataset that also reads a run of blocks, or one
    window of a `WindowLayout`, for a range of shots. The dataset holds full shots,
    so the window layout is chosen at read time; `dataset[i]` returns a full shot.

    Attributes:
        meta: The parsed `meta.json`.

    """

    def __init__(
        self,
        dataset_dir: str | Path,
        max_open_shards: int = DEFAULT_MAX_OPEN_SHARDS,
    ) -> None:
        """
        Load `meta.json` as `LmdbDataset` does and read the block widths.

        Args:
            dataset_dir: The dataset directory, holding `meta.json` and the shards.
            max_open_shards: Cap on the shard environments this handle keeps open.

        Raises:
            ValueError: As `LmdbDataset`, or when `meta.json` has no valid `stream`
                section with block widths.
            FileNotFoundError: When `dataset_dir` holds no `meta.json`.

        """
        super().__init__(dataset_dir, max_open_shards)
        stream = self.meta.get("stream")
        if stream is None:
            raise ValueError(
                f"{self._dir} was written by sampler_kind="
                f"{self.meta.get('sampler_kind')!r}, not by a stream kind, so its "
                "shots have no blocks; read it with LmdbDataset."
            )
        if "blocks" not in stream:
            raise ValueError(
                f"{self._dir} holds no blocks widths in the stream section of its "
                "meta.json; resample it with save_precomputed_dataset."
            )
        self._num_body_units: int = stream["num_body_units"]
        self._entry_size = _compute_entry_size(
            self._M, self._D, self._O, self._is_lossy
        )
        self._det_widths = _Widths(**stream["blocks"]["num_detectors"])
        self._meas_widths = _Widths(**stream["blocks"]["num_measurements"])
        for widths, total, name in (
            (self._det_widths, self._D, "num_detectors"),
            (self._meas_widths, self._M, "num_measurements"),
        ):
            if widths.edge(self._num_body_units + 1, self._num_body_units) != total:
                raise ValueError(
                    f"the blocks widths of {name} in {self._dir} do not add up to "
                    f"the dataset's {total}."
                )

    @property
    def num_body_units(self) -> int:
        """
        Number of body units of every shot.
        """
        return self._num_body_units

    def read_blocks(self, shots_range: range, blocks_range: range) -> InputData:
        """
        Read a run of blocks of a range of shots. Only the bytes that cover the
        blocks are copied, so the cost does not grow with the length of the stream.

        Args:
            shots_range: The shots, a non-empty `range` of step 1 within
                `[0, len(self))`.
            blocks_range: The blocks, a non-empty `range` of step 1 within
                `[PROLOGUE, num_body_units + 1)`: block `PROLOGUE` (-1) is the
                prologue, block `u` body unit `u` and block `num_body_units` the
                epilogue.

        Returns:
            An `InputData` with `det_values` bool `[n_shots, n_det]` over the
            blocks' detectors and, on a lossy dataset, `det_dirty` and `meas_lost`
            over their detectors and measurements; both are `None` otherwise.

        Raises:
            ValueError: On an invalid range or an entry of the wrong length.
            IndexError: When `shots_range` leaves `[0, len(self))`.
            KeyError: When a shard lacks an entry (a corrupted dataset).
            RuntimeError: When the handle has been closed.

        """
        self._check_shots(shots_range)
        if (
            len(blocks_range) == 0
            or blocks_range.step != 1
            or blocks_range.start < PROLOGUE
            or blocks_range.stop > self._num_body_units + 1
        ):
            raise ValueError(
                "blocks_range must be a non-empty range of step 1 within "
                f"[{PROLOGUE}, {self._num_body_units + 1}), the prologue, "
                f"{self._num_body_units} body units and the epilogue; got "
                f"{blocks_range}."
            )
        units = self._num_body_units
        det = self._det_widths.columns(blocks_range.start, blocks_range.stop, units)
        meas = self._meas_widths.columns(blocks_range.start, blocks_range.stop, units)
        meas_bytes = (self._M + 7) // 8 if self._is_lossy else 0
        det_bytes = (self._D + 7) // 8
        fields = [(meas_bytes, det)]
        if self._is_lossy:
            fields += [(0, meas), (meas_bytes + det_bytes, det)]
        bits = self._read_bits(shots_range, fields)
        return InputData(
            meas_lost=bits[1] if self._is_lossy else None,
            det_values=bits[0],
            det_dirty=bits[2] if self._is_lossy else None,
            info=[{} for _ in shots_range],
            convention=self._convention,
        )

    def read_obs(self, shots_range: range) -> TargetData:
        """
        Read the observable values of a range of shots.

        Args:
            shots_range: The shots, as for `read_blocks`.

        Returns:
            A `TargetData` with `obs` bool `[n_shots, n_obs]`.

        Raises:
            ValueError: When `shots_range` is empty or has another step than 1.
            IndexError: When `shots_range` leaves `[0, len(self))`.

        """
        self._check_shots(shots_range)
        offset = self._entry_size - (self._O + 7) // 8
        [obs] = self._read_bits(shots_range, [(offset, (0, self._O))])
        return TargetData(
            obs=obs,
            info=[{} for _ in shots_range],
            convention=self._convention,
        )

    def read_window(self, shots_range: range, layout: WindowLayout) -> StreamedWindow:
        """
        Read the window of `layout` for a range of shots: the prologue and the
        layout's body units on a PROLOGUE, its body units on a BODY, and its body
        units and the epilogue on an EPILOGUE, whose target holds `obs`.

        The layout is checked against the dataset by its detector widths (and
        measurement widths on a lossy dataset) alone, which do not identify the
        experiment (the X and Z memories of the gross code have equal widths). A
        caller should compare `meta["stream"]` (`params` and `tiling`) with its own
        `WindowContext`.

        Args:
            shots_range: The shots, as for `read_blocks`.
            layout: A window of `build_layouts` for the experiment's unit structure,
                at any commit and buffer units.

        Returns:
            The window as a stream sampler yields it, with `imprint=None` and a
            target only on the EPILOGUE.

        Raises:
            ValueError: As `read_blocks`, or when the layout's widths do not match
                its blocks in this dataset.
            IndexError: When `shots_range` leaves `[0, len(self))`.

        """
        if layout.kind is WindowKind.PROLOGUE:
            blocks_range = range(PROLOGUE, layout.body_units)
        elif layout.kind is WindowKind.BODY:
            blocks_range = range(
                layout.body_start, layout.body_start + layout.body_units
            )
        else:
            blocks_range = range(layout.body_start, self._num_body_units + 1)
        inputs = self.read_blocks(shots_range, blocks_range)
        widths = [(layout.num_detectors, inputs.det_values.shape[1], "num_detectors")]
        if layout.num_measurements is not None and inputs.meas_lost is not None:
            widths.append(
                (layout.num_measurements, inputs.meas_lost.shape[1], "num_measurements")
            )
        for declared, held, name in widths:
            if declared != held:
                raise ValueError(
                    f"the layout declares {name}={declared} for blocks "
                    f"{blocks_range}, which hold {held} in this dataset; the "
                    "layout belongs to another unit structure."
                )
        return StreamedWindow(
            inputs=WindowInputData(
                meas_lost=inputs.meas_lost,
                det_values=inputs.det_values,
                det_dirty=inputs.det_dirty,
                info=inputs.info,
                convention=self._convention,
                kind=layout.kind,
                imprint=None,
            ),
            target=self.read_obs(shots_range)
            if layout.kind is WindowKind.EPILOGUE
            else None,
        )

    def _check_shots(self, shots_range: range) -> None:
        """
        Raises:
            ValueError: When `shots_range` is empty or has another step than 1.
            IndexError: When `shots_range` leaves `[0, len(self))`.

        """
        if len(shots_range) == 0 or shots_range.step != 1:
            raise ValueError(
                f"shots_range must be a non-empty range of step 1, got {shots_range}."
            )
        if shots_range.start < 0 or shots_range.stop > self._total:
            raise IndexError(
                f"shots_range {shots_range} leaves the dataset's [0, {self._total})."
            )

    def _read_bits(
        self, shots_range: range, fields: Sequence[tuple[int, tuple[int, int]]]
    ) -> list[npt.NDArray[np.bool_]]:
        """
        Unpack column ranges of the entries of a range of shots, reading each shard
        in one transaction and copying only the bytes that cover each range.

        Args:
            shots_range: The shots, already checked.
            fields: Per column range, the byte at which its field starts in an entry
                and the half-open column range within the field.

        Returns:
            Per column range, bool `[n_shots, n_columns]`.

        Raises:
            RuntimeError: When the handle has been closed.
            KeyError: When a shard lacks an entry (a corrupted dataset).
            ValueError: When an entry's length does not match `meta.json`.

        """
        if self._closed:
            raise RuntimeError("LmdbDataset has been closed.")
        spans = [
            (offset + lo // 8, offset + (hi + 7) // 8) for offset, (lo, hi) in fields
        ]
        packed = [
            np.empty((len(shots_range), stop - start), dtype=np.uint8)
            for start, stop in spans
        ]
        row = 0
        index = shots_range.start
        while index < shots_range.stop:
            shard = bisect.bisect_right(self._offsets, index) - 1
            first = self._offsets[shard]
            last = min(shots_range.stop, first + self.meta["shard_sizes"][shard])
            env = self._cache.get(self._shard_paths[shard])
            with env.begin(write=False, buffers=True) as txn:
                for local in range(index - first, last - first):
                    key = f"{local:08d}".encode()
                    entry = txn.get(key)
                    if entry is None:
                        raise KeyError(
                            f"Key {key!r} not found in shard {shard}. The dataset "
                            "may be corrupted."
                        )
                    if len(entry) != self._entry_size:
                        raise ValueError(
                            f"Entry {key!r} of shard {shard} has {len(entry)} "
                            f"bytes, expected {self._entry_size}."
                        )
                    for array, (start, stop) in zip(packed, spans, strict=True):
                        array[row] = np.frombuffer(
                            entry, dtype=np.uint8, count=stop - start, offset=start
                        )
                    row += 1
            index = last
        return [
            np.unpackbits(array, axis=1, bitorder="little")[
                :, lo % 8 : lo % 8 + hi - lo
            ].astype(np.bool_)
            for array, (_, (lo, hi)) in zip(packed, fields, strict=True)
        ]


class _Widths:
    """
    The width of each kind of block in one field: the prologue's, one body unit's
    and the epilogue's.
    """

    def __init__(self, prologue: int, unit: int, epilogue: int) -> None:
        self.prologue = prologue
        self.unit = unit
        self.epilogue = epilogue

    def edge(self, block: int, num_body_units: int) -> int:
        """
        Return the column at which `block` starts; `num_body_units + 1` gives the
        field's width.
        """
        if block == PROLOGUE:
            return 0
        body = min(block, num_body_units) * self.unit
        return self.prologue + body + (self.epilogue if block > num_body_units else 0)

    def columns(self, start: int, stop: int, num_body_units: int) -> tuple[int, int]:
        """
        Return the half-open column range of blocks `[start, stop)`.
        """
        return self.edge(start, num_body_units), self.edge(stop, num_body_units)
