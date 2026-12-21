"""
Frozen dataclass containers for batches of shots: the sampler output `SimData`, its
decoder input `InputData` and decoder target `TargetData`, the `RecordConvention`
tag they carry, and the `QECData` base with indexing, `collate` and numpy/torch
transport.
"""

from __future__ import annotations

import dataclasses
import enum
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Self, Union

import numpy as np
import numpy.typing as npt

try:
    import torch
except ImportError:
    warnings.warn(
        "torch is not installed. QECData.to_tensor "
        "will raise ImportError at call time; to_numpy, to and pin_memory pass "
        "numpy arrays through unchanged, so a device move silently does nothing. "
        "Install torch to enable the full training pipeline.",
        ImportWarning,
        stacklevel=2,
    )
    torch = None  # type: ignore[assignment, unused-ignore]

if TYPE_CHECKING:
    import torch as _torch_type

    Array = Union[npt.NDArray[np.generic], _torch_type.Tensor]
else:
    # torch may be absent at run time, so the alias is only precise for mypy.
    Array = Any


class RecordConvention(enum.StrEnum):
    """
    Record convention of `det_values` and `obs`. RAW holds parities of the measurement
    record; FLIP holds RAW ^ baseline, which is stim's detection events and logical
    flips. The bits alone do not reveal the convention, so every container is tagged
    with it.
    """

    RAW = "raw"
    FLIP = "flip"


def _cat_field(vals: list[Any]) -> Any:
    """
    Concatenate one field's values from several batches along the shot axis.

    Args:
        vals: The field of each batch. All entries are `None`, all lists (`info`),
            all torch tensors, or all array-likes; the first entry picks the branch.

    Returns:
        `None`, the flattened list, or the concatenated tensor or numpy array.

    """
    first = vals[0]
    if first is None:
        return None
    if isinstance(first, list):
        return [item for v in vals for item in v]
    if torch is not None and isinstance(first, torch.Tensor):
        return torch.cat(vals, dim=0)
    return np.concatenate([np.asarray(v) for v in vals], axis=0)


def _is_array(value: Any) -> bool:
    """
    Return whether `value` is a numpy array or, when torch is installed, a tensor.
    """
    if isinstance(value, np.ndarray):
        return True
    return torch is not None and isinstance(value, torch.Tensor)


def _to_tensor(a: Array | None) -> Any:
    """
    Wrap a numpy array as a tensor sharing its memory; tensors pass through.

    Raises:
        ImportError: When `a` is not `None` and torch is not installed.

    """
    if a is None:
        return None
    if torch is None:
        raise ImportError(
            "torch is required for to_tensor(). "
            "Install it with: pip install 'qec-atom[ml]'"
        )
    return torch.from_numpy(np.asarray(a)) if isinstance(a, np.ndarray) else a


def _to_numpy(a: Array | None) -> Any:
    """
    Return a tensor as a host numpy array, which shares memory with a CPU tensor and
    is a copy of a tensor on another device; numpy arrays and `None` pass through.
    """
    if a is None:
        return None
    if isinstance(a, np.ndarray):
        return a
    return a.cpu().numpy()


def _move(
    a: Array | None,
    device: Any,
    non_blocking: bool,
    dtype: Any = None,
) -> Any:
    """
    Move a tensor to `device`, casting to `dtype` when supplied. Numpy arrays and
    `None` pass through unchanged, so a field never converted with `to_tensor` stays
    on the host.
    """
    if a is None or isinstance(a, np.ndarray):
        return a
    kw: dict[str, Any] = {"device": device, "non_blocking": non_blocking}
    if dtype is not None:
        kw["dtype"] = dtype
    return a.to(**kw)


def _pin(a: Array | None) -> Any:
    """
    Return a tensor in page-locked host memory; numpy arrays and `None` pass through.
    """
    if a is None or isinstance(a, np.ndarray):
        return a
    if not a.is_pinned():
        return a.pin_memory()
    return a


class QECData:
    """
    Base of every shot container: batch indexing, `collate`, and transport. Subclasses
    are frozen dataclasses whose array fields have a leading shot axis and whose `info`
    field is a list with one metadata dict per shot. Every method iterates
    `dataclasses.fields(self)`, so a field added by a subclass needs no override.
    Array fields (numpy or torch) are converted or moved; `None`, `info` and enum tags
    pass through.
    """

    #: Fields that `to_tensor`, `to` and `pin_memory` leave on the host as numpy.
    #: A subclass extends it with `QECData._CPU_ONLY_FIELDS | {...}`.
    _CPU_ONLY_FIELDS: ClassVar[frozenset[str]] = frozenset({"meas_lost"})

    def __post_init__(self) -> None:
        """
        Coerce `convention` to a `RecordConvention`, so `"raw"` or `"flip"` is
        accepted.

        Raises:
            ValueError: If `convention` is not a record convention.

        """
        convention = RecordConvention(self.convention)  # type: ignore[attr-defined]
        object.__setattr__(self, "convention", convention)

    def __len__(self) -> int:
        """
        Return the number of shots, the length of `info`.
        """
        return len(self.info)  # type: ignore[attr-defined]

    @staticmethod
    def _slice_field(value: Any, slc: slice) -> Any:
        """
        Slice one field along the shot axis; `None` and enum tags pass through.
        """
        if value is None or isinstance(value, enum.Enum):
            return value
        return value[slc]

    def _map_arrays(self, fn: Callable[[Any], Any], skip_cpu_only: bool) -> Self:
        """
        Return a copy with `fn` applied to every array field.

        Args:
            fn: Map from one array field to its replacement.
            skip_cpu_only: Leave the fields named in `_CPU_ONLY_FIELDS` unchanged.

        """
        changes = {
            f.name: fn(getattr(self, f.name))
            for f in dataclasses.fields(self)  # type: ignore[arg-type]
            if not (skip_cpu_only and f.name in self._CPU_ONLY_FIELDS)
            and _is_array(getattr(self, f.name))
        }
        return dataclasses.replace(self, **changes)  # type: ignore[type-var]

    def to_tensor(self) -> Self:
        """
        Return a copy with every numpy field wrapped as a tensor sharing its memory;
        the fields in `_CPU_ONLY_FIELDS` stay numpy.

        Raises:
            ImportError: When torch is not installed.

        """
        return self._map_arrays(_to_tensor, skip_cpu_only=True)

    def to_numpy(self) -> Self:
        """
        Return a copy with every tensor field, including those in `_CPU_ONLY_FIELDS`,
        as a host numpy array; it shares memory with a CPU tensor.
        """
        return self._map_arrays(_to_numpy, skip_cpu_only=False)

    def to(
        self,
        device: str | torch.device,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> Self:
        """
        Return a copy with every tensor field moved to `device`. Numpy fields,
        including those in `_CPU_ONLY_FIELDS`, stay on the host, so call `to_tensor`
        first.

        Args:
            device: Target torch device.
            dtype: When supplied, every moved field is cast to it.
            non_blocking: Forwarded to `torch.Tensor.to`; pair it with `pin_memory`.

        """
        return self._map_arrays(
            lambda a: _move(a, device, non_blocking, dtype), skip_cpu_only=True
        )

    def pin_memory(self) -> Self:
        """
        Return a copy with every tensor field outside `_CPU_ONLY_FIELDS` in
        page-locked host memory; `DataLoader(pin_memory=True)` calls this.
        """
        return self._map_arrays(_pin, skip_cpu_only=True)

    def __getitem__(self, idx: int | slice) -> Self:
        """
        Select shots along the shot axis. An integer returns a one-shot batch (the shot
        axis is kept); negative integers count from the end.

        Raises:
            IndexError: When an integer index is out of range, which also ends
                `for shot in data`.

        """
        if isinstance(idx, (int, np.integer)):
            idx = int(idx)
            size = len(self)
            if not -size <= idx < size:
                raise IndexError(f"shot index {idx} out of range for batch of {size}")
            if idx < 0:
                idx = size + idx
            slc = slice(idx, idx + 1)
        else:
            slc = idx
        kwargs = {
            f.name: self._slice_field(getattr(self, f.name), slc)
            for f in dataclasses.fields(self)  # type: ignore[arg-type]
        }
        return type(self)(**kwargs)

    @classmethod
    def collate(cls, samples: list[Self]) -> Self:
        """
        Concatenate batches along the shot axis, keeping enum tags. The result has
        the type of the first sample, so a base class collates a subclass's items.

        Args:
            samples: Batches of the same container type, possibly of different sizes.

        Raises:
            ValueError: When `samples` is empty, an enum field differs between
                samples, or a field is `None` in some samples and an array in others.

        """
        if not samples:
            raise ValueError(f"{cls.__name__}.collate requires at least one sample")
        kwargs = {}
        for f in dataclasses.fields(samples[0]):  # type: ignore[arg-type]
            vals = [getattr(s, f.name) for s in samples]
            if f.name == "convention":
                tags = {RecordConvention(v) for v in vals}
                if len(tags) != 1:
                    raise ValueError(
                        f"Cannot collate mixed record conventions "
                        f"{sorted(t.value for t in tags)}; RAW parities and "
                        "FLIP detection events are not interchangeable."
                    )
                kwargs[f.name] = tags.pop()
                continue
            if any(isinstance(v, enum.Enum) for v in vals):
                unique = set(vals)
                if len(unique) != 1:
                    raise ValueError(
                        f"Cannot collate mixed values "
                        f"{sorted(str(v) for v in unique)} for field '{f.name}'; "
                        "every sample of one batch must be tagged with the same "
                        "value."
                    )
                kwargs[f.name] = unique.pop()
                continue
            none_mask = [v is None for v in vals]
            if any(none_mask) and not all(none_mask):
                raise ValueError(
                    f"Field '{f.name}' is None in some samples but not others; "
                    "cannot collate a mix of None and array values."
                )
            kwargs[f.name] = _cat_field(vals)
        return type(samples[0])(**kwargs)


@dataclasses.dataclass(frozen=True)
class SimData(QECData):
    """
    Sampler output: one batch of shots with its observable values. `split` projects it
    onto the decoder input and the decoder target. A lossless sampler sets `meas_lost`
    and `det_dirty` to `None`.

    Attributes:
        obs: bool `[n_shots, n_obs]`, observable values; column `k` is
            `OBSERVABLE_INCLUDE(k)`.
        meas_lost: bool `[n_shots, n_meas]`, True where the measurement is a lost
            measurement; `None` for a lossless circuit.
        det_values: bool `[n_shots, n_det]`, detector values.
        det_dirty: bool `[n_shots, n_det]`, True where the detector is dirty; `None`
            for a lossless circuit.
        info: One metadata dict per shot.
        convention: Record convention of `obs` and `det_values`.

    """

    obs: npt.NDArray[np.bool_]
    meas_lost: npt.NDArray[np.bool_] | None
    det_values: npt.NDArray[np.bool_]
    det_dirty: npt.NDArray[np.bool_] | None
    info: list[dict[str, Any]]
    convention: RecordConvention = RecordConvention.RAW

    @staticmethod
    def from_single(
        obs: npt.NDArray[np.bool_],
        det_values: npt.NDArray[np.bool_],
        meas_lost: npt.NDArray[np.bool_] | None = None,
        det_dirty: npt.NDArray[np.bool_] | None = None,
        info: dict[str, Any] | None = None,
        convention: RecordConvention = RecordConvention.RAW,
    ) -> SimData:
        """
        Wrap one shot's 1-D arrays as a one-shot batch, cast to bool and reshaped to
        `[1, -1]`; `info=None` gives an empty dict.
        """
        return SimData(
            obs=np.asarray(obs, dtype=bool).reshape(1, -1),
            meas_lost=(
                None
                if meas_lost is None
                else np.asarray(meas_lost, dtype=bool).reshape(1, -1)
            ),
            det_values=np.asarray(det_values, dtype=bool).reshape(1, -1),
            det_dirty=(
                None
                if det_dirty is None
                else np.asarray(det_dirty, dtype=bool).reshape(1, -1)
            ),
            info=[info or {}],
            convention=convention,
        )

    def split(self) -> tuple[InputData, TargetData]:
        """
        Split into `(InputData, TargetData)`. Both halves share this batch's arrays
        and `info` without copying and carry its convention.
        """
        return (
            InputData(
                meas_lost=self.meas_lost,
                det_values=self.det_values,
                det_dirty=self.det_dirty,
                info=self.info,
                convention=self.convention,
            ),
            TargetData(obs=self.obs, info=self.info, convention=self.convention),
        )


@dataclasses.dataclass(frozen=True)
class InputData(QECData):
    """
    Decoder input: everything in `SimData` except the observable values.

    Attributes:
        meas_lost: bool `[n_shots, n_meas]`, True where the measurement is a lost
            measurement; `None` for a lossless circuit. Stays numpy on transport.
        det_values: bool `[n_shots, n_det]`, detector values.
        det_dirty: bool `[n_shots, n_det]`, True where the detector is dirty; `None`
            for a lossless circuit.
        info: One metadata dict per shot.
        convention: Record convention of `det_values`.

    """

    meas_lost: npt.NDArray[np.bool_] | None
    det_values: Array
    det_dirty: Array | None
    info: list[dict[str, Any]]
    convention: RecordConvention = RecordConvention.RAW


@dataclasses.dataclass(frozen=True)
class TargetData(QECData):
    """
    Decoder target: the observable values a decoder must predict.

    Attributes:
        obs: bool `[n_shots, n_obs]`, observable values.
        info: One metadata dict per shot.
        convention: Record convention of `obs`.

    """

    obs: Array
    info: list[dict[str, Any]]
    convention: RecordConvention = RecordConvention.RAW

    @staticmethod
    def from_single(
        obs: npt.NDArray[np.bool_],
        info: dict[str, Any] | None = None,
        convention: RecordConvention = RecordConvention.RAW,
    ) -> TargetData:
        """
        Wrap one shot's observable values `[n_obs]` as a one-shot bool batch;
        `info=None` gives an empty dict.
        """
        return TargetData(
            obs=np.asarray(obs, dtype=bool).reshape(1, -1),
            info=[info or {}],
            convention=convention,
        )
