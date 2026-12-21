"""
Sliding-window subclasses of the shot containers: `WindowSimData`, `WindowInputData`
and `WindowTargetData` add the window kind and imprints to the base containers,
and `StreamedWindow` is one item of a stream sampler.
"""

from __future__ import annotations

import dataclasses
import enum

from qec_atom.data.data_classes import (
    Array,
    InputData,
    SimData,
    TargetData,
)


class WindowKind(enum.StrEnum):
    """
    Position of a window in its stream. `PROLOGUE` holds the circuit's initialization
    and has no incoming imprint, `BODY` holds only body units, and `EPILOGUE` holds the
    final data readout.
    """

    PROLOGUE = "prologue"
    BODY = "body"
    EPILOGUE = "epilogue"


# The window fields need defaults because the base containers end with the
# defaulted `convention` field.
@dataclasses.dataclass(frozen=True)
class WindowInputData(InputData):
    """
    Window decoder input: `InputData` tagged with its window kind, plus the incoming
    imprint.

    Attributes:
        kind: Position of the window in its stream.
        imprint: bool `[n_shots, imprint_span * n_det_unit]`, the imprint of the
            preceding units on this window's first `imprint_span` units; `None` when
            the decoder must build it from its own committed corrections.

    """

    kind: WindowKind = WindowKind.BODY
    imprint: Array | None = None

    def __post_init__(self) -> None:
        """
        Coerce `kind` to a `WindowKind`, after the base coerces `convention`.

        Raises:
            ValueError: If `kind` is not a window kind.

        """
        super().__post_init__()
        object.__setattr__(self, "kind", WindowKind(self.kind))


@dataclasses.dataclass(frozen=True)
class WindowTargetData(TargetData):
    """
    Window decoder target: `TargetData` plus the imprint this window leaves on the
    next one.

    Attributes:
        next_imprint: bool `[n_shots, imprint_span * n_det_unit]`, the imprint this
            window leaves on the next window's first `imprint_span` units, or `None`.

    """

    next_imprint: Array | None = None


@dataclasses.dataclass(frozen=True)
class WindowSimData(SimData):
    """
    Single-window sampler output: `SimData` plus the window kind and both imprints,
    which hold the per-window oracle as training data.

    Attributes:
        kind: Position of the window in its stream.
        imprint: bool `[n_shots, imprint_span * n_det_unit]`, the true incoming
            imprint, or `None`.
        next_imprint: bool `[n_shots, imprint_span * n_det_unit]`, the true imprint
            left on the next window, or `None`.

    """

    kind: WindowKind = WindowKind.BODY
    imprint: Array | None = None
    next_imprint: Array | None = None

    def __post_init__(self) -> None:
        """
        Coerce `kind` to a `WindowKind`, after the base coerces `convention`.

        Raises:
            ValueError: If `kind` is not a window kind.

        """
        super().__post_init__()
        object.__setattr__(self, "kind", WindowKind(self.kind))

    def split(self) -> tuple[WindowInputData, WindowTargetData]:
        """
        Split into the window decoder input, which receives `kind` and `imprint`,
        and the window decoder target, which receives `next_imprint`; arrays and
        `info` are shared without copying.
        """
        return (
            WindowInputData(
                meas_lost=self.meas_lost,
                det_values=self.det_values,
                det_dirty=self.det_dirty,
                info=self.info,
                convention=self.convention,
                kind=self.kind,
                imprint=self.imprint,
            ),
            WindowTargetData(
                obs=self.obs,
                info=self.info,
                convention=self.convention,
                next_imprint=self.next_imprint,
            ),
        )


@dataclasses.dataclass(frozen=True)
class StreamedWindow:
    """
    One stream item: evaluation data that holds no oracle.

    Attributes:
        inputs: The window's decoder input, with `imprint=None`, so the decoder
            applies an imprint built from its own committed corrections.
        target: The observable values of the whole memory experiment on the
            `EPILOGUE` item; `None` on every earlier item, since no observable is
            measured before the final data readout.

    """

    inputs: WindowInputData
    target: TargetData | None
