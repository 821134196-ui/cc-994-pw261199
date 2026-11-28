"""Sparse, non-overlapping extent map for one diff layer.

A layer only stores *defined* ranges.  Two kinds of definition exist:

* :data:`DATA` -- concrete bytes written by this layer (this includes writes
  whose payload happens to be all zeroes).
* :data:`ZERO` -- an explicit zero-fill that shadows lower layers.

Absence of an extent is the third state: *sparse*.  A sparse byte does not
belong to this layer at all and is resolved from the parent layer (or the base
image).  ``release()`` is the operation that turns coverage back into sparse
state; it must never be confused with ``zero()``.

Invariants maintained by :class:`ExtentMap`:

* extents are sorted by ``start`` and never overlap or touch with the same
  kind merged lazily;
* every extent is non-empty;
* ``DATA`` extents carry exactly ``end - start`` bytes, ``ZERO`` extents carry
  no payload.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Iterable, Iterator

DATA = "data"
ZERO = "zero"
_KINDS = (DATA, ZERO)


@dataclass(frozen=True, slots=True)
class Extent:
    """A half-open, single-kind interval ``[start, end)``."""

    start: int
    end: int
    kind: str
    data: bytes | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.start, int) or not isinstance(self.end, int):
            raise TypeError("extent bounds must be integers")
        if self.start < 0:
            raise ValueError("extent start must be non-negative")
        if self.end <= self.start:
            raise ValueError("extent must be non-empty (end > start)")
        if self.kind not in _KINDS:
            raise ValueError(f"unknown extent kind: {self.kind!r}")
        if self.kind == DATA:
            if not isinstance(self.data, bytes):
                raise TypeError("DATA extent requires a bytes payload")
            if len(self.data) != self.end - self.start:
                raise ValueError("DATA payload length does not match extent span")
        elif self.data is not None:
            raise ValueError("ZERO extent must not carry a payload")

    @property
    def length(self) -> int:
        return self.end - self.start

    def payload(self, start: int, end: int) -> bytes | None:
        """Return the payload slice for a sub-range (``None`` for ZERO)."""
        if not (self.start <= start < end <= self.end):
            raise ValueError("sub-range outside extent")
        if self.kind == ZERO:
            return None
        assert self.data is not None
        return self.data[start - self.start : end - self.start]


class ExtentMap:
    """Ordered collection of disjoint extents with split/merge semantics."""

    __slots__ = ("_extents", "_starts")

    def __init__(self, extents: Iterable[Extent] = ()) -> None:
        self._set(list(extents))

    # ------------------------------------------------------------------ setup
    def _set(self, extents: list[Extent]) -> None:
        items = sorted(extents, key=lambda e: e.start)
        previous: Extent | None = None
        for extent in items:
            if previous is not None and extent.start < previous.end:
                raise ValueError(
                    f"overlapping extents: {previous!r} and {extent!r}"
                )
            previous = extent
        coalesced: list[Extent] = []
        for extent in items:
            if (
                coalesced
                and coalesced[-1].end == extent.start
                and coalesced[-1].kind == extent.kind
            ):
                previous = coalesced[-1]
                if extent.kind == DATA:
                    assert previous.data is not None and extent.data is not None
                    merged = Extent(
                        previous.start,
                        extent.end,
                        DATA,
                        previous.data + extent.data,
                    )
                else:
                    merged = Extent(previous.start, extent.end, ZERO)
                coalesced[-1] = merged
            else:
                coalesced.append(extent)
        self._extents = coalesced
        self._starts = [extent.start for extent in coalesced]

    def copy(self) -> "ExtentMap":
        return ExtentMap(self._extents)

    def validate(self, size: int | None = None) -> None:
        """Defensive invariant check; useful from tests and consolidation."""
        previous: Extent | None = None
        for extent in self._extents:
            if size is not None and extent.end > size:
                raise ValueError("extent exceeds layer size")
            if previous is not None:
                if extent.start < previous.end:
                    raise ValueError("overlapping extents")
                if extent.start == previous.end and extent.kind == previous.kind:
                    raise ValueError("adjacent same-kind extents were not coalesced")
            previous = extent

    # --------------------------------------------------------------- mutators
    def set_range(
        self, start: int, end: int, kind: str, data: bytes | None = None
    ) -> None:
        """Define ``[start, end)`` as ``kind``, overwriting any overlap.

        This implements both a full-segment write (``DATA``) and a partial
        zero-fill (``ZERO``).  Overlapped extents are trimmed or split; the new
        range always wins inside this layer.
        """
        if start < 0:
            raise ValueError("start must be non-negative")
        if end <= start:
            raise ValueError("range must be non-empty")
        if kind == DATA:
            if data is None or len(data) != end - start:
                raise ValueError("DATA payload length must equal range length")
            payload = bytes(data)
        elif kind == ZERO:
            if data is not None:
                raise ValueError("ZERO range must not carry a payload")
            payload = None
        else:
            raise ValueError(f"unknown kind: {kind!r}")

        kept: list[Extent] = []
        for extent in self._extents:
            if extent.end <= start or extent.start >= end:
                kept.append(extent)
                continue
            if extent.start < start:
                kept.append(self._trim(extent, extent.start, start))
            if extent.end > end:
                kept.append(self._trim(extent, end, extent.end))
        kept.append(Extent(start, end, kind, payload))
        self._set(kept)

    def remove_range(self, start: int, end: int) -> None:
        """Make ``[start, end)`` sparse in this layer (the ``release`` op).

        Coverage owned by this layer is dropped; lower layers become visible
        again.  This is deliberately *not* a zero-fill.
        """
        if start < 0:
            raise ValueError("start must be non-negative")
        if end <= start:
            raise ValueError("range must be non-empty")
        kept: list[Extent] = []
        for extent in self._extents:
            if extent.end <= start or extent.start >= end:
                kept.append(extent)
                continue
            if extent.start < start:
                kept.append(self._trim(extent, extent.start, start))
            if extent.end > end:
                kept.append(self._trim(extent, end, extent.end))
        self._set(kept)

    @staticmethod
    def _trim(extent: Extent, start: int, end: int) -> Extent:
        if extent.kind == DATA:
            assert extent.data is not None
            return Extent(
                start, end, DATA, extent.data[start - extent.start : end - extent.start]
            )
        return Extent(start, end, ZERO)

    # ---------------------------------------------------------------- queries
    @property
    def extents(self) -> tuple[Extent, ...]:
        return tuple(self._extents)

    def __iter__(self) -> Iterator[Extent]:
        return iter(self._extents)

    def __getitem__(self, index: int) -> Extent:
        return self._extents[index]

    def __len__(self) -> int:
        return len(self._extents)

    def __bool__(self) -> bool:
        return bool(self._extents)

    @property
    def defined_length(self) -> int:
        return sum(extent.length for extent in self._extents)

    def contains(self, position: int) -> Extent | None:
        """Return the extent covering ``position`` in this layer, if any."""
        index = bisect_right(self._starts, position) - 1
        if index >= 0:
            extent = self._extents[index]
            if extent.end > position:
                return extent
        return None

    def intersections(
        self, start: int, end: int
    ) -> Iterator[tuple[int, int, Extent]]:
        """Yield ``(slice_start, slice_end, extent)`` in ascending order.

        Only extents that genuinely overlap ``[start, end)`` are yielded; the
        returned bounds are clipped to the requested range.
        """
        if end <= start:
            return
        index = bisect_right(self._starts, start) - 1
        if index < 0:
            index = 0
        count = len(self._extents)
        while index < count and self._extents[index].start < end:
            extent = self._extents[index]
            if extent.end > start:
                yield max(extent.start, start), min(extent.end, end), extent
            index += 1

    def holes(self, size: int) -> Iterator[tuple[int, int]]:
        """Yield the sparse sub-ranges of ``[0, size)``."""
        cursor = 0
        for extent in self._extents:
            if cursor < extent.start:
                yield cursor, extent.start
            cursor = max(cursor, extent.end)
        if cursor < size:
            yield cursor, size

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ExtentMap({len(self._extents)} extents, {self.defined_length} bytes)"


def merge_extent_maps(lower: ExtentMap, upper: ExtentMap, size: int) -> ExtentMap:
    """Merge two stacked layers into one layer relative to their parent.

    Bytes defined by ``upper`` win; bytes only defined by ``lower`` are carried
    through; bytes defined by neither stay sparse so the common parent remains
    visible.  This is exactly the priority rule used by the read path, which is
    why a full-image comparison after consolidation is a meaningful proof.
    """
    pieces: list[Extent] = list(upper.extents)
    for hole_start, hole_end in upper.holes(size):
        for start, end, extent in lower.intersections(hole_start, hole_end):
            pieces.append(
                Extent(
                    start,
                    end,
                    extent.kind,
                    extent.payload(start, end) if extent.kind == DATA else None,
                )
            )
    return ExtentMap(pieces)
