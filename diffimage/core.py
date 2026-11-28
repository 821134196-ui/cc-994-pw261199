"""Layered difference image with a top-down, extent-resolving read path.

The image is a stack of :class:`Layer` objects over an immutable full-coverage
base.  Every layer owns an :class:`~diffimage.extents.ExtentMap`; the meaning of
the three states is:

===========  ==========================================================
DATA         bytes written by this layer (even if they are all zero)
ZERO         bytes explicitly zero-filled *by this layer*
(absent)     sparse: this layer says nothing, resolve from the parent
===========  ==========================================================

``release`` moves a range back to the sparse state.  It is the opposite of a
write, not a kind of zero-fill: after ``zero`` a read returns ``0x00``; after
``release`` a read returns the inherited parent contents.  The two must never
collapse into the same representation, which is why ZERO is a distinct extent
kind rather than "DATA with zero bytes".

``read`` resolves a range from the top layer down: each layer answers the
chunks it defines (DATA payload or explicit zeroes) and forwards the remaining
holes to its parent.  ``export`` is the same resolver over the whole image; a
random-position read and a slice of a sequential export must agree.
"""

from __future__ import annotations

from typing import Iterable, Iterator

from .extents import DATA, ZERO, Extent, ExtentMap, merge_extent_maps


class DataUnavailable(Exception):
    """Raised when a read reaches the base without being fully resolved."""


class Layer:
    """A mutable diff layer.  Layer 0 is the immutable base image."""

    __slots__ = ("_image", "index", "label", "extents")

    def __init__(self, image: "DiffImage", index: int, label: str) -> None:
        self._image = image
        self.index = index
        self.label = label
        self.extents = ExtentMap()

    # -- convenient mutators -------------------------------------------------
    def write(self, start: int, end: int, data: bytes) -> None:
        self._image.write(self, start, end, data)

    def zero(self, start: int, end: int) -> None:
        self._image.zero(self, start, end)

    def release(self, start: int, end: int) -> None:
        self._image.release(self, start, end)

    def read(self, start: int, end: int) -> bytes:
        return self._image.read(start, end)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Layer({self.index}, {self.label!r}, {len(self.extents)} extents)"


class DiffImage:
    """Stack of sparse layers over an immutable base image."""

    __slots__ = ("_size", "_layers")

    def __init__(self, base: bytes, base_label: str = "base") -> None:
        if not isinstance(base, (bytes, bytearray)):
            raise TypeError("base must be bytes")
        base = bytes(base)
        if not base:
            raise ValueError("base image must not be empty")
        self._size = len(base)
        base_layer = Layer(self, 0, base_label)
        base_layer.extents = ExtentMap([Extent(0, self._size, DATA, base)])
        self._layers: list[Layer] = [base_layer]

    # --------------------------------------------------------------- geometry
    @property
    def size(self) -> int:
        return self._size

    @property
    def layers(self) -> tuple[Layer, ...]:
        return tuple(self._layers)

    @property
    def depth(self) -> int:
        """Number of mutable diff layers above the base."""
        return len(self._layers) - 1

    def top(self) -> Layer:
        return self._layers[-1]

    def push_layer(self, label: str | None = None) -> Layer:
        index = len(self._layers)
        layer = Layer(self, index, label or f"layer{index}")
        self._layers.append(layer)
        return layer

    # ------------------------------------------------------------- validation
    def _check_layer(self, layer: Layer) -> None:
        if layer._image is not self:
            raise ValueError("layer belongs to another image")
        if not (0 <= layer.index < len(self._layers)):
            raise ValueError("layer is no longer part of this image")
        if layer.index == 0:
            raise ValueError("base layer is immutable")
        if id(layer) != id(self._layers[layer.index]):
            raise ValueError("layer handle is stale")

    def _check_range(self, start: int, end: int) -> None:
        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("range bounds must be integers")
        if not (0 <= start < end <= self._size):
            raise ValueError("range must be non-empty and within the image")

    # --------------------------------------------------------------- mutators
    def write(self, layer: Layer, start: int, end: int, data: bytes) -> None:
        """Fully define ``[start, end)`` in ``layer`` with ``data``."""
        self._check_layer(layer)
        self._check_range(start, end)
        if len(data) != end - start:
            raise ValueError("payload length must equal range length")
        layer.extents.set_range(start, end, DATA, bytes(data))

    def zero(self, layer: Layer, start: int, end: int) -> None:
        """Define ``[start, end)`` in ``layer`` as explicit zeroes."""
        self._check_layer(layer)
        self._check_range(start, end)
        layer.extents.set_range(start, end, ZERO)

    def release(self, layer: Layer, start: int, end: int) -> None:
        """Drop ``layer``'s coverage over ``[start, end)`` so the parent shows."""
        self._check_layer(layer)
        self._check_range(start, end)
        layer.extents.remove_range(start, end)

    # -------------------------------------------------------------- read path
    def _resolve(
        self,
        layer_index: int,
        chunks: list[tuple[int, int]],
        out: bytearray,
        base: int,
    ) -> list[tuple[int, int]]:
        """Ask one layer to resolve chunks; return unresolved (sparse) holes.

        ``out`` covers ``[base, base + len(out))``; writes are offset by
        ``base`` so a read starting mid-image lands correctly.  DATA chunks are
        copied from the layer; ZERO chunks are already zero-filled in ``out``
        and count as resolved, so they are deliberately *not* forwarded down.
        """
        layer = self._layers[layer_index]
        remaining: list[tuple[int, int]] = []
        for start, end in chunks:
            cursor = start
            for slice_start, slice_end, extent in layer.extents.intersections(
                start, end
            ):
                if cursor < slice_start:
                    remaining.append((cursor, slice_start))
                if extent.kind == DATA:
                    out[slice_start - base : slice_end - base] = extent.payload(
                        slice_start, slice_end
                    )
                cursor = slice_end
            if cursor < end:
                remaining.append((cursor, end))
        return remaining

    def read(self, start: int, end: int) -> bytes:
        """Resolve ``[start, end)`` from the top layer down.

        Bytes defined by a higher layer always win; only genuinely sparse
        chunks are passed to the next lower layer.  The base layer covers every
        byte, so a well-formed image always resolves completely.
        """
        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("range bounds must be integers")
        if not (0 <= start <= end <= self._size):
            raise ValueError("range outside the image")
        if start == end:
            return b""

        out = bytearray(end - start)
        chunks: list[tuple[int, int]] = [(start, end)]
        for layer_index in range(len(self._layers) - 1, -1, -1):
            if not chunks:
                break
            chunks = self._resolve(layer_index, chunks, out, start)
        if chunks:
            raise DataUnavailable(
                f"uncovered byte ranges after resolving: {chunks[:4]}"
            )
        return bytes(out)

    def read_at(self, position: int) -> int:
        """Read a single byte at ``position`` (inclusive 0..size-1)."""
        if not (0 <= position < self._size):
            raise ValueError("position outside the image")
        return self.read(position, position + 1)[0]

    def export(self) -> bytes:
        """Sequential full-image export through the same resolver."""
        return self.read(0, self._size)

    # --------------------------------------------------------- consolidation
    def flatten_layers(self) -> ExtentMap:
        """Merge every layer bottom-up into one map relative to the base.

        ``merge_extent_maps`` applies the same precedence as ``read``: upper
        coverage wins, upper holes reveal the lower stack.  The result must be
        full coverage because the base is.
        """
        merged = self._layers[0].extents.copy()
        for layer in self._layers[1:]:
            merged = merge_extent_maps(merged, layer.extents, self._size)
        merged.validate(self._size)
        if any(True for _ in merged.holes(self._size)):
            raise DataUnavailable("consolidated map left sparse ranges")
        return merged

    def consolidate(self, label: str = "consolidated") -> "DiffImage":
        """Return an equivalent single-layer image.

        The caller is expected to compare full exports before and after: equal
        bytes prove the consolidation did not disturb layer priority (including
        the ZERO-vs-sparse distinction).
        """
        merged = self.flatten_layers()
        size = self._size
        image = DiffImage.__new__(DiffImage)
        image._size = size
        layer = Layer.__new__(Layer)
        layer._image = image
        layer.index = 0
        layer.label = label
        layer.extents = merged
        image._layers = [layer]
        return image

    # ------------------------------------------------------------ inspection
    def layer_extents(self) -> Iterator[tuple[str, Extent]]:
        for layer in self._layers:
            for extent in layer.extents.extents:
                yield layer.label, extent

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"DiffImage(size={self._size}, layers={len(self._layers)})"


def build_from_operations(
    base: bytes, operations: Iterable[tuple]
) -> DiffImage:
    """Small helper for tests/experiments: replay layer operations.

    Operations are tuples ``("push", label)``, ``("write", layer, start, end,
    data)``, ``("zero", layer, start, end)``, ``("release", layer, start, end)``.
    """
    image = DiffImage(base)
    handles: list[Layer] = [image.layers[0]]
    for operation in operations:
        kind = operation[0]
        if kind == "push":
            handles.append(image.push_layer(operation[1]))
        else:
            _, index, start, end, *rest = operation
            layer = handles[index]
            if kind == "write":
                image.write(layer, start, end, rest[0])
            elif kind == "zero":
                image.zero(layer, start, end)
            elif kind == "release":
                image.release(layer, start, end)
            else:
                raise ValueError(f"unknown operation: {kind!r}")
    return image
