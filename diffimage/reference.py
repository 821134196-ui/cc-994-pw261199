"""Independent, deliberately naive reference model for cross-checking.

This module does not reuse :mod:`diffimage.extents` or the extent-based read
path.  It keeps, per layer, a plain per-byte array of states (sparse / zero /
data) and resolves a byte by walking the layer stack top-down.  It is the
oracle the fast implementation is validated against: any disagreement is a bug
in one of them, and because the oracle is structurally different it will not
share the same blind spots.
"""

from __future__ import annotations

from typing import Iterable

SPARSE = 0
ZERO = 1
DATA = 2


class ReferenceLayer:
    __slots__ = ("states", "values")

    def __init__(self, size: int) -> None:
        self.states = bytearray(size)  # SPARSE everywhere
        self.values = bytearray(size)


class ReferenceImage:
    """Byte-granular model of a layered difference image."""

    __slots__ = ("size", "_layers")

    def __init__(self, base: bytes) -> None:
        self.size = len(base)
        # Layer 0 is the base: full DATA coverage of the immutable image.
        base_layer = ReferenceLayer(self.size)
        base_layer.states[:] = bytes([DATA]) * self.size
        base_layer.values[:] = base
        self._layers: list[ReferenceLayer] = [base_layer]

    @property
    def layers(self) -> list[ReferenceLayer]:
        return self._layers

    def push_layer(self) -> int:
        self._layers.append(ReferenceLayer(self.size))
        return len(self._layers) - 1

    def write(self, index: int, start: int, end: int, data: bytes) -> None:
        layer = self._layers[index]
        if len(data) != end - start:
            raise ValueError("payload length must equal range length")
        layer.states[start:end] = bytes([DATA]) * (end - start)
        layer.values[start:end] = data

    def zero(self, index: int, start: int, end: int) -> None:
        layer = self._layers[index]
        layer.states[start:end] = bytes([ZERO]) * (end - start)
        layer.values[start:end] = bytes(end - start)

    def release(self, index: int, start: int, end: int) -> None:
        layer = self._layers[index]
        layer.states[start:end] = bytes([SPARSE]) * (end - start)
        layer.values[start:end] = bytes(end - start)

    def read_byte(self, position: int) -> int:
        for layer in reversed(self._layers):
            state = layer.states[position]
            if state == ZERO:
                return 0
            if state == DATA:
                return layer.values[position]
            # SPARSE: keep falling toward the parent
        raise AssertionError("base is full coverage; byte must resolve")

    def read(self, start: int, end: int) -> bytes:
        return bytes(self.read_byte(position) for position in range(start, end))

    def export(self) -> bytes:
        return self.read(0, self.size)


def apply_operations(base: bytes, operations: Iterable[tuple]) -> ReferenceImage:
    """Replay the same operation stream the fast image receives.

    Operations mirror :func:`diffimage.core.build_from_operations`.
    """
    image = ReferenceImage(base)
    handles = [0]
    for operation in operations:
        kind = operation[0]
        if kind == "push":
            handles.append(image.push_layer())
            continue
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
