"""Property-style randomized cross-check against the reference model.

These tests build random operation streams (full writes, in-layer zero-fills,
partial zero-fills, releases, pushes) and verify:

* every random-position read agrees with the independent per-byte model;
* a read equal to a slice of the sequential export agrees byte-for-byte;
* consolidation preserves the full export.

Seeded so failures are reproducible; each seed prints its operation stream on
failure.
"""

import random
import unittest

from diffimage import DiffImage
from diffimage.core import build_from_operations
from diffimage.reference import ReferenceImage, apply_operations


SIZES = (1, 2, 7, 16, 31, 64)


def random_operations(rng: random.Random, size: int, depth: int) -> list[tuple]:
    operations: list[tuple] = []
    handles = 1
    for _ in range(depth):
        operations.append(("push", f"layer{handles}"))
        handles += 1
    for _ in range(rng.randint(1, 40)):
        if handles == 1:
            break  # no mutable layer to operate on (depth == 0)
        layer = rng.randrange(1, handles)
        start = rng.randrange(0, size)
        end = rng.randint(start + 1, size)
        kind = rng.choices(
            ("write", "zero", "release"), weights=(4, 3, 3), k=1
        )[0]
        if kind == "write":
            payload = bytes(rng.randrange(256) for _ in range(end - start))
            operations.append(("write", layer, start, end, payload))
        else:
            operations.append((kind, layer, start, end))
    return operations


def build_pair(base: bytes, operations: list[tuple]):
    fast = build_from_operations(base, operations)
    reference = apply_operations(base, operations)
    return fast, reference


class RandomizedCrossCheckTest(unittest.TestCase):
    def test_random_reads_match_reference(self) -> None:
        for seed in range(120):
            rng = random.Random(seed)
            size = rng.choice(SIZES)
            depth = rng.randint(0, 5)
            base = bytes(rng.randrange(256) for _ in range(size))
            operations = random_operations(rng, size, depth)
            fast, reference = build_pair(base, operations)
            with self.subTest(seed=seed):
                try:
                    for _ in range(20):
                        start = rng.randrange(0, size)
                        end = rng.randint(start + 1, size)
                        self.assertEqual(
                            fast.read(start, end),
                            reference.read(start, end),
                        )
                    # single-byte probe over every position
                    for position in range(size):
                        self.assertEqual(
                            fast.read_at(position), reference.read_byte(position)
                        )
                except AssertionError:
                    self._dump(seed, size, depth, base, operations)
                    raise

    def test_random_read_equals_export_slice(self) -> None:
        for seed in range(60):
            rng = random.Random(1000 + seed)
            size = rng.choice(SIZES)
            depth = rng.randint(1, 5)
            base = bytes(rng.randrange(256) for _ in range(size))
            operations = random_operations(rng, size, depth)
            fast, _ = build_pair(base, operations)
            with self.subTest(seed=seed):
                export = fast.export()
                for _ in range(30):
                    start = rng.randrange(0, size)
                    end = rng.randint(start + 1, size)
                    self.assertEqual(fast.read(start, end), export[start:end])
                # deliberately cross layer boundaries: reads spanning the
                # whole image and reads straddling every extent boundary
                self.assertEqual(fast.read(0, size), export)
                boundaries = sorted(
                    {e.start for e in fast.top().extents}
                    | {e.end for e in fast.top().extents}
                )
                for boundary in boundaries:
                    if 0 < boundary < size:
                        self.assertEqual(
                            fast.read(boundary - 1, min(size, boundary + 1)),
                            export[boundary - 1 : min(size, boundary + 1)],
                        )

    def test_consolidation_preserves_export_randomized(self) -> None:
        for seed in range(60):
            rng = random.Random(2000 + seed)
            size = rng.choice(SIZES)
            depth = rng.randint(1, 5)
            base = bytes(rng.randrange(256) for _ in range(size))
            operations = random_operations(rng, size, depth)
            fast, oracle = build_pair(base, operations)
            with self.subTest(seed=seed):
                before = fast.export()
                self.assertEqual(before, oracle.export())
                consolidated = fast.consolidate()
                self.assertEqual(consolidated.depth, 0)
                # Full-image comparison proves consolidation preserved the
                # priority, including the ZERO-vs-sparse distinction.
                self.assertEqual(consolidated.export(), before)
                self.assertEqual(consolidated.export(), oracle.export())
                consolidated.flatten_layers().validate(size)

    def _dump(self, seed, size, depth, base, operations) -> None:
        print(f"\nFAILING seed={seed} size={size} depth={depth}")
        print(f"base={base!r}")
        for operation in operations:
            print(operation)


class CrossLayerBoundaryTest(unittest.TestCase):
    """A single read must weave through every layer boundary."""

    def test_comb_pattern_crosses_every_layer(self) -> None:
        depth, size, window = 16, 4096, 1024
        rng = random.Random(4242)
        base = bytes(rng.randrange(256) for _ in range(size))
        image = DiffImage(base)
        reference = ReferenceImage(base)
        fast = [image.layers[0]]
        refs = [0]
        for i in range(depth):
            fast.append(image.push_layer(f"comb{i}"))
            refs.append(reference.push_layer())
        for i in range(depth):
            value = (255 - i) & 0xFF
            for position in range(i, window, depth):
                image.write(fast[i + 1], position, position + 1, bytes([value]))
                reference.write(refs[i + 1], position, position + 1, bytes([value]))
        # Zero-fill in the topmost comb layer, then release a sub-range in an
        # extra layer above it: the released half must reveal the ZERO (not
        # the comb bytes, not the base).
        image.zero(fast[depth], 100, 140)
        reference.zero(refs[depth], 100, 140)
        fast.append(image.push_layer("releaser"))
        refs.append(reference.push_layer())
        image.release(fast[depth + 1], 110, 130)
        reference.release(refs[depth + 1], 110, 130)

        whole = image.read(0, window)
        export = image.export()
        self.assertEqual(whole, export[0:window])
        self.assertEqual(whole, reference.read(0, window))
        self.assertEqual(export, reference.export())
        boundaries = {edge for layer in image.layers[1:]
                      for extent in layer.extents
                      for edge in (extent.start, extent.end)
                      if 0 < edge < window}
        self.assertGreaterEqual(len(boundaries), depth)
        self.assertEqual(whole[110:130], bytes(20))

    def test_random_reads_straddling_layer_seams(self) -> None:
        size = 64
        base = bytes(range(size))
        image = DiffImage(base)
        reference = ReferenceImage(base)
        l1 = image.push_layer()
        r1 = reference.push_layer()
        l2 = image.push_layer()
        r2 = reference.push_layer()
        l3 = image.push_layer()
        r3 = reference.push_layer()
        image.write(l1, 0, 32, b"A" * 32); reference.write(r1, 0, 32, b"A" * 32)
        image.write(l2, 16, 48, b"B" * 32); reference.write(r2, 16, 48, b"B" * 32)
        image.write(l3, 24, 40, b"C" * 16); reference.write(r3, 24, 40, b"C" * 16)
        image.release(l2, 20, 44); reference.release(r2, 20, 44)
        image.zero(l3, 28, 36); reference.zero(r3, 28, 36)
        export = image.export()
        for start in range(size):
            for end in range(start + 1, size + 1):
                chunk = image.read(start, end)
                self.assertEqual(chunk, export[start:end])
                self.assertEqual(chunk, reference.read(start, end))


class BugDetectionTest(unittest.TestCase):
    """The oracle must catch the two classic priority bugs."""

    def test_zero_as_sparse_bug_is_detected(self) -> None:
        # Bug model: zero implemented as "sparse" -> base bytes leak through.
        base = bytes(range(8))
        image = build_from_operations(base, [("push", "l1"), ("zero", 1, 0, 4)])
        oracle = apply_operations(base, [("push", "l1"), ("zero", 1, 0, 4)])
        self.assertEqual(image.read(0, 4), bytes(4))
        self.assertEqual(oracle.read(0, 4), bytes(4))
        self.assertNotEqual(image.read(0, 4), base[0:4])

    def test_release_as_zero_bug_is_detected(self) -> None:
        # Bug model: release implemented as zero-fill -> inherited data lost.
        base = bytes(range(8))
        operations = [
            ("push", "l1"),
            ("write", 1, 0, 8, b"Z" * 8),
            ("push", "l2"),
            ("write", 2, 0, 8, b"Y" * 8),
            ("release", 2, 2, 6),
        ]
        image = build_from_operations(base, operations)
        oracle = apply_operations(base, operations)
        expected = b"YY" + b"Z" * 4 + b"YY"
        self.assertEqual(image.read(0, 8), expected)
        self.assertEqual(oracle.read(0, 8), expected)
        # A release-as-zero implementation would yield b"YY\x00\x00\x00\x00YY".
        self.assertNotEqual(image.read(0, 8), b"YY" + bytes(4) + b"YY")
        # A release-as-sparse-to-base implementation would yield base bytes.
        self.assertNotEqual(image.read(0, 8), b"YY" + base[2:6] + b"YY")


if __name__ == "__main__":
    unittest.main()
