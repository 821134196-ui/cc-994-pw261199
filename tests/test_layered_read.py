"""Semantics tests for the layered difference image read path."""

import unittest

from diffimage import DATA, ZERO, DiffImage
from diffimage.reference import ReferenceImage


class LayeredReadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.base = bytes(range(32))
        self.image = DiffImage(self.base)

    def test_base_only(self) -> None:
        self.assertEqual(self.image.read(0, 32), self.base)
        self.assertEqual(self.image.export(), self.base)

    def test_full_write_wins_over_base(self) -> None:
        top = self.image.push_layer()
        top.write(0, 32, b"W" * 32)
        self.assertEqual(self.image.export(), b"W" * 32)

    def test_partial_write_leaves_rest_inherited(self) -> None:
        top = self.image.push_layer()
        top.write(5, 9, b"wxyz")
        expected = self.base[:5] + b"wxyz" + self.base[9:]
        self.assertEqual(self.image.export(), expected)

    def test_zero_is_not_release(self) -> None:
        top = self.image.push_layer()
        top.zero(4, 12)
        expected = self.base[:4] + bytes(8) + self.base[12:]
        self.assertEqual(self.image.export(), expected)
        top.release(4, 12)
        self.assertEqual(self.image.export(), self.base)

    def test_release_restores_inherited_zero(self) -> None:
        # Parent layer explicitly zeroes; child release must reveal that zero,
        # not the base payload, and not "sparse to base".
        parent = self.image.push_layer()
        parent.zero(3, 7)
        child = self.image.push_layer()
        child.write(0, 32, b"c" * 32)
        child.release(3, 7)
        expected = b"c" * 3 + bytes(4) + b"c" * (32 - 7)
        self.assertEqual(self.image.export(), expected)

    def test_released_range_falls_through_several_layers(self) -> None:
        l1 = self.image.push_layer()
        l2 = self.image.push_layer()
        l3 = self.image.push_layer()
        l1.write(0, 32, b"A" * 32)
        l2.write(0, 32, b"B" * 32)
        l3.write(0, 32, b"C" * 32)
        l3.release(8, 16)
        l2.release(10, 14)
        expected = (
            b"C" * 8 + b"B" * 2 + b"A" * 4 + b"B" * 2 + b"C" * 16
        )
        self.assertEqual(self.image.export(), expected)

    def test_write_after_release(self) -> None:
        top = self.image.push_layer()
        top.write(0, 8, b"11111111")
        top.release(2, 6)
        top.write(3, 5, b"77")
        # After release(2, 6) and write(3, 5): positions 0..4 = "11" + base[2]
        # + "77"; position 5 is still released; 6..7 keep "11".
        expected = b"11" + self.base[2:3] + b"77" + self.base[5:6] + b"11" + self.base[8:]
        self.assertEqual(self.image.export(), expected)

    def test_in_layer_zero_then_write_priority(self) -> None:
        top = self.image.push_layer()
        top.zero(0, 10)
        top.write(2, 4, b"ab")
        expected = bytes(2) + b"ab" + bytes(6) + self.base[10:]
        self.assertEqual(self.image.export(), expected)

    def test_read_at_matches_read(self) -> None:
        top = self.image.push_layer()
        top.write(10, 20, b"0123456789")
        top.zero(15, 18)
        for position in range(32):
            self.assertEqual(
                self.image.read_at(position), self.image.read(position, position + 1)[0]
            )

    def test_empty_read(self) -> None:
        self.assertEqual(self.image.read(7, 7), b"")

    def test_range_errors(self) -> None:
        top = self.image.push_layer()
        with self.assertRaises(ValueError):
            self.image.read(-1, 2)
        with self.assertRaises(ValueError):
            self.image.read(0, 33)
        with self.assertRaises(ValueError):
            top.write(0, 2, b"abc")
        with self.assertRaises(ValueError):
            top.write(30, 34, b"abcd")
        with self.assertRaises(ValueError):
            top.zero(5, 5)
        with self.assertRaises(ValueError):
            self.image.read_at(32)
        with self.assertRaises(TypeError):
            self.image.read(0.0, 1)  # type: ignore[arg-type]

    def test_base_is_immutable(self) -> None:
        with self.assertRaises(ValueError):
            self.image.write(self.image.layers[0], 0, 4, b"abcd")

    def test_stale_and_foreign_layer_rejected(self) -> None:
        layer = self.image.push_layer()
        other = DiffImage(self.base)
        with self.assertRaises(ValueError):
            other.write(layer, 0, 4, b"abcd")
        fresh = DiffImage(self.base).push_layer()  # unrelated handle
        with self.assertRaises(ValueError):
            self.image.write(fresh, 0, 4, b"abcd")

    def test_fast_matches_reference_on_direct_scenario(self) -> None:
        reference = ReferenceImage(self.base)
        top_fast = self.image.push_layer()
        top_ref = reference.push_layer()
        top_fast.write(0, 32, b"R" * 32)
        reference.write(top_ref, 0, 32, b"R" * 32)
        reference.release(top_ref, 4, 20)
        top_fast.release(4, 20)
        for start in range(0, 32, 4):
            self.assertEqual(
                self.image.read(start, start + 4), reference.read(start, start + 4)
            )


class EdgeSemanticsTest(unittest.TestCase):
    """Corner cases that distinguish zero-fill, release and inheritance."""

    def setUp(self) -> None:
        self.base = bytes([0xAA]) * 16
        self.image = DiffImage(self.base)

    def test_release_exact_extent_results_in_empty_layer(self) -> None:
        top = self.image.push_layer()
        top.write(2, 6, b"wxyz")
        top.release(2, 6)
        self.assertEqual(len(top.extents), 0)
        self.assertEqual(self.image.export(), self.base)

    def test_release_then_zero_then_release(self) -> None:
        top = self.image.push_layer()
        top.write(0, 16, b"P" * 16)
        top.release(4, 8)
        top.zero(4, 8)
        top.release(4, 8)
        # After the final release the parent (base 0xAA) shows again.
        self.assertEqual(self.image.export(), b"PPPP" + b"\xaa" * 4 + b"P" * 8)

    def test_zero_over_write_then_release_returns_base(self) -> None:
        top = self.image.push_layer()
        top.write(0, 16, b"P" * 16)
        top.zero(4, 8)
        self.assertEqual(self.image.export(), b"PPPP" + bytes(4) + b"P" * 8)
        top.release(4, 8)
        self.assertEqual(self.image.export(), b"PPPP" + b"\xaa" * 4 + b"P" * 8)

    def test_sparse_by_default_equals_base(self) -> None:
        self.image.push_layer()
        self.assertEqual(self.image.export(), self.base)

    def test_deep_release_reveals_intermediate_zero(self) -> None:
        base_aa = b"\xaa" * 8
        image = DiffImage(base_aa)
        l1 = image.push_layer()
        l2 = image.push_layer()
        l3 = image.push_layer()
        l1.zero(0, 8)
        l2.write(0, 8, b"2" * 8)
        l3.write(0, 8, b"3" * 8)
        l3.release(0, 8)
        # l2 DATA wins over l1 ZERO...
        self.assertEqual(image.export(), b"2" * 8)
        l2.release(0, 8)
        # ...and once l2 is gone, l1's explicit ZERO (not base 0xAA) shows.
        self.assertEqual(image.export(), bytes(8))

    def test_contains_boundaries(self) -> None:
        top = self.image.push_layer()
        top.write(0, 4, b"abcd")
        extent_map = top.extents
        self.assertIsNotNone(extent_map.contains(0))
        self.assertIsNone(extent_map.contains(4))
        self.assertIsNone(extent_map.contains(-1))

    def test_export_of_image_with_many_empty_layers(self) -> None:
        for _ in range(5):
            self.image.push_layer()
        self.assertEqual(self.image.export(), self.base)

    def test_read_single_byte_edges(self) -> None:
        top = self.image.push_layer()
        top.zero(0, 16)
        self.assertEqual(self.image.read(0, 1), b"\x00")
        self.assertEqual(self.image.read(15, 16), b"\x00")
        self.assertEqual(self.image.read(0, 16), bytes(16))


class ConsolidationTest(unittest.TestCase):
    def test_consolidate_preserves_export(self) -> None:
        base = b"".join(bytes([i]) * 8 for i in range(8))
        image = DiffImage(base)
        l1 = image.push_layer("l1")
        l2 = image.push_layer("l2")
        l3 = image.push_layer("l3")
        l1.zero(0, 20)
        l1.write(8, 12, b"mid!")
        l2.write(0, 64, b"Q" * 64)
        l2.release(10, 40)
        l3.zero(16, 48)
        l3.release(24, 32)
        l3.write(30, 34, b"tail")
        before = image.export()
        consolidated = image.consolidate()
        self.assertEqual(consolidated.depth, 0)
        self.assertEqual(consolidated.export(), before)

    def test_flatten_map_is_full_coverage(self) -> None:
        image = DiffImage(b"0123456789")
        top = image.push_layer()
        top.zero(2, 5)
        top.release(7, 9)
        merged = image.flatten_layers()
        merged.validate(image.size)
        self.assertEqual(list(merged.holes(image.size)), [])
        # ZERO breaks coalescing, so the explicit zero-fill must still be
        # visible as a ZERO extent in the flattened map.
        self.assertEqual(
            [(e.start, e.end, e.kind) for e in merged.extents],
            [(0, 2, DATA), (2, 5, ZERO), (5, 10, DATA)],
        )

    def test_merge_keeps_zero_vs_release_distinct(self) -> None:
        base = bytes(range(8))
        image = DiffImage(base)
        lower = image.push_layer()
        upper = image.push_layer()
        lower.zero(0, 4)
        upper.release(0, 8)  # releases upper only; lower zero must survive
        merged = image.flatten_layers()
        self.assertEqual(
            [(e.start, e.end, e.kind) for e in merged.extents][:2],
            [(0, 4, ZERO), (4, 8, DATA)],
        )


class ExtentKindTest(unittest.TestCase):
    def test_kind_constants(self) -> None:
        self.assertNotEqual(DATA, ZERO)
        self.assertEqual(DATA, "data")
        self.assertEqual(ZERO, "zero")


if __name__ == "__main__":
    unittest.main()
