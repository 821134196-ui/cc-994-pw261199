"""Unit tests for extent-map mechanics."""

import unittest

from diffimage.extents import DATA, ZERO, Extent, ExtentMap


class ExtentMapTest(unittest.TestCase):
    def test_write_creates_single_data_extent(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(10, 20, DATA, b"x" * 10)
        self.assertEqual(len(extent_map), 1)
        extent = extent_map.extents[0]
        self.assertEqual((extent.start, extent.end, extent.kind), (10, 20, DATA))

    def test_write_overlapping_old_extent_trims_and_splits(self) -> None:
        # Inside one DATA run, overwriting with DATA keeps one coalesced
        # extent; the payload must reflect the new bytes in the middle.
        extent_map = ExtentMap()
        extent_map.set_range(0, 30, DATA, b"a" * 30)
        extent_map.set_range(10, 20, DATA, b"b" * 10)
        extents = extent_map.extents
        self.assertEqual(len(extents), 1)
        self.assertEqual(extents[0].data, b"a" * 10 + b"b" * 10 + b"a" * 10)
        extent_map.validate(30)

    def test_write_inside_zero_splits_into_three(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(0, 30, ZERO)
        extent_map.set_range(10, 20, DATA, b"b" * 10)
        self.assertEqual(
            [(e.start, e.end, e.kind) for e in extent_map.extents],
            [(0, 10, ZERO), (10, 20, DATA), (20, 30, ZERO)],
        )
        extent_map.validate(30)

    def test_zero_overrides_data_inside_layer(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(0, 9, DATA, b"abcdefghi")
        extent_map.set_range(3, 6, ZERO)
        pieces = [(s, e, x.kind) for s, e, x in extent_map.intersections(0, 9)]
        self.assertEqual(pieces, [(0, 3, DATA), (3, 6, ZERO), (6, 9, DATA)])
        self.assertEqual(extent_map.contains(4).kind, ZERO)
        self.assertIsNone(extent_map.contains(9))

    def test_remove_range_releases_coverage(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(0, 30, DATA, b"q" * 30)
        extent_map.remove_range(10, 20)
        self.assertEqual(
            [(e.start, e.end) for e in extent_map.extents], [(0, 10), (20, 30)]
        )

    def test_remove_range_across_zero_and_data(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(0, 10, DATA, b"0123456789")
        extent_map.set_range(10, 20, ZERO)
        extent_map.remove_range(5, 15)
        self.assertEqual(
            [(e.start, e.end, e.kind) for e in extent_map.extents],
            [(0, 5, DATA), (15, 20, ZERO)],
        )

    def test_adjacent_same_kind_is_coalesced(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(0, 5, DATA, b"12345")
        extent_map.set_range(5, 9, DATA, b"6789")
        self.assertEqual(len(extent_map), 1)
        self.assertEqual(extent_map.extents[0].data, b"123456789")
        self.assertEqual(extent_map.extents[0].end, 9)

    def test_adjacent_different_kind_is_not_coalesced(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(0, 5, DATA, b"abcde")
        extent_map.set_range(5, 9, ZERO)
        self.assertEqual(len(extent_map), 2)

    def test_holes(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(2, 5, DATA, b"abc")
        extent_map.set_range(8, 10, ZERO)
        self.assertEqual(list(extent_map.holes(12)), [(0, 2), (5, 8), (10, 12)])
        empty = ExtentMap()
        self.assertEqual(list(empty.holes(4)), [(0, 4)])
        full = ExtentMap()
        full.set_range(0, 4, DATA, b"abcd")
        self.assertEqual(list(full.holes(4)), [])

    def test_intersections_clip_and_order(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(2, 6, DATA, b"abcd")
        extent_map.set_range(9, 12, ZERO)
        self.assertEqual(
            [(s, e) for s, e, _ in extent_map.intersections(4, 10)], [(4, 6), (9, 10)]
        )

    def test_reject_overlap_at_construction(self) -> None:
        with self.assertRaises(ValueError):
            ExtentMap([Extent(0, 5, ZERO), Extent(3, 6, ZERO)])

    def test_reject_payload_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            Extent(0, 5, DATA, b"abc")

    def test_reject_payload_on_zero(self) -> None:
        with self.assertRaises(ValueError):
            Extent(0, 5, ZERO, b"abc")

    def test_reject_empty_extent(self) -> None:
        with self.assertRaises(ValueError):
            Extent(3, 3, ZERO)

    def test_reject_empty_and_negative_mutation(self) -> None:
        extent_map = ExtentMap()
        with self.assertRaises(ValueError):
            extent_map.set_range(4, 4, ZERO)
        with self.assertRaises(ValueError):
            extent_map.remove_range(4, 4)
        with self.assertRaises(ValueError):
            extent_map.set_range(-1, 4, ZERO)

    def test_copy_is_independent(self) -> None:
        extent_map = ExtentMap()
        extent_map.set_range(0, 4, ZERO)
        clone = extent_map.copy()
        clone.set_range(4, 8, ZERO)
        self.assertEqual(len(extent_map), 1)
        self.assertEqual(len(clone), 1)
        self.assertEqual(clone.extents[0].end, 8)


if __name__ == "__main__":
    unittest.main()
