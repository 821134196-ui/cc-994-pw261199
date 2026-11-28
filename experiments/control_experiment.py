"""Controlled experiments for the layered read path.

Two experiments, each printing timing plus correctness checks:

1. *Random-position reads vs sequential export.*  Build a multi-layer image,
   then time (a) many random-position/short-range reads and (b) a single
   sequential export, and verify every read equals the corresponding slice of
   the export.  A dedicated boundary sweep reads 1-byte-straddling windows
   around every layer extent boundary to exercise reads that cross several
   layer boundaries at once.

2. *Consolidation full-image comparison.*  Flatten a deep, heavily sparse
   layer stack and compare the complete export before/after, plus the
   per-byte model.  This is the proof that consolidation preserves the
   DATA > ZERO > sparse-to-parent priority.

Run ``python3 -m experiments.control_experiment`` from the repo root.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from diffimage import DiffImage
from diffimage.extents import DATA, ZERO
from diffimage.reference import ReferenceImage


SIZE = 1 << 16
BASE = bytes((i * 37 + 11) & 0xFF for i in range(SIZE))
LAYER_DEPTH = 12
OPERATIONS_PER_LAYER = 48


@dataclass
class Build:
    image: DiffImage
    reference: ReferenceImage
    reads_expected: int


def _random_span(rng: random.Random, max_len: int) -> tuple[int, int]:
    start = rng.randrange(0, SIZE)
    length = rng.randint(1, max_len)
    return start, min(SIZE, start + length)


def build_scenario(seed: int) -> Build:
    """Deterministically build matching fast and reference images."""
    rng = random.Random(seed)
    image = DiffImage(BASE)
    reference = ReferenceImage(BASE)
    fast_layers = [image.layers[0]]
    ref_layers = [0]
    for depth in range(LAYER_DEPTH):
        fast_layers.append(image.push_layer(f"L{depth + 1}"))
        ref_layers.append(reference.push_layer())

    def fast_layer(depth: int):
        return fast_layers[depth]

    def ref_layer(depth: int):
        return ref_layers[depth]

    reads_expected = 0
    for depth in range(1, LAYER_DEPTH + 1):
        for _ in range(OPERATIONS_PER_LAYER):
            start, end = _random_span(rng, (1 << 15))
            kind = rng.choices(
                ("write", "zero", "release"), weights=(5, 3, 2), k=1
            )[0]
            fast = fast_layer(depth)
            ref = ref_layer(depth)
            if kind == "write":
                payload = bytes(rng.randrange(256) for _ in range(end - start))
                image.write(fast, start, end, payload)
                reference.write(ref, start, end, payload)
            elif kind == "zero":
                image.zero(fast, start, end)
                reference.zero(ref, start, end)
            else:
                image.release(fast, start, end)
                reference.release(ref, start, end)
            reads_expected += end - start
    return Build(image, reference, reads_expected)


def cross_layer_experiment(depth: int = 16, size: int = 4096, seed: int = 99) -> dict:
    """Build a comb pattern so a single read crosses every layer boundary.

    Layer ``i`` owns only positions ``p`` with ``p % depth == i`` across a
    1024-byte window: every window byte is therefore defined by exactly one
    layer, none are sparse, and a whole-window read must weave through all
    ``depth`` layers.  One layer additionally zero-fills a sub-range (and the
    layer above releases part of it), so ZERO precedence is also exercised
    inside the comb.
    """
    rng = random.Random(seed)
    base = bytes(rng.randrange(256) for _ in range(size))
    image = DiffImage(base)
    reference = ReferenceImage(base)
    fast_handles = [image.layers[0]]
    ref_handles = [0]
    window = 1024
    for i in range(depth):
        fast_handles.append(image.push_layer(f"comb{i}"))
        ref_handles.append(reference.push_layer())

    for i in range(depth):
        byte = (255 - i) & 0xFF
        for position in range(i, window, depth):
            image.write(fast_handles[i + 1], position, position + 1, bytes([byte]))
            reference.write(ref_handles[i + 1], position, position + 1, bytes([byte]))
    # Layer 5 zero-fills 100..140; layer 6 releases 110..130 within it, so
    # the released half falls back to layer 5's zero rather than to the base.
    image.zero(fast_handles[6], 100, 140)
    reference.zero(ref_handles[6], 100, 140)
    image.release(fast_handles[7], 110, 130)
    reference.release(ref_handles[7], 110, 130)
    # The layers above the comb cover the same positions again, so repeat the
    # zero/release pair in two extra topmost layers to make the released
    # half observably fall back to the explicit ZERO.
    image.zero(fast_handles[depth], 100, 140)
    reference.zero(ref_handles[depth], 100, 140)
    fast_handles.append(image.push_layer("releaser"))
    ref_handles.append(reference.push_layer())
    image.release(fast_handles[depth + 1], 110, 130)
    reference.release(ref_handles[depth + 1], 110, 130)

    export = image.export()
    whole = image.read(0, window)
    reference_window = reference.read(0, window)
    boundaries = sorted(
        {
            edge
            for layer in image.layers[1:]
            for extent in layer.extents
            for edge in (extent.start, extent.end)
            if 0 < edge < window
        }
    )
    crossing = sum(1 for boundary in boundaries if 0 < boundary < window)
    mismatches = sum(1 for a, b in zip(whole, reference_window) if a != b)
    export_mismatches = sum(1 for a, b in zip(export, reference.export()) if a != b)
    return {
        "depth": depth,
        "window": window,
        "boundaries_crossed": crossing,
        "whole_window_vs_reference_mismatches": mismatches,
        "full_export_vs_reference_mismatches": export_mismatches,
        "window_matches_export_slice": whole == export[0:window],
        "released_half_is_explicit_zero": whole[110:130] == bytes(20),
    }


def _print_cross_layer_report(report: dict) -> None:
    print("=" * 72)
    print("Experiment 1b: single read weaving through every layer boundary")
    print("=" * 72)
    print(f"layer depth            : {report['depth']}")
    print(f"read window            : {report['window']:,} bytes")
    print(f"layer boundaries inside the read: {report['boundaries_crossed']}")
    print(f"window-vs-reference mismatches   : "
          f"{report['whole_window_vs_reference_mismatches']}")
    print(f"full-export-vs-reference mismatches: "
          f"{report['full_export_vs_reference_mismatches']}")
    print(f"window equals export slice        : "
          f"{report['window_matches_export_slice']}")
    print(f"released half fell back to explicit ZERO: "
          f"{report['released_half_is_explicit_zero']}")
    print()


def random_position_experiment(seed: int = 7, read_count: int = 4000) -> dict:
    rng = random.Random(seed + 1)
    build = build_scenario(seed)
    image = build.image

    # --- timed random-position reads ------------------------------------
    requests = [_random_span(rng, 512) for _ in range(read_count)]
    random_bytes = 0
    started = time.perf_counter()
    random_results = []
    for start, end in requests:
        chunk = image.read(start, end)
        random_results.append(chunk)
        random_bytes += len(chunk)
    random_elapsed = time.perf_counter() - started

    # --- timed sequential export ----------------------------------------
    started = time.perf_counter()
    export = image.export()
    export_elapsed = time.perf_counter() - started

    # --- agreement: random reads vs export slices -----------------------
    mismatches = 0
    for (start, end), result in zip(requests, random_results):
        if result != export[start:end]:
            mismatches += 1
    reference_export = build.reference.export()
    reference_mismatches = sum(
        1 for a, b in zip(export, reference_export) if a != b
    )

    # --- boundary sweep: reads straddling many layer boundaries ---------
    boundaries = sorted(
        {
            edge
            for layer in image.layers[1:]
            for extent in layer.extents
            for edge in (extent.start, extent.end)
        }
    )
    boundary_reads = 0
    boundary_mismatches = 0
    widest_span = 0
    started = time.perf_counter()
    for index, boundary in enumerate(boundaries):
        for radius in (1, 2, 8, 64):
            start = max(0, boundary - radius)
            end = min(SIZE, boundary + radius)
            chunk = image.read(start, end)
            boundary_reads += 1
            if chunk != export[start:end]:
                boundary_mismatches += 1
            # count how many layer boundaries fall strictly inside the read,
            # i.e. layers whose resolution is actually exercised by this read
            crossing = sum(
                1 for other in boundaries if start < other < end
            )
            widest_span = max(widest_span, crossing)
    boundary_elapsed = time.perf_counter() - started

    return {
        "layer_depth": image.depth,
        "definition_bytes": image.flatten_layers().defined_length,
        "read_count": read_count,
        "random_bytes": random_bytes,
        "random_elapsed_s": random_elapsed,
        "random_throughput_mib_s": random_bytes / random_elapsed / (1 << 20),
        "export_elapsed_s": export_elapsed,
        "export_throughput_mib_s": SIZE / export_elapsed / (1 << 20),
        "random_read_mismatches": mismatches,
        "export_vs_reference_mismatches": reference_mismatches,
        "boundary_count": len(boundaries),
        "boundary_reads": boundary_reads,
        "boundary_mismatches": boundary_mismatches,
        "boundaries_crossed_by_single_read": widest_span,
        "boundary_elapsed_s": boundary_elapsed,
    }


def consolidation_experiment(seed: int = 7) -> dict:
    build = build_scenario(seed)
    image = build.image
    full_before = image.export()

    started = time.perf_counter()
    consolidated = image.consolidate("consolidated")
    consolidate_elapsed = time.perf_counter() - started

    started = time.perf_counter()
    full_after = consolidated.export()
    export_after_elapsed = time.perf_counter() - started

    reference_export = build.reference.export()
    before_vs_reference = sum(1 for a, b in zip(full_before, reference_export) if a != b)
    after_vs_reference = sum(1 for a, b in zip(full_after, reference_export) if a != b)
    before_vs_after = sum(1 for a, b in zip(full_before, full_after) if a != b)

    merged = consolidated.layers[0].extents
    zero_bytes = sum(e.length for e in merged if e.kind == ZERO)
    data_bytes = sum(e.length for e in merged if e.kind == DATA)
    assert data_bytes + zero_bytes == SIZE
    assert not list(merged.holes(SIZE))

    return {
        "layer_depth_before": image.depth,
        "layer_depth_after": consolidated.depth,
        "consolidate_elapsed_s": consolidate_elapsed,
        "export_after_elapsed_s": export_after_elapsed,
        "before_vs_reference_mismatches": before_vs_reference,
        "after_vs_reference_mismatches": after_vs_reference,
        "before_vs_after_mismatches": before_vs_after,
        "consolidated_data_bytes": data_bytes,
        "consolidated_zero_bytes": zero_bytes,
        "consolidated_extent_count": len(merged),
    }


def _print_report(random_report: dict, consolidation_report: dict) -> None:
    print("=" * 72)
    print("Experiment 1: random-position reads vs sequential export")
    print("=" * 72)
    print(f"image size            : {SIZE:,} bytes")
    print(f"layer depth           : {random_report['layer_depth']}")
    print(f"flattened coverage bytes   : {random_report['definition_bytes']:,}")
    print(f"random reads          : {random_report['read_count']:,} "
          f"({random_report['random_bytes']:,} bytes)")
    print(f"  elapsed             : {random_report['random_elapsed_s']:.4f} s "
          f"({random_report['random_throughput_mib_s']:.2f} MiB/s)")
    print(f"sequential export     : {SIZE:,} bytes in "
          f"{random_report['export_elapsed_s']:.4f} s "
          f"({random_report['export_throughput_mib_s']:.2f} MiB/s)")
    print(f"random-vs-export mismatches      : "
          f"{random_report['random_read_mismatches']}")
    print(f"export-vs-reference mismatches   : "
          f"{random_report['export_vs_reference_mismatches']}")
    print(f"boundary reads         : "
          f"{random_report['boundary_reads']} around "
          f"{random_report['boundary_count']} extent boundaries")
    print(f"boundary-read mismatches         : "
          f"{random_report['boundary_mismatches']}")
    print(f"most layer boundaries inside one read: "
          f"{random_report['boundaries_crossed_by_single_read']}")
    print(f"boundary sweep elapsed           : "
          f"{random_report['boundary_elapsed_s']:.4f} s")
    print()
    print("=" * 72)
    print("Experiment 2: consolidation full-image comparison")
    print("=" * 72)
    print(f"layer depth before/after : {consolidation_report['layer_depth_before']}"
          f" -> {consolidation_report['layer_depth_after']}")
    print(f"consolidate elapsed      : "
          f"{consolidation_report['consolidate_elapsed_s']:.4f} s")
    print(f"export-after elapsed     : "
          f"{consolidation_report['export_after_elapsed_s']:.4f} s")
    print(f"before-vs-after mismatches        : "
          f"{consolidation_report['before_vs_after_mismatches']}")
    print(f"before-vs-reference mismatches    : "
          f"{consolidation_report['before_vs_reference_mismatches']}")
    print(f"after-vs-reference mismatches     : "
          f"{consolidation_report['after_vs_reference_mismatches']}")
    print(f"consolidated DATA/ZERO bytes      : "
          f"{consolidation_report['consolidated_data_bytes']:,} / "
          f"{consolidation_report['consolidated_zero_bytes']:,}")
    print(f"consolidated extents              : "
          f"{consolidation_report['consolidated_extent_count']:,}")


def assert_experiment_invariants(
    random_report: dict, cross_report: dict, consolidation_report: dict
) -> None:
    assert random_report["random_read_mismatches"] == 0
    assert random_report["export_vs_reference_mismatches"] == 0
    assert random_report["boundary_mismatches"] == 0
    assert random_report["boundaries_crossed_by_single_read"] >= 2
    assert cross_report["whole_window_vs_reference_mismatches"] == 0
    assert cross_report["full_export_vs_reference_mismatches"] == 0
    assert cross_report["window_matches_export_slice"]
    assert cross_report["released_half_is_explicit_zero"]
    assert cross_report["boundaries_crossed"] >= cross_report["depth"]
    assert consolidation_report["before_vs_after_mismatches"] == 0
    assert consolidation_report["before_vs_reference_mismatches"] == 0
    assert consolidation_report["after_vs_reference_mismatches"] == 0


def main() -> None:
    random_report = random_position_experiment()
    cross_report = cross_layer_experiment()
    consolidation_report = consolidation_experiment()
    _print_report(random_report, consolidation_report)
    _print_cross_layer_report(cross_report)
    assert_experiment_invariants(random_report, cross_report, consolidation_report)
    print("All experiment invariants hold.")


if __name__ == "__main__":
    main()
