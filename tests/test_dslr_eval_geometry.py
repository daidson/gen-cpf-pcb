"""Angular annotation parser and tile clipping, on synthetic inputs only."""

from __future__ import annotations

import math

import pytest

from gen_cpf_pcb import dslr_eval_geometry as geo
from gen_cpf_pcb.dslr_eval_geometry import AnnotationFormatError, RotatedBox

TILES = [("t00", 0, 0), ("t10", 512, 0), ("t01", 0, 512), ("t11", 512, 512)]
IMAGE = (1100, 1100)  # whole tiles end at 1024; [1024, 1100) is residual


def box(cx, cy, w, h, angle=0.0, line=1):
    return RotatedBox(cx, cy, w, h, angle, line)


def approx_box(a, b):
    return all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip(a, b))


# ---------------------------------------------------------------- parser


def test_parser_reads_fields_marking_and_skips_blank_lines():
    text = "100.5 200.25 80 40 30 IC 74HC 00\n\n   \n600 300 50 50 -45\n"
    boxes = geo.parse_annotation_text(text, angle_unit="degrees")
    assert boxes == (RotatedBox(100.5, 200.25, 80, 40, 30, 1, "IC 74HC 00"),
                     RotatedBox(600, 300, 50, 50, -45, 4, ""))


def test_parser_requires_explicit_degrees():
    with pytest.raises(TypeError):
        geo.parse_annotation_text("1 2 3 4 5")
    for unit in ("radians", "deg", "DEGREES", None):
        with pytest.raises(ValueError):
            geo.parse_annotation_text("1 2 3 4 5", angle_unit=unit)


@pytest.mark.parametrize("line,reason", [
    ("1 2 3 4", "fewer than five fields"),
    ("1 2 x 4 5", "non-numeric field"),
    ("1 2 3 4 nan", "non-finite value"),
    ("1 inf 3 4 5", "non-finite value"),
    ("1 2 0 4 5", "non-positive size"),
    ("1 2 3 -4 5", "non-positive size"),
])
def test_parser_rejects_malformed_lines_with_line_number(line, reason):
    with pytest.raises(AnnotationFormatError) as info:
        geo.parse_annotation_text("10 10 5 5 0\n" + line + "\n", angle_unit="degrees")
    assert info.value.line == 2 and info.value.reason == reason


def test_empty_text_has_no_boxes():
    assert geo.parse_annotation_text("", angle_unit="degrees") == ()


# ---------------------------------------------------------------- degrees to AABB


def test_angle_is_converted_from_degrees():
    assert approx_box(geo.axis_aligned_box(box(100, 100, 80, 20, 0)), (60, 90, 140, 110))
    # 90 degrees swaps width and height; read as radians, 90 would not
    assert approx_box(geo.axis_aligned_box(box(100, 100, 80, 20, 90)), (90, 60, 110, 140))
    radians_reading = (abs(80 * math.cos(90)) + abs(20 * math.sin(90))) / 2
    assert not math.isclose(radians_reading, 10)
    half = (80 + 20) / math.sqrt(2) / 2
    assert approx_box(geo.axis_aligned_box(box(100, 100, 80, 20, 45)),
                      (100 - half, 100 - half, 100 + half, 100 + half))


def test_small_angles_are_not_reinterpreted_as_radians():
    # pi/2 written in the file means 1.57 degrees, not a quarter turn
    x1, y1, x2, y2 = geo.axis_aligned_box(box(0, 0, 80, 20, math.pi / 2))
    assert x2 - x1 > 79 and y2 - y1 < 23


@pytest.mark.parametrize("a,b", [(30, -30), (0, 180), (0, 360), (90, -90), (10, 190)])
def test_aabb_does_not_depend_on_angle_sign_or_half_turns(a, b):
    assert approx_box(geo.axis_aligned_box(box(50, 70, 30, 12, a)),
                      geo.axis_aligned_box(box(50, 70, 30, 12, b)))


# ---------------------------------------------------------------- clipping


def records_by_tile(records):
    return {r.tile: r for r in records}


def test_box_inside_one_tile():
    records, summary = geo.assign_to_tiles([box(100, 100, 40, 20)], IMAGE, TILES)
    assert list(records_by_tile(records)) == ["t00"]
    assert records[0].visible_fraction == 1.0 and records[0].box_tile == (80, 90, 120, 110)
    assert summary[0].tiles == 1 and summary[0].covered_fraction == 1.0


def test_box_across_a_vertical_tile_border():
    records, summary = geo.assign_to_tiles([box(502, 100, 40, 20)], IMAGE, TILES)
    by_tile = records_by_tile(records)
    assert set(by_tile) == {"t00", "t10"}
    assert math.isclose(by_tile["t00"].visible_fraction, 30 / 40)
    assert math.isclose(by_tile["t10"].visible_fraction, 10 / 40)
    assert approx_box(by_tile["t00"].box_tile, (482, 90, 512, 110))
    assert approx_box(by_tile["t10"].box_tile, (0, 90, 10, 110))
    assert math.isclose(summary[0].max_visible_fraction, 0.75)
    assert math.isclose(summary[0].covered_fraction, 1.0)


def test_box_across_four_tiles_sums_to_one():
    records, summary = geo.assign_to_tiles([box(512, 512, 100, 60, 0)], IMAGE, TILES)
    assert len(records) == 4
    assert math.isclose(sum(r.visible_fraction for r in records), 1.0)
    assert all(math.isclose(r.visible_fraction, 0.25) for r in records)
    assert summary[0].tiles == 4


def test_rotated_box_on_a_border_uses_its_aabb():
    # 80 x 20 rotated by 90 degrees: AABB 20 wide, 80 high, centred on y = 512
    records, _ = geo.assign_to_tiles([box(100, 512, 80, 20, 90)], IMAGE, TILES)
    by_tile = records_by_tile(records)
    assert set(by_tile) == {"t00", "t01"}
    assert approx_box(by_tile["t00"].box_tile, (90, 472, 110, 512))
    assert approx_box(by_tile["t01"].box_tile, (90, 0, 110, 40))


def test_touching_a_tile_edge_is_not_an_intersection():
    records, _ = geo.assign_to_tiles([box(492, 100, 40, 20)], IMAGE, TILES)
    assert list(records_by_tile(records)) == ["t00"]  # x2 == 512 exactly


def test_box_in_residual_strip_reaches_no_kept_tile():
    records, summary = geo.assign_to_tiles([box(1060, 100, 40, 20)], IMAGE, TILES)
    assert records == [] and summary[0].tiles == 0
    assert summary[0].covered_fraction == 0.0 and summary[0].aabb_in_image is not None


def test_tile_subset_leaves_part_of_the_box_uncovered():
    records, summary = geo.assign_to_tiles([box(502, 100, 40, 20)], IMAGE, TILES[:1])
    assert [r.tile for r in records] == ["t00"]
    assert math.isclose(summary[0].covered_fraction, 0.75)


def test_box_crossing_the_image_border_has_two_fractions():
    records, summary = geo.assign_to_tiles([box(10, 100, 40, 20)], IMAGE, TILES)
    record, = records
    assert approx_box(record.box_tile, (0, 90, 30, 110))
    assert record.visible_fraction == 1.0           # of the part inside the image
    assert math.isclose(record.visible_fraction_unclamped, 30 / 40)
    assert approx_box(summary[0].aabb_in_image, (0, 90, 30, 110))


def test_box_outside_the_image():
    records, summary = geo.assign_to_tiles([box(-100, -100, 20, 20)], IMAGE, TILES)
    assert records == [] and summary[0].aabb_in_image is None and summary[0].tiles == 0


def test_small_slivers_are_kept_without_a_threshold():
    records, _ = geo.assign_to_tiles([box(561, 100, 100, 20)], IMAGE, TILES)
    fractions = sorted(r.visible_fraction for r in records)
    assert len(fractions) == 2 and math.isclose(fractions[0], 0.01)
    assert not hasattr(geo, "TRUNCATION_THRESHOLD")
