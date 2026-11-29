"""Evaluation geometry for CVL PCB DSLR IC annotations (synthetic inputs in this lot).

Line format of ``recM-annot.txt``: ``cx cy w h angle [marking text ...]``, with
the rectangle centre and size in full-image pixels and the rotation in
DEGREES. The unit must be named by the caller (``angle_unit="degrees"``); the
conversion to radians happens in one place, :func:`axis_aligned_box`.

Only the axis-aligned box (AABB) of the rotated rectangle is used. For a
rectangle rotated about its centre, the AABB half extents are
``(|w cos t| + |h sin t|) / 2`` and ``(|w sin t| + |h cos t|) / 2``, which do not
depend on the sign convention of the angle. Polygon clipping would depend on
that sign, which cannot be checked here without opening real annotations.

For each tile the AABB is intersected with the tile window. Two visible
fractions are reported, and no truncation threshold is applied:

* ``visible_fraction``: clipped area / area of the AABB clamped to the image
  (primary; truncation caused by tiling only);
* ``visible_fraction_unclamped``: clipped area / area of the unclamped AABB
  (also counts the part of the box outside the image).

This module reads no files. It is not imported by the split or tile modules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

ANGLE_UNIT = "degrees"


class AnnotationFormatError(ValueError):
    def __init__(self, line: int, reason: str, text: str):
        super().__init__(f"line {line}: {reason}: {text!r}")
        self.line, self.reason, self.text = line, reason, text


@dataclass(frozen=True)
class RotatedBox:
    cx: float
    cy: float
    width: float
    height: float
    angle_deg: float
    line: int
    marking: str = ""


Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def parse_annotation_text(text: str, *, angle_unit: str) -> tuple[RotatedBox, ...]:
    """Parse annotation text; malformed lines raise with their line number.

    Blank lines are skipped. Every other line needs five numeric fields;
    coordinates and angle must be finite and width and height positive. Extra
    fields are kept as the marking text.
    """
    if angle_unit != ANGLE_UNIT:
        raise ValueError(f"angle_unit must be {ANGLE_UNIT!r}, got {angle_unit!r}")
    boxes = []
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 5:
            raise AnnotationFormatError(number, "fewer than five fields", line)
        try:
            values = [float(p) for p in parts[:5]]
        except ValueError:
            raise AnnotationFormatError(number, "non-numeric field", line) from None
        if not all(math.isfinite(v) for v in values):
            raise AnnotationFormatError(number, "non-finite value", line)
        cx, cy, w, h, angle = values
        if w <= 0 or h <= 0:
            raise AnnotationFormatError(number, "non-positive size", line)
        boxes.append(RotatedBox(cx, cy, w, h, angle, number, " ".join(parts[5:])))
    return tuple(boxes)


def axis_aligned_box(box: RotatedBox) -> Box:
    """Unclamped AABB of the rotated rectangle, in image pixels."""
    theta = math.radians(box.angle_deg)
    cos, sin = abs(math.cos(theta)), abs(math.sin(theta))
    half_x = (box.width * cos + box.height * sin) / 2
    half_y = (box.width * sin + box.height * cos) / 2
    return box.cx - half_x, box.cy - half_y, box.cx + half_x, box.cy + half_y


def area(box: Box | None) -> float:
    if box is None:
        return 0.0
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersect(box: Box, window: Box) -> Box | None:
    """Intersection with positive area, or None (touching edges give None)."""
    x1, y1 = max(box[0], window[0]), max(box[1], window[1])
    x2, y2 = min(box[2], window[2]), min(box[3], window[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


@dataclass(frozen=True)
class TileBox:
    tile: str
    box_line: int
    box_tile: Box  # clipped AABB in tile coordinates
    visible_fraction: float
    visible_fraction_unclamped: float


@dataclass(frozen=True)
class BoxSummary:
    line: int
    aabb: Box
    aabb_in_image: Box | None
    tiles: int
    max_visible_fraction: float
    covered_fraction: float  # area inside kept tiles / clamped area


def assign_to_tiles(boxes: Sequence[RotatedBox], image_size: tuple[int, int],
                    tiles: Iterable[tuple[str, int, int]], tile_size: int = 512,
                    ) -> tuple[list[TileBox], list[BoxSummary]]:
    """Clip every box to every tile window; no truncation rule is applied.

    ``tiles`` are ``(tile_id, x0, y0)`` of kept tiles. Boxes entirely outside
    the image get ``aabb_in_image=None`` and no tile records.
    """
    width, height = image_size
    image = (0.0, 0.0, float(width), float(height))
    tiles = list(tiles)
    records: list[TileBox] = []
    summaries: list[BoxSummary] = []
    for box in boxes:
        full = axis_aligned_box(box)
        clamped = intersect(full, image)
        hits = []
        if clamped is not None:
            for tile_id, x0, y0 in tiles:
                window = (float(x0), float(y0), float(x0 + tile_size), float(y0 + tile_size))
                clipped = intersect(clamped, window)
                if clipped is None:
                    continue
                shown = area(clipped)
                hits.append(shown)
                records.append(TileBox(
                    tile_id, box.line,
                    (clipped[0] - x0, clipped[1] - y0, clipped[2] - x0, clipped[3] - y0),
                    shown / area(clamped), shown / area(full)))
        summaries.append(BoxSummary(
            box.line, full, clamped, len(hits),
            max(hits, default=0.0) / area(clamped) if clamped else 0.0,
            sum(hits) / area(clamped) if clamped else 0.0))
    return records, summaries
