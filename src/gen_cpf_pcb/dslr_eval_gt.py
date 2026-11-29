"""Evaluation ground truth for the DSLR TEST tiles: IC boxes, truncated regions, coverage.

Inputs: the frozen TEST tile root, whose ``manifest.json`` is pinned by sha256
and whose ``captures.jsonl`` and ``tiles.jsonl`` tables are checked against
it (no tile image is read); the split; and the archives. Only annotation
members ``pcbN/recM-annot.txt`` of TEST recordings are opened, through
:class:`AnnotationReader`, which refuses image, mask and TRAIN members. The
TEST inference collector (``dslr_test_collect``) does not import this module
and takes no ground truth.

Annotation source of each TEST recording:

* ``missing``: no annotation member for the recording in any archive;
* ``duplicate_source``: the member name is present in more than one archive;
* ``unreadable``: the member cannot be read (ZIP, CRC or compression error);
* ``malformed``: bytes were read but some non-blank line does not parse
  (every bad line is listed);
* ``empty``: the member exists and has no non-blank line;
* ``valid``: at least one line, and every non-blank line parses.

Decisions (``--decisions``, schema ``gen-cpf-pcb/dslr-eval-decisions/1``)
are required for every recording that has tiles and is not ``valid``. Only an
``empty`` recording may become ``negative_confirmed``; every other non-valid
state needs ``exclude``, so a missing or unreadable annotation is never turned
into a negative. A ``valid`` recording may be excluded with a reason.
Recordings without tiles take no decision.

Geometry (``dslr_eval_geometry``): angles in degrees, axis-aligned box (AABB)
of the rotated rectangle, clipped to each kept tile. ``v`` is the clipped area
over the area of the AABB clamped to the image. A fragment with
``v >= visible_min`` is a regular GT box (COCO ``[x, y, w, h]`` in tile pixels,
``area = w * h``, ``iscrowd = 0``). A fragment with ``0 < v < visible_min`` is
a truncated region; it is not a COCO annotation and is used only by the
evaluator's pre-filter.

Duplicate rule: rows of one recording whose unclamped AABBs are equal after
rounding every coordinate to 1e-6 px are one instance, and the row with the
lowest line number is kept. This covers identical rows and equivalent
parameterizations of one rectangle (angle and angle + 180, or w, h, angle and
h, w, angle + 90), which COCOeval would otherwise see as two identical GT
boxes, one of them an unavoidable FN. Pairs of kept instances with AABB
IoU >= 0.9 are reported, never merged.

IDs: image id = 1 + position of the tile in the TEST ``tiles.jsonl`` (all
tiles). Annotation and region ids are 1-based ranks of the regular and the
truncated fragments of all valid recordings, in (image id, line) order. All
three are assigned before decisions are applied, so an exclusion leaves gaps
instead of renumbering.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import zipfile
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

from .dslr_eval_geometry import (
    ANGLE_UNIT,
    AnnotationFormatError,
    RotatedBox,
    assign_to_tiles,
    axis_aligned_box,
    intersect,
    parse_annotation_text,
)
from .dslr_eval_geometry import area as box_area
from .dslr_source import (
    MEMBER_RE,
    DslrSourceError,
    absolute,
    board_number,
    canonical_json,
    canonical_number,
    check_output_isolated,
    inventory_digest,
    jsonl_text,
    list_archives,
    resolved_target,
    scan_archives,
    sha256_bytes,
    sha256_file,
    write_new_file,
)
from .dslr_split import load_split
from .dslr_tiles import TILE, TILES_SCHEMA, tile_name

GT_SCHEMA = "gen-cpf-pcb/dslr-eval-gt/1"
INVENTORY_SCHEMA = "gen-cpf-pcb/dslr-eval-gt-inventory/1"
DECISIONS_SCHEMA = "gen-cpf-pcb/dslr-eval-decisions/1"
GT_ENTRIES = ("coco_gt.json", "instances.jsonl", "manifest.json", "recordings.jsonl",
              "regions.jsonl", "tiles.jsonl")
TABLES = ("coco_gt.json", "instances.jsonl", "recordings.jsonl", "regions.jsonl", "tiles.jsonl")
CATEGORY_ID = 1
CATEGORY_NAME = "ic"
DETECTOR_CLASS = 2  # index of "ic" in the training names
STATES = ("valid", "empty", "missing", "duplicate_source", "unreadable", "malformed")
ACTIONS = {"negative_confirmed": ("empty",), "exclude": STATES}
AABB_DECIMALS = 6
NEAR_DUPLICATE_IOU = 0.9
BOM = b"\xef\xbb\xbf"
READ_ERRORS = (zipfile.BadZipFile, NotImplementedError, RuntimeError, OSError, EOFError,
               zlib.error)
SOURCE_FILES = ("dslr_eval_gt.py", "dslr_eval_geometry.py", "dslr_source.py", "dslr_split.py",
                "dslr_tiles.py")
HEX64 = re.compile(r"[0-9a-f]{64}")
COVERAGE_KEYS = ("instances", "instances_without_intersection", "instances_with_intersection",
                 "instances_with_regular_fragment", "fragments", "regular_fragments",
                 "truncated_regions")


class EvalGtError(DslrSourceError):
    """Refused input or failed GT verification."""


def check_threshold(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            not math.isfinite(value) or not 0 < value <= 1:
        raise EvalGtError(f"{name} must be a number in (0, 1]",
                          [{"kind": "invalid_threshold", "field": name, "value": repr(value)}])
    return float(value)


def check_angle_unit(angle_unit: str) -> None:
    if angle_unit != ANGLE_UNIT:
        raise EvalGtError("DSLR annotation angles are in degrees",
                          [{"kind": "angle_unit", "value": repr(angle_unit),
                            "expected": ANGLE_UNIT}])


def rules_record(visible_min: float) -> dict:
    return {
        "angle_unit": ANGLE_UNIT,
        "line_format": "cx cy w h angle [marking ...]; centre and size in full-image pixels",
        "parser": "strict: every non-blank line needs five finite numeric fields and w, h > 0",
        "text": "UTF-8; a leading BOM is removed; invalid UTF-8 is decoded with replacement "
                "characters and flagged",
        "box": "axis-aligned box of the rotated rectangle (sign-independent), clipped to each "
               "kept tile",
        "visible_fraction": "clipped area / area of the AABB clamped to the image",
        "visible_min": repr(visible_min),
        "visible_min_value": visible_min,
        "regular": "visible_fraction >= visible_min: COCO bbox [x, y, w, h] in tile pixels, "
                   "area = w * h, iscrowd = 0",
        "truncated_region": "0 < visible_fraction < visible_min: box [x1, y1, x2, y2] in tile "
                            "pixels, not a COCO annotation",
        "duplicate_rows": f"rows of one recording whose unclamped AABBs are equal after "
                          f"rounding each coordinate to {AABB_DECIMALS} decimals are one "
                          f"instance; the lowest line is kept",
        "near_duplicates": f"pairs of kept instances with unclamped AABB IoU >= "
                           f"{NEAR_DUPLICATE_IOU} are reported, not merged",
        "image_id": "1 + position of the tile in the TEST tiles.jsonl (all tiles, before "
                    "decisions)",
        "annotation_id": "1-based rank of the regular fragments of all valid recordings in "
                         "(image_id, line) order, before decisions",
        "region_id": "1-based rank of the truncated fragments of all valid recordings in "
                     "(image_id, line) order, before decisions",
        "eligibility": "tiles of valid recordings that are not excluded and of empty "
                       "recordings with a negative_confirmed decision",
        "decisions": "required for every non-valid recording with tiles; negative_confirmed "
                     "only for empty; missing, duplicate_source, unreadable and malformed need "
                     "exclude; valid recordings may be excluded with a reason",
        "category": {"id": CATEGORY_ID, "name": CATEGORY_NAME,
                     "detector_class": DETECTOR_CLASS},
    }


# ---------------------------------------------------------------- TEST tables


@dataclass(frozen=True)
class EvalTables:
    manifest: dict
    captures: list
    tiles: list
    split: dict
    provenance: dict


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("ascii").splitlines()]


def tile_row_problems(captures: list[dict], tiles: list[dict]) -> list[dict]:
    problems = []
    by_capture = {c["capture"]: c for c in captures}
    counts: dict[str, int] = {}
    names = [t.get("tile") for t in tiles]
    if len(set(names)) != len(names):
        problems.append({"kind": "duplicate_tile"})
    for t in tiles:
        capture = by_capture.get(f"{t.get('board')}_{t.get('recording')}")
        if capture is None:
            problems.append({"kind": "tile_without_capture", "tile": t.get("tile")})
            continue
        counts[capture["capture"]] = counts.get(capture["capture"], 0) + 1
        x, y = t.get("x"), t.get("y")
        ok = isinstance(x, int) and isinstance(y, int) and x % TILE == 0 and y % TILE == 0 and \
            0 <= x and 0 <= y and x + TILE <= capture["width"] and y + TILE <= capture["height"]
        if not ok or (t.get("width"), t.get("height")) != (TILE, TILE) or \
                t.get("tile") != tile_name(t["board"], t["recording"], x, y) or \
                t.get("file") != f"images/{t.get('tile')}.png":
            problems.append({"kind": "tile_geometry", "tile": t.get("tile")})
    for c in captures:
        if counts.get(c["capture"], 0) != c.get("tiles_kept"):
            problems.append({"kind": "capture_tile_count", "capture": c["capture"]})
    return problems


def load_test_tables(tiles_root: Path, split_path: Path, expected_manifest_sha256: str
                     ) -> EvalTables:
    """Tables of the frozen TEST tile root, without reading any tile image."""
    root = absolute(tiles_root)
    path = root / "manifest.json"
    try:
        sha = sha256_file(path)
    except OSError as exc:
        raise EvalGtError("tiles manifest unreadable",
                          [{"kind": "invalid_tiles_root", "error": str(exc)}]) from None
    if sha != expected_manifest_sha256:
        raise EvalGtError("tiles manifest is not the frozen one",
                          [{"kind": "tiles_manifest_not_frozen", "found": sha,
                            "expected": expected_manifest_sha256}])
    try:
        manifest = json.loads(path.read_text("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        manifest = None
    if not isinstance(manifest, dict) or manifest.get("schema") != TILES_SCHEMA:
        raise EvalGtError("not a tile root", [{"kind": "invalid_tiles_root"}])
    if manifest.get("partition") != "test":
        raise EvalGtError("only the TEST tile root has evaluation labels",
                          [{"kind": "not_test_partition",
                            "partition": repr(manifest.get("partition"))}])
    problems = []
    for table in ("captures.jsonl", "tiles.jsonl"):
        if sha256_file(root / table) != manifest["tables"][table]["sha256"]:
            problems.append({"kind": "table_hash", "table": table})
    if problems:
        raise EvalGtError("tile tables differ from the manifest", problems)
    captures = _read_jsonl(root / "captures.jsonl")
    tiles = _read_jsonl(root / "tiles.jsonl")
    if len(captures) != manifest["tables"]["captures.jsonl"]["rows"] or \
            len(tiles) != manifest["tables"]["tiles.jsonl"]["rows"]:
        problems.append({"kind": "table_rows"})
    split, split_sha = load_split(split_path)
    if split_sha != manifest["split"]["sha256"]:
        problems.append({"kind": "split_differs"})
    expected = {f"{row['board']}_{r}" for row in split["boards"] if row["partition"] == "test"
                for r in row["recordings"]}
    if {c["capture"] for c in captures} != expected or len(captures) != len(expected):
        problems.append({"kind": "partition_captures_differ"})
    problems += tile_row_problems(captures, tiles)
    if problems:
        raise EvalGtError("TEST tile tables failed verification", problems)
    provenance = {
        "partition": "test",
        "manifest_sha256": sha,
        "tiles_table_sha256": manifest["tables"]["tiles.jsonl"]["sha256"],
        "captures_table_sha256": manifest["tables"]["captures.jsonl"]["sha256"],
        "split_sha256": split_sha,
        "assignment_digest": manifest["split"]["assignment_digest"],
        "image_set_sha256": manifest["image_set_sha256"],
        "pixel_set_sha256": manifest["pixel_set_sha256"],
        "tiles": len(tiles),
        "captures": len(captures),
    }
    return EvalTables(manifest, captures, tiles, split, provenance)


# ---------------------------------------------------------------- annotation sources


@dataclass(frozen=True)
class AnnotationRef:
    archive: Path
    name: str
    size: int

    def record(self) -> dict:
        return {"archive": self.archive.name, "member": self.name, "bytes": self.size}


def annotation_key(name: str) -> tuple[str, str] | None:
    match = MEMBER_RE.match(name)
    if not match or match["suffix"] != "-annot.txt":
        return None
    board, rec = canonical_number(match["board"]), canonical_number(match["rec"])
    if board is None or rec is None:
        return None
    return f"pcb{board}", f"rec{rec}"


def annotation_sources(archive_dir: Path, wanted: set[tuple[str, str]]
                       ) -> dict[tuple[str, str], list[AnnotationRef]]:
    """Annotation members of the wanted recordings, from central directories only."""
    refs: dict[tuple[str, str], list[AnnotationRef]] = {}
    for archive in list_archives(archive_dir):
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                key = annotation_key(info.filename)
                if key in wanted and not info.is_dir():
                    refs.setdefault(key, []).append(
                        AnnotationRef(archive, info.filename, info.file_size))
    return refs


class AnnotationReader:
    """Open annotation members of the allowed recordings; refuse every other member."""

    def __init__(self, allowed: Iterable[tuple[str, str]]) -> None:
        self.allowed = frozenset(allowed)
        self._open: dict[Path, zipfile.ZipFile] = {}

    def __enter__(self) -> "AnnotationReader":
        return self

    def __exit__(self, *exc) -> None:
        for bundle in self._open.values():
            bundle.close()
        self._open.clear()

    def read(self, ref: AnnotationRef) -> bytes:
        key = annotation_key(ref.name)
        if key is None or key not in self.allowed:
            raise EvalGtError("refused to open this member",
                              [{"kind": "refused_member", "member": ref.name}])
        if ref.archive not in self._open:
            self._open[ref.archive] = zipfile.ZipFile(ref.archive)
        data = self._open[ref.archive].read(ref.name)
        if len(data) != ref.size:
            raise OSError(f"member size {len(data)} differs from the central directory "
                          f"{ref.size}")
        return data


# ---------------------------------------------------------------- parsing


def decode_annotation(data: bytes) -> tuple[str, list[str]]:
    flags = []
    if data.startswith(BOM):
        data = data[len(BOM):]
        flags.append("bom_removed")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("utf-8", errors="replace")
        flags.append("invalid_utf8_replaced")
    return text, flags


def parse_lines(text: str, angle_unit: str) -> tuple[list[RotatedBox], list[dict], int]:
    """Every non-blank line parsed alone, so all malformed lines are listed."""
    boxes, bad, rows = [], [], 0
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.split():
            continue
        rows += 1
        try:
            (box,) = parse_annotation_text(line, angle_unit=angle_unit)
        except AnnotationFormatError as exc:
            bad.append({"line": number, "reason": exc.reason})
            continue
        boxes.append(replace(box, line=number))
    return boxes, bad, rows


def aabb_key(box: RotatedBox) -> tuple[float, ...]:
    return tuple(round(v, AABB_DECIMALS) for v in axis_aligned_box(box))


def deduplicate(boxes: Sequence[RotatedBox]) -> tuple[list[RotatedBox], list[dict]]:
    first: dict[tuple, RotatedBox] = {}
    kept, dropped = [], []
    for box in boxes:
        key = aabb_key(box)
        if key in first:
            orig = first[key]
            same = (box.cx, box.cy, box.width, box.height, box.angle_deg) == \
                (orig.cx, orig.cy, orig.width, orig.height, orig.angle_deg)
            dropped.append({"line": box.line, "duplicate_of": orig.line,
                            "kind": "identical_fields" if same else "same_aabb"})
        else:
            first[key] = box
            kept.append(box)
    return kept, dropped


def box_iou(a, b) -> float:
    inter = intersect(a, b)
    if inter is None:
        return 0.0
    shared = box_area(inter)
    return shared / (box_area(a) + box_area(b) - shared)


def near_duplicates(boxes: Sequence[RotatedBox]) -> list[dict]:
    aabbs = [axis_aligned_box(b) for b in boxes]
    pairs = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            iou = box_iou(aabbs[i], aabbs[j])
            if iou >= NEAR_DUPLICATE_IOU:
                pairs.append({"lines": [boxes[i].line, boxes[j].line], "iou": iou})
    return pairs


# ---------------------------------------------------------------- decisions


def load_decisions(path: Path) -> tuple[dict[str, dict], str, list]:
    data = Path(path).read_bytes()
    try:
        doc = json.loads(data)
    except json.JSONDecodeError as exc:
        raise EvalGtError("decisions file is not JSON",
                          [{"kind": "invalid_decisions", "error": str(exc)}]) from None
    if not isinstance(doc, dict) or doc.get("schema") != DECISIONS_SCHEMA or \
            not isinstance(doc.get("decisions"), list):
        raise EvalGtError("unexpected decisions schema", [{"kind": "invalid_decisions"}])
    entries, problems = {}, []
    for item in doc["decisions"]:
        ok = isinstance(item, dict) and isinstance(item.get("capture"), str) and \
            item.get("state") in STATES and item.get("action") in ACTIONS and \
            isinstance(item.get("reason"), str) and item["reason"].strip() != "" and \
            set(item) <= {"capture", "state", "action", "reason", "evidence"}
        if not ok:
            problems.append({"kind": "invalid_decision", "entry": repr(item)[:200]})
        elif item["capture"] in entries:
            problems.append({"kind": "duplicate_decision", "capture": item["capture"]})
        else:
            entries[item["capture"]] = item
    if problems:
        raise EvalGtError("invalid decisions", problems)
    return entries, sha256_bytes(data), doc["decisions"]


def apply_decision(row: dict, decision: dict | None) -> tuple[str, list[dict], bool]:
    """Final status of one recording, decision problems, and whether one is missing."""
    capture, state = row["capture"], row["state"]
    if row["tiles"] == 0:
        if decision is not None:
            return "no_tiles", [{"kind": "decision_without_tiles", "capture": capture}], False
        return "no_tiles", [], False
    if decision is None:
        if state == "valid":
            return "included", [], False
        return "undecided", [], True
    if decision["state"] != state:
        return "undecided", [{"kind": "decision_state_differs", "capture": capture,
                              "decided": decision["state"], "found": state}], False
    if state not in ACTIONS[decision["action"]]:
        return "undecided", [{"kind": "action_not_allowed", "capture": capture,
                              "state": state, "action": decision["action"]}], False
    if decision["action"] == "exclude":
        return "excluded", [], False
    return "negative_confirmed", [], False


# ---------------------------------------------------------------- computation


def _read_recording(reader: AnnotationReader, capture: dict, refs: list[AnnotationRef],
                    angle_unit: str) -> tuple[dict, list[RotatedBox]]:
    row = {"source": None, "flags": [], "error": None, "malformed_lines": [], "rows": None,
           "duplicate_rows": [], "near_duplicates": []}
    if not refs:
        return dict(row, state="missing"), []
    if len(refs) > 1:
        return dict(row, state="duplicate_source",
                    source=[r.record() for r in sorted(refs, key=lambda r: r.archive.name)]), []
    ref = refs[0]
    source = dict(ref.record(), same_archive_as_image=ref.archive.name == capture["archive"])
    if not source["same_archive_as_image"]:
        row["flags"].append("annotation_in_other_archive")
    try:
        data = reader.read(ref)
    except READ_ERRORS as exc:
        return dict(row, state="unreadable", source=source,
                    error=f"{type(exc).__name__}: {exc}"), []
    source["sha256"] = sha256_bytes(data)
    text, flags = decode_annotation(data)
    row["flags"] += flags
    boxes, bad, rows = parse_lines(text, angle_unit)
    row.update(source=source, rows=rows)
    if bad:
        return dict(row, state="malformed", malformed_lines=bad), []
    if rows == 0:
        return dict(row, state="empty"), []
    kept, dropped = deduplicate(boxes)
    row.update(duplicate_rows=dropped, near_duplicates=near_duplicates(kept))
    return dict(row, state="valid"), kept


def _empty_coverage() -> dict:
    return {k: 0 for k in COVERAGE_KEYS}


def compute_gt(archive_dir: Path, split_path: Path, tiles_root: Path,
               expected_manifest_sha256: str, visible_min: float, angle_unit: str,
               decisions_path: Path | None = None) -> dict:
    """All GT tables, the manifest body and the list of decisions still required."""
    check_angle_unit(angle_unit)
    visible_min = check_threshold("visible_min", visible_min)
    tables = load_test_tables(tiles_root, split_path, expected_manifest_sha256)
    inventory = scan_archives(archive_dir)
    if inventory_digest(inventory.boards()) != tables.split["inventory"]["digest"]:
        raise EvalGtError("archives differ from the split inventory",
                          [{"kind": "inventory_differs_from_split"}])
    decisions, decisions_sha, decisions_list = ({}, None, [])
    if decisions_path is not None:
        decisions, decisions_sha, decisions_list = load_decisions(decisions_path)
    captures = tables.captures
    known = {c["capture"] for c in captures}
    problems = [{"kind": "decision_unknown_capture", "capture": k}
                for k in sorted(set(decisions) - known)]
    wanted = {(c["board"], c["recording"]) for c in captures}
    sources = annotation_sources(archive_dir, wanted)
    image_id = {t["tile"]: i + 1 for i, t in enumerate(tables.tiles)}
    tiles_by_capture: dict[str, list[dict]] = {}
    for t in tables.tiles:
        tiles_by_capture.setdefault(f"{t['board']}_{t['recording']}", []).append(t)

    recordings, fragments, instance_rows, required = [], [], [], []
    with AnnotationReader(wanted) as reader:
        for capture in captures:
            key = (capture["board"], capture["recording"])
            own_tiles = tiles_by_capture.get(capture["capture"], [])
            info, boxes = _read_recording(reader, capture, sources.get(key, []), angle_unit)
            row = {"capture": capture["capture"], "board": capture["board"],
                   "recording": capture["recording"], "width": capture["width"],
                   "height": capture["height"], "tiles": len(own_tiles), **info}
            coverage = None
            if row["state"] in ("valid", "empty"):
                coverage = _empty_coverage()
                coverage["instances"] = len(boxes)
                frame = {"instances_outside_image": 0, "instances_partly_outside_image": 0,
                         "max_cx": None, "max_cy": None}
                records, summaries = assign_to_tiles(
                    boxes, (capture["width"], capture["height"]),
                    [(t["tile"], t["x"], t["y"]) for t in own_tiles])
                per_line: dict[int, dict] = {b.line: {"fragments": 0, "regular": 0,
                                                      "truncated": 0} for b in boxes}
                for rec in records:
                    regular = rec.visible_fraction >= visible_min
                    stats = per_line[rec.box_line]
                    stats["fragments"] += 1
                    stats["regular" if regular else "truncated"] += 1
                    fragments.append({"image_id": image_id[rec.tile], "tile": rec.tile,
                                      "line": rec.box_line, "capture": capture["capture"],
                                      "box": list(rec.box_tile), "regular": regular,
                                      "visible_fraction": rec.visible_fraction,
                                      "visible_fraction_unclamped":
                                          rec.visible_fraction_unclamped})
                for box, summary in zip(boxes, summaries):
                    stats = per_line[box.line]
                    full = summary.aabb
                    clamped = summary.aabb_in_image
                    if clamped is None:
                        frame["instances_outside_image"] += 1
                    elif tuple(clamped) != tuple(full):
                        frame["instances_partly_outside_image"] += 1
                    frame["max_cx"] = box.cx if frame["max_cx"] is None else \
                        max(frame["max_cx"], box.cx)
                    frame["max_cy"] = box.cy if frame["max_cy"] is None else \
                        max(frame["max_cy"], box.cy)
                    coverage["fragments"] += stats["fragments"]
                    coverage["regular_fragments"] += stats["regular"]
                    coverage["truncated_regions"] += stats["truncated"]
                    coverage["instances_without_intersection"] += stats["fragments"] == 0
                    coverage["instances_with_intersection"] += stats["fragments"] > 0
                    coverage["instances_with_regular_fragment"] += stats["regular"] > 0
                    instance_rows.append({
                        "instance": f"{capture['capture']}#L{box.line}",
                        "capture": capture["capture"], "line": box.line,
                        "aabb": list(full),
                        "aabb_in_image": list(clamped) if clamped is not None else None,
                        "tiles": summary.tiles, "fragments": stats["fragments"],
                        "regular_fragments": stats["regular"],
                        "truncated_regions": stats["truncated"],
                        "max_visible_fraction": summary.max_visible_fraction,
                        "covered_fraction": summary.covered_fraction})
                row.update(frame)
            row["coverage"] = coverage
            decision = decisions.get(capture["capture"])
            status, bad, missing = apply_decision(row, decision)
            problems += bad
            if missing:
                required.append({"capture": row["capture"], "state": row["state"],
                                 "tiles": row["tiles"]})
            row["decision"] = decision
            row["status"] = status
            recordings.append(row)

    status_of = {r["capture"]: r["status"] for r in recordings}
    eligible_captures = {c for c, s in status_of.items() if s in ("included",
                                                                   "negative_confirmed")}
    fragments.sort(key=lambda f: (f["image_id"], f["line"]))
    next_id = {True: 1, False: 1}
    annotations, regions = [], []
    per_image = {i: {"regular": 0, "regions": 0} for i in image_id.values()}
    for f in fragments:
        f["id"] = next_id[f["regular"]]
        next_id[f["regular"]] += 1
        if f["capture"] not in eligible_captures:
            continue
        x1, y1, x2, y2 = f["box"]
        if f["regular"]:
            w, h = x2 - x1, y2 - y1
            annotations.append({"id": f["id"], "image_id": f["image_id"],
                                "category_id": CATEGORY_ID, "bbox": [x1, y1, w, h],
                                "area": w * h, "iscrowd": 0,
                                "instance": f"{f['capture']}#L{f['line']}",
                                "visible_fraction": f["visible_fraction"]})
            per_image[f["image_id"]]["regular"] += 1
        else:
            regions.append({"id": f["id"], "image_id": f["image_id"], "tile": f["tile"],
                            "instance": f"{f['capture']}#L{f['line']}",
                            "box": [x1, y1, x2, y2],
                            "visible_fraction": f["visible_fraction"],
                            "visible_fraction_unclamped": f["visible_fraction_unclamped"]})
            per_image[f["image_id"]]["regions"] += 1
    tile_rows, images = [], []
    for t in tables.tiles:
        capture = f"{t['board']}_{t['recording']}"
        iid = image_id[t["tile"]]
        eligible = capture in eligible_captures
        tile_rows.append({"tile": t["tile"], "image_id": iid, "capture": capture,
                          "board": t["board"], "recording": t["recording"], "x": t["x"],
                          "y": t["y"], "file": t["file"], "file_sha256": t["file_sha256"],
                          "eligible": eligible, "status": status_of[capture],
                          "regular": per_image[iid]["regular"] if eligible else None,
                          "regions": per_image[iid]["regions"] if eligible else None})
        if eligible:
            images.append({"id": iid, "file_name": t["file"], "width": TILE, "height": TILE,
                           "tile": t["tile"]})
    for inst in instance_rows:
        inst["eligible"] = inst["capture"] in eligible_captures
    coco = {"info": {"description": "DSLR TEST IC boxes per tile", "schema": GT_SCHEMA},
            "images": images, "annotations": annotations,
            "categories": [{"id": CATEGORY_ID, "name": CATEGORY_NAME}]}
    texts = {
        "coco_gt.json": canonical_json(coco),
        "instances.jsonl": jsonl_text(instance_rows),
        "recordings.jsonl": jsonl_text(recordings),
        "regions.jsonl": jsonl_text(regions),
        "tiles.jsonl": jsonl_text(tile_rows),
    }
    counts = gt_counts(recordings, tile_rows, coco, regions)
    body = {
        "schema": GT_SCHEMA,
        "rules": rules_record(visible_min),
        "tiles": tables.provenance,
        "sources": {"archives": [a.name for a in inventory.archives],
                    "inventory_digest": inventory_digest(inventory.boards()),
                    "members_opened": "annotation members of TEST recordings only"},
        "decisions": {"file_sha256": decisions_sha, "entries": decisions_list},
        "counts": counts,
        "tables": {name: {"sha256": sha256_bytes(text.encode("ascii")),
                          "rows": _rows(name, text)} for name, text in texts.items()},
        "code": code_record(),
    }
    return {"texts": texts, "manifest": body, "problems": problems, "required": required,
            "recordings": recordings}


def _rows(name: str, text: str) -> int:
    if name == "coco_gt.json":
        return len(json.loads(text)["images"])
    return len(text.splitlines())


def _add(total: dict, coverage: dict) -> None:
    for k in COVERAGE_KEYS:
        total[k] += coverage[k]


def gt_counts(recordings: list[dict], tile_rows: list[dict], coco: dict, regions: list) -> dict:
    by_state = {s: 0 for s in STATES}
    by_status: dict[str, int] = {}
    known, eligible = _empty_coverage(), _empty_coverage()
    by_board: dict[str, dict] = {}
    unknown = 0
    for r in recordings:
        by_state[r["state"]] += 1
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        board = by_board.setdefault(r["board"], {"recordings": 0, "tiles": 0,
                                                 "eligible_tiles": 0,
                                                 "recordings_without_counts": 0,
                                                 **_empty_coverage()})
        board["recordings"] += 1
        board["tiles"] += r["tiles"]
        if r["status"] in ("included", "negative_confirmed"):
            board["eligible_tiles"] += r["tiles"]
        if r["coverage"] is None:
            unknown += 1
            board["recordings_without_counts"] += 1
            continue
        _add(known, r["coverage"])
        _add(board, r["coverage"])
        if r["status"] in ("included", "negative_confirmed"):
            _add(eligible, r["coverage"])
    eligible_tiles = [t for t in tile_rows if t["eligible"]]
    return {
        "captures": len(recordings),
        "recordings_by_state": by_state,
        "recordings_by_status": dict(sorted(by_status.items())),
        "recordings_without_counts": unknown,
        "tiles": len(tile_rows),
        "eligible_tiles": len(eligible_tiles),
        "excluded_or_undecided_tiles": len(tile_rows) - len(eligible_tiles),
        "eligible_tiles_with_regular_gt": sum(t["regular"] > 0 for t in eligible_tiles),
        "eligible_tiles_with_regions_only": sum(t["regular"] == 0 and t["regions"] > 0
                                                for t in eligible_tiles),
        "eligible_tiles_without_fragments": sum(t["regular"] == 0 and t["regions"] == 0
                                                for t in eligible_tiles),
        "images": len(coco["images"]),
        "annotations": len(coco["annotations"]),
        "regions": len(regions),
        "coverage_all_recordings_with_counts": known,
        "coverage_eligible_recordings": eligible,
        "by_board": dict(sorted(by_board.items(), key=lambda kv: board_number(kv[0]))),
    }


def code_record() -> dict:
    here = Path(__file__).resolve().parent
    return {"module": "gen_cpf_pcb.dslr_eval_gt",
            "source_sha256": {n: sha256_file(here / n) for n in SOURCE_FILES},
            "python": sys.version.split()[0]}


# ---------------------------------------------------------------- inventory and build


def inventory_report(archive_dir: Path, split_path: Path, tiles_root: Path,
                     expected_manifest_sha256: str, visible_min: float, angle_unit: str,
                     decisions_path: Path | None = None) -> dict:
    """Recording states, counts and the decisions a build would still need."""
    result = compute_gt(archive_dir, split_path, tiles_root, expected_manifest_sha256,
                        visible_min, angle_unit, decisions_path)
    manifest = result["manifest"]
    return {"schema": INVENTORY_SCHEMA, "rules": manifest["rules"], "tiles": manifest["tiles"],
            "decisions": manifest["decisions"], "counts": manifest["counts"],
            "required_decisions": result["required"], "decision_problems": result["problems"],
            "recordings": [{k: v for k, v in r.items()} for r in result["recordings"]],
            "code": manifest["code"]}


def build_gt(archive_dir: Path, split_path: Path, tiles_root: Path,
             expected_manifest_sha256: str, visible_min: float, angle_unit: str, out: Path,
             decisions_path: Path | None = None, protect: Sequence[Path] = ()) -> dict:
    result = compute_gt(archive_dir, split_path, tiles_root, expected_manifest_sha256,
                        visible_min, angle_unit, decisions_path)
    problems = list(result["problems"])
    problems += [dict(r, kind="decision_required") for r in result["required"]]
    if problems:
        raise EvalGtError(f"GT build refused: {len(problems)} decision problem(s)", problems)
    final = resolved_target(out)
    staging = final.with_name(final.name + ".partial")
    protected = [absolute(archive_dir), absolute(split_path), absolute(tiles_root),
                 *map(Path, protect)]
    if decisions_path is not None:
        protected.append(absolute(decisions_path))
    diagnostics = check_output_isolated(out, protected)
    diagnostics += [dict(d, kind="staging_" + d["kind"])
                    for d in check_output_isolated(staging, protected)]
    if diagnostics:
        raise EvalGtError("refused output root", diagnostics)
    os.mkdir(staging)
    for name, text in result["texts"].items():
        write_new_file(staging / name, text.encode("ascii"))
    write_new_file(staging / "manifest.json", canonical_json(result["manifest"]).encode("ascii"))
    report = verify_gt(staging)
    if os.path.lexists(final):
        raise EvalGtError(f"output appeared during the build; GT left at {staging}",
                          [{"kind": "output_exists", "path": str(final)}])
    os.rename(staging, final)
    report["root"] = str(final)
    return report


# ---------------------------------------------------------------- loading and verification


@dataclass(frozen=True)
class GtData:
    manifest: dict
    manifest_sha256: str
    coco: dict
    tiles: list
    regions: list
    regular_by_image: dict
    regions_by_image: dict

    @property
    def visible_min(self) -> float:
        return self.manifest["rules"]["visible_min_value"]

    @property
    def eligible_ids(self) -> list[int]:
        return [img["id"] for img in self.coco["images"]]


def _finite(values) -> bool:
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in values)


def load_gt(root: Path) -> GtData:
    """Read a GT root and check its internal consistency."""
    root = absolute(root)
    try:
        entries = sorted(os.listdir(root))
    except OSError as exc:
        raise EvalGtError("GT root unreadable", [{"kind": "invalid_gt_root",
                                                  "error": str(exc)}]) from None
    if entries != sorted(GT_ENTRIES):
        raise EvalGtError("unexpected GT root entries", [{"kind": "gt_entries",
                                                          "found": entries}])
    try:
        manifest = json.loads((root / "manifest.json").read_text("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        manifest = None
    if not isinstance(manifest, dict) or manifest.get("schema") != GT_SCHEMA:
        raise EvalGtError("not a GT manifest", [{"kind": "invalid_gt_manifest"}])
    problems = [{"kind": "table_hash", "table": n} for n in TABLES
                if sha256_file(root / n) != manifest["tables"][n]["sha256"]]
    if problems:
        raise EvalGtError("GT tables differ from the manifest", problems)
    coco = json.loads((root / "coco_gt.json").read_text("ascii"))
    tiles = _read_jsonl(root / "tiles.jsonl")
    regions = _read_jsonl(root / "regions.jsonl")
    recordings = _read_jsonl(root / "recordings.jsonl")
    v0 = manifest["rules"]["visible_min_value"]
    problems = gt_consistency(coco, tiles, regions, v0)
    if not problems:
        recount = gt_counts(recordings, tiles, coco, regions)
        if recount != manifest["counts"]:
            problems.append({"kind": "counts_differ"})
    if problems:
        raise EvalGtError(f"GT verification failed: {len(problems)} problem(s)", problems)
    regular_by_image: dict[int, list] = {i: [] for i in (img["id"] for img in coco["images"])}
    regions_by_image: dict[int, list] = {i: [] for i in regular_by_image}
    for ann in coco["annotations"]:
        regular_by_image[ann["image_id"]].append(ann["bbox"])
    for reg in regions:
        x1, y1, x2, y2 = reg["box"]
        regions_by_image[reg["image_id"]].append({"id": reg["id"],
                                                  "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return GtData(manifest, sha256_file(root / "manifest.json"), coco, tiles, regions,
                  regular_by_image, regions_by_image)


def gt_consistency(coco: dict, tiles: list, regions: list, v0: float) -> list[dict]:
    problems = []
    if coco.get("categories") != [{"id": CATEGORY_ID, "name": CATEGORY_NAME}]:
        problems.append({"kind": "categories"})
    for i, t in enumerate(tiles):
        if t.get("image_id") != i + 1:
            problems.append({"kind": "image_id_rule", "tile": t.get("tile")})
    eligible = {t["image_id"]: t for t in tiles if t.get("eligible") is True}
    ids = [img.get("id") for img in coco.get("images", [])]
    if ids != sorted(eligible) or len(set(ids)) != len(ids):
        problems.append({"kind": "images_differ_from_eligible_tiles"})
    for img in coco.get("images", []):
        t = eligible.get(img.get("id"))
        if t is None or img.get("tile") != t["tile"] or img.get("file_name") != t["file"] or \
                (img.get("width"), img.get("height")) != (TILE, TILE):
            problems.append({"kind": "image_record", "id": img.get("id")})
    per_image = {i: [0, 0] for i in eligible}
    seen = set()
    for ann in coco.get("annotations", []):
        aid, bbox = ann.get("id"), ann.get("bbox")
        ok = isinstance(aid, int) and not isinstance(aid, bool) and aid >= 1 and \
            aid not in seen and ann.get("image_id") in eligible and \
            ann.get("category_id") == CATEGORY_ID and ann.get("iscrowd") == 0 and \
            isinstance(bbox, list) and len(bbox) == 4 and _finite(bbox) and \
            bbox[2] > 0 and bbox[3] > 0 and bbox[0] >= 0 and bbox[1] >= 0 and \
            bbox[0] + bbox[2] <= TILE and bbox[1] + bbox[3] <= TILE and \
            ann.get("area") == bbox[2] * bbox[3] and \
            _finite([ann.get("visible_fraction")]) and ann["visible_fraction"] >= v0
        if not ok:
            problems.append({"kind": "annotation_record", "id": repr(aid)})
            continue
        seen.add(aid)
        per_image[ann["image_id"]][0] += 1
    seen = set()
    for reg in regions:
        rid, box = reg.get("id"), reg.get("box")
        ok = isinstance(rid, int) and not isinstance(rid, bool) and rid >= 1 and \
            rid not in seen and reg.get("image_id") in eligible and \
            reg.get("tile") == eligible[reg["image_id"]]["tile"] and \
            isinstance(box, list) and len(box) == 4 and _finite(box) and \
            0 <= box[0] < box[2] <= TILE and 0 <= box[1] < box[3] <= TILE and \
            _finite([reg.get("visible_fraction")]) and 0 < reg["visible_fraction"] < v0
        if not ok:
            problems.append({"kind": "region_record", "id": repr(rid)})
            continue
        seen.add(rid)
        per_image[reg["image_id"]][1] += 1
    for iid, t in eligible.items():
        if [t.get("regular"), t.get("regions")] != per_image[iid]:
            problems.append({"kind": "tile_counts", "tile": t["tile"]})
    return problems


def verify_gt(root: Path, archive_dir: Path | None = None, split_path: Path | None = None,
              tiles_root: Path | None = None, expected_manifest_sha256: str | None = None,
              decisions_path: Path | None = None) -> dict:
    """Internal checks; with the sources, a rebuild compared table by table."""
    gt = load_gt(root)
    rebuilt = archive_dir is not None
    if rebuilt:
        if split_path is None or tiles_root is None or expected_manifest_sha256 is None:
            raise EvalGtError("rebuild needs the split, the tiles root and its manifest sha",
                              [{"kind": "rebuild_inputs"}])
        if expected_manifest_sha256 != gt.manifest["tiles"]["manifest_sha256"]:
            raise EvalGtError("GT was built from another tiles manifest",
                              [{"kind": "tiles_manifest_differs"}])
        result = compute_gt(archive_dir, split_path, tiles_root, expected_manifest_sha256,
                            gt.visible_min, gt.manifest["rules"]["angle_unit"], decisions_path)
        problems = [{"kind": "table_differs", "table": n} for n, text in result["texts"].items()
                    if (absolute(root) / n).read_text("ascii") != text]
        for key in ("rules", "tiles", "decisions", "counts", "sources"):
            if result["manifest"][key] != gt.manifest[key]:
                problems.append({"kind": "manifest_differs", "field": key})
        if problems:
            raise EvalGtError("GT differs from a rebuild", problems)
    counts = gt.manifest["counts"]
    return {"status": "ok", "images": counts["images"], "annotations": counts["annotations"],
            "regions": counts["regions"], "eligible_tiles": counts["eligible_tiles"],
            "tiles": counts["tiles"], "recordings_by_status": counts["recordings_by_status"],
            "manifest_sha256": gt.manifest_sha256, "rebuilt": rebuilt}


# ---------------------------------------------------------------- CLI


def _write_report(path: Path, obj: dict, protected: list[Path]) -> None:
    problems = check_output_isolated(path, protected)
    if problems:
        raise EvalGtError("refused report path", problems)
    write_new_file(absolute(path), canonical_json(obj).encode("ascii"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.dslr_eval_gt",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, out_help):
        p.add_argument("--archive-dir", type=Path, required=True)
        p.add_argument("--split", type=Path, required=True)
        p.add_argument("--tiles-root", type=Path, required=True, help="frozen TEST tile root")
        p.add_argument("--expect-tiles-manifest-sha256", required=True)
        p.add_argument("--visible-min", type=float, required=True)
        p.add_argument("--angle-unit", required=True, help="must be 'degrees'")
        p.add_argument("--decisions", type=Path)
        p.add_argument("--out", type=Path, required=True, help=out_help)
        p.add_argument("--protect", type=Path, action="append", default=[])

    common(sub.add_parser("inventory", help="recording states and required decisions"),
           "report JSON (new file)")
    common(sub.add_parser("build", help="build the GT root"), "GT root (new directory)")
    ver = sub.add_parser("verify", help="verify a GT root, optionally by a rebuild")
    ver.add_argument("root", type=Path)
    ver.add_argument("--archive-dir", type=Path)
    ver.add_argument("--split", type=Path)
    ver.add_argument("--tiles-root", type=Path)
    ver.add_argument("--expect-tiles-manifest-sha256")
    ver.add_argument("--decisions", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command in ("inventory", "build"):
            if not HEX64.fullmatch(args.expect_tiles_manifest_sha256):
                raise EvalGtError("expected manifest sha256 must be 64 lowercase hex digits",
                                  [{"kind": "invalid_sha256"}])
            inputs = (args.archive_dir, args.split, args.tiles_root,
                      args.expect_tiles_manifest_sha256, args.visible_min, args.angle_unit)
            protected = [args.archive_dir, args.split, args.tiles_root, *args.protect]
            if args.command == "inventory":
                report = inventory_report(*inputs, decisions_path=args.decisions)
                _write_report(args.out, report, protected)
                summary = {"status": "ok", "report": str(absolute(args.out)),
                           "required_decisions": len(report["required_decisions"]),
                           "decision_problems": len(report["decision_problems"]),
                           "recordings_by_state": report["counts"]["recordings_by_state"]}
            else:
                summary = build_gt(*inputs, out=args.out, decisions_path=args.decisions,
                                   protect=args.protect)
        else:
            summary = verify_gt(args.root, args.archive_dir, args.split, args.tiles_root,
                                args.expect_tiles_manifest_sha256, args.decisions)
    except DslrSourceError as exc:
        sys.stderr.write(json.dumps({"status": "error", "message": str(exc),
                                     "diagnostics": exc.diagnostics}, sort_keys=True,
                                    ensure_ascii=True, indent=2) + "\n")
        return 2
    sys.stdout.write(canonical_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
