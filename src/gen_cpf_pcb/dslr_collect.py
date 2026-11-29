"""Post-NMS candidate pool of one Gen0 teacher over the DSLR TRAIN tiles.

The collector enumerates the tiles of a verified TRAIN root (``dslr_tiles``),
sends them in batches to an injectable detector and writes one record per
tile, including tiles without candidates. It applies no fixed threshold, no
CPF and writes no YOLO labels: the pool is the common input of both filters
of one condition.

Detector contract (``Detector``): one ``predict_batch`` call per batch of
``TileImage`` items (tile path and decoded RGB pixels), returning one
``RawDetections`` per item with float32 ``xyxy`` boxes in tile pixels, float32
scores and integer-valued classes, after the backend's own NMS. The collector
reads each PNG once, checks its ``file_sha256`` and ``rgb_sha256`` against the
tiles table and passes those pixels, so the backend reads no file. Responses
are associated by path, never by position; missing, duplicated or unknown
paths, a wrong image size, more than ``max_det`` boxes and a backend NMS
time-limit warning fail the run.

Conventions recorded in every manifest:

* box: ``[x1, y1, x2, y2]`` in pixels of the 512 x 512 tile, origin at the
  top-left corner, x to the right, y down, continuous coordinates as returned
  by the backend (clipped by it to the tile);
* score and box values are float32 numbers stored exactly (JSON floats that
  round-trip to the same float32);
* the collection floor is compared as float32 and the backend keeps
  ``score > floor`` (strict), so the floor must be strictly below the fixed
  control 0.25 in float32 for scores equal to 0.25 to be kept;
* candidate id: ``<tile>#<k:04d>``, k = rank after sorting the tile's
  candidates by (-score, class, x1, y1, x2, y2);
* a tile is saturated when its number of candidates equals the effective
  ``max_det``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from PIL import Image

from .dslr_source import (
    DslrSourceError,
    absolute,
    canonical_json,
    check_output_isolated,
    resolved_target,
    sha256_bytes,
    sha256_file,
    write_new_file,
)
from .dslr_tiles import TILE, TILES_SCHEMA, verify_root

POOL_SCHEMA = "gen-cpf-pcb/dslr-pool/1"
FIXED_CONTROL_SCORE = np.float32(0.25)
POOL_ENTRIES = ("manifest.json", "pool.jsonl")
BACKEND_LOGGER = "ultralytics"
NMS_TIME_LIMIT_TEXT = "NMS time limit"
CLASS_POLICIES = ("all",)
NMS_MODES = ("class-aware", "agnostic")
SOURCE_FILES = ("dslr_collect.py", "ultralytics_detector.py", "dslr_tiles.py", "dslr_source.py",
                "dslr_split.py")
CONVENTIONS = {
    "box": "[x1, y1, x2, y2] in tile pixels; origin top-left, x right, y down; continuous "
           "coordinates as returned by the backend",
    "values": "float32 numbers stored as JSON floats that round-trip exactly",
    "floor": "float32 comparison; the backend keeps score > floor (strict)",
    "candidate_id": "<tile>#<k:04d>, k = rank by (-score, class, x1, y1, x2, y2)",
    "saturated": "number of candidates == effective max_det",
    "input": "each PNG is read once by the collector, checked against file_sha256 and "
             "rgb_sha256 of the tiles table and passed as an RGB uint8 array",
    "candidates_sha256": "sha256 of lines '<id>\\t<class>\\t<score>\\t<x1>\\t<y1>\\t<x2>\\t<y2>\\n' "
                         "in pool order, floats written with repr()",
}


class CollectorError(DslrSourceError):
    """Refused input, invalid backend response or failed pool verification."""


# ---------------------------------------------------------------- configuration


def float32_value(value: float) -> float:
    return float(np.float32(value))


@dataclass(frozen=True)
class CollectionConfig:
    imgsz: int
    conf_floor: float
    iou: float
    max_det: int | None  # None: backend default, recorded as effective value
    class_policy: str
    nms: str
    device: str
    batch: int

    def validate(self) -> None:
        problems = []

        def positive_int(name, value):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                problems.append({"kind": "invalid_config", "field": name, "value": repr(value)})
                return False
            return True

        if positive_int("imgsz", self.imgsz) and self.imgsz % 32:
            problems.append({"kind": "invalid_config", "field": "imgsz",
                             "value": self.imgsz, "reason": "not a multiple of 32"})
        positive_int("batch", self.batch)
        if self.max_det is not None:
            positive_int("max_det", self.max_det)
        floor = self.conf_floor
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or \
                not math.isfinite(floor) or floor < 0:
            problems.append({"kind": "invalid_config", "field": "conf_floor", "value": repr(floor)})
        elif not np.float32(floor) < FIXED_CONTROL_SCORE:
            problems.append({"kind": "floor_not_below_fixed_control", "conf_floor": repr(floor),
                             "float32": float32_value(floor), "fixed_control": 0.25})
        iou = self.iou
        if isinstance(iou, bool) or not isinstance(iou, (int, float)) or \
                not math.isfinite(iou) or not 0 < iou <= 1:
            problems.append({"kind": "invalid_config", "field": "iou", "value": repr(iou)})
        if self.class_policy not in CLASS_POLICIES:
            problems.append({"kind": "invalid_config", "field": "class_policy",
                             "value": repr(self.class_policy)})
        if self.nms not in NMS_MODES:
            problems.append({"kind": "invalid_config", "field": "nms", "value": repr(self.nms)})
        if not isinstance(self.device, str) or not self.device:
            problems.append({"kind": "invalid_config", "field": "device",
                             "value": repr(self.device)})
        if problems:
            raise CollectorError("invalid collection configuration", problems)

    def record(self) -> dict:
        data = asdict(self)
        data["conf_floor"] = repr(self.conf_floor)
        data["conf_floor_float32"] = float32_value(self.conf_floor)
        data["iou"] = repr(self.iou)
        data["max_det_requested"] = data.pop("max_det")
        data["class_policy_meaning"] = "no class filter; the backend keeps the best class per box"
        return data


# ---------------------------------------------------------------- detector contract


@dataclass(frozen=True)
class TileImage:
    path: str
    rgb: np.ndarray  # (512, 512, 3) uint8, decoded from the verified PNG bytes


@dataclass(frozen=True)
class RawDetections:
    path: str
    image_shape: tuple[int, int]  # (height, width)
    boxes: np.ndarray  # (n, 4) float32, xyxy
    scores: np.ndarray  # (n,) float32
    classes: np.ndarray  # (n,) integer-valued


class Detector(Protocol):
    def describe(self) -> dict:
        """Backend record; must contain 'names', 'max_det_effective', 'conf_floor_float32'."""

    def predict_batch(self, images: Sequence[TileImage]) -> Sequence[RawDetections]:
        """One backend call for the whole batch."""


class _BackendWarnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


# ---------------------------------------------------------------- tiles


@dataclass(frozen=True)
class TileRef:
    tile: str
    file: str
    path: Path
    file_sha256: str
    rgb_sha256: str


def tile_ref(root: Path, row: dict) -> TileRef:
    """Absolute path of a tile, refusing anything outside ``root/images``."""
    tile, file = row.get("tile"), row.get("file")
    if not isinstance(tile, str) or file != f"images/{tile}.png" or "/" in tile or \
            tile in ("", ".", ".."):
        raise CollectorError("tile path outside the images directory",
                             [{"kind": "path_outside_images", "tile": repr(tile),
                               "file": repr(file)}])
    images = (root / "images").resolve()
    path = root / file
    if path.is_symlink() or path.resolve().parent != images:
        raise CollectorError("tile path outside the images directory",
                             [{"kind": "path_outside_images", "tile": tile, "file": file}])
    if (row.get("width"), row.get("height")) != (TILE, TILE):
        raise CollectorError("unexpected tile size", [{"kind": "tile_size", "tile": tile}])
    return TileRef(tile, file, path, row["file_sha256"], row["rgb_sha256"])


def load_train_tiles(tiles_root: Path, split_path: Path) -> tuple[list[TileRef], dict]:
    """Verified TRAIN tiles in table order, and the provenance record."""
    root = absolute(tiles_root)
    try:
        manifest = json.loads((root / "manifest.json").read_text("ascii"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CollectorError("tiles manifest unreadable",
                             [{"kind": "invalid_tiles_root", "error": str(exc)}]) from None
    if not isinstance(manifest, dict) or manifest.get("schema") != TILES_SCHEMA:
        raise CollectorError("not a tile root", [{"kind": "invalid_tiles_root"}])
    if manifest.get("partition") != "train":
        raise CollectorError("only the TRAIN tile root can be collected",
                             [{"kind": "not_train_partition",
                               "partition": repr(manifest.get("partition"))}])
    report = verify_root(root, deep=False, split_path=split_path)
    rows = [json.loads(line) for line in (root / "tiles.jsonl").read_text("ascii").splitlines()]
    tiles = [tile_ref(root, row) for row in rows]
    provenance = {
        "partition": "train",
        "manifest_sha256": sha256_file(root / "manifest.json"),
        "tiles_table_sha256": manifest["tables"]["tiles.jsonl"]["sha256"],
        "split_sha256": report["split_sha256"],
        "assignment_digest": manifest["split"]["assignment_digest"],
        "image_set_sha256": manifest["image_set_sha256"],
        "pixel_set_sha256": manifest["pixel_set_sha256"],
        "tiles": len(tiles),
    }
    return tiles, provenance


# ---------------------------------------------------------------- normalization


def _float32_exact(value) -> bool:
    return isinstance(value, float) and math.isfinite(value) and float(np.float32(value)) == value


def check_candidate(cand: dict, floor32: np.float32, n_classes: int, size: int) -> list[str]:
    """Problems of one stored candidate (values already Python floats/ints)."""
    problems = []
    cls, score, box = cand.get("class"), cand.get("score"), cand.get("box")
    if isinstance(cls, bool) or not isinstance(cls, int) or not 0 <= cls < n_classes:
        problems.append("class")
    if not _float32_exact(score) or not (np.float32(score) > floor32 and score <= 1.0):
        problems.append("score")
    if not isinstance(box, list) or len(box) != 4 or not all(_float32_exact(v) for v in box):
        problems.append("box")
    else:
        x1, y1, x2, y2 = box
        if not (0.0 <= x1 <= x2 <= size and 0.0 <= y1 <= y2 <= size):
            problems.append("box_limits")
    return problems


def sort_key(cand: dict) -> tuple:
    return (-cand["score"], cand["class"], *cand["box"])


def normalize(raw: RawDetections, tile: TileRef, floor32: np.float32, n_classes: int,
              max_det: int) -> list[dict]:
    """Validated, canonically ordered candidates of one tile."""
    problems = []
    boxes, scores, classes = (np.asarray(raw.boxes), np.asarray(raw.scores),
                              np.asarray(raw.classes))
    n = scores.shape[0] if scores.ndim == 1 else -1
    if tuple(raw.image_shape) != (TILE, TILE):
        problems.append({"kind": "image_shape", "shape": list(raw.image_shape)})
    if boxes.dtype != np.float32 or scores.dtype != np.float32:
        problems.append({"kind": "dtype", "boxes": str(boxes.dtype), "scores": str(scores.dtype)})
    if n < 0 or boxes.shape != (n, 4) or classes.shape != (n,):
        problems.append({"kind": "array_shapes", "boxes": list(boxes.shape),
                         "scores": list(scores.shape), "classes": list(classes.shape)})
    elif n > max_det:
        problems.append({"kind": "max_det_exceeded", "candidates": n, "max_det": max_det})
    if problems:
        raise CollectorError("invalid detector response",
                             [{"tile": tile.tile, **p} for p in problems])
    candidates = []
    for i in range(n):
        raw_class = float(classes[i])
        cls = int(raw_class) if math.isfinite(raw_class) and raw_class.is_integer() else -1
        cand = {"class": cls, "score": float(scores[i]),
                "box": [float(v) for v in boxes[i]]}
        bad = check_candidate(cand, floor32, n_classes, TILE)
        if bad:
            problems.append({"tile": tile.tile, "kind": "invalid_candidate", "fields": bad,
                             "index": i})
        candidates.append(cand)
    if problems:
        raise CollectorError("invalid detector response", problems)
    candidates.sort(key=sort_key)
    return [{"id": f"{tile.tile}#{k:04d}", **c} for k, c in enumerate(candidates)]


def candidate_line(cand: dict) -> str:
    x1, y1, x2, y2 = cand["box"]
    return (f"{cand['id']}\t{cand['class']}\t{cand['score']!r}\t{x1!r}\t{y1!r}\t{x2!r}"
            f"\t{y2!r}\n")


# ---------------------------------------------------------------- collection


def code_record() -> dict:
    here = Path(__file__).resolve().parent
    return {"module": "gen_cpf_pcb.dslr_collect",
            "source_sha256": {n: sha256_file(here / n) for n in SOURCE_FILES
                              if (here / n).exists()},
            "python": sys.version.split()[0], "numpy": np.__version__}


def _names(describe: dict) -> dict[int, str]:
    names = describe.get("names")
    try:
        ok = isinstance(names, dict) and bool(names) and \
            sorted(int(k) for k in names) == list(range(len(names)))
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise CollectorError("detector names must map 0..nc-1", [{"kind": "invalid_names"}])
    return {int(k): str(v) for k, v in names.items()}


def read_tile(tile: TileRef) -> TileImage:
    """Read a tile once, check both hashes from the table and return its pixels."""
    data = tile.path.read_bytes()
    if sha256_bytes(data) != tile.file_sha256:
        raise CollectorError("tile file differs from the tiles table",
                             [{"kind": "tile_hash", "tile": tile.tile}])
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        ok = image.format == "PNG" and image.mode == "RGB" and image.size == (TILE, TILE)
        raw = image.tobytes() if ok else b""
    if not ok or sha256_bytes(raw) != tile.rgb_sha256:
        raise CollectorError("tile pixels differ from the tiles table",
                             [{"kind": "tile_pixels", "tile": tile.tile}])
    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(TILE, TILE, 3)
    return TileImage(str(tile.path), rgb)


def staging_path(out: Path) -> Path:
    final = resolved_target(out)
    return final.with_name(final.name + ".partial")


def collect(tiles_root: Path, split_path: Path, detector: Detector, config: CollectionConfig,
            teacher: str, checkpoint: Path, out: Path, protect: Sequence[Path] = (),
            expect_train_data: str | None = None) -> dict:
    """Run the detector on every TRAIN tile and publish a verified pool at ``out``."""
    config.validate()
    if not isinstance(teacher, str) or not teacher.isidentifier():
        raise CollectorError("teacher label must be an identifier such as T0",
                             [{"kind": "invalid_teacher", "value": repr(teacher)}])
    tiles, provenance = load_train_tiles(tiles_root, split_path)
    checkpoint = absolute(checkpoint)
    if not checkpoint.is_file():
        raise CollectorError("checkpoint not found", [{"kind": "checkpoint_missing",
                                                       "path": str(checkpoint)}])
    describe = detector.describe()
    names = _names(describe)
    max_det = describe.get("max_det_effective")
    if isinstance(max_det, bool) or not isinstance(max_det, int) or max_det < 1 or \
            (config.max_det is not None and max_det != config.max_det):
        raise CollectorError("detector max_det differs from the configuration",
                             [{"kind": "max_det_mismatch", "detector": repr(max_det)}])
    floor32 = np.float32(config.conf_floor)
    if describe.get("conf_floor_float32") != float(floor32):
        raise CollectorError("detector floor differs from the configuration",
                             [{"kind": "floor_mismatch"}])
    train_data = (describe.get("checkpoint_meta") or {}).get("train_data")
    if expect_train_data is not None and (not isinstance(train_data, str)
                                          or expect_train_data not in train_data):
        raise CollectorError("checkpoint was not trained on the expected data",
                             [{"kind": "train_data_mismatch", "expected": expect_train_data,
                               "found": repr(train_data)}])
    staging = staging_path(out)
    protected = [absolute(tiles_root), absolute(split_path), checkpoint, *map(Path, protect)]
    problems = check_output_isolated(out, protected)
    problems += [dict(p, kind="staging_" + p["kind"])
                 for p in check_output_isolated(staging, protected)]
    if problems:
        raise CollectorError("refused output root", problems)
    checkpoint_sha = sha256_file(checkpoint)
    os.mkdir(staging)
    watcher = _BackendWarnings()
    logger = logging.getLogger(BACKEND_LOGGER)
    logger.addHandler(watcher)
    counts = {"tiles": 0, "tiles_with_candidates": 0, "tiles_without_candidates": 0,
              "candidates": 0, "saturated_tiles": 0, "zero_area_candidates": 0,
              "candidates_by_class": {str(k): 0 for k in names}}
    cand_hash, pool_hash = hashlib.sha256(), hashlib.sha256()
    try:
        with open(staging / "pool.jsonl", "xb") as pool:
            for start in range(0, len(tiles), config.batch):
                batch = tiles[start:start + config.batch]
                images = [read_tile(tile) for tile in batch]
                responses = list(detector.predict_batch(images))
                if any(NMS_TIME_LIMIT_TEXT in m for m in watcher.messages):
                    raise CollectorError("backend NMS time limit exceeded; tiles of the batch "
                                         "may be missing detections",
                                         [{"kind": "nms_time_limit", "batch_start": start,
                                           "messages": watcher.messages[-3:]}])
                by_path: dict[str, RawDetections] = {}
                for response in responses:
                    key = str(response.path)
                    if key in by_path:
                        raise CollectorError("duplicated response", [{"kind": "duplicate_response",
                                                                      "path": key}])
                    by_path[key] = response
                expected = {str(t.path) for t in batch}
                if set(by_path) != expected:
                    raise CollectorError("responses do not match the batch", [{
                        "kind": "response_mismatch", "batch_start": start,
                        "missing": sorted(expected - set(by_path))[:5],
                        "unknown": sorted(set(by_path) - expected)[:5]}])
                for tile in batch:
                    cands = normalize(by_path[str(tile.path)], tile, floor32, len(names), max_det)
                    record = {"tile": tile.tile, "file": tile.file,
                              "file_sha256": tile.file_sha256, "n": len(cands),
                              "saturated": len(cands) == max_det, "candidates": cands}
                    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                    data = line.encode("ascii")
                    pool.write(data)
                    pool_hash.update(data)
                    for cand in cands:
                        cand_hash.update(candidate_line(cand).encode("ascii"))
                        counts["candidates_by_class"][str(cand["class"])] += 1
                        x1, y1, x2, y2 = cand["box"]
                        counts["zero_area_candidates"] += (x2 - x1) * (y2 - y1) == 0
                    counts["tiles"] += 1
                    counts["candidates"] += len(cands)
                    counts["tiles_with_candidates"] += bool(cands)
                    counts["tiles_without_candidates"] += not cands
                    counts["saturated_tiles"] += record["saturated"]
    except DslrSourceError as exc:
        raise CollectorError(f"{exc}; partial pool left at {staging} (never reused)",
                             exc.diagnostics) from None
    except Exception as exc:
        raise CollectorError(f"collection failed; partial pool left at {staging} (never reused)",
                             [{"kind": "collection_error",
                               "error": f"{type(exc).__name__}: {exc}"}]) from exc
    finally:
        logger.removeHandler(watcher)
    manifest = {
        "schema": POOL_SCHEMA,
        "teacher": {"label": teacher, "checkpoint": str(checkpoint),
                    "checkpoint_sha256": checkpoint_sha,
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "expect_train_data": expect_train_data,
                    "checkpoint_meta": describe.get("checkpoint_meta")},
        "tiles": provenance,
        "config": config.record(),
        "backend": {k: v for k, v in describe.items() if k not in ("names", "checkpoint_meta")},
        "names": {str(k): v for k, v in names.items()},
        "conventions": CONVENTIONS,
        "counts": counts,
        "tables": {"pool.jsonl": {"sha256": pool_hash.hexdigest(), "rows": counts["tiles"]}},
        "candidates_sha256": cand_hash.hexdigest(),
        "code": code_record(),
    }
    write_new_file(staging / "manifest.json", canonical_json(manifest).encode("ascii"))
    report = verify_pool(staging, tiles_root, split_path, checkpoint=checkpoint)
    final = resolved_target(out)
    if os.path.lexists(final):
        raise CollectorError(f"output appeared during collection; pool left at {staging}",
                             [{"kind": "output_exists", "path": str(final)}])
    os.rename(staging, final)
    report["root"] = str(final)
    return report


# ---------------------------------------------------------------- verification


def verify_pool(pool_root: Path, tiles_root: Path, split_path: Path,
                checkpoint: Path | None = None) -> dict:
    """Check a pool against its manifest, the TRAIN tile root and the checkpoint."""
    root = absolute(pool_root)
    entries = sorted(os.listdir(root))
    if entries != sorted(POOL_ENTRIES):
        raise CollectorError("unexpected pool entries", [{"kind": "pool_entries",
                                                          "found": entries}])
    try:
        manifest = json.loads((root / "manifest.json").read_text("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        manifest = None
    if not isinstance(manifest, dict) or manifest.get("schema") != POOL_SCHEMA:
        raise CollectorError("not a pool manifest", [{"kind": "invalid_pool_manifest"}])
    if sha256_file(root / "pool.jsonl") != manifest["tables"]["pool.jsonl"]["sha256"]:
        raise CollectorError("pool table differs from the manifest", [{"kind": "pool_hash"}])
    tiles, provenance = load_train_tiles(tiles_root, split_path)
    problems = []
    if provenance != manifest["tiles"]:
        problems.append({"kind": "tiles_provenance_differs"})
    if checkpoint is not None and sha256_file(absolute(checkpoint)) != \
            manifest["teacher"]["checkpoint_sha256"]:
        problems.append({"kind": "checkpoint_differs"})
    names = {int(k): v for k, v in manifest["names"].items()}
    floor32 = np.float32(manifest["config"]["conf_floor_float32"])
    max_det = manifest["backend"]["max_det_effective"]
    records = [json.loads(line) for line in
               (root / "pool.jsonl").read_text("ascii").splitlines()]
    if [r.get("tile") for r in records] != [t.tile for t in tiles]:
        problems.append({"kind": "tile_sequence_differs"})
    cand_hash = hashlib.sha256()
    counts = {"tiles": 0, "tiles_with_candidates": 0, "tiles_without_candidates": 0,
              "candidates": 0, "saturated_tiles": 0, "zero_area_candidates": 0,
              "candidates_by_class": {str(k): 0 for k in names}}
    for record, tile in zip(records, tiles):
        cands = record.get("candidates")
        if record.get("file") != tile.file or record.get("file_sha256") != tile.file_sha256 or \
                not isinstance(cands, list) or record.get("n") != len(cands) or \
                record.get("saturated") != (len(cands) == max_det) or len(cands) > max_det:
            problems.append({"kind": "tile_record", "tile": tile.tile})
            continue
        for k, cand in enumerate(cands):
            bad = check_candidate(cand, floor32, len(names), TILE)
            if bad or cand.get("id") != f"{tile.tile}#{k:04d}" or set(cand) != {
                    "id", "class", "score", "box"}:
                problems.append({"kind": "invalid_candidate", "tile": tile.tile, "index": k,
                                 "fields": bad})
                break
            cand_hash.update(candidate_line(cand).encode("ascii"))
            counts["candidates_by_class"][str(cand["class"])] += 1
            x1, y1, x2, y2 = cand["box"]
            counts["zero_area_candidates"] += (x2 - x1) * (y2 - y1) == 0
        else:
            if [sort_key(c) for c in cands] != sorted(sort_key(c) for c in cands):
                problems.append({"kind": "candidate_order", "tile": tile.tile})
        counts["tiles"] += 1
        counts["candidates"] += len(cands)
        counts["tiles_with_candidates"] += bool(cands)
        counts["tiles_without_candidates"] += not cands
        counts["saturated_tiles"] += len(cands) == max_det
    if not problems:
        if counts != manifest["counts"]:
            problems.append({"kind": "counts_differ"})
        if cand_hash.hexdigest() != manifest["candidates_sha256"]:
            problems.append({"kind": "candidates_hash"})
    if problems:
        raise CollectorError(f"pool verification failed: {len(problems)} problem(s)", problems)
    return {"status": "ok", "teacher": manifest["teacher"]["label"],
            "checkpoint_sha256": manifest["teacher"]["checkpoint_sha256"],
            "tiles": counts["tiles"], "candidates": counts["candidates"],
            "tiles_without_candidates": counts["tiles_without_candidates"],
            "saturated_tiles": counts["saturated_tiles"],
            "candidates_sha256": manifest["candidates_sha256"],
            "pool_sha256": manifest["tables"]["pool.jsonl"]["sha256"],
            "checkpoint_checked": checkpoint is not None}


def verify_set(pools: Sequence[Path], tiles_root: Path, split_path: Path) -> dict:
    """Pools of different teachers built from the same tiles, rules and code."""
    reports, manifests = [], []
    for pool in pools:
        reports.append(verify_pool(pool, tiles_root, split_path))
        manifests.append(json.loads((absolute(pool) / "manifest.json").read_text("ascii")))
    problems = []
    first = manifests[0]
    for m in manifests[1:]:
        for key in ("tiles", "config", "names", "conventions", "code"):
            if m[key] != first[key]:
                problems.append({"kind": f"{key}_differ", "teacher": m["teacher"]["label"]})
        if {k: v for k, v in m["backend"].items()} != first["backend"]:
            problems.append({"kind": "backend_differs", "teacher": m["teacher"]["label"]})
    labels = [m["teacher"]["label"] for m in manifests]
    shas = [m["teacher"]["checkpoint_sha256"] for m in manifests]
    if len(set(labels)) != len(labels):
        problems.append({"kind": "teacher_labels_repeat"})
    if len(set(shas)) != len(shas):
        problems.append({"kind": "checkpoints_repeat"})
    if problems:
        raise CollectorError("pool set verification failed", problems)
    return {"status": "ok", "pools": reports}


# ---------------------------------------------------------------- CLI


def _max_det(text: str) -> int | None:
    if text == "backend-default":
        return None
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("integer or 'backend-default'") from None
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.dslr_collect",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    col = sub.add_parser("collect", help="run one teacher over the TRAIN tiles")
    col.add_argument("--tiles-root", type=Path, required=True)
    col.add_argument("--split", type=Path, required=True)
    col.add_argument("--teacher", required=True, help="label such as T0 or T25")
    col.add_argument("--checkpoint", type=Path, required=True)
    col.add_argument("--expect-train-data", help="substring required in the checkpoint's "
                                                 "train_args.data")
    col.add_argument("--imgsz", type=int, required=True)
    col.add_argument("--conf-floor", type=float, required=True)
    col.add_argument("--iou", type=float, required=True)
    col.add_argument("--max-det", type=_max_det, required=True)
    col.add_argument("--class-policy", choices=CLASS_POLICIES, required=True)
    col.add_argument("--nms", choices=NMS_MODES, required=True)
    col.add_argument("--device", required=True)
    col.add_argument("--batch", type=int, required=True)
    col.add_argument("--out", type=Path, required=True)
    col.add_argument("--protect", type=Path, action="append", default=[])
    ver = sub.add_parser("verify", help="verify one pool")
    ver.add_argument("pool", type=Path)
    ver.add_argument("--tiles-root", type=Path, required=True)
    ver.add_argument("--split", type=Path, required=True)
    ver.add_argument("--checkpoint", type=Path)
    vset = sub.add_parser("verify-set", help="verify pools of several teachers together")
    vset.add_argument("pools", type=Path, nargs="+")
    vset.add_argument("--tiles-root", type=Path, required=True)
    vset.add_argument("--split", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "collect":
            config = CollectionConfig(imgsz=args.imgsz, conf_floor=args.conf_floor,
                                      iou=args.iou, max_det=args.max_det,
                                      class_policy=args.class_policy, nms=args.nms,
                                      device=args.device, batch=args.batch)
            config.validate()
            from .ultralytics_detector import UltralyticsDetector

            detector = UltralyticsDetector(args.checkpoint, config,
                                           project=staging_path(args.out))
            summary = collect(args.tiles_root, args.split, detector, config, args.teacher,
                              args.checkpoint, args.out, args.protect, args.expect_train_data)
        elif args.command == "verify":
            summary = verify_pool(args.pool, args.tiles_root, args.split, args.checkpoint)
        else:
            summary = verify_set(args.pools, args.tiles_root, args.split)
    except DslrSourceError as exc:
        sys.stderr.write(json.dumps({"status": "error", "message": str(exc),
                                     "diagnostics": exc.diagnostics}, sort_keys=True,
                                    ensure_ascii=True, indent=2) + "\n")
        return 2
    sys.stdout.write(canonical_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
