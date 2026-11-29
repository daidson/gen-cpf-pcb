"""GT-free 512 px tile roots for CVL PCB DSLR, one isolated root per partition.

Inputs are the image and mask members of the archives and a split manifest
from ``gen_cpf_pcb.dslr_split``. Annotation members are never opened, so a
TRAIN root can be produced when they are absent or unreadable. The same code
produces the TEST image root in its own directory; evaluation labels are not
part of these roots.

Geometry (recorded in every manifest under ``rules``):

* grid anchored at pixel (0, 0) of the primary image frame, stride 512, no
  overlap; only whole 512 x 512 windows are tiles, so the residual strips
  ``x >= 512 * floor(W / 512)`` and ``y >= 512 * floor(H / 512)`` are dropped;
* a mask pixel is board when its luminance is >= 128; masks must be PNG in
  mode L, or LA with alpha 255 everywhere, have the image size and at most 1%
  of pixels strictly between 0 and 255;
* coverage = board pixels in the window / 262144; a tile is kept when
  ``2 * board_pixels >= 262144`` (coverage >= 1/2, inclusive);
* images must be RGB JPEG (or MPO, primary frame 0) with EXIF orientation
  absent or 1; tiles are written as PNG without ancillary chunks.

Error policy: every capture (mask, image header and full image decode) is
checked before anything is written; any problem fails the run with all
diagnostics. Outputs are created in
``<out>.partial`` with exclusive file creation and renamed at the end; an
existing output or staging path is refused, never removed.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import zipfile
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import PIL
import PIL.features
from PIL import Image

from .dslr_source import (
    ArchiveReader,
    Capture,
    DslrSourceError,
    Inventory,
    absolute,
    board_number,
    canonical_json,
    check_output_isolated,
    inventory_digest,
    jsonl_text,
    resolved_target,
    scan_archives,
    sha256_bytes,
    sha256_file,
    write_new_file,
)
from .dslr_split import PARTITIONS, load_split, manifest_boards

TILES_SCHEMA = "gen-cpf-pcb/dslr-tiles/1"
SURVEY_SCHEMA = "gen-cpf-pcb/dslr-tile-survey/1"
TILE = 512
TILE_AREA = TILE * TILE
BOARD_LEVEL = 128
MAX_INTERMEDIATE = Fraction(1, 100)
EXIF_ORIENTATION = 0x0112
OUTPUT_ENTRIES = ("captures.jsonl", "images", "manifest.json", "tiles.jsonl")
SOURCE_FILES = ("dslr_source.py", "dslr_split.py", "dslr_tiles.py")
DECODE_ERRORS = (OSError, SyntaxError, ValueError, EOFError, zipfile.BadZipFile,
                 NotImplementedError, Image.DecompressionBombError)

RULES = {
    "tile_size_px": TILE,
    "stride_px": TILE,
    "grid_anchor_px": [0, 0],
    "overlap_px": 0,
    "residual_strips": "dropped: only whole windows x0 = 512*i, y0 = 512*j with "
                       "x0 + 512 <= W and y0 + 512 <= H are tiles",
    "board_pixel": "mask luminance >= 128",
    "mask_modes": "PNG L, or LA with alpha 255 at every pixel",
    "mask_max_intermediate_fraction": str(MAX_INTERMEDIATE),
    "coverage": "board pixels in window / 262144",
    "accept": "2 * board_pixels >= 262144 (coverage >= 1/2, inclusive)",
    "image": "JPEG or MPO primary frame 0, mode RGB, EXIF orientation absent or 1, "
             "size equal to the mask",
    "tile_encoding": "PNG RGB 8 bit, rebuilt from raw pixels, no ancillary chunks",
    "tile_id": "<board>_<recording>_x<x0:05d>_y<y0:05d>",
    "rgb_sha256": "sha256 of the 512*512*3 RGB bytes in row-major order",
}


# ---------------------------------------------------------------- geometry


def grid_positions(width: int, height: int) -> list[tuple[int, int]]:
    """Top-left corners of the whole tiles, row-major."""
    return [(x, y) for y in range(0, (height // TILE) * TILE, TILE)
            for x in range(0, (width // TILE) * TILE, TILE)]


def tile_name(board: str, recording: str, x: int, y: int) -> str:
    return f"{board}_{recording}_x{x:05d}_y{y:05d}"


def accepted(board_pixels: int) -> bool:
    return 2 * board_pixels >= TILE_AREA


# ---------------------------------------------------------------- decoding


def decode_mask(data: bytes) -> tuple[Image.Image, dict]:
    """Luminance image of a mask and its description; raises on policy errors."""
    problems = []
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG":
            problems.append({"kind": "mask_not_png", "format": image.format})
        if getattr(image, "n_frames", 1) != 1:
            problems.append({"kind": "mask_multiframe", "frames": image.n_frames})
        if image.mode not in ("L", "LA"):
            problems.append({"kind": "mask_mode", "mode": image.mode})
        if problems:
            raise DslrSourceError("mask rejected", problems)
        image.load()
        mode = image.mode
        luminance = image.getchannel(0)
        alpha = "absent"
        if mode == "LA":
            extrema = image.getchannel(1).getextrema()
            if extrema != (255, 255):
                raise DslrSourceError("mask rejected", [{"kind": "mask_alpha_not_opaque",
                                                         "alpha_extrema": list(extrema)}])
            alpha = "opaque"
    width, height = luminance.size
    hist = luminance.histogram()
    total = width * height
    intermediate = total - hist[0] - hist[255]
    if intermediate * MAX_INTERMEDIATE.denominator > total * MAX_INTERMEDIATE.numerator:
        raise DslrSourceError("mask rejected", [{"kind": "mask_not_binary",
                                                 "intermediate_pixels": intermediate,
                                                 "pixels": total}])
    return luminance, {"mask_mode": mode, "mask_alpha": alpha,
                       "mask_intermediate_pixels": intermediate,
                       "board_pixels": sum(hist[BOARD_LEVEL:]),
                       "mask_width": width, "mask_height": height}


def check_image(image: Image.Image) -> dict:
    problems = []
    if image.format not in ("JPEG", "MPO"):
        problems.append({"kind": "image_format", "format": image.format})
    if image.mode != "RGB":
        problems.append({"kind": "image_mode", "mode": image.mode})
    orientation = image.getexif().get(EXIF_ORIENTATION)
    if orientation not in (None, 1):
        problems.append({"kind": "exif_orientation", "value": orientation})
    if problems:
        raise DslrSourceError("image rejected", problems)
    return {"image_format": image.format, "image_frames": getattr(image, "n_frames", 1),
            "exif_orientation": orientation, "width": image.size[0],
            "height": image.size[1]}


def tile_counts(luminance: Image.Image, positions, levels=(BOARD_LEVEL,)) -> list[tuple]:
    """Per tile, the number of pixels with luminance >= each level."""
    result = []
    for x, y in positions:
        hist = luminance.crop((x, y, x + TILE, y + TILE)).histogram()
        result.append(tuple(sum(hist[level:]) for level in levels))
    return result


# ---------------------------------------------------------------- planning


def _capture_diagnostics(capture: Capture, exc: Exception) -> list[dict]:
    if isinstance(exc, DslrSourceError):
        items = exc.diagnostics or [{"kind": "error", "error": str(exc)}]
    else:
        items = [{"kind": "decode_error", "error": f"{type(exc).__name__}: {exc}"}]
    return [{"capture": capture.capture_id, **item} for item in items]


def plan_capture(reader: ArchiveReader, capture: Capture, levels=(BOARD_LEVEL,),
                 decode: bool = False) -> tuple[dict, list[tuple[int, int, int]], list]:
    """Mask pass plus image header (or full decode). Returns record, kept tiles, counts.

    With ``decode`` the whole image member is read, hashed and decoded, so a
    truncated or corrupt JPEG fails here, before any output exists.
    """
    mask_bytes = reader.read(capture.mask, "mask")
    luminance, mask_info = decode_mask(mask_bytes)
    image_sha = None
    if decode:
        data = reader.read(capture.image, "image")
        image_sha = sha256_bytes(data)
        with Image.open(io.BytesIO(data)) as image:
            header = check_image(image)
            image.load()
    else:
        with reader.stream(capture.image, "image") as stream, Image.open(stream) as image:
            header = check_image(image)
    if (header["width"], header["height"]) != luminance.size:
        raise DslrSourceError("image and mask sizes differ",
                              [{"kind": "mask_size_mismatch",
                                "image": [header["width"], header["height"]],
                                "mask": list(luminance.size)}])
    width, height = luminance.size
    positions = grid_positions(width, height)
    counts = tile_counts(luminance, positions, levels)
    kept = [(x, y, c[0]) for (x, y), c in zip(positions, counts) if accepted(c[0])]
    in_grid = sum(c[0] for c in counts)
    in_kept = sum(c for _, _, c in kept)
    record = {
        "capture": capture.capture_id,
        "board": capture.board,
        "recording": capture.recording,
        "archive": capture.image.archive.name,
        "image_member": capture.image.name,
        "image_bytes": capture.image.size,
        "mask_member": capture.mask.name,
        "mask_bytes": capture.mask.size,
        "mask_sha256": sha256_bytes(mask_bytes),
        "mask_mode": mask_info["mask_mode"],
        "mask_alpha": mask_info["mask_alpha"],
        "mask_intermediate_pixels": mask_info["mask_intermediate_pixels"],
        **header,
        "grid_cols": width // TILE,
        "grid_rows": height // TILE,
        "residual_right_px": width % TILE,
        "residual_bottom_px": height % TILE,
        "tiles_in_grid": len(positions),
        "tiles_kept": len(kept),
        "board_pixels": mask_info["board_pixels"],
        "board_pixels_in_kept_tiles": in_kept,
        "board_pixels_in_rejected_tiles": in_grid - in_kept,
        "board_pixels_in_residual_strips": mask_info["board_pixels"] - in_grid,
    }
    if decode:
        record["image_sha256"] = image_sha
    return record, kept, counts


def plan_captures(reader: ArchiveReader, captures: Iterable[Capture], decode: bool = True):
    planned, diagnostics = [], []
    for capture in captures:
        try:
            record, kept, _ = plan_capture(reader, capture, decode=decode)
        except DECODE_ERRORS + (DslrSourceError,) as exc:
            diagnostics.extend(_capture_diagnostics(capture, exc))
            continue
        planned.append((capture, record, kept))
    if diagnostics:
        raise DslrSourceError(f"{len(diagnostics)} capture problem(s); nothing was written",
                              diagnostics)
    return planned


# ---------------------------------------------------------------- building


def builder_record() -> dict:
    here = Path(__file__).resolve().parent
    return {
        "module": "gen_cpf_pcb.dslr_tiles",
        "source_sha256": {name: sha256_file(here / name) for name in SOURCE_FILES},
        "python": sys.version.split()[0],
        "pillow": PIL.__version__,
        "libjpeg_turbo": PIL.features.version("libjpeg_turbo"),
        "zlib": PIL.features.version("zlib"),
    }


def encode_tile(image: Image.Image, x: int, y: int) -> tuple[bytes, str]:
    raw = image.crop((x, y, x + TILE, y + TILE)).tobytes()
    fresh = Image.frombytes("RGB", (TILE, TILE), raw)
    buffer = io.BytesIO()
    fresh.save(buffer, format="PNG")
    return buffer.getvalue(), sha256_bytes(raw)


def _partition_captures(inventory: Inventory, split: dict, partition: str) -> list[Capture]:
    if partition not in PARTITIONS:
        raise DslrSourceError("unknown partition", [{"kind": "invalid_partition",
                                                     "partition": repr(partition)}])
    assignment = {row["board"]: row["partition"] for row in split["boards"]}
    return [c for c in inventory.captures if assignment[c.board] == partition]


def _split_inventory_diagnostics(inventory: Inventory, split: dict) -> list[dict]:
    fresh = inventory.boards()
    if inventory_digest(fresh) == split["inventory"]["digest"]:
        return []
    recorded = manifest_boards(split)
    return [{"kind": "inventory_differs_from_split", "board": board,
             "archives": list(fresh.get(board, ())), "split": list(recorded.get(board, ()))}
            for board in sorted(set(fresh) | set(recorded), key=board_number)
            if fresh.get(board) != recorded.get(board)]


def _split_record(split: dict, split_sha: str, partition: str) -> dict:
    boards = sorted((r["board"] for r in split["boards"] if r["partition"] == partition),
                    key=board_number)
    return {"schema": split["schema"], "sha256": split_sha, "seed": split["seed"],
            "partition_sizes": split["partition_sizes"],
            "assignment_digest": split["assignment_digest"],
            "inventory_digest": split["inventory"]["digest"],
            "boards": boards}


def _labels_note(partition: str) -> str:
    if partition == "train":
        return "none: TRAIN tiles carry no target labels; annotation members are not read"
    return "none: evaluation labels are prepared in a separate root"


def build_partition(archive_dir: Path, split_path: Path, partition: str, out: Path,
                    protect: Sequence[Path] = ()) -> dict:
    split, split_sha = load_split(split_path)
    inventory = scan_archives(archive_dir)
    diagnostics = _split_inventory_diagnostics(inventory, split)
    if diagnostics:
        raise DslrSourceError("archives differ from the split inventory", diagnostics)
    captures = _partition_captures(inventory, split, partition)
    final = resolved_target(out)
    staging = final.with_name(final.name + ".partial")
    protected = [Path(archive_dir), *inventory.archives, Path(split_path), *map(Path, protect)]
    diagnostics = check_output_isolated(out, protected)
    diagnostics += [dict(d, kind="staging_" + d["kind"])
                    for d in check_output_isolated(staging, protected)]
    if diagnostics:
        raise DslrSourceError("refused output root", diagnostics)
    with ArchiveReader() as reader:
        planned = plan_captures(reader, captures, decode=True)
        os.mkdir(staging)
        os.mkdir(staging / "images")
        capture_rows, tile_rows = [], []
        for capture, record, kept in planned:
            data = reader.read(capture.image, "image")
            try:
                if sha256_bytes(data) != record["image_sha256"]:
                    raise DslrSourceError("image changed between passes",
                                          [{"kind": "image_changed"}])
                with Image.open(io.BytesIO(data)) as image:
                    check_image(image)
                    image.load()
                    for x, y, count in kept:
                        png, rgb_sha = encode_tile(image, x, y)
                        name = tile_name(capture.board, capture.recording, x, y)
                        write_new_file(staging / "images" / f"{name}.png", png)
                        tile_rows.append({
                            "tile": name, "board": capture.board,
                            "recording": capture.recording, "x": x, "y": y,
                            "width": TILE, "height": TILE, "board_pixels": count,
                            "coverage": count / TILE_AREA,
                            "file": f"images/{name}.png", "file_sha256": sha256_bytes(png),
                            "rgb_sha256": rgb_sha, "archive": capture.image.archive.name,
                            "image_member": capture.image.name,
                            "mask_member": capture.mask.name,
                        })
            except DECODE_ERRORS as exc:
                raise DslrSourceError(f"decoding failed; partial output left at {staging}",
                                      _capture_diagnostics(capture, exc)) from None
            capture_rows.append(record)
        manifest = _manifest(partition, split, split_sha, inventory, capture_rows, tile_rows,
                             jsonl_text(capture_rows), jsonl_text(tile_rows))
        write_new_file(staging / "captures.jsonl", jsonl_text(capture_rows).encode("ascii"))
        write_new_file(staging / "tiles.jsonl", jsonl_text(tile_rows).encode("ascii"))
        write_new_file(staging / "manifest.json", canonical_json(manifest).encode("ascii"))
    report = verify_root(staging, deep=True)
    after = scan_archives(archive_dir)
    if [(c.capture_id, c.image.size, c.mask.size) for c in after.captures] != \
            [(c.capture_id, c.image.size, c.mask.size) for c in inventory.captures]:
        raise DslrSourceError(f"sources changed during the build; output left at {staging}",
                              [{"kind": "sources_changed"}])
    if os.path.lexists(final):
        raise DslrSourceError(f"output appeared during the build; output left at {staging}",
                              [{"kind": "output_exists", "path": str(final)}])
    os.rename(staging, final)
    report["root"] = str(final)
    return report


def _manifest(partition, split, split_sha, inventory, capture_rows, tile_rows,
              captures_text, tiles_text) -> dict:
    boards = sorted({r["board"] for r in capture_rows}, key=board_number)
    tiles_by_board: dict[str, int] = {b: 0 for b in boards}
    for row in capture_rows:
        tiles_by_board[row["board"]] += row["tiles_kept"]
    return {
        "schema": TILES_SCHEMA,
        "partition": partition,
        "split": _split_record(split, split_sha, partition),
        "rules": RULES,
        "labels": _labels_note(partition),
        "sources": {
            "archive_dir": str(inventory.archive_dir),
            "archives": [a.name for a in inventory.archives],
            "member_identity": "archive basename, member name, uncompressed bytes, sha256",
        },
        "counts": {
            "boards": len(boards),
            "captures": len(capture_rows),
            "tiles": len(tile_rows),
            "tiles_in_grid": sum(r["tiles_in_grid"] for r in capture_rows),
            "captures_without_tiles": sorted(r["capture"] for r in capture_rows
                                             if r["tiles_kept"] == 0),
            "boards_without_tiles": [b for b in boards if tiles_by_board[b] == 0],
            "board_pixels": sum(r["board_pixels"] for r in capture_rows),
            "board_pixels_in_kept_tiles": sum(r["board_pixels_in_kept_tiles"]
                                              for r in capture_rows),
            "board_pixels_in_rejected_tiles": sum(r["board_pixels_in_rejected_tiles"]
                                                  for r in capture_rows),
            "board_pixels_in_residual_strips": sum(r["board_pixels_in_residual_strips"]
                                                   for r in capture_rows),
        },
        "tables": {
            "captures.jsonl": {"sha256": sha256_bytes(captures_text.encode("ascii")),
                               "rows": len(capture_rows)},
            "tiles.jsonl": {"sha256": sha256_bytes(tiles_text.encode("ascii")),
                            "rows": len(tile_rows)},
        },
        "image_set_sha256": _set_digest((r["file"], r["file_sha256"]) for r in tile_rows),
        "pixel_set_sha256": _set_digest((r["tile"], r["rgb_sha256"]) for r in tile_rows),
        "builder": builder_record(),
    }


def _set_digest(pairs) -> str:
    return sha256_bytes("".join(f"{a}\t{b}\n" for a, b in sorted(pairs)).encode("ascii"))


# ---------------------------------------------------------------- verification


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("ascii").splitlines()]


def verify_root(root: Path, *, deep: bool = True, archive_dir: Path | None = None,
                split_path: Path | None = None) -> dict:
    """Check a tile root against its manifest, optionally against split and sources.

    ``deep`` decodes every PNG and compares its RGB hash. With ``archive_dir``,
    every capture is re-planned from the archives and every tile is re-cut from
    the decoded source image and compared by RGB hash.
    """
    root = absolute(root)
    problems: list[dict] = []
    entries = sorted(os.listdir(root))
    if entries != sorted(OUTPUT_ENTRIES):
        raise DslrSourceError("unexpected root entries",
                              [{"kind": "root_entries", "found": entries,
                                "expected": sorted(OUTPUT_ENTRIES)}])
    try:
        manifest = json.loads((root / "manifest.json").read_text("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        manifest = None
    if not isinstance(manifest, dict) or manifest.get("schema") != TILES_SCHEMA or \
            manifest.get("partition") not in PARTITIONS:
        raise DslrSourceError("unexpected tile manifest", [{"kind": "invalid_manifest"}])
    for table in ("captures.jsonl", "tiles.jsonl"):
        if sha256_file(root / table) != manifest["tables"][table]["sha256"]:
            problems.append({"kind": "table_hash", "table": table})
    if problems:  # tables that do not match the manifest are not parsed
        raise DslrSourceError("tile tables differ from the manifest", problems)
    captures = _read_jsonl(root / "captures.jsonl")
    tiles = _read_jsonl(root / "tiles.jsonl")
    if len(captures) != manifest["tables"]["captures.jsonl"]["rows"] or \
            len(tiles) != manifest["tables"]["tiles.jsonl"]["rows"]:
        problems.append({"kind": "table_rows"})
    images = root / "images"
    files = {}
    for entry in os.scandir(images):
        if not entry.is_file(follow_symlinks=False):
            problems.append({"kind": "non_regular_entry", "entry": entry.name})
        files[f"images/{entry.name}"] = entry
    listed = [t["file"] for t in tiles]
    if len(set(listed)) != len(listed) or len({t["tile"] for t in tiles}) != len(tiles):
        problems.append({"kind": "duplicate_tile"})
    for name in sorted(set(files) - set(listed)):
        problems.append({"kind": "unlisted_file", "file": name})
    for tile in tiles:
        path = root / tile["file"]
        if tile["file"] not in files:
            problems.append({"kind": "missing_file", "file": tile["file"]})
            continue
        if sha256_file(path) != tile["file_sha256"]:
            problems.append({"kind": "file_hash", "file": tile["file"]})
            continue
        expected_name = tile_name(tile["board"], tile["recording"], tile["x"], tile["y"])
        if tile["tile"] != expected_name or tile["file"] != f"images/{expected_name}.png":
            problems.append({"kind": "tile_name", "tile": tile["tile"]})
        if tile["x"] % TILE or tile["y"] % TILE or not accepted(tile["board_pixels"]):
            problems.append({"kind": "tile_geometry", "tile": tile["tile"]})
        if deep:
            with Image.open(path) as image:
                ok = image.format == "PNG" and image.mode == "RGB" and image.size == (TILE, TILE)
                if not ok or sha256_bytes(image.tobytes()) != tile["rgb_sha256"]:
                    problems.append({"kind": "pixel_hash", "file": tile["file"]})
    by_capture: dict[str, int] = {}
    for tile in tiles:
        key = f"{tile['board']}_{tile['recording']}"
        by_capture[key] = by_capture.get(key, 0) + 1
    capture_ids = [c["capture"] for c in captures]
    if len(set(capture_ids)) != len(capture_ids):
        problems.append({"kind": "duplicate_capture"})
    for capture in captures:
        if by_capture.get(capture["capture"], 0) != capture["tiles_kept"]:
            problems.append({"kind": "capture_tile_count", "capture": capture["capture"]})
    for key in sorted(set(by_capture) - set(capture_ids)):
        problems.append({"kind": "tile_without_capture", "capture": key})
    boards = {c["board"] for c in captures}
    if not boards <= set(manifest["split"]["boards"]):
        problems.append({"kind": "board_outside_partition"})
    if _set_digest((t["file"], t["file_sha256"]) for t in tiles) != manifest["image_set_sha256"]:
        problems.append({"kind": "image_set_digest"})
    if _set_digest((t["tile"], t["rgb_sha256"]) for t in tiles) != manifest["pixel_set_sha256"]:
        problems.append({"kind": "pixel_set_digest"})
    if manifest["counts"]["tiles"] != len(tiles) or manifest["counts"]["captures"] != len(captures):
        problems.append({"kind": "manifest_counts"})
    if split_path is not None:
        split, split_sha = load_split(split_path)
        if split_sha != manifest["split"]["sha256"]:
            problems.append({"kind": "split_differs"})
        expected = {c for row in split["boards"] if row["partition"] == manifest["partition"]
                    for c in (f"{row['board']}_{r}" for r in row["recordings"])}
        if set(capture_ids) != expected:
            problems.append({"kind": "partition_captures_differ"})
    if archive_dir is not None and not problems:
        problems += _recheck_sources(archive_dir, captures, tiles)
    if problems:
        raise DslrSourceError(f"tile root verification failed: {len(problems)} problem(s)",
                              problems)
    return {"status": "ok", "partition": manifest["partition"], "captures": len(captures),
            "tiles": len(tiles), "boards": len(boards), "deep": deep,
            "sources_rechecked": archive_dir is not None,
            "image_set_sha256": manifest["image_set_sha256"],
            "pixel_set_sha256": manifest["pixel_set_sha256"],
            "split_sha256": manifest["split"]["sha256"]}


def _recheck_sources(archive_dir: Path, captures: list[dict], tiles: list[dict]) -> list[dict]:
    problems = []
    inventory = scan_archives(archive_dir).capture_map()
    tiles_by_capture: dict[str, list[dict]] = {}
    for tile in tiles:
        tiles_by_capture.setdefault(f"{tile['board']}_{tile['recording']}", []).append(tile)
    with ArchiveReader() as reader:
        for row in captures:
            capture = inventory.get((row["board"], row["recording"]))
            if capture is None:
                problems.append({"kind": "capture_missing_in_sources",
                                 "capture": row["capture"]})
                continue
            try:
                record, kept, _ = plan_capture(reader, capture, decode=True)
                data = reader.read(capture.image, "image")
                if record != row or sha256_bytes(data) != row["image_sha256"]:
                    problems.append({"kind": "capture_record_differs",
                                     "capture": row["capture"]})
                    continue
                expected = {tile_name(capture.board, capture.recording, x, y): (x, y, c)
                            for x, y, c in kept}
                stored = {t["tile"]: t for t in tiles_by_capture.get(row["capture"], [])}
                if set(expected) != set(stored):
                    problems.append({"kind": "tile_set_differs", "capture": row["capture"]})
                    continue
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    for name, (x, y, count) in expected.items():
                        raw = image.crop((x, y, x + TILE, y + TILE)).tobytes()
                        if sha256_bytes(raw) != stored[name]["rgb_sha256"] or \
                                count != stored[name]["board_pixels"]:
                            problems.append({"kind": "tile_differs_from_source", "tile": name})
            except DECODE_ERRORS + (DslrSourceError,) as exc:
                problems.extend(_capture_diagnostics(capture, exc))
    return problems


def verify_pair(train_root: Path, test_root: Path, split_path: Path, *,
                deep: bool = True) -> dict:
    """Two partition roots built from one split: disjoint and jointly complete."""
    train_root, test_root = absolute(train_root), absolute(test_root)
    problems = []
    a, b = train_root.resolve(), test_root.resolve()
    if a == b or a in b.parents or b in a.parents:
        raise DslrSourceError("roots overlap", [{"kind": "roots_overlap"}])
    reports = {"train": verify_root(train_root, deep=deep, split_path=split_path),
               "test": verify_root(test_root, deep=deep, split_path=split_path)}
    for partition, report in reports.items():
        if report["partition"] != partition:
            problems.append({"kind": "partition_role", "expected": partition,
                             "found": report["partition"]})
    split, _ = load_split(split_path)
    manifests = {p: json.loads((r / "manifest.json").read_text("ascii"))
                 for p, r in (("train", train_root), ("test", test_root))}
    tables = {p: _read_jsonl(r / "tiles.jsonl")
              for p, r in (("train", train_root), ("test", test_root))}
    boards = {p: set(m["split"]["boards"]) for p, m in manifests.items()}
    if boards["train"] & boards["test"]:
        problems.append({"kind": "boards_shared", "boards": sorted(boards["train"]
                                                                   & boards["test"])})
    if boards["train"] | boards["test"] != {row["board"] for row in split["boards"]}:
        problems.append({"kind": "boards_not_covered"})
    if {t["tile"] for t in tables["train"]} & {t["tile"] for t in tables["test"]}:
        problems.append({"kind": "tiles_shared"})
    inodes = {p: {os.stat(r / t["file"]).st_ino for t in tables[p]}
              for p, r in (("train", train_root), ("test", test_root))}
    if os.stat(train_root).st_dev == os.stat(test_root).st_dev and \
            inodes["train"] & inodes["test"]:
        problems.append({"kind": "files_shared"})
    if manifests["train"]["rules"] != manifests["test"]["rules"]:
        problems.append({"kind": "rules_differ"})
    if problems:
        raise DslrSourceError("pair verification failed", problems)
    return {"status": "ok", "train": reports["train"], "test": reports["test"]}


# ---------------------------------------------------------------- survey


def survey(archive_dir: Path, decode: bool = False) -> dict:
    """Read-only mask/header pass over every capture; no split and no tiles.

    With ``decode`` every image member is also read, hashed and fully decoded.

    Also counts how many tile decisions would change if the board level were
    1 (any non-zero luminance) or 255 instead of 128.
    """
    inventory = scan_archives(archive_dir)
    levels = (BOARD_LEVEL, 1, 255)
    rows, diagnostics = [], []
    flips = {"level_1": 0, "level_255": 0}
    with ArchiveReader() as reader:
        for capture in inventory.captures:
            try:
                record, kept, counts = plan_capture(reader, capture, levels, decode)
            except DECODE_ERRORS + (DslrSourceError,) as exc:
                diagnostics.extend(_capture_diagnostics(capture, exc))
                continue
            for c in counts:
                flips["level_1"] += accepted(c[0]) != accepted(c[1])
                flips["level_255"] += accepted(c[0]) != accepted(c[2])
            rows.append(record)
    boards: dict[str, int] = {}
    for row in rows:
        boards[row["board"]] = boards.get(row["board"], 0) + row["tiles_kept"]
    return {
        "schema": SURVEY_SCHEMA,
        "archive_dir": str(inventory.archive_dir),
        "images_decoded": decode,
        "rules": RULES,
        "captures": len(rows),
        "boards": len(boards),
        "tiles_in_grid": sum(r["tiles_in_grid"] for r in rows),
        "tiles_kept": sum(r["tiles_kept"] for r in rows),
        "decision_changes_vs_level_128": flips,
        "captures_without_tiles": sorted((r["capture"] for r in rows if r["tiles_kept"] == 0),
                                         key=lambda c: tuple(int(p[3:]) for p in c.split("_"))),
        "boards_without_tiles": sorted((b for b, n in boards.items() if n == 0),
                                       key=board_number),
        "tiles_per_board": {b: boards[b] for b in sorted(boards, key=board_number)},
        "board_pixels": sum(r["board_pixels"] for r in rows),
        "board_pixels_in_kept_tiles": sum(r["board_pixels_in_kept_tiles"] for r in rows),
        "board_pixels_in_rejected_tiles": sum(r["board_pixels_in_rejected_tiles"] for r in rows),
        "board_pixels_in_residual_strips": sum(r["board_pixels_in_residual_strips"]
                                               for r in rows),
        "masks_la_opaque": sum(r["mask_alpha"] == "opaque" for r in rows),
        "masks_with_intermediate_values": sum(r["mask_intermediate_pixels"] > 0 for r in rows),
        "max_intermediate_fraction": max((r["mask_intermediate_pixels"] /
                                          (r["width"] * r["height"]) for r in rows), default=0.0),
        "image_sizes": sorted({f"{r['width']}x{r['height']}" for r in rows}),
        "image_formats": sorted({f"{r['image_format']}/{r['image_frames']}" for r in rows}),
        "diagnostics": diagnostics,
        "capture_records": rows,
        "builder": builder_record(),
    }


# ---------------------------------------------------------------- CLI


def _write_report(path: Path, obj: dict, protected: list[Path]) -> None:
    diagnostics = check_output_isolated(path, protected)
    if diagnostics:
        raise DslrSourceError("refused report path", diagnostics)
    write_new_file(absolute(path), canonical_json(obj).encode("ascii"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.dslr_tiles",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    srv = sub.add_parser("survey", help="mask/header pass over all captures; writes a report")
    srv.add_argument("--archive-dir", type=Path, required=True)
    srv.add_argument("--report", type=Path, required=True)
    srv.add_argument("--decode", action="store_true", help="also read and decode every image")
    pln = sub.add_parser("plan", help="mask/header pass for one partition; writes a report")
    bld = sub.add_parser("build", help="materialize one partition root")
    for p in (pln, bld):
        p.add_argument("--archive-dir", type=Path, required=True)
        p.add_argument("--split", type=Path, required=True)
        p.add_argument("--partition", choices=PARTITIONS, required=True)
    pln.add_argument("--report", type=Path, required=True)
    pln.add_argument("--decode", action="store_true", help="also read and decode every image")
    bld.add_argument("--out", type=Path, required=True)
    bld.add_argument("--protect", type=Path, action="append", default=[])
    ver = sub.add_parser("verify", help="verify one root")
    ver.add_argument("root", type=Path)
    ver.add_argument("--shallow", action="store_true", help="skip PNG decoding")
    ver.add_argument("--split", type=Path)
    ver.add_argument("--archive-dir", type=Path, help="also re-plan and re-cut from sources")
    par = sub.add_parser("verify-pair", help="verify TRAIN and TEST roots of one split")
    par.add_argument("train_root", type=Path)
    par.add_argument("test_root", type=Path)
    par.add_argument("--split", type=Path, required=True)
    par.add_argument("--shallow", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "survey":
            report = survey(args.archive_dir, decode=args.decode)
            _write_report(args.report, report, [args.archive_dir])
            if report["diagnostics"]:
                raise DslrSourceError("survey found capture problems", report["diagnostics"])
            summary = {k: v for k, v in report.items()
                       if k not in ("capture_records", "tiles_per_board", "rules")}
        elif args.command == "plan":
            split, split_sha = load_split(args.split)
            inventory = scan_archives(args.archive_dir)
            diagnostics = _split_inventory_diagnostics(inventory, split)
            if diagnostics:
                raise DslrSourceError("archives differ from the split inventory", diagnostics)
            captures = _partition_captures(inventory, split, args.partition)
            with ArchiveReader() as reader:
                planned = plan_captures(reader, captures, decode=args.decode)
            rows = [record for _, record, _ in planned]
            report = {"schema": TILES_SCHEMA + "/plan", "partition": args.partition,
                      "split": _split_record(split, split_sha, args.partition),
                      "rules": RULES, "captures": rows,
                      "tiles": sum(r["tiles_kept"] for r in rows)}
            _write_report(args.report, report, [args.archive_dir, args.split])
            summary = {"status": "ok", "partition": args.partition, "captures": len(rows),
                       "tiles": report["tiles"]}
        elif args.command == "build":
            summary = build_partition(args.archive_dir, args.split, args.partition, args.out,
                                      args.protect)
        elif args.command == "verify":
            summary = verify_root(args.root, deep=not args.shallow, archive_dir=args.archive_dir,
                                  split_path=args.split)
        else:
            summary = verify_pair(args.train_root, args.test_root, args.split,
                                  deep=not args.shallow)
    except DslrSourceError as exc:
        sys.stderr.write(json.dumps({"status": "error", "message": str(exc),
                                     "diagnostics": exc.diagnostics}, sort_keys=True,
                                    ensure_ascii=True, indent=2) + "\n")
        return 2
    sys.stdout.write(canonical_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
