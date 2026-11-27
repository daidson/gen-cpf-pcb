"""Class-stratified removal of FICS TRAIN annotations by source identity.

The FICS TRAIN split (v3, board grouped) stores six geometric copies of each
base crop: ``normal``, ``fliph``, ``flipv``, ``rot90``, ``rot180`` and
``rot270``. One annotation of a base crop appears once in each of the six
label files. This module

1. groups the six label files and the six images of every base crop and fails
   when a group is incomplete or a file does not follow the convention;
2. maps every annotation of the ``normal`` copy to exactly one line of each
   copy by class and transformed box, independent of the line order, and
   fails with diagnostics when the mapping is missing or ambiguous;
3. selects, for each class k, ``floor(rate * n_k)`` source identities ranked
   by a seeded SHA-256 key and removes the matching lines from the six copies;
4. writes the condition into a new, isolated root (per-file image symlinks,
   regular label files) with a deterministic manifest, and verifies it.

Only the standard library is used. Source images and labels are opened for
reading only. Existing output paths are refused and never deleted.

Command line::

    python -m gen_cpf_pcb.fics_removal plan   ... --rate 0.25 --seed S --report R
    python -m gen_cpf_pcb.fics_removal build  ... --rate 0.25 --seed S --out ROOT
    python -m gen_cpf_pcb.fics_removal verify ROOT [ROOT_B]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Mapping, Sequence

SCHEMA = "gen-cpf-pcb/fics-removal/1"
BUILDER_VERSION = "1.0.0"
SELECTION_DOMAIN = "gen-cpf-pcb/fics-removal/selection/1"
MAX_TOTAL_RATE = Fraction(1, 4)

VARIANTS = ("normal", "fliph", "flipv", "rot90", "rot180", "rot270")
REFERENCE_VARIANT = "normal"

# Class order of the FICS remap used by GEN (configs/data.yaml at commit 864f17c).
FICS_CLASS_NAMES = (
    "ceramic_capacitor",
    "resistor_smd",
    "ic",
    "diode",
    "inductor",
    "electrolytic_capacitor",
    "led",
    "tantalum_capacitor",
)

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")
STEM_RE = re.compile(
    r"^(?P<base>(?P<board>s\d+)_(?P<photo>[A-Za-z0-9]+)_crop_(?P<crop>\d+))"
    r"_(?P<variant>" + "|".join(VARIANTS) + r")$"
)
BOARD_RE = re.compile(r"^(s\d+)_")
CLASS_RE = re.compile(r"^\d+$")

DEFAULT_MATCH_TOL = 1e-6
DEFAULT_AMBIGUITY_MARGIN = 1e-3
DUPLICATE_POLICIES = ("fail", "merge")

# YOLO xywh (normalized) of the normal copy mapped into each copy.
TRANSFORM_FORMULAS = {
    "normal": "(x, y, w, h)",
    "fliph": "(1 - x, y, w, h)",
    "flipv": "(x, 1 - y, w, h)",
    "rot90": "(1 - y, x, h, w)",
    "rot180": "(1 - x, 1 - y, w, h)",
    "rot270": "(y, 1 - x, h, w)",
}

MANIFEST_NAME = "manifest.json"
FILES_TABLE = "files.jsonl"
IDENTITIES_TABLE = "identities.jsonl"
DATA_YAML = "data.yaml"
OUTPUT_ENTRIES = ("images", "labels", MANIFEST_NAME, FILES_TABLE, IDENTITIES_TABLE, DATA_YAML)
ULTRALYTICS_BINDING = {
    "label_path_rule": "replace the last '/images/' of the unresolved image path by "
    "'/labels/' and the extension by '.txt'",
    "checked_against": "ultralytics 8.4.48, data/utils.py:60-63 (img2label_paths)",
    "train_dir_resolution": "check_det_dataset resolves the train directory "
    "(data/utils.py:473), so images/ must be a real directory next to labels/",
    "cache_file": "<root>/labels.cache, one per condition root",
    "val_cache_file": "<root>/dev/labels.cache; DEV is mirrored inside each root so the "
    "validation cache is neither shared between conditions nor written in the dataset tree",
}
DEV_MIRROR = "dev"


class FicsRemovalError(Exception):
    """Validation or build failure carrying machine-readable diagnostics."""

    def __init__(self, message: str, diagnostics: Iterable[Mapping] = ()):
        super().__init__(message)
        self.diagnostics = [dict(d) for d in diagnostics]

    def report(self, limit: int | None = None) -> dict:
        diags = self.diagnostics if limit is None else self.diagnostics[:limit]
        return {
            "status": "failed",
            "error": str(self),
            "n_diagnostics": len(self.diagnostics),
            "codes": dict(sorted(Counter(d.get("code", "?") for d in self.diagnostics).items())),
            "diagnostics": diags,
        }


# --------------------------------------------------------------------------
# Small helpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def set_digest(rows: Iterable[Sequence[object]]) -> str:
    """SHA-256 of tab-joined rows, sorted, one per line."""
    lines = sorted("\t".join(str(v) for v in row) for row in rows)
    return sha256_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def canonical_line(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def manifest_text(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


def table_text(rows: Iterable[object]) -> str:
    return "".join(canonical_line(r) + "\n" for r in rows)


def _abs(path: Path | str) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _real(path: Path | str) -> Path:
    return Path(os.path.realpath(os.fspath(path)))


def _within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _dir_record(path: Path | str) -> dict:
    return {"listed": str(_abs(path)), "resolved": str(_real(path))}


def builder_sha256() -> str:
    return sha256_file(Path(__file__))


def split_lines(raw: bytes) -> tuple[list[str], bool]:
    """Split label bytes into physical lines and a trailing-newline flag."""
    text = raw.decode("utf-8")
    if text == "":
        return [], False
    trailing = text.endswith("\n")
    parts = text.split("\n")
    if trailing:
        parts = parts[:-1]
    return parts, trailing


def join_lines(lines: Sequence[str], trailing: bool) -> bytes:
    """Inverse of :func:`split_lines`; an empty list gives an empty file."""
    if not lines:
        return b""
    return ("\n".join(lines) + ("\n" if trailing else "")).encode("utf-8")


def transform_box(variant: str, box: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, w, h = box
    if variant == "normal":
        return (x, y, w, h)
    if variant == "fliph":
        return (1.0 - x, y, w, h)
    if variant == "flipv":
        return (x, 1.0 - y, w, h)
    if variant == "rot90":
        return (1.0 - y, x, h, w)
    if variant == "rot180":
        return (1.0 - x, 1.0 - y, w, h)
    if variant == "rot270":
        return (y, 1.0 - x, h, w)
    raise ValueError(f"unknown variant {variant!r}")


def residual(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(p - q) for p, q in zip(a, b))


def ultralytics_label_path(image_path: str) -> str:
    """Label path Ultralytics derives from an image path (see ULTRALYTICS_BINDING)."""
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    return sb.join(image_path.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt"


def parse_rate(value: object) -> Fraction:
    """Exact removal rate in [0, MAX_TOTAL_RATE]; floats are read by repr."""
    if isinstance(value, bool):
        raise FicsRemovalError(f"rate {value!r} is not a number", [{"code": "bad_rate", "value": repr(value)}])
    if isinstance(value, Fraction):
        q = value
    else:
        text = repr(value) if isinstance(value, float) else str(value).strip()
        try:
            dec = Decimal(text)
        except InvalidOperation:
            raise FicsRemovalError(f"rate {value!r} is not a number", [{"code": "bad_rate", "value": str(value)}])
        if not dec.is_finite():
            raise FicsRemovalError(f"rate {value!r} is not finite", [{"code": "bad_rate", "value": str(value)}])
        q = Fraction(dec)
    if q < 0 or q > MAX_TOTAL_RATE:
        raise FicsRemovalError(
            f"rate {value!r} outside [0, {MAX_TOTAL_RATE}]",
            [{"code": "rate_outside_cap", "value": str(value), "cap": str(MAX_TOTAL_RATE)}],
        )
    return q


def parse_seed(value: object) -> int:
    if isinstance(value, bool) or value is None:
        raise FicsRemovalError("an explicit integer seed is required", [{"code": "bad_seed", "value": repr(value)}])
    if isinstance(value, int):
        seed = value
    else:
        text = str(value).strip()
        if not re.fullmatch(r"\d+", text):
            raise FicsRemovalError(f"seed {value!r} is not a non-negative integer", [{"code": "bad_seed", "value": text}])
        seed = int(text)
    if seed < 0:
        raise FicsRemovalError(f"seed {value!r} is negative", [{"code": "bad_seed", "value": str(value)}])
    return seed


def rate_record(rate: Fraction) -> dict:
    return {"fraction": f"{rate.numerator}/{rate.denominator}", "float": float(rate)}


# --------------------------------------------------------------------------
# Source model


@dataclass(frozen=True)
class Row:
    index: int
    cls: int
    box: tuple[float, float, float, float]
    text: str


@dataclass
class LabelFile:
    name: str
    stem: str
    listed: Path
    target: Path
    raw: bytes
    sha256: str
    lines: list[str]
    trailing_newline: bool
    rows: list[Row]


@dataclass
class ImageRef:
    name: str
    stem: str
    listed: Path
    target: Path
    size: int
    sha256: str | None


@dataclass
class Identity:
    id: str
    base: str
    board: str
    cls: int
    normal_text: str
    lines: dict[str, tuple[int, ...]]
    max_residual: float

    @property
    def multiplicity(self) -> int:
        return len(self.lines[REFERENCE_VARIANT])

    def record(self) -> dict:
        return {
            "id": self.id,
            "base": self.base,
            "board": self.board,
            "class": self.cls,
            "multiplicity": self.multiplicity,
            "normal_text": self.normal_text,
            "lines": {v: list(self.lines[v]) for v in VARIANTS},
            "max_residual": self.max_residual,
        }


@dataclass
class SourceIndex:
    train_images: Path
    train_labels: Path
    names: tuple[str, ...]
    images: dict[str, ImageRef]
    labels: dict[str, LabelFile]
    groups: dict[str, dict[str, str]]
    identities: list[Identity]
    split: dict
    references: dict[str, dict]
    matching: dict
    hash_images: bool
    protected: list[Path] = field(default_factory=list)
    dev_images: dict[str, ImageRef] = field(default_factory=dict)
    dev_labels: dict[str, tuple[Path, Path, bytes]] = field(default_factory=dict)

    @property
    def nc(self) -> int:
        return len(self.names)


def parse_rows(lines: Sequence[str], nc: int, where: str) -> tuple[list[Row], list[dict]]:
    rows: list[Row] = []
    diags: list[dict] = []
    for i, line in enumerate(lines):
        fields = line.split()
        if not fields:
            diags.append({"code": "blank_line", "file": where, "line": i})
            continue
        if len(fields) != 5:
            diags.append({"code": "bad_columns", "file": where, "line": i, "columns": len(fields)})
            continue
        if not CLASS_RE.fullmatch(fields[0]):
            diags.append({"code": "bad_class", "file": where, "line": i, "value": fields[0]})
            continue
        cls = int(fields[0])
        if cls >= nc:
            diags.append({"code": "class_out_of_range", "file": where, "line": i, "class": cls, "nc": nc})
            continue
        try:
            x, y, w, h = (float(v) for v in fields[1:])
        except ValueError:
            diags.append({"code": "bad_number", "file": where, "line": i, "text": line})
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            diags.append({"code": "bad_number", "file": where, "line": i, "text": line})
            continue
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            diags.append({"code": "coordinate_out_of_range", "file": where, "line": i, "text": line})
            continue
        rows.append(Row(index=i, cls=cls, box=(x, y, w, h), text=line))
    return rows, diags


def load_split(paths: Sequence[Path | str]) -> tuple[dict, list[dict]]:
    """Read one or more split manifests; board lists must agree."""
    diags: list[dict] = []
    if not paths:
        raise FicsRemovalError("at least one split manifest is required", [{"code": "split_manifest_missing"}])
    records = []
    boards = None
    per_class = None
    per_class_differs: list[str] = []
    for p in paths:
        raw = Path(p).read_bytes()
        data = json.loads(raw.decode("utf-8"))
        rec = {**_dir_record(p), "sha256": sha256_bytes(raw), "seed": data.get("seed"),
               "split_unit": data.get("split_unit")}
        records.append(rec)
        try:
            these = {k: sorted(data[k]) for k in ("train_boards", "dev_boards", "test_boards")}
        except KeyError as exc:
            diags.append({"code": "split_manifest_incomplete", "manifest": str(p), "missing": str(exc)})
            continue
        if boards is None:
            boards = these
            per_class = data.get("per_class")
        else:
            if these != boards:
                diags.append({"code": "split_manifest_disagreement", "manifest": str(p)})
            other = data.get("per_class")
            if per_class is not None and other is not None and other != per_class:
                per_class_differs = sorted(
                    k for k in set(per_class) | set(other) if per_class.get(k) != other.get(k)
                )
    if boards is None:
        raise FicsRemovalError("no usable split manifest", diags)
    seen: dict[str, str] = {}
    for split_name in ("train_boards", "dev_boards", "test_boards"):
        for b in boards[split_name]:
            if b in seen:
                diags.append({"code": "split_overlap", "board": b, "splits": [seen[b], split_name]})
            seen[b] = split_name
    split = {
        "manifests": records,
        "train_boards": boards["train_boards"],
        "dev_boards": boards["dev_boards"],
        "test_boards": boards["test_boards"],
        "per_class_entries_differing_between_manifests": per_class_differs,
    }
    return split, diags


def _scan_pairs(images_dir: Path, labels_dir: Path, *, strict_names: bool, hash_images: bool,
                where: str) -> tuple[dict[str, ImageRef], dict[str, tuple[Path, Path, bytes]], list[dict]]:
    """List images and label files of one directory pair."""
    diags: list[dict] = []
    images: dict[str, ImageRef] = {}
    labels: dict[str, tuple[Path, Path, bytes]] = {}
    for d, kind in ((images_dir, "images"), (labels_dir, "labels")):
        if not Path(d).is_dir():
            raise FicsRemovalError(f"{where} {kind} directory not found: {d}",
                                   [{"code": "missing_directory", "path": str(d)}])
    for name in sorted(os.listdir(images_dir)):
        listed = _abs(Path(images_dir) / name)
        stem, suffix = os.path.splitext(name)
        if suffix.lower() not in IMAGE_SUFFIXES or (strict_names and not STEM_RE.match(stem)):
            diags.append({"code": "unexpected_entry", "split": where, "path": str(listed)})
            continue
        target = _real(listed)
        if not target.is_file():
            diags.append({"code": "broken_image_link", "split": where, "path": str(listed)})
            continue
        if stem in images:
            diags.append({"code": "duplicate_image_stem", "split": where, "stem": stem})
            continue
        images[stem] = ImageRef(name=name, stem=stem, listed=listed, target=target,
                                size=target.stat().st_size,
                                sha256=sha256_file(target) if hash_images else None)
    for name in sorted(os.listdir(labels_dir)):
        listed = _abs(Path(labels_dir) / name)
        stem, suffix = os.path.splitext(name)
        if suffix != ".txt" or (strict_names and not STEM_RE.match(stem)):
            diags.append({"code": "unexpected_entry", "split": where, "path": str(listed)})
            continue
        target = _real(listed)
        if not target.is_file():
            diags.append({"code": "broken_label_link", "split": where, "path": str(listed)})
            continue
        with open(listed, "rb") as fh:
            labels[stem] = (listed, target, fh.read())
    for stem in sorted(set(images) - set(labels)):
        diags.append({"code": "missing_label", "split": where, "stem": stem})
    for stem in sorted(set(labels) - set(images)):
        diags.append({"code": "missing_image", "split": where, "stem": stem})
    return images, labels, diags


def scan_reference(name: str, images_dir: Path | str, labels_dir: Path | str, boards: Sequence[str],
                   hash_images: bool) -> tuple[dict, list[dict]]:
    """Digest a clean reference split (DEV or TEST) without modifying it."""
    record, diags, _, _ = _scan_reference_files(name, images_dir, labels_dir, boards, hash_images)
    return record, diags


def _scan_reference_files(name: str, images_dir: Path | str, labels_dir: Path | str, boards: Sequence[str],
                          hash_images: bool):
    images, labels, diags = _scan_pairs(Path(images_dir), Path(labels_dir), strict_names=False,
                                        hash_images=hash_images, where=name)
    allowed = set(boards)
    present = set()
    rows = 0
    dup_files = 0
    for stem in sorted(set(images) | set(labels)):
        m = BOARD_RE.match(stem)
        board = m.group(1) if m else None
        present.add(board)
        if board not in allowed:
            diags.append({"code": "reference_board_outside_split", "split": name, "stem": stem, "board": board})
    for stem, (_, _, raw) in labels.items():
        lines = [ln for ln in raw.decode("utf-8").split("\n") if ln.strip()]
        rows += len(lines)
        if len(set(lines)) != len(lines):
            dup_files += 1
    record = {
        "images_dir": _dir_record(images_dir),
        "labels_dir": _dir_record(labels_dir),
        "n_images": len(images),
        "n_labels": len(labels),
        "rows": rows,
        "files_with_duplicate_rows": dup_files,
        "boards_present": sorted(b for b in present if b is not None),
        "label_set_sha256": set_digest((s, sha256_bytes(v[2])) for s, v in labels.items()),
        "image_set_sha256": set_digest(_image_row(i) for i in images.values()),
        "image_hashes": hash_images,
    }
    parents = {_real(images_dir), _real(labels_dir)}
    parents |= {i.target.parent for i in images.values()}
    parents |= {v[1].parent for v in labels.values()}
    record["_protected"] = sorted(str(p) for p in parents)
    return record, diags, images, labels


def _image_row(img: ImageRef) -> tuple:
    return (img.name, str(img.target), img.size, img.sha256 or "-")


def match_group(base: str, board: str, files: Mapping[str, LabelFile], *, tol: float, margin: float,
                duplicate_rows: str) -> tuple[list[Identity], list[dict], dict]:
    """Map every normal annotation to one line in each of the six copies."""
    diags: list[dict] = []
    stats = {"reordered_variants": [], "merged": []}
    normal = files[REFERENCE_VARIANT].rows
    n = len(normal)
    for v in VARIANTS:
        if len(files[v].rows) != n:
            diags.append({"code": "row_count_mismatch", "group": base, "variant": v,
                          "expected": n, "found": len(files[v].rows)})
    if diags:
        return [], diags, stats

    # Exact duplicates (same class, box within tol) form clusters; boxes that
    # are close but not identical make the identity ambiguous.
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if normal[i].cls != normal[j].cls:
                continue
            d = residual(normal[i].box, normal[j].box)
            if d <= tol:
                parent[find(j)] = find(i)
            elif d <= margin:
                diags.append({"code": "ambiguous_near_duplicate", "group": base, "variant": REFERENCE_VARIANT,
                              "lines": [normal[i].index, normal[j].index], "residual": d})
    clusters_map: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        clusters_map[find(i)].append(i)
    clusters = sorted(clusters_map.values(), key=lambda c: c[0])
    for cl in clusters:
        if len(cl) > 1:
            info = {"group": base, "lines": [normal[i].index for i in cl], "text": normal[cl[0]].text}
            if duplicate_rows == "merge":
                stats["merged"].append(info)
            else:
                diags.append({"code": "duplicate_rows", **info,
                              "hint": "exact duplicate annotations; --duplicate-rows merge "
                                      "(duplicate_rows='merge') treats them as one identity"})
    if diags:
        return [], diags, stats

    assigned: dict[str, dict[int, int]] = {v: {} for v in VARIANTS}
    lines_by_cluster: list[dict[str, tuple[int, ...]]] = [dict() for _ in clusters]
    res_by_cluster = [0.0 for _ in clusters]
    for v in VARIANTS:
        vrows = files[v].rows
        for ci, cl in enumerate(clusters):
            ref = normal[cl[0]]
            t = transform_box(v, ref.box)
            same = [(residual(t, r.box), r.index) for r in vrows if r.cls == ref.cls]
            exact = sorted(idx for d, idx in same if d <= tol)
            near = sorted((d, idx) for d, idx in same if tol < d <= margin)
            ident = {"group": base, "variant": v, "normal_lines": [normal[i].index for i in cl]}
            if near:
                diags.append({"code": "ambiguous_match", **ident,
                              "near_candidates": [{"line": idx, "residual": d} for d, idx in near]})
                continue
            if len(exact) != len(cl):
                if exact:
                    diags.append({"code": "multiplicity_mismatch", **ident, "expected": len(cl),
                                  "found_lines": exact})
                    continue
                cross = sorted((residual(t, r.box), r.index, r.cls) for r in vrows if r.cls != ref.cls)
                if cross and cross[0][0] <= tol:
                    diags.append({"code": "class_mismatch", **ident, "line": cross[0][1],
                                  "expected_class": ref.cls, "found_class": cross[0][2]})
                else:
                    best = min((d for d, _ in same), default=None)
                    diags.append({"code": "unmatched", **ident, "nearest_same_class_residual": best})
                continue
            for idx in exact:
                if idx in assigned[v]:
                    diags.append({"code": "ambiguous_assignment", **ident, "line": idx})
                assigned[v][idx] = ci
            lines_by_cluster[ci][v] = tuple(exact)
            res_by_cluster[ci] = max(res_by_cluster[ci], max(d for d, idx in same if d <= tol))
        if not diags:
            unclaimed = sorted(set(r.index for r in vrows) - set(assigned[v]))
            if unclaimed:
                diags.append({"code": "unmatched_variant_rows", "group": base, "variant": v, "lines": unclaimed})
    if diags:
        return [], diags, stats

    identities = []
    for ci, cl in enumerate(clusters):
        lines = lines_by_cluster[ci]
        idx = [normal[i].index for i in cl]
        identities.append(Identity(
            id=f"{base}#{'+'.join(str(i) for i in idx)}",
            base=base, board=board, cls=normal[cl[0]].cls, normal_text=normal[cl[0]].text,
            lines={v: lines[v] for v in VARIANTS}, max_residual=res_by_cluster[ci],
        ))
    for v in VARIANTS:
        if any(ident.lines[v] != ident.lines[REFERENCE_VARIANT] for ident in identities):
            stats["reordered_variants"].append(v)
    return identities, diags, stats


def scan_source(*, train_images: Path | str, train_labels: Path | str, split_manifests: Sequence[Path | str],
                references: Mapping[str, tuple[Path | str, Path | str]] | None = None,
                names: Sequence[str] = FICS_CLASS_NAMES, match_tol: float = DEFAULT_MATCH_TOL,
                ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN, duplicate_rows: str = "fail",
                hash_images: bool = False) -> SourceIndex:
    """Read the TRAIN split and reference splits; raise on any inconsistency."""
    if duplicate_rows not in DUPLICATE_POLICIES:
        raise FicsRemovalError(f"duplicate_rows must be one of {DUPLICATE_POLICIES}",
                               [{"code": "bad_duplicate_policy", "value": duplicate_rows}])
    if not (0 < match_tol and 2 * match_tol < ambiguity_margin):
        raise FicsRemovalError("require 0 < match_tol and 2 * match_tol < ambiguity_margin",
                               [{"code": "bad_tolerance", "match_tol": match_tol,
                                 "ambiguity_margin": ambiguity_margin}])
    names = tuple(names)
    split, diags = load_split(split_manifests)
    train_images, train_labels = Path(train_images), Path(train_labels)
    images, raw_labels, d = _scan_pairs(train_images, train_labels, strict_names=True,
                                        hash_images=hash_images, where="train")
    diags += d

    labels: dict[str, LabelFile] = {}
    for stem, (listed, target, raw) in raw_labels.items():
        try:
            lines, trailing = split_lines(raw)
        except UnicodeDecodeError:
            diags.append({"code": "label_not_utf8", "file": str(listed)})
            continue
        rows, d = parse_rows(lines, len(names), str(listed))
        diags += d
        labels[stem] = LabelFile(name=listed.name, stem=stem, listed=listed, target=target, raw=raw,
                                 sha256=sha256_bytes(raw), lines=lines, trailing_newline=trailing, rows=rows)

    groups: dict[str, dict[str, str]] = defaultdict(dict)
    boards_of: dict[str, str] = {}
    for stem in sorted(set(images) | set(labels)):
        m = STEM_RE.match(stem)
        groups[m.group("base")][m.group("variant")] = stem
        boards_of[m.group("base")] = m.group("board")
    train_boards = set(split["train_boards"])
    other_split = {b: s for s in ("dev_boards", "test_boards") for b in split[s]}
    for base in sorted(groups):
        board = boards_of[base]
        if board not in train_boards:
            diags.append({"code": "board_not_in_train_split", "group": base, "board": board,
                          "listed_in": other_split.get(board, "none")})
        missing = [v for v in VARIANTS if v not in groups[base]]
        if missing:
            diags.append({"code": "group_incomplete", "group": base, "missing_variants": missing})
    for board in sorted(train_boards - set(boards_of.values())):
        diags.append({"code": "train_board_absent", "board": board})

    refs: dict[str, dict] = {}
    protected: set[Path] = {_abs(train_images), _abs(train_labels), _real(train_images), _real(train_labels)}
    protected |= {i.target.parent for i in images.values()}
    protected |= {lf.target.parent for lf in labels.values()}
    protected |= {_abs(p).parent for p in split_manifests} | {_real(p).parent for p in split_manifests}
    board_lists = {"dev": split["dev_boards"], "test": split["test_boards"]}
    dev_images: dict[str, ImageRef] = {}
    dev_labels: dict[str, tuple[Path, Path, bytes]] = {}
    for ref_name, (ri, rl) in sorted((references or {}).items()):
        if ref_name not in board_lists:
            raise FicsRemovalError(f"unknown reference split {ref_name!r}", [{"code": "bad_reference", "name": ref_name}])
        record, d, ref_images, ref_labels = _scan_reference_files(ref_name, ri, rl, board_lists[ref_name],
                                                                  hash_images)
        if ref_name == "dev":
            dev_images, dev_labels = ref_images, ref_labels
        diags += d
        protected |= {Path(p) for p in record.pop("_protected")}
        protected |= {_abs(ri), _abs(rl)}
        refs[ref_name] = record

    if diags:
        raise FicsRemovalError("source validation failed", diags)

    identities: list[Identity] = []
    max_res = 0.0
    reordered_files = 0
    reordered_groups = 0
    merged: list[dict] = []
    for base in sorted(groups):
        files = {v: labels[groups[base][v]] for v in VARIANTS}
        ids, d, stats = match_group(base, boards_of[base], files, tol=match_tol, margin=ambiguity_margin,
                                    duplicate_rows=duplicate_rows)
        diags += d
        identities += ids
        max_res = max([max_res] + [i.max_residual for i in ids])
        reordered_files += len(stats["reordered_variants"])
        reordered_groups += bool(stats["reordered_variants"])
        merged += stats["merged"]
    if diags:
        raise FicsRemovalError("annotation identity is missing or ambiguous", diags)

    matching = {
        "variants": list(VARIANTS),
        "reference_variant": REFERENCE_VARIANT,
        "transforms": dict(TRANSFORM_FORMULAS),
        "match_tolerance": match_tol,
        "ambiguity_margin": ambiguity_margin,
        "duplicate_rows": duplicate_rows,
        "max_residual": max_res,
        "groups_with_reordered_lines": reordered_groups,
        "variant_files_with_reordered_lines": reordered_files,
        "merged_duplicate_rows": merged,
    }
    return SourceIndex(train_images=train_images, train_labels=train_labels, names=names, images=images,
                       labels=labels, groups=dict(groups), identities=identities, split=split, references=refs,
                       matching=matching, hash_images=hash_images, protected=sorted(protected),
                       dev_images=dev_images, dev_labels=dev_labels)


# --------------------------------------------------------------------------
# Selection and planning


def selection_key(seed: int, identity_id: str) -> str:
    return sha256_bytes(f"{SELECTION_DOMAIN}|{seed}|{identity_id}".encode("utf-8"))


def select_identities(identities: Sequence[Identity], rate: Fraction, seed: int) -> dict[int, list[str]]:
    """Per class, the floor(rate * n_k) identities with the smallest seeded key."""
    by_class: dict[int, list[str]] = defaultdict(list)
    for ident in identities:
        by_class[ident.cls].append(ident.id)
    selected: dict[int, list[str]] = {}
    for cls in sorted(by_class):
        ranked = sorted(by_class[cls], key=lambda i: (selection_key(seed, i), i))
        quota = math.floor(rate * len(ranked))
        selected[cls] = sorted(ranked[:quota])
    return selected


@dataclass
class FilePlan:
    stem: str
    out_bytes: bytes
    removed_lines: list[int]
    removed_ids: list[str]


@dataclass
class Plan:
    rate: Fraction
    seed: int
    selected: dict[int, list[str]]
    files: dict[str, FilePlan]
    per_class: dict[str, dict]
    totals: dict


def plan_condition(source: SourceIndex, rate: object, seed: object) -> Plan:
    rate = parse_rate(rate)
    seed = parse_seed(seed)
    selected = select_identities(source.identities, rate, seed)
    chosen = {i for ids in selected.values() for i in ids}
    by_id = {i.id: i for i in source.identities}
    removed: dict[str, list[int]] = defaultdict(list)
    removed_ids: dict[str, list[str]] = defaultdict(list)
    for ident_id in sorted(chosen):
        ident = by_id[ident_id]
        for v in VARIANTS:
            stem = source.groups[ident.base][v]
            removed[stem] += list(ident.lines[v])
            removed_ids[stem].append(ident_id)
    files: dict[str, FilePlan] = {}
    for stem, lf in sorted(source.labels.items()):
        drop = set(removed.get(stem, []))
        if len(drop) != len(removed.get(stem, [])):
            raise FicsRemovalError("a label line was selected twice", [{"code": "double_removal", "stem": stem}])
        kept = [ln for i, ln in enumerate(lf.lines) if i not in drop]
        files[stem] = FilePlan(stem=stem, out_bytes=join_lines(kept, lf.trailing_newline),
                               removed_lines=sorted(drop), removed_ids=sorted(removed_ids.get(stem, [])))

    per_class: dict[str, dict] = {}
    ids_per_class = Counter(i.cls for i in source.identities)
    rows_per_class: Counter = Counter()
    rows_removed: Counter = Counter()
    for ident in source.identities:
        rows_per_class[ident.cls] += ident.multiplicity * len(VARIANTS)
        if ident.id in chosen:
            rows_removed[ident.cls] += ident.multiplicity * len(VARIANTS)
    for cls in range(source.nc):
        n = ids_per_class.get(cls, 0)
        r = len(selected.get(cls, []))
        per_class[str(cls)] = {
            "name": source.names[cls],
            "identities": n,
            "selected": r,
            "kept": n - r,
            "rate_identities": (r / n) if n else 0.0,
            "rows_before": rows_per_class[cls],
            "rows_removed": rows_removed[cls],
            "rows_after": rows_per_class[cls] - rows_removed[cls],
        }
    n_ids = len(source.identities)
    n_rows = sum(len(lf.rows) for lf in source.labels.values())
    n_sel = len(chosen)
    n_rows_removed = sum(len(fp.removed_lines) for fp in files.values())
    if n_rows_removed != sum(rows_removed.values()):
        raise FicsRemovalError("row accounting mismatch", [{"code": "row_accounting"}])
    sel_frac = Fraction(n_sel, n_ids) if n_ids else Fraction(0)
    row_frac = Fraction(n_rows_removed, n_rows) if n_rows else Fraction(0)
    over = []
    if sel_frac > rate:
        over.append({"code": "identity_rate_exceeds_nominal", "realized": str(sel_frac), "nominal": str(rate)})
    if row_frac > MAX_TOTAL_RATE:
        over.append({"code": "row_rate_exceeds_cap", "realized": str(row_frac), "cap": str(MAX_TOTAL_RATE)})
    for cls, ids in selected.items():
        if Fraction(len(ids)) > rate * ids_per_class[cls]:
            over.append({"code": "class_rate_exceeds_nominal", "class": cls})
    if over:
        raise FicsRemovalError("removal exceeds the declared cap", over)
    totals = {
        "identities": n_ids,
        "selected": n_sel,
        "kept": n_ids - n_sel,
        "rate_identities": float(sel_frac),
        "rate_identities_fraction": f"{sel_frac.numerator}/{sel_frac.denominator}",
        "rows_before": n_rows,
        "rows_removed": n_rows_removed,
        "rows_after": n_rows - n_rows_removed,
        "rate_rows": float(row_frac),
        "rate_rows_fraction": f"{row_frac.numerator}/{row_frac.denominator}",
        "cap_total": float(MAX_TOTAL_RATE),
        "within_cap": True,
    }
    return Plan(rate=rate, seed=seed, selected=selected, files=files, per_class=per_class, totals=totals)


# --------------------------------------------------------------------------
# Manifest


def identities_table(source: SourceIndex) -> list[dict]:
    return [i.record() for i in source.identities]


def files_table(source: SourceIndex, plan: Plan) -> list[dict]:
    rows = []
    for stem in sorted(source.labels):
        lf = source.labels[stem]
        img = source.images[stem]
        fp = plan.files[stem]
        m = STEM_RE.match(stem)
        rows.append({
            "stem": stem,
            "base": m.group("base"),
            "board": m.group("board"),
            "variant": m.group("variant"),
            "image": {"name": img.name, "listed": str(img.listed), "target": str(img.target),
                      "size": img.size, "sha256": img.sha256},
            "label": {"name": lf.name, "listed": str(lf.listed), "target": str(lf.target),
                      "source_sha256": lf.sha256, "source_rows": len(lf.rows),
                      "out_sha256": sha256_bytes(fp.out_bytes),
                      "out_rows": len(lf.rows) - len(fp.removed_lines),
                      "removed_lines": fp.removed_lines, "removed_ids": fp.removed_ids},
        })
    return rows


def build_manifest(source: SourceIndex, plan: Plan, files_rows: list[dict], ident_rows: list[dict]) -> dict:
    emptied = [r for r in files_rows if r["label"]["source_rows"] > 0 and r["label"]["out_rows"] == 0]
    emptied_groups = sorted({r["base"] for r in emptied})
    return {
        "schema": SCHEMA,
        "builder": {"module": "gen_cpf_pcb.fics_removal", "version": BUILDER_VERSION,
                    "source_sha256": builder_sha256(), "python": platform.python_version()},
        "condition": {
            "rate": rate_record(plan.rate),
            "cap_total": rate_record(MAX_TOTAL_RATE),
            "seed": plan.seed,
            "stratify_by": "class",
            "unit": "source annotation identity (base crop, normal line index), propagated to six copies",
            "quota": "floor(rate * n_k) identities per class k",
            "selection": f"ascending sha256('{SELECTION_DOMAIN}|<seed>|<identity id>'), ties by id",
            "duplicate_rows": source.matching["duplicate_rows"],
        },
        "classes": {"nc": source.nc, "names": list(source.names)},
        "split": source.split,
        "source": {
            "images_dir": _dir_record(source.train_images),
            "labels_dir": _dir_record(source.train_labels),
            "n_groups": len(source.groups),
            "n_images": len(source.images),
            "n_label_files": len(source.labels),
            "label_set_sha256": set_digest((s, lf.sha256) for s, lf in source.labels.items()),
            "image_set_sha256": set_digest(_image_row(i) for i in source.images.values()),
            "image_hashes": source.hash_images,
            "empty_label_files": sum(1 for lf in source.labels.values() if not lf.rows),
        },
        "matching": source.matching,
        "identities": {
            "n": len(source.identities),
            "rows": sum(i.multiplicity for i in source.identities) * len(VARIANTS),
            "table": IDENTITIES_TABLE,
            "table_sha256": sha256_bytes(table_text(ident_rows).encode("utf-8")),
        },
        "removal": {
            "per_class": plan.per_class,
            "total": plan.totals,
            "selected_ids": sorted(i for ids in plan.selected.values() for i in ids),
        },
        "output": {
            "layout": {"images": "directory of per-file symlinks to the source image targets",
                       "labels": "directory of regular files; kept lines are byte-identical to the source",
                       "dev": "clean DEV mirror: dev/images symlinks, dev/labels byte copies",
                       "data_yaml": DATA_YAML},
            "n_images": len(files_rows),
            "n_label_files": len(files_rows),
            "label_set_sha256": set_digest((r["stem"], r["label"]["out_sha256"]) for r in files_rows),
            "image_set_sha256": set_digest((r["image"]["name"], r["image"]["target"]) for r in files_rows),
            "empty_label_files": sum(1 for r in files_rows if r["label"]["out_rows"] == 0),
            "label_files_emptied_by_removal": len(emptied),
            "groups_emptied_by_removal": len(emptied_groups),
            "files_table": FILES_TABLE,
            "files_table_sha256": sha256_bytes(table_text(files_rows).encode("utf-8")),
            "dev_mirror": _dev_mirror_record(source),
        },
        "reference_splits": source.references,
        "ultralytics_binding": ULTRALYTICS_BINDING,
    }


def _dev_mirror_record(source: SourceIndex) -> dict | None:
    """DEV copy inside the root: image symlinks and byte copies of the clean labels."""
    if "dev" not in source.references:
        return None
    return {
        "images": f"{DEV_MIRROR}/images",
        "labels": f"{DEV_MIRROR}/labels",
        "n_images": len(source.dev_images),
        "n_labels": len(source.dev_labels),
        "image_set_sha256": set_digest((i.name, str(i.target)) for i in source.dev_images.values()),
        "label_set_sha256": set_digest((s, sha256_bytes(v[2])) for s, v in source.dev_labels.items()),
        "equals": "reference_splits.dev.label_set_sha256",
        "purpose": "validation set private to this root, so its labels.cache is not shared or "
                   "written in the dataset tree",
    }


def _yaml_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def data_yaml_text(root: Path, manifest: dict) -> str:
    lines = [
        "# FICS TRAIN removal condition generated by gen_cpf_pcb.fics_removal; do not edit.",
        f"# rate {manifest['condition']['rate']['fraction']}, seed {manifest['condition']['seed']}",
        f"path: {_yaml_quote(str(_abs(root)))}",
        "train: images",
    ]
    if manifest["output"].get("dev_mirror"):
        lines.append(f"val: {manifest['output']['dev_mirror']['images']}")
    lines.append(f"nc: {manifest['classes']['nc']}")
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(manifest["classes"]["names"])]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Build and verify


def check_output_isolated(out_path: Path | str, protected: Iterable[Path], extra: Iterable[Path | str] = ()) -> None:
    out_abs = _abs(out_path)
    out_res = out_abs.resolve()
    diags = []
    for p in list(protected) + [Path(e) for e in extra]:
        for q in {_abs(p), _real(p)}:
            if out_abs == q or out_res == q or _within(out_abs, q) or _within(out_res, q) \
                    or _within(q, out_abs) or _within(q, out_res):
                diags.append({"code": "output_not_isolated", "output": str(out_abs), "protected": str(q)})
    if diags:
        raise FicsRemovalError("output path overlaps an input or protected directory", diags)


def _write_new(path: Path, data: bytes) -> None:
    with open(path, "xb") as fh:
        fh.write(data)


def source_fingerprint(source: SourceIndex) -> dict:
    """Re-read sources: label hashes, image targets/sizes and reference digests."""
    labels = {}
    for stem, lf in source.labels.items():
        with open(lf.listed, "rb") as fh:
            labels[stem] = sha256_bytes(fh.read())
    images = {stem: (str(_real(i.listed)), _real(i.listed).stat().st_size) for stem, i in source.images.items()}
    refs = {}
    for name, rec in source.references.items():
        r, _ = scan_reference(name, rec["images_dir"]["listed"], rec["labels_dir"]["listed"],
                              source.split[f"{name}_boards"], hash_images=False)
        refs[name] = (r["label_set_sha256"], r["n_images"], r["n_labels"])
    return {"labels": labels, "images": images, "references": refs}


def _expected_fingerprint(source: SourceIndex) -> dict:
    return {
        "labels": {s: lf.sha256 for s, lf in source.labels.items()},
        "images": {s: (str(i.target), i.size) for s, i in source.images.items()},
        "references": {n: (r["label_set_sha256"], r["n_images"], r["n_labels"])
                       for n, r in source.references.items()},
    }


def build_condition(source: SourceIndex, *, rate: object, seed: object, out_root: Path | str,
                    protect: Iterable[Path | str] = ()) -> dict:
    """Write one condition to a new root; refuse existing paths; verify before publishing."""
    out_root = _abs(out_root)
    staging = out_root.with_name(out_root.name + ".partial")
    check_output_isolated(out_root, source.protected, protect)
    for p in (out_root, staging):
        if os.path.lexists(p):
            raise FicsRemovalError(f"output path already exists: {p}", [{"code": "output_exists", "path": str(p)}])
    plan = plan_condition(source, rate, seed)
    files_rows = files_table(source, plan)
    ident_rows = identities_table(source)
    manifest = build_manifest(source, plan, files_rows, ident_rows)
    before = _expected_fingerprint(source)

    out_root.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(staging)
    os.mkdir(staging / "images")
    os.mkdir(staging / "labels")
    for stem in sorted(source.labels):
        img = source.images[stem]
        os.symlink(str(img.target), staging / "images" / img.name)
        _write_new(staging / "labels" / f"{stem}.txt", plan.files[stem].out_bytes)
    if manifest["output"]["dev_mirror"]:
        dev = staging / DEV_MIRROR
        os.mkdir(dev)
        os.mkdir(dev / "images")
        os.mkdir(dev / "labels")
        for stem in sorted(source.dev_labels):
            img = source.dev_images[stem]
            os.symlink(str(img.target), dev / "images" / img.name)
            _write_new(dev / "labels" / f"{stem}.txt", source.dev_labels[stem][2])
    _write_new(staging / FILES_TABLE, table_text(files_rows).encode("utf-8"))
    _write_new(staging / IDENTITIES_TABLE, table_text(ident_rows).encode("utf-8"))
    _write_new(staging / DATA_YAML, data_yaml_text(out_root, manifest).encode("utf-8"))
    _write_new(staging / MANIFEST_NAME, manifest_text(manifest).encode("utf-8"))

    verify_root(staging, final_root=out_root, fresh=True, deep=False)
    after = source_fingerprint(source)
    if after != before:
        raise FicsRemovalError(f"sources changed during the build; staging kept at {staging}",
                               [{"code": "source_changed"}])
    if os.path.lexists(out_root):
        raise FicsRemovalError(f"output path appeared during the build; staging kept at {staging}",
                               [{"code": "output_exists", "path": str(out_root)}])
    os.rename(staging, out_root)
    verify_root(out_root, fresh=True, deep=False, recheck_sources=False)
    return manifest


def _load_root(root: Path) -> tuple[dict, str, str]:
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    files_raw = (root / FILES_TABLE).read_text(encoding="utf-8")
    ident_raw = (root / IDENTITIES_TABLE).read_text(encoding="utf-8")
    return manifest, files_raw, ident_raw


def verify_root(root: Path | str, *, final_root: Path | str | None = None, fresh: bool = False,
                recheck_sources: bool = True, deep: bool = False) -> dict:
    """Check a built condition root against its manifest and, optionally, its sources.

    fresh: no cache file may exist yet (state right after the build).
    recheck_sources: re-hash the source labels and reference splits.
    deep: re-run the scan, matching and selection from the recorded inputs and
    compare the manifest and tables with the stored ones.
    """
    root = _abs(root)
    final_root = _abs(final_root) if final_root is not None else root
    diags: list[dict] = []
    warnings: list[dict] = []

    if root.is_symlink() or not root.is_dir():
        raise FicsRemovalError(f"not a condition root: {root}", [{"code": "root_not_directory", "path": str(root)}])
    for sub in ("images", "labels"):
        p = root / sub
        if p.is_symlink() or not p.is_dir():
            diags.append({"code": "layout_not_real_directory", "path": str(p)})
    if diags:
        raise FicsRemovalError("condition root layout is unsafe for label binding", diags)
    if (root / "images").resolve().parent != (root / "labels").resolve().parent:
        diags.append({"code": "binding_dirs_not_siblings", "root": str(root)})
    for name in sorted(os.listdir(root)):
        if name in OUTPUT_ENTRIES or name == DEV_MIRROR:
            continue
        if name.endswith(".cache"):
            (diags if fresh else warnings).append({"code": "cache_present", "path": str(root / name)})
        else:
            diags.append({"code": "unexpected_entry", "path": str(root / name)})
    for name in OUTPUT_ENTRIES:
        if not (root / name).exists():
            diags.append({"code": "missing_entry", "path": str(root / name)})
    if diags:
        raise FicsRemovalError("condition root is incomplete", diags)

    manifest, files_raw, ident_raw = _load_root(root)
    if manifest.get("schema") != SCHEMA:
        raise FicsRemovalError("unknown manifest schema", [{"code": "bad_schema", "found": manifest.get("schema")}])
    if sha256_bytes(files_raw.encode("utf-8")) != manifest["output"]["files_table_sha256"]:
        diags.append({"code": "files_table_hash_mismatch"})
    if sha256_bytes(ident_raw.encode("utf-8")) != manifest["identities"]["table_sha256"]:
        diags.append({"code": "identities_table_hash_mismatch"})
    rows = [json.loads(ln) for ln in files_raw.splitlines() if ln]

    expected_images = {r["image"]["name"] for r in rows}
    expected_labels = {f"{r['stem']}.txt" for r in rows}
    extra_i = sorted(set(os.listdir(root / "images")) - expected_images)
    extra_l = sorted(set(os.listdir(root / "labels")) - expected_labels)
    if extra_i or extra_l:
        diags.append({"code": "unexpected_output_files", "images": extra_i[:20], "labels": extra_l[:20]})

    root_res = root.resolve()
    removed_rows = 0
    selected_from_files: set[str] = set()
    for r in rows:
        stem = r["stem"]
        img_link = root / "images" / r["image"]["name"]
        lbl = root / "labels" / f"{stem}.txt"
        if not img_link.is_symlink():
            diags.append({"code": "image_not_symlink", "stem": stem})
        elif os.readlink(img_link) != r["image"]["target"]:
            diags.append({"code": "image_target_changed", "stem": stem})
        elif not img_link.is_file() or img_link.stat().st_size != r["image"]["size"]:
            diags.append({"code": "image_target_missing_or_resized", "stem": stem})
        if lbl.is_symlink() or not lbl.is_file():
            diags.append({"code": "label_not_regular_file", "stem": stem})
            continue
        data = lbl.read_bytes()
        if sha256_bytes(data) != r["label"]["out_sha256"]:
            diags.append({"code": "label_hash_mismatch", "stem": stem})
            continue
        lines, _ = split_lines(data)
        parsed, d = parse_rows(lines, manifest["classes"]["nc"], str(lbl))
        diags += d
        if len(parsed) != r["label"]["out_rows"]:
            diags.append({"code": "label_row_count_mismatch", "stem": stem})
        for base in (str(root), str(root_res)):
            got = ultralytics_label_path(os.path.join(base, "images", r["image"]["name"]))
            if got != os.path.join(base, "labels", f"{stem}.txt"):
                diags.append({"code": "binding_rule_mismatch", "stem": stem, "derived": got})
        removed_rows += len(r["label"]["removed_lines"])
        selected_from_files |= set(r["label"]["removed_ids"])
        if recheck_sources:
            with open(r["label"]["listed"], "rb") as fh:
                src = fh.read()
            if sha256_bytes(src) != r["label"]["source_sha256"]:
                diags.append({"code": "source_label_changed", "stem": stem})
                continue
            src_lines, trailing = split_lines(src)
            drop = set(r["label"]["removed_lines"])
            expect = join_lines([ln for i, ln in enumerate(src_lines) if i not in drop], trailing)
            if expect != data:
                diags.append({"code": "label_not_derived_from_source", "stem": stem})
    total = manifest["removal"]["total"]
    if removed_rows != total["rows_removed"]:
        diags.append({"code": "removed_rows_mismatch", "files": removed_rows, "manifest": total["rows_removed"]})
    if sorted(selected_from_files) != manifest["removal"]["selected_ids"]:
        diags.append({"code": "selected_ids_mismatch"})
    if set_digest((r["stem"], r["label"]["out_sha256"]) for r in rows) != manifest["output"]["label_set_sha256"]:
        diags.append({"code": "label_set_digest_mismatch"})
    if (root / DATA_YAML).read_text(encoding="utf-8") != data_yaml_text(final_root, manifest):
        diags.append({"code": "data_yaml_mismatch", "expected_root": str(final_root)})
    if Fraction(manifest["condition"]["rate"]["fraction"]) == 0:
        if any(r["label"]["out_sha256"] != r["label"]["source_sha256"] for r in rows):
            diags.append({"code": "zero_rate_labels_differ_from_source"})
    dm = manifest["output"].get("dev_mirror")
    if dm:
        _verify_dev_mirror(root, dm, fresh=fresh, diags=diags, warnings=warnings)
        ref = manifest["reference_splits"].get("dev", {})
        if dm["label_set_sha256"] != ref.get("label_set_sha256"):
            diags.append({"code": "dev_mirror_differs_from_reference"})
    elif os.path.lexists(root / DEV_MIRROR):
        diags.append({"code": "unexpected_entry", "path": str(root / DEV_MIRROR)})

    if recheck_sources:
        for name, rec in manifest["reference_splits"].items():
            fresh_rec, d = scan_reference(name, rec["images_dir"]["listed"], rec["labels_dir"]["listed"],
                                          manifest["split"][f"{name}_boards"], hash_images=rec["image_hashes"])
            diags += d
            for key in ("label_set_sha256", "image_set_sha256", "n_images", "n_labels"):
                if fresh_rec[key] != rec[key]:
                    diags.append({"code": "reference_split_changed", "split": name, "field": key})
    if deep and not diags:
        diags += _deep_compare(manifest, files_raw, ident_raw, warnings)
    if diags:
        raise FicsRemovalError(f"verification failed for {root}", diags)
    return {"status": "ok", "root": str(root), "deep": deep, "recheck_sources": recheck_sources,
            "warnings": warnings, "rate": manifest["condition"]["rate"]["fraction"],
            "seed": manifest["condition"]["seed"], "selected": total["selected"],
            "rows_removed": total["rows_removed"]}


def _verify_dev_mirror(root: Path, dm: dict, *, fresh: bool, diags: list[dict], warnings: list[dict]) -> None:
    dev = root / DEV_MIRROR
    for p in (dev, dev / "images", dev / "labels"):
        if p.is_symlink() or not p.is_dir():
            diags.append({"code": "layout_not_real_directory", "path": str(p)})
            return
    for name in sorted(os.listdir(dev)):
        if name in ("images", "labels"):
            continue
        if name.endswith(".cache"):
            (diags if fresh else warnings).append({"code": "cache_present", "path": str(dev / name)})
        else:
            diags.append({"code": "unexpected_entry", "path": str(dev / name)})
    root_res = root.resolve()
    img_rows, lbl_rows = [], []
    for name in sorted(os.listdir(dev / "images")):
        link = dev / "images" / name
        if not link.is_symlink() or not link.is_file():
            diags.append({"code": "dev_image_not_valid_symlink", "name": name})
            continue
        img_rows.append((name, os.readlink(link)))
        stem = os.path.splitext(name)[0]
        for base in (str(root), str(root_res)):
            got = ultralytics_label_path(os.path.join(base, DEV_MIRROR, "images", name))
            if got != os.path.join(base, DEV_MIRROR, "labels", f"{stem}.txt"):
                diags.append({"code": "binding_rule_mismatch", "dev_image": name, "derived": got})
        if not (dev / "labels" / f"{stem}.txt").is_file():
            diags.append({"code": "dev_label_missing", "name": name})
    for name in sorted(os.listdir(dev / "labels")):
        p = dev / "labels" / name
        if p.is_symlink() or not p.is_file() or not name.endswith(".txt"):
            diags.append({"code": "dev_label_not_regular_file", "name": name})
            continue
        lbl_rows.append((name[:-4], sha256_file(p)))
    if len(img_rows) != dm["n_images"] or len(lbl_rows) != dm["n_labels"]:
        diags.append({"code": "dev_mirror_count_mismatch", "images": len(img_rows), "labels": len(lbl_rows)})
    if set_digest(img_rows) != dm["image_set_sha256"]:
        diags.append({"code": "dev_mirror_images_changed"})
    if set_digest(lbl_rows) != dm["label_set_sha256"]:
        diags.append({"code": "dev_mirror_labels_changed"})


ENVIRONMENT_FIELDS = ("source_sha256", "python")


def _strip_builder(m: dict) -> dict:
    out = dict(m)
    out["builder"] = {k: v for k, v in m["builder"].items() if k not in ENVIRONMENT_FIELDS}
    return out


def _deep_compare(manifest: dict, files_raw: str, ident_raw: str, warnings: list[dict]) -> list[dict]:
    src = manifest["source"]
    source = scan_source(
        train_images=src["images_dir"]["listed"], train_labels=src["labels_dir"]["listed"],
        split_manifests=[m["listed"] for m in manifest["split"]["manifests"]],
        references={k: (v["images_dir"]["listed"], v["labels_dir"]["listed"])
                    for k, v in manifest["reference_splits"].items()},
        names=manifest["classes"]["names"], match_tol=manifest["matching"]["match_tolerance"],
        ambiguity_margin=manifest["matching"]["ambiguity_margin"],
        duplicate_rows=manifest["matching"]["duplicate_rows"], hash_images=src["image_hashes"])
    plan = plan_condition(source, Fraction(manifest["condition"]["rate"]["fraction"]), manifest["condition"]["seed"])
    files_rows = files_table(source, plan)
    ident_rows = identities_table(source)
    again = build_manifest(source, plan, files_rows, ident_rows)
    diags = []
    for key in ENVIRONMENT_FIELDS:
        if again["builder"][key] != manifest["builder"][key]:
            warnings.append({"code": "builder_environment_changed", "field": key,
                             "built": manifest["builder"][key], "now": again["builder"][key]})
    if manifest_text(_strip_builder(again)) != manifest_text(_strip_builder(manifest)):
        diags.append({"code": "deep_manifest_mismatch"})
    if table_text(files_rows) != files_raw:
        diags.append({"code": "deep_files_table_mismatch"})
    if table_text(ident_rows) != ident_raw:
        diags.append({"code": "deep_identities_table_mismatch"})
    return diags


def verify_pair(root_a: Path | str, root_b: Path | str) -> dict:
    """Cross-check two conditions built from the same source."""
    root_a, root_b = _abs(root_a), _abs(root_b)
    ma, fa, _ = _load_root(root_a)
    mb, fb, _ = _load_root(root_b)
    diags = []
    ra, rb = root_a.resolve(), root_b.resolve()
    if ra == rb or _within(ra, rb) or _within(rb, ra):
        diags.append({"code": "roots_not_disjoint"})
    for key, path in (("image_set", ("output", "image_set_sha256")), ("source_labels", ("source", "label_set_sha256")),
                      ("identities", ("identities", "table_sha256")), ("split", ("split",)),
                      ("references", ("reference_splits",)), ("matching", ("matching",)),
                      ("classes", ("classes",)), ("dev_mirror", ("output", "dev_mirror"))):
        va, vb = ma, mb
        for k in path:
            va, vb = va[k], vb[k]
        if va != vb:
            diags.append({"code": "pair_differs", "field": key})
    sel_a, sel_b = set(ma["removal"]["selected_ids"]), set(mb["removal"]["selected_ids"])
    qa, qb = Fraction(ma["condition"]["rate"]["fraction"]), Fraction(mb["condition"]["rate"]["fraction"])
    nested = None
    if ma["condition"]["seed"] == mb["condition"]["seed"] or min(qa, qb) == 0:
        low, high = (sel_a, sel_b) if qa <= qb else (sel_b, sel_a)
        nested = low <= high
        if not nested:
            diags.append({"code": "selection_not_nested"})
    if diags:
        raise FicsRemovalError("pair verification failed", diags)
    return {"status": "ok", "roots": [str(root_a), str(root_b)],
            "rates": [ma["condition"]["rate"]["fraction"], mb["condition"]["rate"]["fraction"]],
            "selected": [len(sel_a), len(sel_b)], "nested_selection": nested,
            "cache_files": [str(root_a / "labels.cache"), str(root_b / "labels.cache")],
            "val_cache_files": [str(root_a / DEV_MIRROR / "labels.cache"),
                                str(root_b / DEV_MIRROR / "labels.cache")]}


# --------------------------------------------------------------------------
# Command line


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--train-images", required=True, type=Path)
    p.add_argument("--train-labels", required=True, type=Path)
    p.add_argument("--split-manifest", required=True, action="append", type=Path,
                   help="split v3 manifest; repeat to cross-check copies (board lists must agree)")
    p.add_argument("--dev-images", required=True, type=Path)
    p.add_argument("--dev-labels", required=True, type=Path)
    p.add_argument("--test-images", required=True, type=Path)
    p.add_argument("--test-labels", required=True, type=Path)
    p.add_argument("--names", default=",".join(FICS_CLASS_NAMES), help="comma-separated class names in id order")
    p.add_argument("--duplicate-rows", choices=DUPLICATE_POLICIES, default="fail")
    p.add_argument("--match-tol", type=float, default=DEFAULT_MATCH_TOL)
    p.add_argument("--ambiguity-margin", type=float, default=DEFAULT_AMBIGUITY_MARGIN)
    p.add_argument("--hash-images", action="store_true", help="also record sha256 of every image")
    p.add_argument("--rate", required=True)
    p.add_argument("--seed", required=True)


def _scan_from_args(a: argparse.Namespace) -> SourceIndex:
    return scan_source(
        train_images=a.train_images, train_labels=a.train_labels, split_manifests=a.split_manifest,
        references={"dev": (a.dev_images, a.dev_labels), "test": (a.test_images, a.test_labels)},
        names=[n.strip() for n in a.names.split(",") if n.strip()], match_tol=a.match_tol,
        ambiguity_margin=a.ambiguity_margin, duplicate_rows=a.duplicate_rows, hash_images=a.hash_images)


def _summary(manifest: dict) -> dict:
    return {
        "rate": manifest["condition"]["rate"]["fraction"],
        "seed": manifest["condition"]["seed"],
        "duplicate_rows": manifest["condition"]["duplicate_rows"],
        "groups": manifest["source"]["n_groups"],
        "images": manifest["source"]["n_images"],
        "identities": manifest["identities"]["n"],
        "selected": manifest["removal"]["total"]["selected"],
        "rate_identities": manifest["removal"]["total"]["rate_identities"],
        "rows_removed": manifest["removal"]["total"]["rows_removed"],
        "rate_rows": manifest["removal"]["total"]["rate_rows"],
        "per_class_selected": {v["name"]: [v["selected"], v["identities"]]
                               for v in manifest["removal"]["per_class"].values()},
        "max_residual": manifest["matching"]["max_residual"],
        "groups_with_reordered_lines": manifest["matching"]["groups_with_reordered_lines"],
        "merged_duplicate_rows": len(manifest["matching"]["merged_duplicate_rows"]),
        "label_files_emptied_by_removal": manifest["output"]["label_files_emptied_by_removal"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.fics_removal", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="read-only scan and selection; writes only the --report file")
    _add_source_args(p_plan)
    p_plan.add_argument("--report", required=True, type=Path)
    p_build = sub.add_parser("build", help="write one condition to a new root")
    _add_source_args(p_build)
    p_build.add_argument("--out", required=True, type=Path)
    p_build.add_argument("--protect", action="append", default=[], type=Path,
                         help="extra directory the output may not overlap (repeatable)")
    p_verify = sub.add_parser("verify", help="verify one root, or two roots as a pair")
    p_verify.add_argument("roots", nargs="+", type=Path)
    p_verify.add_argument("--shallow", action="store_true", help="skip the deep reproduction")
    p_verify.add_argument("--fresh", action="store_true", help="fail if a cache file exists")
    a = parser.parse_args(argv)

    try:
        if a.cmd == "plan":
            report_path = _abs(a.report)
            if os.path.lexists(report_path):
                raise FicsRemovalError(f"report exists: {report_path}", [{"code": "output_exists"}])
            inputs = [a.train_images, a.train_labels, a.dev_images, a.dev_labels, a.test_images, a.test_labels]
            check_output_isolated(report_path, [Path(p) for p in inputs] + [p.parent for p in a.split_manifest])
            try:
                source = _scan_from_args(a)
                check_output_isolated(report_path, source.protected)
                plan = plan_condition(source, a.rate, a.seed)
                manifest = build_manifest(source, plan, files_table(source, plan), identities_table(source))
                result = {"status": "ok", "dry_run": True, "summary": _summary(manifest), "manifest": manifest}
            except FicsRemovalError as exc:
                if not any(d.get("code") == "output_not_isolated" for d in exc.diagnostics):
                    result = {"dry_run": True, **exc.report()}
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    _write_new(report_path, manifest_text(result).encode("utf-8"))
                raise
            report_path.parent.mkdir(parents=True, exist_ok=True)
            _write_new(report_path, manifest_text(result).encode("utf-8"))
            print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
        elif a.cmd == "build":
            source = _scan_from_args(a)
            manifest = build_condition(source, rate=a.rate, seed=a.seed, out_root=a.out, protect=a.protect)
            print(json.dumps({"status": "ok", "root": str(_abs(a.out)), **_summary(manifest)},
                             indent=2, ensure_ascii=False))
        else:
            if len(a.roots) > 2:
                parser.error("verify takes one or two roots")
            out = [verify_root(r, fresh=a.fresh, deep=not a.shallow) for r in a.roots]
            if len(a.roots) == 2:
                out.append(verify_pair(*a.roots))
            print(json.dumps(out, indent=2, ensure_ascii=False))
    except FicsRemovalError as exc:
        print(json.dumps(exc.report(limit=200), indent=2, ensure_ascii=False), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
