"""Post-NMS predictions of the frozen six-checkpoint cohort on the DSLR TEST tiles.

This command is separate from the TRAIN collector. It accepts only a TEST tile
root whose ``manifest.json`` matches a pinned sha256, takes no ground truth (it
does not import the GT or metric modules and has no GT argument) and writes one
record per tile, with or without detections, for one model of the cohort. The
tested pieces of ``dslr_collect`` are reused unchanged: configuration and its
float32 floor rule, tile reading with both hashes, response normalization and
the backend NMS time-limit guard. ``dslr_collect.collect`` keeps refusing TEST.

Checks before the first detector call: TEST partition, ``verify_root`` of the
tile root against the split (tables, hash of every PNG, names), the cohort
manifest against its pinned sha256 and its own internal hashes, the checkpoint
file against the cohort sha256, the detector names (class 2 must be ``ic``)
and the checkpoint's recorded training data against the cohort entry.

Every record keeps all classes after the backend NMS, so the detector ceiling
(``max_det``) is recorded with the saturated tiles; the evaluator selects IC
after NMS. Outputs are written to ``<out>.partial`` and renamed after
verification; an existing output or staging directory is refused, so a
partial or interrupted collection is never reused. ``verify-set`` requires the
six cohort labels exactly once, one ``set_id``, and identical tiles,
configuration, backend, names, conventions and code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Sequence

import numpy as np

from . import dslr_collect as dc
from .dslr_source import (
    DslrSourceError,
    absolute,
    canonical_json,
    check_output_isolated,
    resolved_target,
    sha256_file,
    write_new_file,
)
from .dslr_tiles import TILE, TILES_SCHEMA, verify_root

PREDICTIONS_SCHEMA = "gen-cpf-pcb/dslr-test-predictions/1"
COHORT_SCHEMA = "gen-cpf-pcb-eval-checkpoints-v1"
COHORT_LABELS = ("T0", "T25", "S0-Fixo", "S0-CPF", "S25-Fixo", "S25-CPF")
COHORT_ROLES = {"T0": ("0", "teacher"), "T25": ("25", "teacher"),
                "S0-Fixo": ("0", "fixed"), "S0-CPF": ("0", "cpf"),
                "S25-Fixo": ("25", "fixed"), "S25-CPF": ("25", "cpf")}
IC_CLASS = 2
IC_NAME = "ic"
PREDICTION_ENTRIES = ("manifest.json", "predictions.jsonl")
SET_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
HEX64 = re.compile(r"[0-9a-f]{64}")
SOURCE_FILES = ("dslr_test_collect.py", "dslr_collect.py", "ultralytics_detector.py",
                "dslr_tiles.py", "dslr_source.py", "dslr_split.py")
SET_KEYS = ("set_id", "cohort", "tiles", "config", "backend", "names", "ic", "ceiling",
            "conventions", "code")
CONVENTIONS = dict(dc.CONVENTIONS, ceiling="max_det_effective is the detector ceiling for all "
                   "classes together, applied by the backend after NMS",
                   ic="class index 2, whose name must be 'ic'")


class EvalCollectError(dc.CollectorError):
    """Refused TEST input, cohort or checkpoint, or failed verification."""



# ---------------------------------------------------------------- cohort


def load_cohort(path: Path, expected_sha256: str) -> dict:
    """The frozen cohort manifest, checked against its pinned sha256 and itself."""
    path = absolute(path)
    try:
        sha = sha256_file(path)
    except OSError as exc:
        raise EvalCollectError("cohort manifest unreadable",
                                 [{"kind": "cohort_unreadable", "error": str(exc)}]) from None
    if sha != expected_sha256:
        raise EvalCollectError("cohort manifest is not the frozen one",
                                 [{"kind": "cohort_not_frozen", "found": sha,
                                   "expected": expected_sha256}])
    data = json.loads(path.read_text("utf-8"))
    if not isinstance(data, dict) or data.get("schema") != COHORT_SCHEMA or \
            not isinstance(data.get("cohort"), dict) or \
            sorted(data["cohort"]) != sorted(COHORT_LABELS):
        raise EvalCollectError("unexpected cohort manifest", [{"kind": "invalid_cohort"}])
    models, problems = {}, []
    for label in COHORT_LABELS:
        entry = data["cohort"][label]
        ckpt, sha_ckpt = entry.get("checkpoint"), entry.get("sha256")
        files = entry.get("file_sha256")
        yamls = [k for k in files if k.endswith(".yaml") and not k.endswith("/args.yaml")] \
            if isinstance(files, dict) else []
        if not isinstance(ckpt, str) or not isinstance(sha_ckpt, str) or \
                not HEX64.fullmatch(sha_ckpt) or not isinstance(files, dict) or \
                files.get(ckpt) != sha_ckpt or len(yamls) != 1:
            problems.append({"kind": "invalid_cohort_entry", "model": label})
            continue
        condition, role = COHORT_ROLES[label]
        models[label] = {"label": label, "checkpoint": ckpt, "sha256": sha_ckpt,
                         "train_data": yamls[0], "condition": condition, "role": role}
    if not problems and len({m["sha256"] for m in models.values()}) != len(models):
        problems.append({"kind": "cohort_checkpoints_repeat"})
    if problems:
        raise EvalCollectError("invalid cohort manifest", problems)
    return {"sha256": sha, "schema": COHORT_SCHEMA, "path": str(path), "models": models}


def train_data_matches(found, expected_relative: str) -> bool:
    """``found`` (checkpoint train_args.data) ends with the cohort's relative path."""
    if not isinstance(found, str) or not found:
        return False
    found_parts = PurePosixPath(found.replace("\\", "/")).parts
    want = PurePosixPath(expected_relative).parts
    return len(found_parts) >= len(want) and found_parts[-len(want):] == want


# ---------------------------------------------------------------- tiles


def load_test_tiles(tiles_root: Path, split_path: Path, expected_manifest_sha256: str
                    ) -> tuple[list[dc.TileRef], dict]:
    """Verified TEST tiles in table order, and the provenance record."""
    root = absolute(tiles_root)
    path = root / "manifest.json"
    try:
        sha = sha256_file(path)
    except OSError as exc:
        raise EvalCollectError("tiles manifest unreadable",
                                 [{"kind": "invalid_tiles_root", "error": str(exc)}]) from None
    if sha != expected_manifest_sha256:
        raise EvalCollectError("tiles manifest is not the frozen one",
                                 [{"kind": "tiles_manifest_not_frozen", "found": sha,
                                   "expected": expected_manifest_sha256}])
    try:
        manifest = json.loads(path.read_text("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        manifest = None
    if not isinstance(manifest, dict) or manifest.get("schema") != TILES_SCHEMA:
        raise EvalCollectError("not a tile root", [{"kind": "invalid_tiles_root"}])
    if manifest.get("partition") != "test":
        raise EvalCollectError("only the TEST tile root is evaluated",
                                 [{"kind": "not_test_partition",
                                   "partition": repr(manifest.get("partition"))}])
    report = verify_root(root, deep=False, split_path=split_path)
    rows = [json.loads(line) for line in (root / "tiles.jsonl").read_text("ascii").splitlines()]
    tiles = [dc.tile_ref(root, row) for row in rows]
    provenance = {
        "partition": "test",
        "manifest_sha256": sha,
        "tiles_table_sha256": manifest["tables"]["tiles.jsonl"]["sha256"],
        "captures_table_sha256": manifest["tables"]["captures.jsonl"]["sha256"],
        "split_sha256": report["split_sha256"],
        "assignment_digest": manifest["split"]["assignment_digest"],
        "image_set_sha256": manifest["image_set_sha256"],
        "pixel_set_sha256": manifest["pixel_set_sha256"],
        "tiles": len(tiles),
        "captures": manifest["tables"]["captures.jsonl"]["rows"],
    }
    return tiles, provenance


# ---------------------------------------------------------------- collection


def _empty_counts(names: dict[int, str]) -> dict:
    return {"tiles": 0, "tiles_with_candidates": 0, "tiles_without_candidates": 0,
            "candidates": 0, "saturated_tiles": 0, "zero_area_candidates": 0,
            "candidates_by_class": {str(k): 0 for k in names}, "ic_candidates": 0,
            "tiles_with_ic": 0, "ic_in_saturated_tiles": 0, "max_candidates_per_tile": 0,
            "max_ic_per_tile": 0}


def _count(counts: dict, cands: list[dict], max_det: int) -> None:
    n_ic = 0
    for cand in cands:
        counts["candidates_by_class"][str(cand["class"])] += 1
        x1, y1, x2, y2 = cand["box"]
        counts["zero_area_candidates"] += (x2 - x1) * (y2 - y1) == 0
        n_ic += cand["class"] == IC_CLASS
    saturated = len(cands) == max_det
    counts["tiles"] += 1
    counts["candidates"] += len(cands)
    counts["tiles_with_candidates"] += bool(cands)
    counts["tiles_without_candidates"] += not cands
    counts["saturated_tiles"] += saturated
    counts["ic_candidates"] += n_ic
    counts["tiles_with_ic"] += n_ic > 0
    counts["ic_in_saturated_tiles"] += n_ic if saturated else 0
    counts["max_candidates_per_tile"] = max(counts["max_candidates_per_tile"], len(cands))
    counts["max_ic_per_tile"] = max(counts["max_ic_per_tile"], n_ic)


def code_record() -> dict:
    here = Path(__file__).resolve().parent
    return {"module": "gen_cpf_pcb.dslr_test_collect",
            "source_sha256": {n: sha256_file(here / n) for n in SOURCE_FILES},
            "python": sys.version.split()[0], "numpy": np.__version__}


def check_set_id(set_id) -> str:
    if not isinstance(set_id, str) or not SET_ID_RE.fullmatch(set_id):
        raise EvalCollectError("set id must match [A-Za-z0-9][A-Za-z0-9_.-]{0,63}",
                                 [{"kind": "invalid_set_id", "value": repr(set_id)}])
    return set_id


def collect_test(tiles_root: Path, split_path: Path, expected_tiles_manifest_sha256: str,
                 cohort_path: Path, cohort_sha256: str, model: str, checkpoint: Path,
                 detector: dc.Detector, config: dc.CollectionConfig, set_id: str, out: Path,
                 protect: Sequence[Path] = ()) -> dict:
    """Run one cohort model on every TEST tile and publish a verified predictions root."""
    config.validate()
    check_set_id(set_id)
    cohort = load_cohort(cohort_path, cohort_sha256)
    entry = cohort["models"].get(model)
    if entry is None:
        raise EvalCollectError("model is not in the cohort",
                                 [{"kind": "unknown_model", "model": repr(model)}])
    tiles, provenance = load_test_tiles(tiles_root, split_path, expected_tiles_manifest_sha256)
    checkpoint = absolute(checkpoint)
    if not checkpoint.is_file():
        raise EvalCollectError("checkpoint not found", [{"kind": "checkpoint_missing",
                                                           "path": str(checkpoint)}])
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != entry["sha256"]:
        raise EvalCollectError("checkpoint differs from the cohort entry",
                                 [{"kind": "checkpoint_differs_from_cohort", "model": model,
                                   "found": checkpoint_sha, "expected": entry["sha256"]}])
    describe = detector.describe()
    names = dc._names(describe)
    if names.get(IC_CLASS) != IC_NAME:
        raise EvalCollectError("detector class 2 is not 'ic'",
                                 [{"kind": "class_name_mismatch",
                                   "found": repr(names.get(IC_CLASS))}])
    max_det = describe.get("max_det_effective")
    if isinstance(max_det, bool) or not isinstance(max_det, int) or max_det < 1 or \
            (config.max_det is not None and max_det != config.max_det):
        raise EvalCollectError("detector max_det differs from the configuration",
                                 [{"kind": "max_det_mismatch", "detector": repr(max_det)}])
    floor32 = np.float32(config.conf_floor)
    if describe.get("conf_floor_float32") != float(floor32):
        raise EvalCollectError("detector floor differs from the configuration",
                                 [{"kind": "floor_mismatch"}])
    train_data = (describe.get("checkpoint_meta") or {}).get("train_data")
    if not train_data_matches(train_data, entry["train_data"]):
        raise EvalCollectError("checkpoint was not trained on the cohort's data",
                                 [{"kind": "train_data_mismatch", "model": model,
                                   "expected": entry["train_data"], "found": repr(train_data)}])
    staging = dc.staging_path(out)
    protected = [absolute(tiles_root), absolute(split_path), checkpoint, absolute(cohort_path),
                 *map(Path, protect)]
    problems = check_output_isolated(out, protected)
    problems += [dict(p, kind="staging_" + p["kind"])
                 for p in check_output_isolated(staging, protected)]
    if problems:
        raise EvalCollectError("refused output root", problems)
    os.mkdir(staging)
    watcher = dc._BackendWarnings()
    logger = logging.getLogger(dc.BACKEND_LOGGER)
    logger.addHandler(watcher)
    counts = _empty_counts(names)
    cand_hash, table_hash = hashlib.sha256(), hashlib.sha256()
    try:
        with open(staging / "predictions.jsonl", "xb") as table:
            for start in range(0, len(tiles), config.batch):
                batch = tiles[start:start + config.batch]
                images = [dc.read_tile(tile) for tile in batch]
                responses = list(detector.predict_batch(images))
                if any(dc.NMS_TIME_LIMIT_TEXT in m for m in watcher.messages):
                    raise EvalCollectError("backend NMS time limit exceeded; tiles of the "
                                             "batch may be missing detections",
                                             [{"kind": "nms_time_limit", "batch_start": start,
                                               "messages": watcher.messages[-3:]}])
                by_path: dict[str, dc.RawDetections] = {}
                for response in responses:
                    key = str(response.path)
                    if key in by_path:
                        raise EvalCollectError("duplicated response",
                                                 [{"kind": "duplicate_response", "path": key}])
                    by_path[key] = response
                expected = {str(t.path) for t in batch}
                if set(by_path) != expected:
                    raise EvalCollectError("responses do not match the batch", [{
                        "kind": "response_mismatch", "batch_start": start,
                        "missing": sorted(expected - set(by_path))[:5],
                        "unknown": sorted(set(by_path) - expected)[:5]}])
                for tile in batch:
                    cands = dc.normalize(by_path[str(tile.path)], tile, floor32, len(names),
                                         max_det)
                    record = {"tile": tile.tile, "file": tile.file,
                              "file_sha256": tile.file_sha256, "n": len(cands),
                              "saturated": len(cands) == max_det, "candidates": cands}
                    data = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                            ).encode("ascii")
                    table.write(data)
                    table_hash.update(data)
                    for cand in cands:
                        cand_hash.update(dc.candidate_line(cand).encode("ascii"))
                    _count(counts, cands, max_det)
    except DslrSourceError as exc:
        raise EvalCollectError(f"{exc}; partial output left at {staging} (never reused)",
                                 exc.diagnostics) from None
    except Exception as exc:
        raise EvalCollectError(f"collection failed; partial output left at {staging} "
                                 f"(never reused)",
                                 [{"kind": "collection_error",
                                   "error": f"{type(exc).__name__}: {exc}"}]) from exc
    finally:
        logger.removeHandler(watcher)
    manifest = {
        "schema": PREDICTIONS_SCHEMA,
        "set_id": set_id,
        "model": {"label": model, "condition": entry["condition"], "role": entry["role"],
                  "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha,
                  "checkpoint_bytes": checkpoint.stat().st_size,
                  "cohort_checkpoint": entry["checkpoint"],
                  "expected_train_data": entry["train_data"],
                  "checkpoint_meta": describe.get("checkpoint_meta")},
        "cohort": {"sha256": cohort["sha256"], "schema": cohort["schema"],
                   "labels": list(COHORT_LABELS)},
        "tiles": provenance,
        "config": config.record(),
        "backend": {k: v for k, v in describe.items() if k not in ("names", "checkpoint_meta")},
        "names": {str(k): v for k, v in names.items()},
        "ic": {"class": IC_CLASS, "name": IC_NAME},
        "ceiling": {"max_det_effective": max_det,
                    "saturated": "number of candidates of all classes == max_det_effective"},
        "conventions": CONVENTIONS,
        "counts": counts,
        "tables": {"predictions.jsonl": {"sha256": table_hash.hexdigest(),
                                         "rows": counts["tiles"]}},
        "candidates_sha256": cand_hash.hexdigest(),
        "code": code_record(),
    }
    write_new_file(staging / "manifest.json", canonical_json(manifest).encode("ascii"))
    report = verify_predictions(staging, tiles_root, split_path, expected_tiles_manifest_sha256,
                                cohort_path, cohort_sha256, checkpoint=checkpoint)
    final = resolved_target(out)
    if os.path.lexists(final):
        raise EvalCollectError(f"output appeared during collection; output left at {staging}",
                                 [{"kind": "output_exists", "path": str(final)}])
    os.rename(staging, final)
    report["root"] = str(final)
    return report


# ---------------------------------------------------------------- verification


def read_predictions(root: Path) -> tuple[dict, list[dict]]:
    """Internal verification of a predictions root; no tile root is needed."""
    root = absolute(root)
    try:
        entries = sorted(os.listdir(root))
    except OSError as exc:
        raise EvalCollectError("predictions root unreadable",
                                 [{"kind": "invalid_predictions_root",
                                   "error": str(exc)}]) from None
    if entries != sorted(PREDICTION_ENTRIES):
        raise EvalCollectError("unexpected predictions entries",
                                 [{"kind": "prediction_entries", "found": entries}])
    try:
        manifest = json.loads((root / "manifest.json").read_text("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        manifest = None
    if not isinstance(manifest, dict) or manifest.get("schema") != PREDICTIONS_SCHEMA:
        raise EvalCollectError("not a predictions manifest",
                                 [{"kind": "invalid_predictions_manifest"}])
    if sha256_file(root / "predictions.jsonl") != \
            manifest["tables"]["predictions.jsonl"]["sha256"]:
        raise EvalCollectError("predictions table differs from the manifest",
                                 [{"kind": "predictions_hash"}])
    names = {int(k): v for k, v in manifest["names"].items()}
    problems = []
    if names.get(IC_CLASS) != IC_NAME or manifest.get("ic") != {"class": IC_CLASS,
                                                                "name": IC_NAME}:
        problems.append({"kind": "class_name_mismatch"})
    floor32 = np.float32(manifest["config"]["conf_floor_float32"])
    max_det = manifest["ceiling"]["max_det_effective"]
    if max_det != manifest["backend"].get("max_det_effective"):
        problems.append({"kind": "ceiling_differs"})
    records = [json.loads(line) for line in
               (root / "predictions.jsonl").read_text("ascii").splitlines()]
    cand_hash = hashlib.sha256()
    counts = _empty_counts(names)
    for record in records:
        tile, cands = record.get("tile"), record.get("candidates")
        if not isinstance(tile, str) or record.get("file") != f"images/{tile}.png" or \
                not isinstance(cands, list) or record.get("n") != len(cands) or \
                record.get("saturated") != (len(cands) == max_det) or len(cands) > max_det:
            problems.append({"kind": "tile_record", "tile": repr(tile)})
            continue
        bad_tile = False
        for k, cand in enumerate(cands):
            bad = dc.check_candidate(cand, floor32, len(names), TILE)
            if bad or cand.get("id") != f"{tile}#{k:04d}" or set(cand) != {
                    "id", "class", "score", "box"}:
                problems.append({"kind": "invalid_candidate", "tile": tile, "index": k,
                                 "fields": bad})
                bad_tile = True
                break
            cand_hash.update(dc.candidate_line(cand).encode("ascii"))
        if bad_tile:
            continue
        if [dc.sort_key(c) for c in cands] != sorted(dc.sort_key(c) for c in cands):
            problems.append({"kind": "candidate_order", "tile": tile})
        _count(counts, cands, max_det)
    tiles_listed = [r.get("tile") for r in records]
    if len(set(tiles_listed)) != len(tiles_listed):
        problems.append({"kind": "duplicate_tile"})
    if len(records) != manifest["tables"]["predictions.jsonl"]["rows"] or \
            len(records) != manifest["tiles"]["tiles"]:
        problems.append({"kind": "tile_count"})
    if not problems:
        if counts != manifest["counts"]:
            problems.append({"kind": "counts_differ"})
        if cand_hash.hexdigest() != manifest["candidates_sha256"]:
            problems.append({"kind": "candidates_hash"})
    if problems:
        raise EvalCollectError(f"predictions verification failed: {len(problems)} "
                                 f"problem(s)", problems)
    return manifest, records


def check_against_cohort(manifest: dict, cohort: dict) -> list[dict]:
    problems = []
    label = manifest["model"]["label"]
    entry = cohort["models"].get(label)
    if manifest["cohort"]["sha256"] != cohort["sha256"]:
        problems.append({"kind": "cohort_differs", "model": label})
    if entry is None:
        problems.append({"kind": "unknown_model", "model": repr(label)})
    elif manifest["model"]["checkpoint_sha256"] != entry["sha256"] or \
            (manifest["model"]["condition"], manifest["model"]["role"]) != \
            (entry["condition"], entry["role"]) or \
            not train_data_matches((manifest["model"]["checkpoint_meta"] or {})
                                   .get("train_data"), entry["train_data"]):
        problems.append({"kind": "model_differs_from_cohort", "model": label})
    return problems


def verify_predictions(root: Path, tiles_root: Path, split_path: Path,
                       expected_tiles_manifest_sha256: str, cohort_path: Path,
                       cohort_sha256: str, checkpoint: Path | None = None) -> dict:
    """A predictions root against the TEST tile root, the cohort and the checkpoint."""
    manifest, records = read_predictions(root)
    tiles, provenance = load_test_tiles(tiles_root, split_path, expected_tiles_manifest_sha256)
    cohort = load_cohort(cohort_path, cohort_sha256)
    problems = check_against_cohort(manifest, cohort)
    if provenance != manifest["tiles"]:
        problems.append({"kind": "tiles_provenance_differs"})
    if [(r["tile"], r["file_sha256"]) for r in records] != \
            [(t.tile, t.file_sha256) for t in tiles]:
        problems.append({"kind": "tile_sequence_differs"})
    if checkpoint is not None and sha256_file(absolute(checkpoint)) != \
            manifest["model"]["checkpoint_sha256"]:
        problems.append({"kind": "checkpoint_differs"})
    if problems:
        raise EvalCollectError("predictions verification failed", problems)
    counts = manifest["counts"]
    return {"status": "ok", "model": manifest["model"]["label"], "set_id": manifest["set_id"],
            "checkpoint_sha256": manifest["model"]["checkpoint_sha256"],
            "tiles": counts["tiles"], "candidates": counts["candidates"],
            "ic_candidates": counts["ic_candidates"],
            "tiles_without_candidates": counts["tiles_without_candidates"],
            "saturated_tiles": counts["saturated_tiles"],
            "max_det_effective": manifest["ceiling"]["max_det_effective"],
            "predictions_sha256": manifest["tables"]["predictions.jsonl"]["sha256"],
            "checkpoint_checked": checkpoint is not None}


def compare_set(manifests: Sequence[dict]) -> list[dict]:
    """Problems of a set of predictions manifests that should form one cohort run."""
    problems = []
    labels = [m["model"]["label"] for m in manifests]
    if sorted(labels) != sorted(COHORT_LABELS):
        problems.append({"kind": "cohort_labels", "found": labels})
    first = manifests[0]
    for m in manifests[1:]:
        for key in SET_KEYS:
            if m[key] != first[key]:
                problems.append({"kind": f"{key}_differ", "model": m["model"]["label"]})
    shas = [m["model"]["checkpoint_sha256"] for m in manifests]
    if len(set(shas)) != len(shas):
        problems.append({"kind": "checkpoints_repeat"})
    return problems


def verify_set(roots: Sequence[Path], tiles_root: Path, split_path: Path,
               expected_tiles_manifest_sha256: str, cohort_path: Path,
               cohort_sha256: str, *, expected_config: dc.CollectionConfig | None = None) -> dict:
    reports = [verify_predictions(r, tiles_root, split_path, expected_tiles_manifest_sha256,
                                  cohort_path, cohort_sha256) for r in roots]
    manifests = [read_predictions(r)[0] for r in roots]
    problems = compare_set(manifests)
    if expected_config is not None:
        expected_config.validate()
        config_record = expected_config.record()
        for manifest in manifests:
            if manifest["config"] != config_record:
                problems.append({"kind": "config_differs_from_expected",
                                 "model": manifest["model"]["label"]})
    if problems:
        raise EvalCollectError("predictions set verification failed", problems)
    return {"status": "ok", "set_id": manifests[0]["set_id"], "models": reports}


# ---------------------------------------------------------------- CLI


def _hex64(text: str) -> str:
    if not HEX64.fullmatch(text):
        raise argparse.ArgumentTypeError("64 lowercase hex digits")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.dslr_test_collect",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def inputs(p):
        p.add_argument("--tiles-root", type=Path, required=True, help="frozen TEST tile root")
        p.add_argument("--split", type=Path, required=True)
        p.add_argument("--expect-tiles-manifest-sha256", type=_hex64, required=True)
        p.add_argument("--cohort", type=Path, required=True)
        p.add_argument("--cohort-sha256", type=_hex64, required=True)

    col = sub.add_parser("collect", help="run one cohort model over the TEST tiles")
    inputs(col)
    col.add_argument("--model", choices=COHORT_LABELS, required=True)
    col.add_argument("--checkpoint", type=Path, required=True)
    col.add_argument("--set-id", required=True)
    col.add_argument("--imgsz", type=int, required=True)
    col.add_argument("--conf-floor", type=float, required=True)
    col.add_argument("--iou", type=float, required=True)
    col.add_argument("--max-det", type=dc._max_det, required=True)
    col.add_argument("--class-policy", choices=dc.CLASS_POLICIES, required=True)
    col.add_argument("--nms", choices=dc.NMS_MODES, required=True)
    col.add_argument("--device", required=True)
    col.add_argument("--batch", type=int, required=True)
    col.add_argument("--out", type=Path, required=True)
    col.add_argument("--protect", type=Path, action="append", default=[])
    ver = sub.add_parser("verify", help="verify one predictions root")
    ver.add_argument("root", type=Path)
    inputs(ver)
    ver.add_argument("--checkpoint", type=Path)
    vset = sub.add_parser("verify-set", help="verify the six predictions roots together")
    vset.add_argument("roots", type=Path, nargs="+")
    vset.add_argument("--expect-config", type=Path, help="JSON with the expected collection settings")
    inputs(vset)
    args = parser.parse_args(argv)
    try:
        common = (args.tiles_root, args.split, args.expect_tiles_manifest_sha256, args.cohort,
                  args.cohort_sha256)
        if args.command == "collect":
            config = dc.CollectionConfig(imgsz=args.imgsz, conf_floor=args.conf_floor,
                                         iou=args.iou, max_det=args.max_det,
                                         class_policy=args.class_policy, nms=args.nms,
                                         device=args.device, batch=args.batch)
            config.validate()
            check_set_id(args.set_id)
            from .ultralytics_detector import UltralyticsDetector

            detector = UltralyticsDetector(args.checkpoint, config,
                                           project=dc.staging_path(args.out))
            summary = collect_test(*common, args.model, args.checkpoint, detector, config,
                                   args.set_id, args.out, args.protect)
        elif args.command == "verify":
            summary = verify_predictions(args.root, *common, checkpoint=args.checkpoint)
        else:
            expected_config = None
            if args.expect_config is not None:
                try:
                    expected_config = dc.CollectionConfig(**json.loads(args.expect_config.read_text("utf-8")))
                except (OSError, UnicodeError, ValueError, TypeError) as exc:
                    raise EvalCollectError("invalid expected collection configuration",
                                           [{"kind": "invalid_expected_config", "error": str(exc)}]) from exc
            summary = verify_set(args.roots, *common, expected_config=expected_config)
    except DslrSourceError as exc:
        sys.stderr.write(json.dumps({"status": "error", "message": str(exc),
                                     "diagnostics": exc.diagnostics}, sort_keys=True,
                                    ensure_ascii=True, indent=2) + "\n")
        return 2
    sys.stdout.write(canonical_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
