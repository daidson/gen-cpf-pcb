"""IC AP of the six cohort models on the DSLR TEST tiles: fixed pre-filter, then COCOeval.

Inputs are a verified GT root (``dslr_eval_gt``) and six verified predictions
roots (``dslr_test_collect``) of one set. Every predictions root must cover the
same TEST tiles, in the same order and with the same file hashes, as the GT
root; the class with index 2 must be named ``ic`` in every detector record.

Pre-filter, per eligible tile and fixed for every IoU threshold:

1. keep only class 2 (``ic``) predictions; other classes are dropped before
   anything else and are never false positives;
2. visit the IC predictions by descending score; ties keep the canonical
   candidate order of the collector (rank ``k`` of ``<tile>#k``);
3. a prediction whose IoU with some regular GT box of the tile is
   ``>= guard_iou`` is kept (protected);
4. otherwise, if some truncated region of the tile not yet used has
   ``IoA = area(p & R) / area(p) >= ioa_min``, the prediction is suppressed
   and that region is used; among such regions the one with the largest IoA
   wins, then the smallest region id. A region suppresses at most one
   prediction; when the best region is already used, the next unused
   qualifying region is taken;
5. a prediction whose qualifying regions are all used is kept and counts as a
   false positive downstream.

IoU and IoA are computed by ``pycocotools.mask.iou`` on the same ``[x, y, w, h]``
lists given to COCOeval (``iscrowd`` 0 for IoU, 1 for IoA), so the 0.5
boundaries match COCOeval's own matching bit for bit. Every prediction that
reached step 3 or 4 with a qualifying region is logged with its fate and reason.

COCOeval (pycocotools 2.0.11) then runs unmodified on the kept predictions
with ``iscrowd = 0`` GT, ``imgIds`` = all eligible tiles (including those
without regular GT and those without detections), one category and
``maxDets = [1, 10, max_dets]``; the ``max_dets`` cut per tile is COCOeval's
own and happens after the pre-filter. It is a different limit from the
detector ceiling recorded by the collector. AP50:95 (primary) and AP50 are
read from the accumulated precision exactly as ``summarize`` does. AP is
``undefined`` when no regular GT box is eligible; AP = 0 with regular GT and
no correct prediction is a defined result.
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import os
import sys
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Sequence

import numpy as np

from .dslr_eval_gt import CATEGORY_ID, CATEGORY_NAME, GtData, load_gt
from .dslr_source import (
    DslrSourceError,
    absolute,
    canonical_json,
    check_output_isolated,
    jsonl_text,
    resolved_target,
    sha256_bytes,
    sha256_file,
    write_new_file,
)
from .dslr_test_collect import (
    COHORT_LABELS,
    COHORT_ROLES,
    IC_CLASS,
    IC_NAME,
    check_against_cohort,
    compare_set,
    load_cohort,
    read_predictions,
)

RESULTS_SCHEMA = "gen-cpf-pcb/dslr-eval-results/1"
RESULT_ENTRIES = ("deltas.csv", "manifest.json", "prefilter.jsonl", "results.csv",
                  "results.json")
TABLES = ("deltas.csv", "prefilter.jsonl", "results.csv", "results.json")
PAIRS = (("0", "S0-Fixo", "S0-CPF"), ("25", "S25-Fixo", "S25-CPF"))
SOURCE_FILES = ("dslr_eval_metric.py", "dslr_eval_gt.py", "dslr_test_collect.py",
                "dslr_eval_geometry.py", "dslr_collect.py", "dslr_source.py")
RESULT_COLUMNS = ("model", "condition", "role", "ap50_95", "ap50", "ap_status",
                  "eligible_tiles", "regular_gt", "truncated_regions", "candidates_all_classes",
                  "non_ic_dropped", "ic_predictions", "ic_on_excluded_tiles",
                  "ic_on_eligible_tiles", "suppressed", "protected_regular",
                  "regions_already_used", "ic_evaluated", "tiles_over_max_dets",
                  "predictions_beyond_max_dets", "detector_ceiling", "saturated_tiles",
                  "saturated_eligible_tiles", "checkpoint_sha256", "eligibility_sha256")
DELTA_COLUMNS = ("condition", "fixed", "cpf", "status", "delta_ap50_95", "delta_ap50",
                 "delta_ap50_95_pp", "delta_ap50_pp")


class EvalMetricError(DslrSourceError):
    """Refused evaluation input or failed results verification."""


# ---------------------------------------------------------------- configuration


@dataclass(frozen=True)
class PrefilterConfig:
    visible_min: float
    ioa_min: float
    guard_iou: float
    max_dets: int

    def validate(self) -> None:
        problems = []
        for name in ("visible_min", "ioa_min", "guard_iou"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or \
                    not math.isfinite(value) or not 0 < value <= 1:
                problems.append({"kind": "invalid_config", "field": name, "value": repr(value)})
        if isinstance(self.max_dets, bool) or not isinstance(self.max_dets, int) or \
                self.max_dets <= 10:
            problems.append({"kind": "invalid_config", "field": "max_dets",
                             "value": repr(self.max_dets), "reason": "COCO uses [1, 10, n]"})
        if problems:
            raise EvalMetricError("invalid evaluation configuration", problems)

    def record(self) -> dict:
        data = asdict(self)
        data["max_dets_coco"] = [1, 10, self.max_dets]
        data["comparisons"] = {
            "regular_gt": "visible_fraction >= visible_min (applied by the GT builder)",
            "guard": "IoU(p, regular GT) >= guard_iou keeps p",
            "region": "IoA(p, region) >= ioa_min with an unused region suppresses p",
        }
        return data


# ---------------------------------------------------------------- geometry


def xywh(box: Sequence[float]) -> list[float]:
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def overlap_matrix(dt: list[list[float]], gt: list[list[float]], crowd: bool) -> np.ndarray:
    """IoU (crowd False) or IoA of each dt over each gt, by pycocotools.mask.iou."""
    if not dt or not gt:
        return np.zeros((len(dt), len(gt)))
    from pycocotools import mask as mask_utils

    out = mask_utils.iou(dt, gt, [int(crowd)] * len(gt))
    return np.asarray(out, dtype=np.float64).reshape(len(dt), len(gt))


def prefilter_tile(predictions: list[dict], regular: list[list[float]], regions: list[dict],
                   config: PrefilterConfig) -> tuple[list[dict], list[dict]]:
    """Kept predictions (input order) and the log of predictions near a region.

    ``predictions``: dicts with ``id``, ``rank``, ``score`` and ``bbox``
    (``[x, y, w, h]``); ``regular``: GT boxes ``[x, y, w, h]``; ``regions``: dicts
    with ``id`` and ``bbox``.
    """
    boxes = [p["bbox"] for p in predictions]
    ious = overlap_matrix(boxes, regular, crowd=False)
    ioas = overlap_matrix(boxes, [r["bbox"] for r in regions], crowd=True)
    order = sorted(range(len(predictions)),
                   key=lambda i: (-predictions[i]["score"], predictions[i]["rank"]))
    used: set[int] = set()
    kept = [True] * len(predictions)
    log = []
    for i in order:
        qualifying = sorted(((float(ioas[i, j]), regions[j]["id"]) for j in range(len(regions))
                             if ioas[i, j] >= config.ioa_min), key=lambda q: (-q[0], q[1]))
        if not qualifying:
            continue
        best_iou = float(ious[i].max()) if regular else 0.0
        entry = {"prediction": predictions[i]["id"], "score": predictions[i]["score"],
                 "max_iou_regular": best_iou,
                 "regions": [{"id": rid, "ioa": ioa} for ioa, rid in qualifying]}
        if best_iou >= config.guard_iou:
            entry.update(action="kept", reason="protected_regular_gt", region=None)
        else:
            free = [q for q in qualifying if q[1] not in used]
            if free:
                ioa, rid = free[0]
                used.add(rid)
                kept[i] = False
                entry.update(action="suppressed", reason="truncated_region", region=rid,
                             ioa=ioa)
            else:
                entry.update(action="kept", reason="regions_already_used", region=None)
        log.append(entry)
    return [p for i, p in enumerate(predictions) if kept[i]], log


# ---------------------------------------------------------------- COCOeval


def _quiet():
    return redirect_stdout(io.StringIO())


def results_by_hand(gt, detections: list[dict]):
    """The box branch of ``COCO.loadRes``, which also accepts an empty list.

    ``loadRes`` reads ``anns[0]`` and fails when there is no detection at all;
    this function is used only in that case. A test checks that it builds the
    same annotations as ``loadRes`` on non-empty input.
    """
    from pycocotools.coco import COCO

    image_ids = {img["id"] for img in gt.dataset["images"]}
    if not {d["image_id"] for d in detections} <= image_ids:
        raise EvalMetricError("detections on images outside the GT",
                              [{"kind": "detection_image_unknown"}])
    res = COCO()
    res.dataset["info"] = copy.deepcopy(gt.dataset.get("info", {}))
    res.dataset["images"] = [img for img in gt.dataset["images"]]
    res.dataset["categories"] = copy.deepcopy(gt.dataset["categories"])
    for k, ann in enumerate(detections, start=1):
        x, y, w, h = ann["bbox"]
        if "segmentation" not in ann:
            ann["segmentation"] = [[x, y, x, y + h, x + w, y + h, x + w, y]]
        ann["area"] = w * h
        ann["id"] = k
        ann["iscrowd"] = 0
    res.dataset["annotations"] = detections
    res.createIndex()
    return res


def _ap_from_precision(ev, iou_thr: float | None, max_dets: int) -> float:
    """The value ``COCOeval.summarize`` reports for AP, area 'all'."""
    p = ev.params
    aind = [i for i, a in enumerate(p.areaRngLbl) if a == "all"]
    mind = [i for i, m in enumerate(p.maxDets) if m == max_dets]
    s = ev.eval["precision"]
    if iou_thr is not None:
        s = s[np.where(iou_thr == p.iouThrs)[0]]
    s = s[:, :, :, aind, mind]
    return -1.0 if len(s[s > -1]) == 0 else float(np.mean(s[s > -1]))


def coco_ap(gt_dataset: dict, image_ids: Sequence[int], detections: list[dict],
            max_dets: int, results=None) -> dict:
    """Plain COCOeval over ``image_ids``; inputs are deep-copied, output is silenced.

    ``results`` overrides how the results object is built (tests only);
    by default ``COCO.loadRes``, or :func:`results_by_hand` for no detection.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with _quiet():
        gt = COCO()
        gt.dataset = copy.deepcopy(gt_dataset)
        gt.createIndex()
        if results is not None:
            dt = results(gt, copy.deepcopy(detections))
        elif detections:
            dt = gt.loadRes(copy.deepcopy(detections))
        else:
            dt = results_by_hand(gt, [])
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = list(image_ids)
        ev.params.catIds = [CATEGORY_ID]
        ev.params.maxDets = [1, 10, max_dets]
        ev.evaluate()
        ev.accumulate()
        ap50_95 = _ap_from_precision(ev, None, max_dets)
        ap50 = _ap_from_precision(ev, 0.5, max_dets)
        if max_dets == 100:
            ev.summarize()
            if (float(ev.stats[0]), float(ev.stats[1])) != (ap50_95, ap50):
                raise EvalMetricError("AP differs from COCOeval.summarize",
                                      [{"kind": "summarize_mismatch"}])
    return {"ap50_95": ap50_95, "ap50": ap50,
            "image_ids": [int(i) for i in ev.params.imgIds]}


def ap_result(raw: dict, n_regular: int) -> dict:
    """Defined AP (0 included) or undefined when no regular GT is eligible."""
    values = (raw["ap50_95"], raw["ap50"])
    if n_regular == 0:
        if values != (-1.0, -1.0):
            raise EvalMetricError("COCOeval returned AP without regular GT",
                                  [{"kind": "undefined_mismatch", "values": list(values)}])
        return {"ap50_95": None, "ap50": None, "ap_status": "undefined_no_regular_gt"}
    if min(values) < 0:
        raise EvalMetricError("COCOeval returned no AP with regular GT",
                              [{"kind": "defined_mismatch", "values": list(values)}])
    return {"ap50_95": values[0], "ap50": values[1], "ap_status": "defined"}


# ---------------------------------------------------------------- per model


def eligibility_digest(gt: GtData, image_ids: Sequence[int]) -> str:
    tile_of = {t["image_id"]: t["tile"] for t in gt.tiles}
    text = "".join(f"{i}\t{tile_of[i]}\n" for i in sorted(image_ids))
    text += f"gt\t{gt.manifest['tables']['coco_gt.json']['sha256']}\n"
    text += f"regions\t{gt.manifest['tables']['regions.jsonl']['sha256']}\n"
    return sha256_bytes(text.encode("ascii"))


def evaluate_model(gt: GtData, manifest: dict, records: list[dict], config: PrefilterConfig
                   ) -> tuple[dict, list[dict]]:
    label = manifest["model"]["label"]
    ceiling = manifest["ceiling"]["max_det_effective"]
    counts = {"candidates_all_classes": 0, "non_ic_dropped": 0, "ic_predictions": 0,
              "ic_on_excluded_tiles": 0, "ic_on_eligible_tiles": 0, "suppressed": 0,
              "protected_regular": 0, "regions_already_used": 0, "ic_evaluated": 0,
              "tiles_over_max_dets": 0, "predictions_beyond_max_dets": 0,
              "saturated_tiles": 0, "saturated_eligible_tiles": 0}
    detections, log = [], []
    for tile, record in zip(gt.tiles, records):
        cands = record["candidates"]
        ic = [c for c in cands if c["class"] == IC_CLASS]
        counts["candidates_all_classes"] += len(cands)
        counts["non_ic_dropped"] += len(cands) - len(ic)
        counts["ic_predictions"] += len(ic)
        counts["saturated_tiles"] += len(cands) == ceiling
        if not tile["eligible"]:
            counts["ic_on_excluded_tiles"] += len(ic)
            continue
        counts["saturated_eligible_tiles"] += len(cands) == ceiling
        counts["ic_on_eligible_tiles"] += len(ic)
        image_id = tile["image_id"]
        preds = [{"id": c["id"], "rank": int(c["id"].rsplit("#", 1)[1]), "score": c["score"],
                  "bbox": xywh(c["box"])} for c in ic]
        kept, tile_log = prefilter_tile(preds, gt.regular_by_image[image_id],
                                        gt.regions_by_image[image_id], config)
        for entry in tile_log:
            key = {"truncated_region": "suppressed", "protected_regular_gt": "protected_regular",
                   "regions_already_used": "regions_already_used"}[entry["reason"]]
            counts[key] += 1
            log.append({"model": label, "tile": tile["tile"], "image_id": image_id, **entry})
        counts["ic_evaluated"] += len(kept)
        if len(kept) > config.max_dets:
            counts["tiles_over_max_dets"] += 1
            counts["predictions_beyond_max_dets"] += len(kept) - config.max_dets
        detections += [{"image_id": image_id, "category_id": CATEGORY_ID, "bbox": p["bbox"],
                        "score": p["score"]} for p in kept]
    raw = coco_ap(gt.coco, gt.eligible_ids, detections, config.max_dets)
    n_regular = len(gt.coco["annotations"])
    row = {"model": label, "condition": manifest["model"]["condition"],
           "role": manifest["model"]["role"], **ap_result(raw, n_regular),
           "eligible_tiles": len(gt.eligible_ids), "regular_gt": n_regular,
           "truncated_regions": len(gt.regions), **counts, "detector_ceiling": ceiling,
           "checkpoint_sha256": manifest["model"]["checkpoint_sha256"],
           "eligibility_sha256": eligibility_digest(gt, raw["image_ids"])}
    return row, log


def deltas(rows: dict[str, dict]) -> list[dict]:
    out = []
    for condition, fixed, cpf in PAIRS:
        a, b = rows[fixed], rows[cpf]
        defined = a["ap_status"] == b["ap_status"] == "defined"
        entry = {"condition": condition, "fixed": fixed, "cpf": cpf,
                 "status": "defined" if defined else "undefined"}
        for metric in ("ap50_95", "ap50"):
            value = b[metric] - a[metric] if defined else None
            entry[f"delta_{metric}"] = value
            entry[f"delta_{metric}_pp"] = 100.0 * value if defined else None
        out.append(entry)
    return out


# ---------------------------------------------------------------- inputs and results


def load_inputs(gt_root: Path, prediction_roots: Sequence[Path], cohort_path: Path,
                cohort_sha256: str, config: PrefilterConfig):
    config.validate()
    gt = load_gt(gt_root)
    if gt.manifest["rules"]["category"]["name"] != IC_NAME or \
            gt.manifest["rules"]["category"]["detector_class"] != IC_CLASS or \
            gt.coco["categories"] != [{"id": CATEGORY_ID, "name": CATEGORY_NAME}]:
        raise EvalMetricError("GT category is not IC", [{"kind": "gt_category"}])
    if gt.visible_min != config.visible_min:
        raise EvalMetricError("visible_min differs from the GT root",
                              [{"kind": "visible_min_differs", "gt": gt.visible_min,
                                "config": config.visible_min}])
    cohort = load_cohort(cohort_path, cohort_sha256)
    loaded, problems = {}, []
    expected_tiles = [(t["tile"], t["file_sha256"]) for t in gt.tiles]
    for root in prediction_roots:
        manifest, records = read_predictions(root)
        label = manifest["model"]["label"]
        problems += check_against_cohort(manifest, cohort)
        if manifest["tiles"] != gt.manifest["tiles"]:
            problems.append({"kind": "tiles_provenance_differs_from_gt", "model": label})
        if [(r["tile"], r["file_sha256"]) for r in records] != expected_tiles:
            problems.append({"kind": "tile_sequence_differs_from_gt", "model": label})
        if label in loaded:
            problems.append({"kind": "model_repeats", "model": label})
        loaded[label] = (absolute(root), manifest, records)
    if not problems:
        problems += compare_set([m for _, m, _ in loaded.values()])
    if problems:
        raise EvalMetricError("evaluation inputs refused", problems)
    return gt, cohort, loaded


def _csv(columns: Sequence[str], rows: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if row[c] is None else repr(row[c]) if isinstance(row[c], float)
                         else row[c] for c in columns])
    return buffer.getvalue()


def code_record() -> dict:
    here = Path(__file__).resolve().parent
    return {"module": "gen_cpf_pcb.dslr_eval_metric",
            "source_sha256": {n: sha256_file(here / n) for n in SOURCE_FILES},
            "python": sys.version.split()[0], "numpy": np.__version__,
            "pycocotools": metadata.version("pycocotools")}


def compute_results(gt_root: Path, prediction_roots: Sequence[Path], cohort_path: Path,
                    cohort_sha256: str, config: PrefilterConfig) -> tuple[dict, dict]:
    gt, cohort, loaded = load_inputs(gt_root, prediction_roots, cohort_path, cohort_sha256,
                                     config)
    rows, logs = {}, []
    for label in COHORT_LABELS:
        _, manifest, records = loaded[label]
        rows[label], log = evaluate_model(gt, manifest, records, config)
        logs += log
    digests = {r["eligibility_sha256"] for r in rows.values()}
    shape = {(r["eligible_tiles"], r["regular_gt"], r["truncated_regions"]) for r in rows.values()}
    if len(digests) != 1 or len(shape) != 1:
        raise EvalMetricError("models were not evaluated on the same eligible tiles",
                              [{"kind": "eligibility_differs"}])
    row_list = [rows[label] for label in COHORT_LABELS]
    delta_list = deltas(rows)
    results = {"schema": RESULTS_SCHEMA, "primary_metric": "ap50_95",
               "metric": "IC AP over the eligible TEST tiles after the fixed pre-filter",
               "config": config.record(), "rows": row_list, "deltas": delta_list,
               "set_id": loaded[COHORT_LABELS[0]][1]["set_id"],
               "eligibility_sha256": digests.pop()}
    texts = {"results.json": canonical_json(results),
             "results.csv": _csv(RESULT_COLUMNS, row_list),
             "deltas.csv": _csv(DELTA_COLUMNS, delta_list),
             "prefilter.jsonl": jsonl_text(logs)}
    manifest = {
        "schema": RESULTS_SCHEMA,
        "config": config.record(),
        "gt": {"manifest_sha256": gt.manifest_sha256, "tables": gt.manifest["tables"],
               "rules": gt.manifest["rules"], "tiles": gt.manifest["tiles"]},
        "cohort": {"sha256": cohort["sha256"], "labels": list(COHORT_LABELS),
                   "roles": {k: list(v) for k, v in COHORT_ROLES.items()}},
        "predictions": {label: {"manifest_sha256": sha256_file(loaded[label][0] /
                                                               "manifest.json"),
                                "predictions_sha256":
                                    loaded[label][1]["tables"]["predictions.jsonl"]["sha256"],
                                "set_id": loaded[label][1]["set_id"]}
                        for label in COHORT_LABELS},
        "tables": {name: {"sha256": sha256_bytes(text.encode("ascii")),
                          "rows": len(text.splitlines())} for name, text in texts.items()},
        "code": code_record(),
    }
    return texts, manifest


def evaluate(gt_root: Path, prediction_roots: Sequence[Path], cohort_path: Path,
             cohort_sha256: str, config: PrefilterConfig, out: Path,
             protect: Sequence[Path] = ()) -> dict:
    final = resolved_target(out)
    staging = final.with_name(final.name + ".partial")
    protected = [absolute(gt_root), absolute(cohort_path), *map(absolute, prediction_roots),
                 *map(Path, protect)]
    problems = check_output_isolated(out, protected)
    problems += [dict(p, kind="staging_" + p["kind"])
                 for p in check_output_isolated(staging, protected)]
    if problems:
        raise EvalMetricError("refused output root", problems)
    texts, manifest = compute_results(gt_root, prediction_roots, cohort_path, cohort_sha256,
                                      config)
    os.mkdir(staging)
    for name, text in texts.items():
        write_new_file(staging / name, text.encode("ascii"))
    write_new_file(staging / "manifest.json", canonical_json(manifest).encode("ascii"))
    report = verify_results(staging, gt_root, prediction_roots, cohort_path, cohort_sha256)
    if os.path.lexists(final):
        raise EvalMetricError(f"output appeared during the evaluation; left at {staging}",
                              [{"kind": "output_exists", "path": str(final)}])
    os.rename(staging, final)
    report["root"] = str(final)
    return report


def verify_results(root: Path, gt_root: Path, prediction_roots: Sequence[Path],
                   cohort_path: Path, cohort_sha256: str) -> dict:
    """Recompute the results from the inputs and compare every table."""
    root = absolute(root)
    entries = sorted(os.listdir(root))
    if entries != sorted(RESULT_ENTRIES):
        raise EvalMetricError("unexpected results entries", [{"kind": "results_entries",
                                                              "found": entries}])
    manifest = json.loads((root / "manifest.json").read_text("ascii"))
    if manifest.get("schema") != RESULTS_SCHEMA:
        raise EvalMetricError("not a results manifest", [{"kind": "invalid_results"}])
    cfg = manifest["config"]
    config = PrefilterConfig(cfg["visible_min"], cfg["ioa_min"], cfg["guard_iou"],
                             cfg["max_dets"])
    texts, fresh = compute_results(gt_root, prediction_roots, cohort_path, cohort_sha256, config)
    problems = [{"kind": "table_differs", "table": n} for n in TABLES
                if (root / n).read_text("ascii") != texts[n]]
    for key in ("config", "gt", "cohort", "predictions", "tables"):
        if fresh[key] != manifest[key]:
            problems.append({"kind": "manifest_differs", "field": key})
    if problems:
        raise EvalMetricError("results differ from a recomputation", problems)
    results = json.loads(texts["results.json"])
    return {"status": "ok", "set_id": results["set_id"],
            "rows": [{k: r[k] for k in ("model", "ap50_95", "ap50", "ap_status")}
                     for r in results["rows"]],
            "deltas": results["deltas"],
            "results_sha256": manifest["tables"]["results.json"]["sha256"]}


# ---------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    from .dslr_test_collect import _hex64

    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.dslr_eval_metric",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def inputs(p):
        p.add_argument("--gt", type=Path, required=True)
        p.add_argument("--predictions", type=Path, nargs=len(COHORT_LABELS), required=True)
        p.add_argument("--cohort", type=Path, required=True)
        p.add_argument("--cohort-sha256", type=_hex64, required=True)

    ev = sub.add_parser("evaluate", help="pre-filter, COCOeval and the six-row table")
    inputs(ev)
    ev.add_argument("--visible-min", type=float, required=True)
    ev.add_argument("--ioa-min", type=float, required=True)
    ev.add_argument("--guard-iou", type=float, required=True)
    ev.add_argument("--max-dets", type=int, required=True)
    ev.add_argument("--out", type=Path, required=True)
    ev.add_argument("--protect", type=Path, action="append", default=[])
    ver = sub.add_parser("verify", help="recompute a results root and compare")
    ver.add_argument("root", type=Path)
    inputs(ver)
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            config = PrefilterConfig(args.visible_min, args.ioa_min, args.guard_iou,
                                     args.max_dets)
            summary = evaluate(args.gt, args.predictions, args.cohort, args.cohort_sha256,
                               config, args.out, args.protect)
        else:
            summary = verify_results(args.root, args.gt, args.predictions, args.cohort,
                                     args.cohort_sha256)
    except DslrSourceError as exc:
        sys.stderr.write(json.dumps({"status": "error", "message": str(exc),
                                     "diagnostics": exc.diagnostics}, sort_keys=True,
                                    ensure_ascii=True, indent=2) + "\n")
        return 2
    sys.stdout.write(canonical_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
