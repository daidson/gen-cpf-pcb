"""Pre-filter and COCOeval wrapper on hand-made boxes (CPU only)."""

from __future__ import annotations

import copy
import io
import random
from contextlib import redirect_stdout

import pytest

pytest.importorskip("pycocotools")

from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402

from gen_cpf_pcb import dslr_eval_metric as m  # noqa: E402
from gen_cpf_pcb.dslr_eval_gt import GtData  # noqa: E402
from gen_cpf_pcb.dslr_source import DslrSourceError  # noqa: E402

CFG = m.PrefilterConfig(visible_min=0.5, ioa_min=0.5, guard_iou=0.5, max_dets=100)
A51 = (51 + 50 * 2 / 3) / 101  # TP, FP, TP with two GT: envelope 1 up to recall 0.5, then 2/3
# COCOeval divides by tp + fp + spacing(1), so a perfect AP is 1 - 2e-16: compare with abs=1e-12.


def dataset(images, annotations):
    return {"images": [{"id": i, "width": 512, "height": 512, "file_name": f"t{i}.png"}
                       for i in images],
            "annotations": [{"id": k + 1, "image_id": img, "category_id": 1, "bbox": list(b),
                             "area": b[2] * b[3], "iscrowd": 0}
                            for k, (img, b) in enumerate(annotations)],
            "categories": [{"id": 1, "name": "ic"}]}


def dets(rows):
    return [{"image_id": img, "category_id": 1, "bbox": list(b), "score": s}
            for img, b, s in rows]


def plain_cocoeval(gt_dataset, image_ids, detections):
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(gt_dataset)
        gt.createIndex()
        dt = gt.loadRes(copy.deepcopy(detections))
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = list(image_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[0]), float(ev.stats[1])


def pred(i, box, score, rank=None):
    return {"id": f"t#{i:04d}", "rank": i if rank is None else rank, "score": score,
            "bbox": list(box)}


def kinds(exc_info):
    return {d["kind"] for d in exc_info.value.diagnostics}


# ---------------------------------------------------------------- COCOeval wrapper


def test_hand_computed_ap50_and_ap50_95():
    gt = dataset([1], [(1, (0, 0, 100, 100)), (1, (200, 200, 100, 100))])
    rows = [(1, (0, 0, 100, 100), 0.9), (1, (400, 400, 50, 50), 0.8),
            (1, (200, 200, 100, 100), 0.7)]
    out = m.coco_ap(gt, [1], dets(rows), 100)
    assert out["ap50"] == pytest.approx(A51, abs=1e-12)
    assert out["ap50_95"] == pytest.approx(A51, abs=1e-12)
    # second TP with IoU 0.77: matched for t <= 0.75 (6 thresholds), FP for t >= 0.8 (4)
    rows[2] = (1, (200, 200, 77, 100), 0.7)
    out = m.coco_ap(gt, [1], dets(rows), 100)
    assert out["ap50"] == pytest.approx(A51, abs=1e-12)
    assert out["ap50_95"] == pytest.approx((6 * A51 + 4 * 51 / 101) / 10, abs=1e-12)


def test_duplicate_prediction_on_a_regular_gt_is_one_tp_and_one_fp():
    gt = dataset([1], [(1, (0, 0, 100, 100)), (1, (200, 200, 100, 100))])
    rows = [(1, (0, 0, 100, 100), 0.9), (1, (0, 0, 100, 100), 0.8),
            (1, (200, 200, 100, 100), 0.7)]
    assert m.coco_ap(gt, [1], dets(rows), 100)["ap50"] == pytest.approx(A51, abs=1e-12)


def test_parity_with_plain_cocoeval_without_regions():
    rng = random.Random(7)
    for trial in range(5):
        images = list(range(1, 9))
        anns, rows, by_image = [], [], {i: [] for i in images}
        for img in images:
            for _ in range(rng.randint(0, 4)):
                x, y = rng.uniform(0, 400), rng.uniform(0, 400)
                box = (x, y, rng.uniform(5, 100), rng.uniform(5, 100))
                anns.append((img, box))
                if rng.random() < 0.8:
                    jit = [v + rng.uniform(-8, 8) for v in box[:2]] + list(box[2:])
                    rows.append((img, tuple(jit), rng.random()))
            for _ in range(rng.randint(0, 3)):
                rows.append((img, (rng.uniform(0, 400), rng.uniform(0, 400), 30.0, 30.0),
                             rng.random()))
        gt = dataset(images, anns)
        expected = plain_cocoeval(gt, images, dets(rows))
        kept_rows = []
        for img in images:
            preds = [pred(k, b, s) for k, (i, b, s) in enumerate(rows) if i == img]
            regular = [list(b) for i, b in anns if i == img]
            kept, log = m.prefilter_tile(preds, regular, [], CFG)
            assert kept == preds and log == []
            kept_rows += [(img, p["bbox"], p["score"]) for p in kept]
        out = m.coco_ap(gt, images, dets(kept_rows), 100)
        assert (out["ap50_95"], out["ap50"]) == expected, trial


def test_hand_built_results_object_equals_loadres():
    gt_data = dataset([1, 2], [(1, (0, 0, 100, 100)), (2, (50, 50, 60, 60))])
    rows = dets([(1, (2, 1, 98, 100), 0.9), (2, (40, 50, 60, 60), 0.6), (2, (0, 0, 9, 9), 0.95)])
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(gt_data)
        gt.createIndex()
        by_hand = m.results_by_hand(gt, copy.deepcopy(rows))
        loaded = gt.loadRes(copy.deepcopy(rows))
    assert by_hand.dataset["annotations"] == loaded.dataset["annotations"]
    a = m.coco_ap(gt_data, [1, 2], rows, 100)
    b = m.coco_ap(gt_data, [1, 2], rows, 100, results=m.results_by_hand)
    assert a == b


def test_all_predictions_empty_is_ap_zero_and_defined():
    gt = dataset([1, 2], [(1, (0, 0, 10, 10))])
    raw = m.coco_ap(gt, [1, 2], [], 100)
    assert (raw["ap50_95"], raw["ap50"]) == (0.0, 0.0)
    assert m.ap_result(raw, 1) == {"ap50_95": 0.0, "ap50": 0.0, "ap_status": "defined"}


def test_zero_eligible_regular_gt_is_undefined_not_zero():
    gt = dataset([1, 2], [])
    raw = m.coco_ap(gt, [1, 2], dets([(1, (0, 0, 10, 10), 0.9)]), 100)
    assert (raw["ap50_95"], raw["ap50"]) == (-1.0, -1.0)
    assert m.ap_result(raw, 0) == {"ap50_95": None, "ap50": None,
                                   "ap_status": "undefined_no_regular_gt"}
    with pytest.raises(DslrSourceError):
        m.ap_result({"ap50_95": 0.0, "ap50": 0.0}, 0)
    with pytest.raises(DslrSourceError):
        m.ap_result({"ap50_95": -1.0, "ap50": -1.0}, 3)


def test_tile_without_ic_with_fp_lowers_precision():
    gt = dataset([1, 2], [(1, (0, 0, 100, 100))])
    base = [(1, (0, 0, 100, 100), 0.5)]
    assert m.coco_ap(gt, [1, 2], dets(base), 100)["ap50"] == pytest.approx(1.0, abs=1e-12)
    with_fp = base + [(2, (10, 10, 50, 50), 0.9)]  # negative tile, higher score
    out = m.coco_ap(gt, [1, 2], dets(with_fp), 100)
    assert out["ap50"] == pytest.approx(51 * 0.5 / 101 + 50 * 0.5 / 101, abs=1e-12)
    # the negative tile is in imgIds; leaving it out would hide the FP
    assert m.coco_ap(gt, [1], dets(base), 100)["ap50"] == pytest.approx(1.0, abs=1e-12)


def test_tile_without_detection_counts_its_gt_as_missed():
    gt = dataset([1, 2], [(1, (0, 0, 100, 100)), (2, (0, 0, 100, 100))])
    out = m.coco_ap(gt, [1, 2], dets([(1, (0, 0, 100, 100), 0.9)]), 100)
    assert out["ap50"] == pytest.approx(51 / 101, abs=1e-12)


def test_max_dets_other_than_100_and_invalid_config():
    gt = dataset([1], [(1, (0, 0, 100, 100))])
    rows = [(1, (300, 300, 10, 10), 0.9 - k / 100) for k in range(20)] + \
        [(1, (0, 0, 100, 100), 0.01)]
    assert m.coco_ap(gt, [1], dets(rows), 20)["ap50"] == 0.0
    assert m.coco_ap(gt, [1], dets(rows), 21)["ap50"] > 0
    for bad in (dict(max_dets=10), dict(ioa_min=0.0), dict(guard_iou=1.5),
                dict(visible_min=float("nan")), dict(max_dets=True)):
        cfg = m.PrefilterConfig(**{**CFG.__dict__, **bad})
        with pytest.raises(DslrSourceError):
            cfg.validate()


# ---------------------------------------------------------------- pre-filter


def test_overlaps_match_pycocotools_definitions():
    p = [[0, 0, 10, 20]]
    assert m.overlap_matrix(p, [[0, 0, 10, 10]], crowd=False)[0, 0] == 0.5   # IoU
    assert m.overlap_matrix(p, [[0, 10, 10, 10]], crowd=True)[0, 0] == 0.5   # IoA of p
    assert m.overlap_matrix([[5, 5, 0, 4]], [[0, 0, 10, 10]], crowd=True)[0, 0] == 0.0
    assert m.overlap_matrix([], [[0, 0, 1, 1]], crowd=True).shape == (0, 1)


def test_guard_iou_exactly_half_protects_and_counts_as_tp():
    regular = [[0, 0, 10, 10]]
    region = [{"id": 7, "bbox": [0, 10, 10, 10]}]
    p = pred(0, (0, 0, 10, 20), 0.9)  # IoU 0.5 with the GT, IoA 0.5 with the region
    kept, log = m.prefilter_tile([p], regular, region, CFG)
    assert kept == [p] and log[0]["reason"] == "protected_regular_gt"
    assert log[0]["max_iou_regular"] == 0.5 and log[0]["regions"] == [{"id": 7, "ioa": 0.5}]
    gt = dataset([1], [(1, (0, 0, 10, 10))])
    ap50 = m.coco_ap(gt, [1], dets([(1, p["bbox"], 0.9)]), 100)["ap50"]
    assert ap50 == pytest.approx(1.0, abs=1e-12)
    q = pred(0, (0, 1, 10, 20), 0.9)  # IoU 90/210 < 0.5, IoA still 0.5
    kept, log = m.prefilter_tile([q], regular, region, CFG)
    assert kept == [] and log[0]["reason"] == "truncated_region" and log[0]["region"] == 7


def test_ioa_boundary_is_inclusive():
    region = [{"id": 1, "bbox": [0, 0, 50, 100]}]
    at = pred(0, (0, 0, 100, 100), 0.9)        # IoA 0.5
    below = pred(1, (1, 0, 100, 100), 0.8)     # IoA 0.49
    kept, log = m.prefilter_tile([below], [], region, CFG)
    assert kept == [below] and log == []
    kept, log = m.prefilter_tile([at], [], region, CFG)
    assert kept == [] and log[0]["ioa"] == 0.5


def test_one_suppression_per_region_and_duplicate_predictions():
    region = [{"id": 3, "bbox": [0, 0, 40, 40]}]
    a, b = pred(0, (0, 0, 40, 40), 0.9), pred(1, (0, 0, 40, 40), 0.8)
    kept, log = m.prefilter_tile([a, b], [], region, CFG)
    assert kept == [b]
    assert [(e["prediction"], e["action"], e["reason"]) for e in log] == [
        (a["id"], "suppressed", "truncated_region"),
        (b["id"], "kept", "regions_already_used")]


def test_competing_regions_largest_ioa_then_smallest_id_then_fall_through():
    regions = [{"id": 5, "bbox": [0, 0, 100, 60]}, {"id": 2, "bbox": [0, 0, 100, 80]}]
    p = pred(0, (0, 0, 100, 100), 0.9)  # IoA 0.6 with id 5, 0.8 with id 2
    kept, log = m.prefilter_tile([p], [], regions, CFG)
    assert log[0]["region"] == 2 and log[0]["regions"] == [{"id": 2, "ioa": 0.8},
                                                           {"id": 5, "ioa": 0.6}]
    tie = [{"id": 9, "bbox": [0, 0, 100, 70]}, {"id": 4, "bbox": [0, 30, 100, 70]}]
    kept, log = m.prefilter_tile([p], [], tie, CFG)
    assert log[0]["region"] == 4 and log[0]["ioa"] == log[0]["regions"][1]["ioa"] == 0.7
    q, r = pred(1, (0, 0, 100, 100), 0.8), pred(2, (0, 0, 100, 100), 0.7)
    kept, log = m.prefilter_tile([p, q, r], [], regions, CFG)
    assert [(e["action"], e["region"]) for e in log] == [
        ("suppressed", 2), ("suppressed", 5), ("kept", None)]
    assert kept == [r] and log[2]["reason"] == "regions_already_used"


def test_order_is_by_score_then_rank_and_input_order_does_not_matter():
    region = [{"id": 1, "bbox": [0, 0, 40, 40]}]
    first, second = pred(3, (0, 0, 40, 40), 0.5), pred(8, (0, 0, 40, 40), 0.5)
    for preds in ([first, second], [second, first]):
        kept, log = m.prefilter_tile(preds, [], region, CFG)
        assert kept == [second] and log[0]["prediction"] == first["id"]
    high = pred(9, (0, 0, 40, 40), 0.6)
    kept, _ = m.prefilter_tile([first, second, high], [], region, CFG)
    assert kept == [first, second]


def gt_data(tiles, regular, regions):
    """GtData from {image_id: eligible}, {image_id: [bbox]}, {image_id: [(id, bbox)]}."""
    tile_rows, images, anns, region_rows = [], [], [], []
    for iid, eligible in tiles.items():
        tile_rows.append({"tile": f"t{iid}", "image_id": iid, "eligible": eligible,
                          "file_sha256": "0" * 64})
        if eligible:
            images.append(iid)
    for iid, boxes in regular.items():
        anns += [(iid, b) for b in boxes]
    coco = dataset(images, anns)
    by_image = {i: [] for i in images}
    for a in coco["annotations"]:
        by_image[a["image_id"]].append(a["bbox"])
    reg_by_image = {i: [] for i in images}
    for iid, items in regions.items():
        for rid, b in items:
            reg_by_image[iid].append({"id": rid, "bbox": list(b)})
            region_rows.append({"id": rid, "image_id": iid})
    manifest = {"rules": {"visible_min_value": 0.5},
                "tables": {"coco_gt.json": {"sha256": "a" * 64},
                           "regions.jsonl": {"sha256": "b" * 64}}}
    return GtData(manifest, "c" * 64, coco, tile_rows, region_rows, by_image, reg_by_image)


def model_inputs(tile_cands, ceiling=300):
    records = [{"tile": f"t{iid}", "candidates": [
        {"id": f"t{iid}#{k:04d}", "class": cls, "score": s,
         "box": [b[0], b[1], b[0] + b[2], b[1] + b[3]]}
        for k, (cls, s, b) in enumerate(cands)]} for iid, cands in tile_cands]
    manifest = {"model": {"label": "S0-Fixo", "condition": "0", "role": "fixed",
                          "checkpoint_sha256": "d" * 64},
                "ceiling": {"max_det_effective": ceiling}}
    return manifest, records


def test_cut_at_max_dets_happens_after_the_prefilter():
    gt = gt_data({1: True}, {1: [(0, 0, 100, 100)]}, {1: [(1, (400, 400, 50, 50))]})
    cands = [(2, 0.99, (400, 400, 50, 50))]                      # suppressed by the region
    cands += [(2, 0.9 - k / 1000, (200, 200, 10, 10)) for k in range(99)]  # FPs
    cands += [(2, 0.01, (0, 0, 100, 100))]                        # TP, rank 101
    manifest, records = model_inputs([(1, cands)])
    row, log = m.evaluate_model(gt, manifest, records, CFG)
    assert row["suppressed"] == 1 and row["ic_evaluated"] == 100
    assert row["tiles_over_max_dets"] == 0 and row["predictions_beyond_max_dets"] == 0
    assert row["ap50"] > 0 and row["ap_status"] == "defined"
    manifest, records = model_inputs([(1, cands[1:])])           # no suppression: 100 + TP
    row, _ = m.evaluate_model(gt, manifest, records, CFG)
    assert row["predictions_beyond_max_dets"] == 0 and row["ap50"] > 0
    manifest, records = model_inputs([(1, cands[1:-1] + [(2, 0.95, (300, 300, 9, 9))]
                                       + cands[-1:])])
    row, _ = m.evaluate_model(gt, manifest, records, CFG)
    assert row["tiles_over_max_dets"] == 1 and row["predictions_beyond_max_dets"] == 1
    assert row["ap50"] == 0.0  # the TP is the 101st kept prediction and is cut by COCOeval


def test_other_classes_never_change_ic_ap_and_excluded_tiles_are_dropped():
    gt = gt_data({1: True, 2: True, 3: False}, {1: [(0, 0, 100, 100)]}, {})
    ic = [(2, 0.6, (0, 0, 100, 100))]
    manifest, records = model_inputs([(1, ic), (2, []), (3, [(2, 0.99, (0, 0, 50, 50))])])
    base, _ = m.evaluate_model(gt, manifest, records, CFG)
    noisy = [(0, 0.99, (0, 0, 100, 100)), (5, 0.98, (10, 10, 30, 30))]
    manifest, records = model_inputs([(1, noisy + ic), (2, noisy),
                                      (3, [(2, 0.99, (0, 0, 50, 50))])])
    row, _ = m.evaluate_model(gt, manifest, records, CFG)
    assert (row["ap50_95"], row["ap50"]) == (base["ap50_95"], base["ap50"])
    assert row["ap50_95"] == pytest.approx(1.0, abs=1e-12)
    assert row["non_ic_dropped"] == 4 and row["ic_on_excluded_tiles"] == 1
    assert row["eligible_tiles"] == 2 and row["eligibility_sha256"] == base["eligibility_sha256"]


def test_saturation_is_counted_against_the_detector_ceiling():
    gt = gt_data({1: True, 2: True}, {1: [(0, 0, 100, 100)]}, {})
    full = [(k % 8, 0.9 - k / 100, (k, k, 5, 5)) for k in range(5)]
    manifest, records = model_inputs([(1, full), (2, full[:2])], ceiling=5)
    row, _ = m.evaluate_model(gt, manifest, records, CFG)
    assert row["saturated_tiles"] == 1 and row["saturated_eligible_tiles"] == 1
    assert row["detector_ceiling"] == 5


def test_deltas_are_cpf_minus_fixed_and_undefined_propagates():
    def row(ap):
        return {"ap50_95": ap, "ap50": None if ap is None else ap + 0.1,
                "ap_status": "defined" if ap is not None else "undefined_no_regular_gt"}
    rows = {"S0-Fixo": row(0.25), "S0-CPF": row(0.5), "S25-Fixo": row(None),
            "S25-CPF": row(0.1)}
    out = m.deltas(rows)
    assert out[0]["delta_ap50_95"] == 0.25 and out[0]["delta_ap50_95_pp"] == 25.0
    assert out[0]["status"] == "defined" and out[0]["delta_ap50"] == pytest.approx(0.25)
    assert out[1]["status"] == "undefined" and out[1]["delta_ap50_95"] is None
