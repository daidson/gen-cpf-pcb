"""Post-NMS collector with a simulated detector (CPU only, synthetic tiles)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dslr_fixtures import SMALL_LAYOUT, file_tree, make_dataset
from gen_cpf_pcb import dslr_collect as dc
from gen_cpf_pcb import dslr_tiles
from gen_cpf_pcb.dslr_source import DslrSourceError, canonical_json, scan_archives
from gen_cpf_pcb.dslr_split import assign

SRC = Path(dc.__file__).resolve().parent
NAMES = {i: f"c{i}" for i in range(8)}
FLOOR = 0.01
MAX_DET = 6


def kinds(exc_info):
    return {d["kind"] for d in exc_info.value.diagnostics}


def config(**changes):
    base = dict(imgsz=640, conf_floor=FLOOR, iou=0.7, max_det=MAX_DET, class_policy="all",
                nms="class-aware", device="cpu", batch=4)
    base.update(changes)
    return dc.CollectionConfig(**base)


def default_plan(tile: str, max_det: int = MAX_DET):
    """Deterministic detections from the tile name; covers empty and saturated tiles."""
    digest = hashlib.sha256(tile.encode()).digest()
    n = digest[0] % (max_det + 2)
    n = min(n, max_det)
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    xy = rng.uniform(0, 400, size=(n, 2)).astype(np.float32)
    wh = rng.uniform(1, 100, size=(n, 2)).astype(np.float32)
    boxes = np.concatenate([xy, np.minimum(xy + wh, np.float32(512))], axis=1).astype(np.float32)
    scores = rng.uniform(0.02, 1.0, size=n).astype(np.float32)
    if n:
        scores[0] = np.float32(0.25)
    classes = rng.integers(0, 8, size=n).astype(np.float32)
    return boxes, scores, classes


class FakeDetector:
    def __init__(self, plan=default_plan, max_det=MAX_DET, floor=FLOOR, train_data=None,
                 respond=None, on_call=None):
        self.plan, self.max_det, self.floor = plan, max_det, floor
        self.train_data = train_data or "/x/fics_removal_v1/r000_s271126/data.yaml"
        self.respond, self.on_call = respond, on_call
        self.calls: list[list[str]] = []

    def describe(self):
        return {"backend": "fake", "backend_version": "1", "names": dict(NAMES),
                "max_det_effective": self.max_det,
                "conf_floor_float32": float(np.float32(self.floor)),
                "checkpoint_meta": {"train_data": self.train_data}}

    def predict_batch(self, images):
        paths = [item.path for item in images]
        assert all(item.rgb.shape == (512, 512, 3) and item.rgb.dtype == np.uint8
                   for item in images)
        self.calls.append(paths)
        if self.on_call:
            self.on_call(len(self.calls), paths)
        out = []
        for p in paths:
            boxes, scores, classes = self.plan(Path(p).stem)
            out.append(dc.RawDetections(p, (512, 512), boxes, scores, classes))
        return self.respond(out) if self.respond else out


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    base = tmp_path_factory.mktemp("roots")
    src = make_dataset(base / "src", SMALL_LAYOUT)
    split = base / "split.json"
    split.write_text(canonical_json(assign(scan_archives(src).boards(), seed=42, n_train=4,
                                           n_test=2)))
    dslr_tiles.build_partition(src, split, "train", base / "train")
    dslr_tiles.build_partition(src, split, "test", base / "test")
    (base / "T0.pt").write_bytes(b"teacher zero weights")
    (base / "T25.pt").write_bytes(b"teacher twenty-five weights")
    return {"src": src, "split": split, "train": base / "train", "test": base / "test",
            "T0": base / "T0.pt", "T25": base / "T25.pt"}


def run(roots, out, detector=None, cfg=None, teacher="T0", **kwargs):
    return dc.collect(roots["train"], roots["split"], detector or FakeDetector(),
                      cfg or config(), teacher, roots[teacher], out, **kwargs)


def pool_rows(root):
    return [json.loads(x) for x in (root / "pool.jsonl").read_text().splitlines()]


def train_tiles(roots):
    return [json.loads(x)["tile"] for x in (roots["train"] / "tiles.jsonl").read_text()
            .splitlines()]


# ---------------------------------------------------------------- outputs


def test_one_record_per_tile_including_empty_ones(roots, tmp_path):
    report = run(roots, tmp_path / "pool")
    rows = pool_rows(tmp_path / "pool")
    assert [r["tile"] for r in rows] == train_tiles(roots)
    assert report["tiles"] == len(rows) == 23
    empty = [r for r in rows if r["n"] == 0]
    assert empty and all(r["candidates"] == [] and not r["saturated"] for r in empty)
    assert sorted(os.listdir(tmp_path / "pool")) == ["manifest.json", "pool.jsonl"]
    manifest = json.loads((tmp_path / "pool/manifest.json").read_text())
    assert manifest["counts"]["tiles_without_candidates"] == len(empty)
    assert manifest["teacher"]["checkpoint_sha256"] == hashlib.sha256(
        roots["T0"].read_bytes()).hexdigest()
    assert manifest["tiles"]["tiles"] == 23 and manifest["tiles"]["partition"] == "train"
    assert manifest["config"]["conf_floor_float32"] == float(np.float32(FLOOR))
    tiles_table = {json.loads(x)["tile"]: json.loads(x) for x in
                   (roots["train"] / "tiles.jsonl").read_text().splitlines()}
    for row in rows:
        assert row["file_sha256"] == tiles_table[row["tile"]]["file_sha256"]


def test_scores_and_boxes_are_preserved_exactly(roots, tmp_path):
    run(roots, tmp_path / "pool")
    for row in pool_rows(tmp_path / "pool"):
        boxes, scores, classes = default_plan(row["tile"])
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), int(classes[i]),
                                                          *map(float, boxes[i])))
        assert [c["score"] for c in row["candidates"]] == [float(scores[i]) for i in order]
        assert [c["box"] for c in row["candidates"]] == [[float(v) for v in boxes[i]]
                                                         for i in order]
        for cand in row["candidates"]:
            assert np.float32(cand["score"]) == cand["score"]
    all_scores = [c["score"] for r in pool_rows(tmp_path / "pool") for c in r["candidates"]]
    assert 0.25 in all_scores  # exactly the fixed control, kept above the floor


def test_candidate_ids_follow_the_canonical_order(roots, tmp_path):
    run(roots, tmp_path / "pool")
    for row in pool_rows(tmp_path / "pool"):
        assert [c["id"] for c in row["candidates"]] == [f"{row['tile']}#{k:04d}"
                                                        for k in range(row["n"])]
        keys = [(-c["score"], c["class"], *c["box"]) for c in row["candidates"]]
        assert keys == sorted(keys)


def test_pool_is_deterministic_and_independent_of_backend_order(roots, tmp_path):
    run(roots, tmp_path / "a")

    def shuffled(tile):
        boxes, scores, classes = default_plan(tile)
        perm = np.random.default_rng(len(tile)).permutation(len(scores))
        return boxes[perm], scores[perm], classes[perm]

    run(roots, tmp_path / "b", FakeDetector(plan=shuffled))
    run(roots, tmp_path / "c", FakeDetector(respond=lambda out: list(reversed(out))))
    assert file_tree(tmp_path / "a") == file_tree(tmp_path / "b") == file_tree(tmp_path / "c")


def test_saturation_is_recorded(roots, tmp_path):
    run(roots, tmp_path / "pool")
    rows = pool_rows(tmp_path / "pool")
    saturated = [r for r in rows if r["saturated"]]
    assert saturated and all(r["n"] == MAX_DET for r in saturated)
    manifest = json.loads((tmp_path / "pool/manifest.json").read_text())
    assert manifest["counts"]["saturated_tiles"] == len(saturated)


def test_one_backend_call_per_batch(roots, tmp_path):
    detector = FakeDetector()
    run(roots, tmp_path / "pool", detector, config(batch=5))
    assert [len(c) for c in detector.calls] == [5, 5, 5, 5, 3]


def test_backend_default_max_det_uses_the_detector_value(roots, tmp_path):
    run(roots, tmp_path / "pool", cfg=config(max_det=None))
    manifest = json.loads((tmp_path / "pool/manifest.json").read_text())
    assert manifest["config"]["max_det_requested"] is None
    assert manifest["backend"]["max_det_effective"] == MAX_DET


# ---------------------------------------------------------------- floor rule


@pytest.mark.parametrize("floor,ok", [
    (0.01, True), (0.0, True), (0.2499, True), (0.24999999, True), (0.249999995, False),
    (0.25, False),
    (0.3, False), (-0.01, False), (float("nan"), False), (True, False),
])
def test_floor_must_be_below_025_in_float32(floor, ok):
    if ok:
        config(conf_floor=floor).validate()
    else:
        with pytest.raises(dc.CollectorError):
            config(conf_floor=floor).validate()


def test_float32_floor_rule_explained():
    # below 0.25 the float32 spacing is 2**-26; closer values round to 0.25 itself
    assert 0.249999995 < 0.25 and np.float32(0.249999995) == np.float32(0.25)
    assert np.float32(0.24999999) < np.float32(0.25)


def test_score_at_the_floor_is_a_backend_violation(roots, tmp_path):
    floor32 = np.float32(FLOOR)

    def at_floor(tile):
        return (np.array([[1, 1, 10, 10]], np.float32), np.array([floor32], np.float32),
                np.array([0], np.float32))

    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "pool", FakeDetector(plan=at_floor))
    assert "invalid_candidate" in kinds(info)


# ---------------------------------------------------------------- invalid responses


def single(box=(1, 1, 10, 10), score=0.5, cls=0, dtype=np.float32):
    return lambda tile: (np.array([box], dtype), np.array([score], dtype),
                         np.array([cls], np.float32))


@pytest.mark.parametrize("plan,kind", [
    (single(box=(float("nan"), 1, 10, 10)), "invalid_candidate"),
    (single(box=(1, 1, 513, 10)), "invalid_candidate"),
    (single(box=(20, 1, 10, 10)), "invalid_candidate"),
    (single(box=(-1, 1, 10, 10)), "invalid_candidate"),
    (single(cls=8), "invalid_candidate"),
    (single(cls=-1), "invalid_candidate"),
    (single(cls=2.5), "invalid_candidate"),
    (single(score=1.5), "invalid_candidate"),
    (single(score=float("nan")), "invalid_candidate"),
    (single(dtype=np.float64), "dtype"),
    (lambda tile: (np.zeros((2, 4), np.float32), np.ones(1, np.float32) / 2,
                   np.zeros(1, np.float32)), "array_shapes"),
    (lambda tile: (np.tile(np.float32([1, 1, 5, 5]), (MAX_DET + 1, 1)),
                   np.full(MAX_DET + 1, 0.5, np.float32), np.zeros(MAX_DET + 1, np.float32)),
     "max_det_exceeded"),
])
def test_invalid_detections_fail_the_run(roots, tmp_path, plan, kind):
    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "pool", FakeDetector(plan=plan))
    assert kind in kinds(info)
    assert not (tmp_path / "pool").exists()


def test_wrong_image_shape(roots, tmp_path):
    def respond(out):
        return [dc.RawDetections(r.path, (640, 640), r.boxes, r.scores, r.classes) for r in out]

    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "pool", FakeDetector(respond=respond))
    assert "image_shape" in kinds(info)


@pytest.mark.parametrize("respond,kind", [
    (lambda out: out[:-1], "response_mismatch"),
    (lambda out: out + out[:1], "duplicate_response"),
    (lambda out: out[:-1] + [dc.RawDetections("/elsewhere/x.png", (512, 512), *default_plan("x"))],
     "response_mismatch"),
])
def test_missing_duplicate_or_unknown_responses(roots, tmp_path, respond, kind):
    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "pool", FakeDetector(respond=respond))
    assert kind in kinds(info)
    assert not (tmp_path / "pool").exists()


def test_nms_time_limit_warning_fails_the_run(roots, tmp_path):
    def warn(call, paths):
        if call == 2:
            logging.getLogger("ultralytics").warning("NMS time limit 2.200s exceeded")

    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "pool", FakeDetector(on_call=warn))
    assert kinds(info) == {"nms_time_limit"}
    assert not (tmp_path / "pool").exists()


def test_partial_pool_is_never_published_or_reused(roots, tmp_path):
    def boom(call, paths):
        if call == 3:
            raise RuntimeError("device lost")

    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "pool", FakeDetector(on_call=boom))
    assert "partial pool left at" in str(info.value)
    assert not (tmp_path / "pool").exists()
    assert os.listdir(tmp_path / "pool.partial") == ["pool.jsonl"]
    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "pool")
    assert "staging_output_exists" in kinds(info)
    with pytest.raises(dc.CollectorError) as info:
        dc.verify_pool(tmp_path / "pool.partial", roots["train"], roots["split"])
    assert kinds(info) == {"pool_entries"}


# ---------------------------------------------------------------- inputs


def test_test_partition_is_refused_before_any_call(roots, tmp_path):
    detector = FakeDetector()
    with pytest.raises(dc.CollectorError) as info:
        dc.collect(roots["test"], roots["split"], detector, config(), "T0", roots["T0"],
                   tmp_path / "pool")
    assert kinds(info) == {"not_train_partition"}
    assert detector.calls == [] and not (tmp_path / "pool").exists()
    assert not (tmp_path / "pool.partial").exists()


@pytest.mark.parametrize("row", [
    {"tile": "x", "file": "../x.png"},
    {"tile": "x", "file": "images/../../x.png"},
    {"tile": "x", "file": "/tmp/x.png"},
    {"tile": "../x", "file": "images/../x.png"},
    {"tile": "a/b", "file": "images/a/b.png"},
    {"tile": "x", "file": "labels/x.png"},
])
def test_paths_outside_the_images_directory_are_refused(roots, row):
    with pytest.raises(dc.CollectorError) as info:
        dc.tile_ref(roots["train"], {**row, "width": 512, "height": 512, "file_sha256": "0"})
    assert kinds(info) == {"path_outside_images"}


def test_symlinked_tile_is_refused(tmp_path):
    images = tmp_path / "root/images"
    images.mkdir(parents=True)
    (tmp_path / "outside.png").write_bytes(b"x")
    (images / "t.png").symlink_to(tmp_path / "outside.png")
    with pytest.raises(dc.CollectorError) as info:
        dc.tile_ref(tmp_path / "root", {"tile": "t", "file": "images/t.png", "width": 512,
                                        "height": 512, "file_sha256": "0"})
    assert kinds(info) == {"path_outside_images"}


def test_tampered_tiles_root_is_refused_before_any_call(roots, tmp_path):
    copy = tmp_path / "train"
    shutil.copytree(roots["train"], copy)
    first = sorted((copy / "images").iterdir())[0]
    first.write_bytes(first.read_bytes()[:-1] + b"\0")
    detector = FakeDetector()
    with pytest.raises(DslrSourceError) as info:
        dc.collect(copy, roots["split"], detector, config(), "T0", roots["T0"], tmp_path / "p")
    assert "file_hash" in kinds(info) and detector.calls == []


def test_tile_changed_during_collection_is_detected(roots, tmp_path):
    copy = tmp_path / "train"
    shutil.copytree(roots["train"], copy)
    last = copy / "images" / f"{train_tiles(roots)[-1]}.png"

    def tamper(call, paths):
        if call == 1:
            last.write_bytes(last.read_bytes() + b"\0")

    with pytest.raises(dc.CollectorError) as info:
        dc.collect(copy, roots["split"], FakeDetector(on_call=tamper), config(), "T0",
                   roots["T0"], tmp_path / "pool")
    assert kinds(info) == {"tile_hash"}


def test_tile_pixels_must_match_the_table(roots, tmp_path):
    ref = dc.load_train_tiles(roots["train"], roots["split"])[0][0]
    image = dc.read_tile(ref)
    assert image.rgb.shape == (512, 512, 3)
    assert hashlib.sha256(image.rgb.tobytes()).hexdigest() == ref.rgb_sha256
    forged = dc.TileRef(ref.tile, ref.file, ref.path, ref.file_sha256, "0" * 64)
    with pytest.raises(dc.CollectorError) as info:
        dc.read_tile(forged)
    assert kinds(info) == {"tile_pixels"}


def test_split_mismatch_is_refused(roots, tmp_path):
    other = tmp_path / "other.json"
    other.write_text(canonical_json(assign(scan_archives(roots["src"]).boards(), seed=7,
                                           n_train=4, n_test=2)))
    with pytest.raises(DslrSourceError) as info:
        dc.collect(roots["train"], other, FakeDetector(), config(), "T0", roots["T0"],
                   tmp_path / "pool")
    assert "split_differs" in kinds(info)


@pytest.mark.parametrize("change", [
    dict(imgsz=500), dict(imgsz=0), dict(batch=0), dict(batch=True), dict(max_det=0),
    dict(iou=0.0), dict(iou=1.5), dict(class_policy="ic"), dict(nms="none"), dict(device=""),
])
def test_invalid_configuration(change):
    with pytest.raises(dc.CollectorError):
        config(**change).validate()


def test_detector_must_match_configuration(roots, tmp_path):
    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "a", FakeDetector(max_det=7))
    assert kinds(info) == {"max_det_mismatch"}
    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "b", FakeDetector(floor=0.02))
    assert kinds(info) == {"floor_mismatch"}


def test_expected_training_data_guards_against_swapped_teachers(roots, tmp_path):
    with pytest.raises(dc.CollectorError) as info:
        run(roots, tmp_path / "a", expect_train_data="r025_s271126")
    assert kinds(info) == {"train_data_mismatch"}
    run(roots, tmp_path / "b", expect_train_data="r000_s271126")


def test_output_isolation(roots, tmp_path):
    (tmp_path / "taken").mkdir()
    cases = [(tmp_path / "taken", {}, "output_exists"),
             (roots["train"] / "pool", {}, "output_overlaps_protected"),
             (roots["T0"].parent / "T0.pt" / "pool", {}, "output_overlaps_protected"),
             (tmp_path / "guarded" / "pool", {"protect": [tmp_path / "guarded"]},
              "output_overlaps_protected")]
    (tmp_path / "guarded").mkdir()
    for out, kwargs, kind in cases:
        with pytest.raises(dc.CollectorError) as info:
            run(roots, out, **kwargs)
        assert kind in kinds(info), (out, kinds(info))


def test_inputs_are_not_modified(roots, tmp_path):
    before = file_tree(roots["train"]), roots["split"].read_bytes(), file_tree(roots["test"])
    run(roots, tmp_path / "pool")
    assert (file_tree(roots["train"]), roots["split"].read_bytes(),
            file_tree(roots["test"])) == before


# ---------------------------------------------------------------- verification


@pytest.fixture
def built(roots, tmp_path):
    run(roots, tmp_path / "T0")
    run(roots, tmp_path / "T25", teacher="T25")
    return tmp_path / "T0", tmp_path / "T25"


def _copy(src, dst, edit):
    shutil.copytree(src, dst)
    edit(dst)
    return dst


def _rewrite(root, mutate):
    rows = pool_rows(root)
    mutate(rows)
    text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    (root / "pool.jsonl").write_text(text)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["tables"]["pool.jsonl"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest))


def _first_with_candidates(rows):
    return next(r for r in rows if r["n"])


def test_verify_detects_tampering(roots, built, tmp_path):
    t0, _ = built
    assert dc.verify_pool(t0, roots["train"], roots["split"], roots["T0"])["status"] == "ok"
    cases = {
        "raw_edit": (lambda r: (r / "pool.jsonl").write_text(
            (r / "pool.jsonl").read_text().replace('"n":0', '"n":1', 1)), "pool_hash"),
        "score": (lambda r: _rewrite(r, lambda rows: _first_with_candidates(rows)["candidates"]
                                     [0].__setitem__("score", 0.75)), "candidates_hash"),
        "drop_tile": (lambda r: _rewrite(r, lambda rows: rows.pop()), "tile_sequence_differs"),
        "extra_entry": (lambda r: (r / "labels").mkdir(), "pool_entries"),
        "id": (lambda r: _rewrite(r, lambda rows: _first_with_candidates(rows)["candidates"]
                                  [0].__setitem__("id", "x#0000")), "invalid_candidate"),
    }
    for name, (edit, kind) in cases.items():
        copy = _copy(t0, tmp_path / f"copy_{name}", edit)
        with pytest.raises(dc.CollectorError) as info:
            dc.verify_pool(copy, roots["train"], roots["split"])
        assert kind in kinds(info), (name, kinds(info))
    with pytest.raises(dc.CollectorError) as info:
        dc.verify_pool(t0, roots["train"], roots["split"], roots["T25"])
    assert kinds(info) == {"checkpoint_differs"}


def test_verify_set(roots, built, tmp_path):
    t0, t25 = built
    report = dc.verify_set([t0, t25], roots["train"], roots["split"])
    assert [p["teacher"] for p in report["pools"]] == ["T0", "T25"]
    with pytest.raises(dc.CollectorError) as info:
        dc.verify_set([t0, t0], roots["train"], roots["split"])
    assert {"teacher_labels_repeat", "checkpoints_repeat"} <= kinds(info)
    run(roots, tmp_path / "T25_iou", cfg=config(iou=0.6), teacher="T25")
    with pytest.raises(dc.CollectorError) as info:
        dc.verify_set([t0, tmp_path / "T25_iou"], roots["train"], roots["split"])
    assert "config_differ" in kinds(info)


def test_cli_verify_and_verify_set(roots, built, capsys):
    t0, t25 = built
    common = ["--tiles-root", str(roots["train"]), "--split", str(roots["split"])]
    assert dc.main(["verify", str(t0), *common, "--checkpoint", str(roots["T0"])]) == 0
    assert dc.main(["verify-set", str(t0), str(t25), *common]) == 0
    capsys.readouterr()
    assert dc.main(["verify", str(t0), *common, "--checkpoint", str(roots["T25"])]) == 2
    assert "checkpoint_differs" in capsys.readouterr().err


def test_cli_requires_every_scientific_parameter(capsys):
    full = ["collect", "--tiles-root", "t", "--split", "s", "--teacher", "T0", "--checkpoint",
            "c", "--imgsz", "640", "--conf-floor", "0.001", "--iou", "0.7", "--max-det", "300",
            "--class-policy", "all", "--nms", "class-aware", "--device", "0", "--batch", "16",
            "--out", "o"]
    for flag in ("--imgsz", "--conf-floor", "--iou", "--max-det", "--class-policy", "--nms",
                 "--device", "--batch"):
        i = full.index(flag)
        with pytest.raises(SystemExit):
            dc.main(full[:i] + full[i + 2:])
    capsys.readouterr()


# ---------------------------------------------------------------- adapter, no torch


class _Arr:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Result:
    def __init__(self, path, data, shape=(512, 512, 3)):
        self.path, self.orig_shape = path, shape
        self.boxes = type("B", (), {"data": _Arr(data)})()


def test_results_conversion_without_torch():
    from gen_cpf_pcb.ultralytics_detector import results_to_raw

    data = np.array([[1, 2, 30, 40, 0.25, 2], [5, 6, 7, 8, 0.9, 0]], np.float32)
    raw, = results_to_raw([_Result("image0.jpg", data)], ["/a/t.png"])
    assert raw.path == "/a/t.png" and raw.image_shape == (512, 512)
    assert raw.scores.tolist() == [0.25, np.float32(0.9)] and raw.classes.tolist() == [2, 0]
    assert raw.boxes.dtype == np.float32 and raw.boxes.shape == (2, 4)
    empty, = results_to_raw([_Result("image0.jpg", np.zeros((0, 6), np.float32))], ["/a/u.png"])
    assert empty.scores.shape == (0,)
    with pytest.raises(dc.CollectorError):
        results_to_raw([_Result("x", data.astype(np.float16))], ["/a/t.png"])
    with pytest.raises(dc.CollectorError):
        results_to_raw([_Result("x", data[:, :5])], ["/a/t.png"])
    with pytest.raises(dc.CollectorError) as info:
        results_to_raw([_Result("x", data)], ["/a/t.png", "/a/u.png"])
    assert kinds(info) == {"backend_result_count"}


def test_module_imports_stay_light_and_offline():
    code = ("import sys, os; import gen_cpf_pcb.dslr_collect; a = 'torch' in sys.modules or "
            "'ultralytics' in sys.modules; import gen_cpf_pcb.ultralytics_detector; "
            "b = 'torch' in sys.modules or 'ultralytics' in sys.modules; "
            "print(a, b, os.environ.get('YOLO_OFFLINE'))")
    env = {k: v for k, v in os.environ.items() if k != "YOLO_OFFLINE"}
    env["PYTHONPATH"] = str(SRC.parent)
    out = subprocess.run([sys.executable, "-s", "-B", "-c", code], env=env, check=True,
                         capture_output=True, text=True).stdout.split()
    assert out == ["False", "False", "true"]


# ---------------------------------------------------------------- opt-in Ultralytics smoke


@pytest.mark.skipif(os.environ.get("GEN_CPF_ULTRALYTICS_SMOKE") != "1",
                    reason="opt-in: set GEN_CPF_ULTRALYTICS_SMOKE=1")
def test_ultralytics_adapter_smoke_with_random_weights(roots, tmp_path):
    """API shape only: random yolov8n weights, synthetic tiles, CPU, tmp outputs."""
    from gen_cpf_pcb.ultralytics_detector import UltralyticsDetector
    from ultralytics import YOLO

    weights = tmp_path / "random_yolov8n.pt"
    YOLO("yolov8n.yaml").save(weights)
    cfg = config(imgsz=128, conf_floor=0.0, max_det=20, batch=8)
    out = tmp_path / "pool"
    detector = UltralyticsDetector(weights, cfg, project=dc.staging_path(out))
    report = dc.collect(roots["train"], roots["split"], detector, cfg, "T0", weights, out)
    assert report["tiles"] == 23
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["backend"]["backend_version"] and manifest["backend"]["offline"] is True
    assert manifest["backend"]["anchors"] == (16 * 16 + 8 * 8 + 4 * 4)
    assert len(manifest["names"]) == 80
    assert dc.verify_pool(out, roots["train"], roots["split"], weights)["status"] == "ok"
    rows = pool_rows(out)
    assert sum(r["n"] for r in rows) > 0 and all(r["n"] <= 20 for r in rows)
    assert manifest["backend"]["logger_level"] in ("DEBUG", "INFO", "WARNING")


@pytest.mark.skipif(os.environ.get("GEN_CPF_ULTRALYTICS_SMOKE") != "1",
                    reason="opt-in: set GEN_CPF_ULTRALYTICS_SMOKE=1")
def test_ultralytics_nms_warning_reaches_the_collector(roots, tmp_path):
    """The real Ultralytics LOGGER warning must stop the run."""
    from gen_cpf_pcb.ultralytics_detector import UltralyticsDetector
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    weights = tmp_path / "random_yolov8n.pt"
    YOLO("yolov8n.yaml").save(weights)
    cfg = config(imgsz=128, conf_floor=0.0, max_det=20, batch=8)
    out = tmp_path / "pool"
    detector = UltralyticsDetector(weights, cfg, project=dc.staging_path(out))
    original = detector.predict_batch

    def warn_then_predict(images):
        LOGGER.warning("NMS time limit 9.900s exceeded")
        return original(images)

    detector.predict_batch = warn_then_predict
    with pytest.raises(dc.CollectorError) as info:
        dc.collect(roots["train"], roots["split"], detector, cfg, "T0", weights, out)
    assert kinds(info) == {"nms_time_limit"}
    with pytest.raises(dc.CollectorError) as info:
        UltralyticsDetector(tmp_path / "yolov8m.pt", cfg, project=tmp_path / "unused")
    assert kinds(info) == {"checkpoint_missing"}


@pytest.mark.skipif(os.environ.get("GEN_CPF_ULTRALYTICS_SMOKE") != "1",
                    reason="opt-in: set GEN_CPF_ULTRALYTICS_SMOKE=1")
def test_ultralytics_input_routes_agree(roots, tmp_path):
    """Array route (collector), PIL path route and cv2 file route give the same output."""
    from gen_cpf_pcb.ultralytics_detector import UltralyticsDetector
    from ultralytics import YOLO

    weights = tmp_path / "random_yolov8n.pt"
    YOLO("yolov8n.yaml").save(weights)
    cfg = config(imgsz=128, conf_floor=0.0, max_det=20, batch=3)
    detector = UltralyticsDetector(weights, cfg, project=tmp_path / "backend")
    tiles = dc.load_train_tiles(roots["train"], roots["split"])[0][:3]
    images = [dc.read_tile(t) for t in tiles]
    via_arrays = detector.predict_batch(images)
    kwargs = detector.kwargs
    via_pil = detector.model.predict(source=[str(t.path) for t in tiles], **kwargs)
    listing = tmp_path / "tiles.txt"
    listing.write_text("".join(f"{t.path}\n" for t in tiles))
    via_cv2 = detector.model.predict(source=str(listing), **kwargs)
    assert [r.path for r in via_cv2] == [str(t.path) for t in tiles]
    for a, b, c in zip(via_arrays, via_pil, via_cv2):
        pil = b.boxes.data.cpu().numpy()
        cv2 = c.boxes.data.cpu().numpy()
        assert len(a.scores) > 0
        assert np.array_equal(a.boxes, pil[:, :4]) and np.array_equal(a.scores, pil[:, 4])
        assert np.array_equal(a.boxes, cv2[:, :4]) and np.array_equal(a.scores, cv2[:, 4])
        assert np.array_equal(a.classes, cv2[:, 5])
    assert not (tmp_path / "backend").exists()
