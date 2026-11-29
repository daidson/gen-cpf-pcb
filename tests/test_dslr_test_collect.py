"""TEST inference collection with imitation detectors (CPU only, synthetic tiles)."""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from eval_fixtures import (
    LABELS,
    POISON,
    FakeDetector,
    collect_config,
    layout_boards,
    make_cohort,
    make_roots,
    rewrite_predictions,
)
from gen_cpf_pcb import dslr_collect as dc
from gen_cpf_pcb import dslr_test_collect as tc
from gen_cpf_pcb.dslr_source import DslrSourceError

SRC = Path(tc.__file__).resolve().parent


def kinds(exc_info):
    return {d["kind"] for d in exc_info.value.diagnostics}


def plan(tile: str):
    """Deterministic mix: empty tiles, IC and other classes, one tile at the ceiling."""
    digest = hashlib.sha256(tile.encode()).digest()
    n = digest[0] % 4
    rows = [(2 if k % 2 == 0 else 6, 0.9 - 0.1 * k, 10 + 40 * k, 20, 40 + 40 * k, 60)
            for k in range(n)]
    if tile.endswith("x00512_y00512") and digest[1] % 2 == 0:
        rows = [(k % 8, 0.5, k, k, k + 10, k + 10) for k in range(5)]
    return rows


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("tc")
    every = {(b, r): POISON for b, recs in layout_boards().items() for r in recs}
    roots = make_roots(base / "data", annotations=every)  # annotations unreadable everywhere
    roots["cohort"] = make_cohort(base / "cohort")
    return roots


def run(env, out, model="S0-Fixo", detector=None, cfg=None, checkpoint=None, set_id="set1",
        tiles=None, tiles_sha=None, cohort_sha=None, **kwargs):
    cfg = cfg or collect_config(max_det=5, batch=3)
    return tc.collect_test(tiles or env["test"], env["split"], tiles_sha or env["test_sha"],
                           env["cohort"]["path"], cohort_sha or env["cohort"]["sha"], model,
                           checkpoint or env["cohort"]["checkpoints"][model],
                           detector or FakeDetector(model, plan, max_det=5), cfg, set_id, out,
                           **kwargs)


def rows(root):
    return [json.loads(x) for x in (root / "predictions.jsonl").read_text().splitlines()]


def tile_names(env):
    return [json.loads(x)["tile"] for x in (env["test"] / "tiles.jsonl").read_text()
            .splitlines()]


@pytest.fixture(scope="module")
def cohort_set(env, tmp_path_factory):
    base = tmp_path_factory.mktemp("set")
    for label in LABELS:
        run(env, base / label, model=label, detector=FakeDetector(label, plan, max_det=5))
    return base


# ---------------------------------------------------------------- outputs


def test_one_record_per_tile_with_or_without_detections(env, tmp_path):
    report = run(env, tmp_path / "p")
    records = rows(tmp_path / "p")
    assert [r["tile"] for r in records] == tile_names(env) and len(records) == 40
    assert any(r["n"] == 0 for r in records) and any(r["n"] > 0 for r in records)
    manifest = json.loads((tmp_path / "p/manifest.json").read_text())
    assert manifest["tiles"]["partition"] == "test" and manifest["set_id"] == "set1"
    assert manifest["model"]["label"] == "S0-Fixo" and manifest["model"]["role"] == "fixed"
    assert manifest["ceiling"]["max_det_effective"] == 5
    counts = manifest["counts"]
    assert counts["saturated_tiles"] == sum(r["saturated"] for r in records) > 0
    assert counts["ic_candidates"] == sum(c["class"] == 2 for r in records
                                          for c in r["candidates"])
    assert counts["max_candidates_per_tile"] == 5 and counts["ic_in_saturated_tiles"] > 0
    assert manifest["names"]["2"] == "ic" and manifest["ic"] == {"class": 2, "name": "ic"}
    assert report["status"] == "ok" and report["max_det_effective"] == 5
    assert sorted(os.listdir(tmp_path / "p")) == ["manifest.json", "predictions.jsonl"]


def test_no_annotation_member_is_opened(env, tmp_path, monkeypatch):
    opened = []
    original = zipfile.ZipFile.open
    monkeypatch.setattr(zipfile.ZipFile, "open",
                        lambda self, name, *a, **k: opened.append(name) or
                        original(self, name, *a, **k))
    run(env, tmp_path / "p")
    assert opened == []


def test_collection_module_takes_no_ground_truth(capsys):
    tree = ast.parse((SRC / "dslr_test_collect.py").read_text())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in imported if m and ("eval_gt" in m or "metric" in m
                                               or "geometry" in m or "pycocotools" in m)}
    code = ("import sys; import gen_cpf_pcb.dslr_test_collect; "
            "print(sorted(m for m in sys.modules if 'eval' in m or 'pycocotools' in m "
            "or m in ('torch', 'ultralytics')))")
    out = subprocess.run([sys.executable, "-s", "-B", "-c", code], check=True,
                         capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(SRC.parent)}).stdout
    assert json.loads(out.replace("'", '"')) == []
    with pytest.raises(SystemExit):
        tc.main(["collect", "--help"])
    usage = capsys.readouterr().out
    assert "--tiles-root" in usage and "--gt" not in usage and "annot" not in usage.lower()


# ---------------------------------------------------------------- refusals


def test_wrong_partition_and_unpinned_manifest(env, tmp_path):
    with pytest.raises(DslrSourceError) as exc:
        run(env, tmp_path / "p", tiles=env["train"], tiles_sha=env["train_sha"])
    assert kinds(exc) == {"not_test_partition"}
    with pytest.raises(DslrSourceError) as exc:
        run(env, tmp_path / "p", tiles_sha="0" * 64)
    assert kinds(exc) == {"tiles_manifest_not_frozen"}
    assert not (tmp_path / "p").exists() and not (tmp_path / "p.partial").exists()


def test_train_collector_still_refuses_test(env, tmp_path):
    with pytest.raises(DslrSourceError) as exc:
        dc.collect(env["test"], env["split"], FakeDetector("T0", plan, max_det=5),
                   collect_config(max_det=5), "T0", env["cohort"]["checkpoints"]["T0"],
                   tmp_path / "pool")
    assert kinds(exc) == {"not_train_partition"}


def test_swapped_checkpoint_is_refused(env, tmp_path):
    detector = FakeDetector("S0-Fixo", plan, max_det=5)
    with pytest.raises(DslrSourceError) as exc:
        run(env, tmp_path / "p", detector=detector,
            checkpoint=env["cohort"]["checkpoints"]["S0-CPF"])
    assert kinds(exc) == {"checkpoint_differs_from_cohort"} and detector.calls == []


def test_checkpoint_trained_on_other_data_is_refused(env, tmp_path):
    for train_data in ("/abs/Projeto/coordination/gen1_data_v1/S0-CPF.yaml", "",
                       "/abs/S0-Fixo.yaml"):
        detector = FakeDetector("S0-Fixo", plan, max_det=5, train_data=train_data)
        with pytest.raises(DslrSourceError) as exc:
            run(env, tmp_path / "p", detector=detector)
        assert kinds(exc) == {"train_data_mismatch"}
    assert tc.train_data_matches("C:\\x\\coordination\\gen1_data_v1\\S0-Fixo.yaml",
                                 "coordination/gen1_data_v1/S0-Fixo.yaml")
    assert not tc.train_data_matches("/x/notcoordination/gen1_data_v1/S0-Fixo.yaml",
                                     "coordination/gen1_data_v1/S0-Fixo.yaml")


def test_class_two_must_be_ic(env, tmp_path):
    names = {i: f"c{i}" for i in range(8)}
    with pytest.raises(DslrSourceError) as exc:
        run(env, tmp_path / "p", detector=FakeDetector("S0-Fixo", plan, max_det=5, names=names))
    assert kinds(exc) == {"class_name_mismatch"}


def test_cohort_must_be_the_frozen_one(env, tmp_path):
    with pytest.raises(DslrSourceError) as exc:
        run(env, tmp_path / "p", cohort_sha="0" * 64)
    assert kinds(exc) == {"cohort_not_frozen"}
    data = json.loads(env["cohort"]["path"].read_text())
    data["cohort"]["S0-Fixo"]["sha256"] = "f" * 64  # differs from file_sha256[checkpoint]
    bad = tmp_path / "cohort.json"
    bad.write_text(json.dumps(data))
    with pytest.raises(DslrSourceError) as exc:
        tc.load_cohort(bad, hashlib.sha256(bad.read_bytes()).hexdigest())
    assert kinds(exc) == {"invalid_cohort_entry"}
    data = json.loads(env["cohort"]["path"].read_text())
    del data["cohort"]["T25"]
    bad.write_text(json.dumps(data))
    with pytest.raises(DslrSourceError) as exc:
        tc.load_cohort(bad, hashlib.sha256(bad.read_bytes()).hexdigest())
    assert kinds(exc) == {"invalid_cohort"}
    with pytest.raises(DslrSourceError) as exc:
        run(env, tmp_path / "p", model="S1-Fixo",
            checkpoint=env["cohort"]["checkpoints"]["S0-Fixo"])
    assert kinds(exc) == {"unknown_model"}


def test_nms_warning_fails_and_the_partial_output_is_never_reused(env, tmp_path):
    def warn(call, paths):
        if call == 2:
            logging.getLogger("ultralytics").warning("NMS time limit 2.050s exceeded")

    out = tmp_path / "p"
    with pytest.raises(DslrSourceError) as exc:
        run(env, out, detector=FakeDetector("S0-Fixo", plan, max_det=5, on_call=warn))
    assert kinds(exc) == {"nms_time_limit"}
    assert not out.exists() and (tmp_path / "p.partial").is_dir()
    with pytest.raises(DslrSourceError) as exc:
        run(env, out)
    assert "staging_output_exists" in kinds(exc)
    with pytest.raises(DslrSourceError) as exc:
        tc.read_predictions(tmp_path / "p.partial")
    assert kinds(exc) == {"prediction_entries"}


def test_response_problems_fail_the_run(env, tmp_path):
    cases = {"response_mismatch": lambda out: out[1:],
             "duplicate_response": lambda out: out + out[:1]}
    for kind, respond in cases.items():
        with pytest.raises(DslrSourceError) as exc:
            run(env, tmp_path / kind,
                detector=FakeDetector("S0-Fixo", plan, max_det=5, respond=respond))
        assert kinds(exc) == {kind}
    with pytest.raises(DslrSourceError) as exc:
        run(env, tmp_path / "over", detector=FakeDetector(
            "S0-Fixo", lambda t: [(2, 0.5, 1, 1, 9, 9)] * 6, max_det=5))
    assert kinds(exc) == {"max_det_exceeded"}


def test_tile_changed_on_disk_is_detected(env, tmp_path):
    copy = tmp_path / "test"
    shutil.copytree(env["test"], copy)
    first = sorted((copy / "images").iterdir())[0]
    first.write_bytes(first.read_bytes() + b"\0")
    with pytest.raises(DslrSourceError) as exc:
        run(env, tmp_path / "p", tiles=copy)
    assert kinds(exc) == {"file_hash"}


# ---------------------------------------------------------------- verification


def verify(env, root, **kwargs):
    return tc.verify_predictions(root, env["test"], env["split"], env["test_sha"],
                                 env["cohort"]["path"], env["cohort"]["sha"], **kwargs)


def test_verify_ok_and_detects_edits_and_a_missing_tile(env, cohort_set, tmp_path):
    root = cohort_set / "S0-Fixo"
    assert verify(env, root, checkpoint=env["cohort"]["checkpoints"]["S0-Fixo"])["status"] == "ok"
    with pytest.raises(DslrSourceError) as exc:
        verify(env, root, checkpoint=env["cohort"]["checkpoints"]["S0-CPF"])
    assert kinds(exc) == {"checkpoint_differs"}
    copy = tmp_path / "p"
    shutil.copytree(root, copy)
    (copy / "predictions.jsonl").write_text((copy / "predictions.jsonl").read_text()
                                            .replace('"n":0', '"n":1', 1))
    with pytest.raises(DslrSourceError) as exc:
        tc.read_predictions(copy)
    assert kinds(exc) == {"predictions_hash"}
    shutil.rmtree(copy)
    shutil.copytree(root, copy)
    rewrite_predictions(copy, rows(root)[1:])  # consistent root, one tile missing
    tc.read_predictions(copy)
    with pytest.raises(DslrSourceError) as exc:
        verify(env, copy)
    assert kinds(exc) == {"tiles_provenance_differs", "tile_sequence_differs"}


def test_verify_set_requires_one_run_of_the_six_models(env, cohort_set, tmp_path):
    roots = [cohort_set / label for label in LABELS]
    report = tc.verify_set(roots, env["test"], env["split"], env["test_sha"],
                           env["cohort"]["path"], env["cohort"]["sha"])
    assert report["status"] == "ok" and len(report["models"]) == 6

    def refused(paths):
        with pytest.raises(DslrSourceError) as exc:
            tc.verify_set(paths, env["test"], env["split"], env["test_sha"],
                          env["cohort"]["path"], env["cohort"]["sha"])
        return kinds(exc)

    assert refused(roots[:5]) == {"cohort_labels"}
    assert refused(roots[:5] + roots[:1]) == {"cohort_labels", "checkpoints_repeat"}
    other = tmp_path / "S25-CPF"
    run(env, other, model="S25-CPF", set_id="set2",
        detector=FakeDetector("S25-CPF", plan, max_det=5))
    assert refused(roots[:5] + [other]) == {"set_id_differ"}
    other2 = tmp_path / "S25-CPF-iou"
    run(env, other2, model="S25-CPF", cfg=collect_config(max_det=5, batch=3, iou=0.6),
        detector=FakeDetector("S25-CPF", plan, max_det=5))
    assert refused(roots[:5] + [other2]) == {"config_differ"}


def test_verify_set_rejects_shared_config_different_from_expected(env, cohort_set, tmp_path, capsys):
    roots = [str(cohort_set / label) for label in LABELS]
    expected = tmp_path / "inference.json"
    config = collect_config(max_det=5, batch=3)
    expected.write_text(json.dumps(vars(config)), encoding="utf-8")
    command = ["verify-set", *roots, "--tiles-root", str(env["test"]), "--split", str(env["split"]),
               "--expect-tiles-manifest-sha256", env["test_sha"], "--cohort",
               str(env["cohort"]["path"]), "--cohort-sha256", env["cohort"]["sha"],
               "--expect-config", str(expected)]
    assert tc.main(command) == 0
    capsys.readouterr()
    expected.write_text(json.dumps(dict(vars(config), conf_floor=0.05)), encoding="utf-8")
    assert tc.main(command) == 2
    diagnostics = json.loads(capsys.readouterr().err)["diagnostics"]
    assert [(d["kind"], d["model"]) for d in diagnostics] == [
        ("config_differs_from_expected", label) for label in LABELS
    ]


def test_cli_verify_and_required_arguments(env, cohort_set, capsys):
    common = ["--tiles-root", str(env["test"]), "--split", str(env["split"]),
              "--expect-tiles-manifest-sha256", env["test_sha"], "--cohort",
              str(env["cohort"]["path"]), "--cohort-sha256", env["cohort"]["sha"]]
    assert tc.main(["verify", str(cohort_set / "T0"), *common]) == 0
    assert json.loads(capsys.readouterr().out)["model"] == "T0"
    assert tc.main(["verify-set", *[str(cohort_set / x) for x in LABELS], *common]) == 0
    capsys.readouterr()
    assert tc.main(["verify", str(cohort_set / "T0"), *common[:-1], "0" * 64]) == 2
    base = ["collect", *common, "--model", "T0", "--checkpoint", "x", "--set-id", "s",
            "--imgsz", "640", "--conf-floor", "0.01", "--iou", "0.7", "--max-det", "300",
            "--class-policy", "all", "--nms", "class-aware", "--device", "cpu",
            "--batch", "1", "--out", "o"]
    for flag in ("--set-id", "--imgsz", "--conf-floor", "--iou", "--max-det", "--nms",
                 "--batch", "--cohort-sha256", "--expect-tiles-manifest-sha256"):
        args = list(base)
        i = args.index(flag)
        del args[i:i + 2]
        with pytest.raises(SystemExit):
            tc.main(args)
    with pytest.raises(SystemExit):
        tc.main([*base[:base.index("--model") + 1], "S1-Fixo", *base[base.index("--model") + 2:]])


# ---------------------------------------------------------------- optional real backend


@pytest.mark.skipif(os.environ.get("GEN_CPF_ULTRALYTICS_SMOKE") != "1",
                    reason="opt-in: set GEN_CPF_ULTRALYTICS_SMOKE=1")
def test_ultralytics_adapter_on_test_tiles_with_random_weights(env, tmp_path):
    """API shape only: random yolov8n weights with the training names, CPU, tmp outputs."""
    # the adapter sets YOLO_OFFLINE before Ultralytics is imported; keep this order
    from gen_cpf_pcb.ultralytics_detector import UltralyticsDetector  # noqa: I001

    import torch
    from ultralytics import YOLO

    from eval_fixtures import NAMES, TRAIN_DATA

    weights = tmp_path / "random_yolov8n.pt"
    model = YOLO("yolov8n.yaml")
    model.model.names = dict(NAMES)
    model.save(weights)
    ckpt = torch.load(weights, weights_only=False)
    ckpt["train_args"] = {"data": f"/abs/Projeto/{TRAIN_DATA['T0']}", "imgsz": 640, "seed": 0}
    torch.save(ckpt, weights)
    cohort = json.loads(env["cohort"]["path"].read_text())
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    entry = cohort["cohort"]["T0"]
    entry["sha256"] = sha
    entry["file_sha256"][entry["checkpoint"]] = sha
    cohort_path = tmp_path / "cohort.json"
    cohort_path.write_text(json.dumps(cohort))
    cohort_sha = hashlib.sha256(cohort_path.read_bytes()).hexdigest()
    cfg = collect_config(imgsz=128, conf_floor=0.0, max_det=20, batch=4)
    out = tmp_path / "T0"
    detector = UltralyticsDetector(weights, cfg, project=dc.staging_path(out))
    report = tc.collect_test(env["test"], env["split"], env["test_sha"], cohort_path,
                             cohort_sha, "T0", weights, detector, cfg, "smoke", out)
    assert report["tiles"] == 40 and report["status"] == "ok"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["names"]["2"] == "ic" and manifest["backend"]["offline"] is True
    assert manifest["ceiling"]["max_det_effective"] == 20
    assert all(r["n"] <= 20 for r in rows(out)) and sum(r["n"] for r in rows(out)) > 0
    assert sorted(os.listdir(out)) == ["manifest.json", "predictions.jsonl"]
