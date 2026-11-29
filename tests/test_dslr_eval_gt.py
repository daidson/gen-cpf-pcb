"""Evaluation GT builder on synthetic DSLR archives (CPU only, no real data)."""

from __future__ import annotations

import ast
import json
import math
import shutil
import zipfile
from pathlib import Path

import pytest

from eval_fixtures import (
    MALFORMED,
    capture,
    make_roots,
    standard_decisions,
    write_json,
)
from gen_cpf_pcb import dslr_eval_gt as g
from gen_cpf_pcb.dslr_eval_geometry import RotatedBox, axis_aligned_box
from gen_cpf_pcb.dslr_source import DslrSourceError

SRC = Path(g.__file__).resolve().parent
V0 = 0.5


def kinds(exc_info):
    return {d["kind"] for d in exc_info.value.diagnostics}


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    base = tmp_path_factory.mktemp("gt")
    data = make_roots(base / "data")
    data["decisions"] = write_json(base / "decisions.json", standard_decisions(data["roles"]))
    data["gt"] = base / "gt"
    g.build_gt(data["src"], data["split"], data["test"], data["test_sha"], V0, "degrees",
               data["gt"], data["decisions"])
    return data


def build(roots, out, decisions=None, v0=V0, **kwargs):
    return g.build_gt(roots["src"], roots["split"], roots["test"], roots["test_sha"], v0,
                      "degrees", out, decisions, **kwargs)


def inventory(roots, decisions=None):
    return g.inventory_report(roots["src"], roots["split"], roots["test"], roots["test_sha"],
                              V0, "degrees", decisions)


def records(root, name):
    return [json.loads(x) for x in (root / name).read_text().splitlines()]


def by_capture(rows):
    return {r["capture"]: r for r in rows}


# ---------------------------------------------------------------- source states


def test_recording_states_are_distinguished(roots):
    report = inventory(roots)
    roles = {k: capture(v) for k, v in roots["roles"].items()}
    rows = by_capture(report["recordings"])
    expected = {"rich": "valid", "simple": "valid", "corner": "valid", "empty": "empty",
                "missing": "missing", "unreadable": "unreadable", "malformed": "malformed",
                "duplicate_source": "duplicate_source", "zero_tiles": "valid",
                "other_archive": "valid"}
    assert {role: rows[roles[role]]["state"] for role in expected} == expected
    assert rows[roles["unreadable"]]["error"].startswith("NotImplementedError")
    assert rows[roles["missing"]]["source"] is None
    assert [s["archive"] for s in rows[roles["duplicate_source"]]["source"]] == [
        "cvl_pcb_dslr_1.zip", "cvl_pcb_dslr_2.zip"]
    assert rows[roles["other_archive"]]["flags"] == ["annotation_in_other_archive"]
    assert rows[roles["other_archive"]]["source"]["same_archive_as_image"] is False
    # unknown counts are never zeros
    for role in ("missing", "unreadable", "malformed", "duplicate_source"):
        assert rows[roles[role]]["coverage"] is None
    assert rows[roles["empty"]]["coverage"]["instances"] == 0
    assert report["counts"]["recordings_without_counts"] == 4


def test_every_malformed_line_is_listed(roots):
    rows = by_capture(inventory(roots)["recordings"])
    row = rows[capture(roots["roles"]["malformed"])]
    assert row["malformed_lines"] == [{"line": 1, "reason": "fewer than five fields"},
                                      {"line": 2, "reason": "non-numeric field"}]
    assert row["rows"] == 3 and MALFORMED.count(b"\n") == 3


def test_build_requires_a_decision_for_each_non_valid_recording(roots, tmp_path):
    report = inventory(roots)
    required = {r["capture"]: r["state"] for r in report["required_decisions"]}
    roles = roots["roles"]
    assert required == {capture(roles[r]): s for r, s in (
        ("empty", "empty"), ("missing", "missing"), ("unreadable", "unreadable"),
        ("malformed", "malformed"), ("duplicate_source", "duplicate_source"))}
    with pytest.raises(DslrSourceError) as exc:
        build(roots, tmp_path / "gt")
    assert kinds(exc) == {"decision_required"}
    assert not (tmp_path / "gt").exists() and not (tmp_path / "gt.partial").exists()


@pytest.mark.parametrize("role,state", [("missing", "missing"), ("unreadable", "unreadable"),
                                        ("malformed", "malformed"),
                                        ("duplicate_source", "duplicate_source")])
def test_absent_or_broken_annotations_never_become_negatives(roots, tmp_path, role, state):
    doc = standard_decisions(roots["roles"])
    for item in doc["decisions"]:
        if item["state"] == state:
            item["action"] = "negative_confirmed"
    with pytest.raises(DslrSourceError) as exc:
        build(roots, tmp_path / "gt", write_json(tmp_path / "d.json", doc))
    assert "action_not_allowed" in kinds(exc)


def test_decision_file_errors(roots, tmp_path):
    roles = roots["roles"]
    base = standard_decisions(roles)
    cases = {
        "decision_state_differs": {"capture": capture(roles["rich"]), "state": "empty",
                                   "action": "exclude", "reason": "x"},
        "decision_unknown_capture": {"capture": "pcb99_rec1", "state": "valid",
                                     "action": "exclude", "reason": "x"},
        "decision_without_tiles": {"capture": capture(roles["zero_tiles"]), "state": "valid",
                                   "action": "exclude", "reason": "x"},
    }
    for kind, entry in cases.items():
        doc = json.loads(json.dumps(base))
        doc["decisions"].append(entry)
        with pytest.raises(DslrSourceError) as exc:
            build(roots, tmp_path / kind, write_json(tmp_path / f"{kind}.json", doc))
        assert kind in kinds(exc), kind
    doc = json.loads(json.dumps(base))
    doc["decisions"].append(dict(doc["decisions"][0]))
    with pytest.raises(DslrSourceError) as exc:
        build(roots, tmp_path / "dup", write_json(tmp_path / "dup.json", doc))
    assert kinds(exc) == {"duplicate_decision"}
    doc = json.loads(json.dumps(base))
    doc["decisions"][0]["reason"] = "  "
    with pytest.raises(DslrSourceError) as exc:
        build(roots, tmp_path / "blank", write_json(tmp_path / "blank.json", doc))
    assert kinds(exc) == {"invalid_decision"}


# ---------------------------------------------------------------- GT root content


def test_gt_root_layout_ids_and_coco_fields(roots):
    gt = roots["gt"]
    coco = json.loads((gt / "coco_gt.json").read_text())
    tiles = records(gt, "tiles.jsonl")
    test_tiles = records(roots["test"], "tiles.jsonl")
    assert [t["tile"] for t in tiles] == [t["tile"] for t in test_tiles]
    assert [t["image_id"] for t in tiles] == list(range(1, len(test_tiles) + 1))
    assert [t["file_sha256"] for t in tiles] == [t["file_sha256"] for t in test_tiles]
    eligible = [t for t in tiles if t["eligible"]]
    assert [img["id"] for img in coco["images"]] == [t["image_id"] for t in eligible]
    assert len(tiles) == 36 and len(eligible) == 20
    assert coco["categories"] == [{"id": 1, "name": "ic"}]
    ids = [a["id"] for a in coco["annotations"]]
    assert min(ids) >= 1 and len(set(ids)) == len(ids) == 10
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        assert ann["iscrowd"] == 0 and ann["category_id"] == 1 and ann["area"] == w * h
        assert w > 0 and h > 0 and 0 <= x and x + w <= 512 and 0 <= y and y + h <= 512
        assert ann["visible_fraction"] >= V0
    regions = records(gt, "regions.jsonl")
    assert len(regions) == 10 and all(0 < r["visible_fraction"] < V0 for r in regions)
    assert min(r["id"] for r in regions) >= 1
    counts = json.loads((gt / "manifest.json").read_text())["counts"]
    assert counts["eligible_tiles_with_regular_gt"] == 7
    assert counts["eligible_tiles_with_regions_only"] == 4
    assert counts["eligible_tiles_without_fragments"] == 9
    assert counts["recordings_by_status"] == {"excluded": 4, "included": 4,
                                              "negative_confirmed": 1, "no_tiles": 1}


def test_negative_and_region_only_tiles_are_kept_as_images(roots):
    tiles = by_capture_tiles(records(roots["gt"], "tiles.jsonl"))
    roles = roots["roles"]
    empty = tiles[capture(roles["empty"])]
    assert len(empty) == 4 and all(t["eligible"] and t["regular"] == 0 and t["regions"] == 0
                                   and t["status"] == "negative_confirmed" for t in empty)
    corner = tiles[capture(roles["corner"])]
    assert all(t["eligible"] and t["regular"] == 0 and t["regions"] == 1 for t in corner)
    for role in ("missing", "unreadable", "malformed", "duplicate_source"):
        assert all(not t["eligible"] and t["image_id"] >= 1 and t["status"] == "excluded"
                   for t in tiles[capture(roles[role])])
    assert capture(roles["zero_tiles"]) not in tiles


def by_capture_tiles(rows):
    out: dict[str, list] = {}
    for r in rows:
        out.setdefault(r["capture"], []).append(r)
    return out


def fragments_of(root, cap):
    coco = json.loads((root / "coco_gt.json").read_text())
    tiles = {t["image_id"]: t for t in records(root, "tiles.jsonl")}
    regular = sorted((tiles[a["image_id"]]["x"], tiles[a["image_id"]]["y"],
                      int(a["instance"].split("#L")[1]), a["visible_fraction"])
                     for a in coco["annotations"] if a["instance"].startswith(cap + "#"))
    regions = sorted((tiles[r["image_id"]]["x"], tiles[r["image_id"]]["y"],
                      int(r["instance"].split("#L")[1]), r["visible_fraction"])
                     for r in records(root, "regions.jsonl") if r["instance"].startswith(cap + "#"))
    return regular, regions


def test_rich_recording_fragments_borders_and_exact_half(roots):
    regular, regions = fragments_of(roots["gt"], capture(roots["roles"]["rich"]))
    approx = lambda rows: [(x, y, line, round(v, 6)) for x, y, line, v in rows]  # noqa: E731
    assert approx(regular) == [
        (0, 0, 1, 1.0), (0, 0, 2, 0.5), (0, 0, 9, 1.0), (0, 0, 11, 1.0),
        (0, 512, 5, 1.0), (512, 0, 2, 0.5), (512, 512, 4, 0.58)]
    assert approx(regions) == [
        (0, 0, 3, 0.4225), (0, 512, 3, 0.2275), (512, 0, 3, 0.2275), (512, 0, 4, 0.42),
        (512, 0, 6, round(14 / 60, 6)), (512, 512, 3, 0.1225)]
    exact = [v for x, y, line, v in regular if line == 2]
    assert exact == [0.5, 0.5]  # exactly 0.5 is regular (inclusive)


def test_exact_half_becomes_truncated_with_a_higher_threshold(roots, tmp_path):
    build(roots, tmp_path / "gt", roots["decisions"], v0=0.6)
    regular, regions = fragments_of(tmp_path / "gt", capture(roots["roles"]["rich"]))
    assert 2 not in {line for _, _, line, _ in regular}
    assert sorted(v for _, _, line, v in regions if line == 2) == [0.5, 0.5]
    assert 4 not in {line for _, _, line, _ in regular}  # 0.58 < 0.6
    assert sorted(round(v, 6) for _, _, line, v in regions if line == 4) == [0.42, 0.58]
    manifest = json.loads((tmp_path / "gt/manifest.json").read_text())
    assert manifest["rules"]["visible_min_value"] == 0.6


def test_rich_recording_counts_duplicates_and_frame(roots):
    row = by_capture(records(roots["gt"], "recordings.jsonl"))[capture(roots["roles"]["rich"])]
    assert row["rows"] == 12
    assert row["duplicate_rows"] == [{"line": 8, "duplicate_of": 1, "kind": "identical_fields"},
                                     {"line": 10, "duplicate_of": 9, "kind": "same_aabb"}]
    assert row["coverage"] == {"instances": 10, "instances_without_intersection": 2,
                               "instances_with_intersection": 8,
                               "instances_with_regular_fragment": 6, "fragments": 13,
                               "regular_fragments": 7, "truncated_regions": 6}
    assert row["instances_outside_image"] == 1 and row["instances_partly_outside_image"] == 1
    assert row["max_cx"] == 1200 and row["max_cy"] == 1060
    assert (row["width"], row["height"]) == (1100, 1100)
    assert row["near_duplicates"] == []
    instances = {i["line"]: i for i in records(roots["gt"], "instances.jsonl")
                 if i["capture"] == row["capture"]}
    assert sorted(instances) == [1, 2, 3, 4, 5, 6, 7, 9, 11, 12]
    assert instances[12]["aabb_in_image"] is None and instances[7]["fragments"] == 0
    assert instances[5]["aabb"][0] == -20 and instances[5]["aabb_in_image"][0] == 0


def test_eligible_coverage_excludes_unknown_and_excluded(roots):
    counts = json.loads((roots["gt"] / "manifest.json").read_text())["counts"]
    assert counts["coverage_eligible_recordings"] == {
        "instances": 14, "instances_without_intersection": 2, "instances_with_intersection": 12,
        "instances_with_regular_fragment": 9, "fragments": 20, "regular_fragments": 10,
        "truncated_regions": 10}
    # the zero-tile recording adds one instance without intersection to the known total
    assert counts["coverage_all_recordings_with_counts"]["instances"] == 15
    assert counts["coverage_all_recordings_with_counts"]["instances_without_intersection"] == 3


# ---------------------------------------------------------------- duplicates and parsing


def test_duplicate_rule_uses_the_aabb():
    rows = [RotatedBox(300, 150, 60, 30, 30, 1), RotatedBox(300, 150, 60, 30, 30, 2),
            RotatedBox(300, 150, 60, 30, 210, 3), RotatedBox(300, 150, 30, 60, 120, 4),
            RotatedBox(300, 150, 60, 30, -30, 5), RotatedBox(301, 150, 60, 30, 30, 6)]
    kept, dropped = g.deduplicate(rows)
    assert [b.line for b in kept] == [1, 6]
    assert dropped == [{"line": 2, "duplicate_of": 1, "kind": "identical_fields"},
                       {"line": 3, "duplicate_of": 1, "kind": "same_aabb"},
                       {"line": 4, "duplicate_of": 1, "kind": "same_aabb"},
                       {"line": 5, "duplicate_of": 1, "kind": "same_aabb"}]
    # 210 degrees gives the same AABB up to the last bits, not bit for bit
    a, b = axis_aligned_box(rows[0]), axis_aligned_box(rows[2])
    assert all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip(a, b))
    near = g.near_duplicates(kept)
    assert near and near[0]["lines"] == [1, 6] and near[0]["iou"] >= 0.9


def test_annotation_text_decoding_flags():
    text, flags = g.decode_annotation(b"\xef\xbb\xbf1 2 3 4 5 caf\xe9\n")
    assert flags == ["bom_removed", "invalid_utf8_replaced"] and text.startswith("1 2 3 4 5")
    boxes, bad, rows = g.parse_lines(text, "degrees")
    assert rows == 1 and not bad and boxes[0].marking.startswith("caf")
    boxes, bad, rows = g.parse_lines("\n1 2 3 4 5\n\n1 2 0 4 5\n", "degrees")
    assert rows == 2 and [b.line for b in boxes] == [2] and bad == [
        {"line": 4, "reason": "non-positive size"}]


def test_angle_unit_is_degrees_only(roots, tmp_path):
    with pytest.raises(DslrSourceError) as exc:
        g.build_gt(roots["src"], roots["split"], roots["test"], roots["test_sha"], V0,
                   "radians", tmp_path / "gt", roots["decisions"])
    assert kinds(exc) == {"angle_unit"}
    assert g.main(["build", "--archive-dir", str(roots["src"]), "--split", str(roots["split"]),
                   "--tiles-root", str(roots["test"]), "--expect-tiles-manifest-sha256",
                   roots["test_sha"], "--visible-min", "0.5", "--angle-unit", "radians",
                   "--decisions", str(roots["decisions"]), "--out",
                   str(tmp_path / "gt2")]) == 2
    # line 11 of the rich recording is 80 x 20 at 90 degrees: the AABB is 20 wide, 80 tall
    instances = {i["line"]: i for i in records(roots["gt"], "instances.jsonl")
                 if i["capture"] == capture(roots["roles"]["rich"])}
    x1, y1, x2, y2 = instances[11]["aabb"]
    assert math.isclose(x2 - x1, 20, abs_tol=1e-9) and math.isclose(y2 - y1, 80, abs_tol=1e-9)
    as_radians = axis_aligned_box(RotatedBox(300, 400, 80, 20, math.degrees(90), 11))
    assert not math.isclose(as_radians[2] - as_radians[0], 20, abs_tol=1)


# ---------------------------------------------------------------- isolation


def test_only_test_annotation_members_are_opened(roots, tmp_path, monkeypatch):
    opened = []
    original = zipfile.ZipFile.open

    def spy(self, name, *args, **kwargs):
        opened.append(name if isinstance(name, str) else name.filename)
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", spy)
    build(roots, tmp_path / "gt", roots["decisions"])
    test_caps = {r["capture"] for r in records(roots["test"], "captures.jsonl")}
    assert opened and all(n.endswith("-annot.txt") for n in opened)
    assert {n.replace("/", "_").removesuffix("-annot.txt") for n in opened} <= test_caps
    # TRAIN annotation members are poisoned, so reading one would have raised
    train_caps = {r["capture"] for r in records(roots["train"], "captures.jsonl")}
    assert not {n.replace("/", "_").removesuffix("-annot.txt") for n in opened} & train_caps


def test_reader_refuses_images_masks_and_train_annotations(roots):
    train = records(roots["train"], "captures.jsonl")[0]
    test = records(roots["test"], "captures.jsonl")[0]
    archive = roots["src"] / test["archive"]
    with g.AnnotationReader({(test["board"], test["recording"])}) as reader:
        for name in (test["image_member"], test["mask_member"],
                     f"{train['board']}/{train['recording']}-annot.txt"):
            with pytest.raises(DslrSourceError) as exc:
                reader.read(g.AnnotationRef(archive, name, 1))
            assert kinds(exc) == {"refused_member"}


def test_gt_module_does_not_import_inference_code():
    tree = ast.parse((SRC / "dslr_eval_gt.py").read_text())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in imported if m and ("collect" in m or "ultralytics" in m
                                               or "metric" in m)}


# ---------------------------------------------------------------- inputs and output


def test_wrong_partition_and_unpinned_manifest_are_refused(roots, tmp_path):
    with pytest.raises(DslrSourceError) as exc:
        g.build_gt(roots["src"], roots["split"], roots["train"], roots["train_sha"], V0,
                   "degrees", tmp_path / "gt", roots["decisions"])
    assert kinds(exc) == {"not_test_partition"}
    with pytest.raises(DslrSourceError) as exc:
        g.build_gt(roots["src"], roots["split"], roots["test"], "0" * 64, V0, "degrees",
                   tmp_path / "gt", roots["decisions"])
    assert kinds(exc) == {"tiles_manifest_not_frozen"}
    assert not (tmp_path / "gt").exists()


def test_tampered_test_tables_are_refused(roots, tmp_path):
    copy = tmp_path / "test"
    shutil.copytree(roots["test"], copy, symlinks=True)
    lines = (copy / "tiles.jsonl").read_text().splitlines(keepends=True)
    (copy / "tiles.jsonl").write_text("".join(lines[1:]))  # one tile missing
    with pytest.raises(DslrSourceError) as exc:
        g.build_gt(roots["src"], roots["split"], copy, roots["test_sha"], V0, "degrees",
                   tmp_path / "gt", roots["decisions"])
    assert kinds(exc) == {"table_hash"}


def test_output_is_new_atomic_and_isolated(roots, tmp_path):
    (tmp_path / "exists").mkdir()
    (tmp_path / "busy.partial").mkdir()
    for out, kind in ((tmp_path / "exists", "output_exists"),
                      (tmp_path / "busy", "staging_output_exists"),
                      (roots["test"] / "gt", "output_overlaps_protected"),
                      (tmp_path / "nope" / "gt", "output_parent_missing")):
        with pytest.raises(DslrSourceError) as exc:
            build(roots, out, roots["decisions"])
        assert kind in kinds(exc)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["busy.partial", "exists"]


def test_build_is_deterministic(roots, tmp_path):
    build(roots, tmp_path / "gt", roots["decisions"])
    for name in g.GT_ENTRIES:
        if name != "manifest.json":
            assert (tmp_path / "gt" / name).read_bytes() == (roots["gt"] / name).read_bytes()


def test_ids_do_not_shift_when_a_recording_is_excluded(roots, tmp_path):
    doc = standard_decisions(roots["roles"])
    doc["decisions"].append({"capture": capture(roots["roles"]["rich"]), "state": "valid",
                             "action": "exclude", "reason": "sensitivity check"})
    build(roots, tmp_path / "gt", write_json(tmp_path / "d.json", doc))
    old = json.loads((roots["gt"] / "coco_gt.json").read_text())
    new = json.loads((tmp_path / "gt/coco_gt.json").read_text())
    rich = capture(roots["roles"]["rich"])
    kept_old = {a["id"]: a for a in old["annotations"] if not a["instance"].startswith(rich)}
    assert {a["id"]: a for a in new["annotations"]} == kept_old
    assert {i["id"] for i in new["images"]} < {i["id"] for i in old["images"]}


def test_verify_detects_edits_and_rebuild_matches(roots, tmp_path):
    report = g.verify_gt(roots["gt"], roots["src"], roots["split"], roots["test"],
                         roots["test_sha"], roots["decisions"])
    assert report["status"] == "ok" and report["rebuilt"]
    with pytest.raises(DslrSourceError) as exc:
        g.verify_gt(roots["gt"], roots["src"], roots["split"], roots["test"], roots["test_sha"])
    assert "table_differs" in kinds(exc) or "manifest_differs" in kinds(exc)
    copy = tmp_path / "gt"
    shutil.copytree(roots["gt"], copy)
    coco = json.loads((copy / "coco_gt.json").read_text())
    coco["annotations"][0]["iscrowd"] = 1
    (copy / "coco_gt.json").write_text(json.dumps(coco))
    with pytest.raises(DslrSourceError) as exc:
        g.verify_gt(copy)
    assert kinds(exc) == {"table_hash"}
    (copy / "extra.txt").write_text("x")
    with pytest.raises(DslrSourceError) as exc:
        g.verify_gt(copy)
    assert kinds(exc) == {"gt_entries"}


def test_internal_consistency_checks():
    tiles = [{"tile": "t1", "image_id": 1, "eligible": True, "file": "images/t1.png",
              "regular": 1, "regions": 0}]
    coco = {"categories": [{"id": 1, "name": "ic"}],
            "images": [{"id": 1, "tile": "t1", "file_name": "images/t1.png", "width": 512,
                        "height": 512}],
            "annotations": [{"id": 0, "image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2],
                             "area": 4, "iscrowd": 0, "visible_fraction": 1.0}]}
    assert {p["kind"] for p in g.gt_consistency(coco, tiles, [], 0.5)} == {
        "annotation_record", "tile_counts"}
    coco["annotations"][0]["id"] = 1
    assert g.gt_consistency(coco, tiles, [], 0.5) == []
    coco["annotations"][0]["area"] = 5
    assert "annotation_record" in {p["kind"] for p in g.gt_consistency(coco, tiles, [], 0.5)}


def test_cli_inventory_build_verify(roots, tmp_path, capsys):
    common = ["--archive-dir", str(roots["src"]), "--split", str(roots["split"]),
              "--tiles-root", str(roots["test"]), "--expect-tiles-manifest-sha256",
              roots["test_sha"], "--visible-min", "0.5", "--angle-unit", "degrees"]
    assert g.main(["inventory", *common, "--out", str(tmp_path / "inv.json")]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["required_decisions"] == 5
    report = json.loads((tmp_path / "inv.json").read_text())
    assert report["schema"] == g.INVENTORY_SCHEMA
    assert g.main(["build", *common, "--out", str(tmp_path / "gt")]) == 2
    assert g.main(["build", *common, "--decisions", str(roots["decisions"]),
                   "--out", str(tmp_path / "gt")]) == 0
    capsys.readouterr()
    assert g.main(["verify", str(tmp_path / "gt"), "--archive-dir", str(roots["src"]),
                   "--split", str(roots["split"]), "--tiles-root", str(roots["test"]),
                   "--expect-tiles-manifest-sha256", roots["test_sha"], "--decisions",
                   str(roots["decisions"])]) == 0
    assert json.loads(capsys.readouterr().out)["rebuilt"] is True
    for missing in ("--visible-min", "--angle-unit", "--expect-tiles-manifest-sha256"):
        args = list(common)
        i = args.index(missing)
        del args[i:i + 2]
        with pytest.raises(SystemExit):
            g.main(["build", *args, "--out", str(tmp_path / "x")])
