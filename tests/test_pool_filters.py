"""Fixed and CPF-inspired arms from one verified pool (scripted GMM backend)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np
import pytest

from dslr_fixtures import file_tree
from gen_cpf_pcb import pool_filters as pf
from gen_cpf_pcb.dslr_source import DslrSourceError
from pool_fixtures import BELOW_025, MAX_DET, MidpointGmm, build_world, config_dict


def kinds(exc_info):
    return {d["kind"] for d in exc_info.value.diagnostics}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("world"))


def write_config(path, **kwargs):
    path.write_text(json.dumps(config_dict(**kwargs)))
    return path


def build(world, tmp_path, teacher="T0", backend=None, fixed=True, cpf=True, **cfg):
    config = write_config(tmp_path / f"cpf_{teacher}.json", **cfg)
    return pf.build_arms(world[teacher], world["train"], world["split"],
                         fixed=("S-Fixo", tmp_path / f"{teacher}_fixed") if fixed else None,
                         cpf=("S-CPF", tmp_path / f"{teacher}_cpf") if cpf else None,
                         cpf_config=config if cpf else None, backend=backend or MidpointGmm())


def rows(root, table="accepted.jsonl"):
    return [json.loads(x) for x in (root / table).read_text().splitlines()]


def by_tile(root):
    return {r["tile"]: r for r in rows(root)}


@pytest.fixture(scope="module")
def arms(world, tmp_path_factory):
    base = tmp_path_factory.mktemp("arms")
    build(world, base)
    return base / "T0_fixed", base / "T0_cpf"


# ---------------------------------------------------------------- outputs


def test_every_tile_gets_an_image_link_and_a_label(world, arms):
    for root in arms:
        names = [r["tile"] for r in rows(root)]
        assert names == world["order"]
        assert sorted(os.listdir(root / "labels")) == sorted(f"{t}.txt" for t in names)
        for tile in names:
            link = root / "images" / f"{tile}.png"
            assert link.is_symlink()
            assert os.readlink(link) == str((world["train"] / "images" / f"{tile}.png").resolve())
        empty = world["order"][0]
        assert (root / "labels" / f"{empty}.txt").read_bytes() == b""


def test_labels_are_five_columns_and_follow_the_side_file(world, arms):
    pool = {json.loads(x)["tile"]: json.loads(x) for x in
            (world["T0"] / "pool.jsonl").read_text().splitlines()}
    for root in arms:
        for row in rows(root):
            text = (root / row["label"]).read_text()
            assert hashlib.sha256(text.encode()).hexdigest() == row["label_sha256"]
            lines = text.splitlines()
            assert len(lines) == len(row["accepted_ids"]) == len(row["accepted_scores"])
            cands = {c["id"]: c for c in pool[row["tile"]]["candidates"]}
            for line, cid, score in zip(lines, row["accepted_ids"], row["accepted_scores"]):
                parts = line.split()
                assert len(parts) == 5 and int(parts[0]) == cands[cid]["class"]
                assert cands[cid]["score"] == score
                x1, y1, x2, y2 = cands[cid]["box"]
                assert float(parts[1]) == (x1 + x2) / 2 / 512
                assert float(parts[3]) == (x2 - x1) / 512


def test_fixed_arm_is_inclusive_at_025(world, arms):
    fixed = by_tile(arms[0])
    tile = world["order"][1]
    assert fixed[tile]["accepted_scores"] == [float(np.float32(0.9)), 0.25]
    pool = json.loads((world["T0"] / "pool.jsonl").read_text().splitlines()[1])
    assert BELOW_025 in [c["score"] for c in pool["candidates"]]


def test_cpf_arm_is_strict_and_reports_groups(world, arms):
    cpf = arms[1]
    groups = {g["group"]: g for g in rows(cpf, "groups.jsonl")}
    assert list(groups) == world["order"]  # tile grouping: one group per tile, pool order
    empty, ties, low, equal = (world["order"][i] for i in (0, 2, 5, 6))
    assert groups[empty]["outcome"] == "empty_group" and groups[empty]["reason"] is None
    assert groups[ties]["outcome"] == "fit_none_accepted"
    assert groups[ties]["threshold"] == float(np.float32(0.7))
    assert groups[low]["outcome"] == "fallback_low_n" and groups[low]["n"] == 2
    assert groups[equal]["outcome"] == "fallback_empty_component"
    assert by_tile(cpf)[ties]["accepted_ids"] == []
    manifest = json.loads((cpf / "manifest.json").read_text())
    assert sum(manifest["counts"]["groups_by_outcome"].values()) == len(groups)
    assert "not the PWOOD CPF" in manifest["rule"]["nature"]


def test_exclusions_apply_to_both_arms(world, arms):
    tile = world["order"][4]
    for root in arms:
        row = by_tile(root)[tile]
        reasons = sorted(e["reason"] for e in row["excluded"])
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["exclusion_rule"] == pf.EXCLUSION_RULE
        if reasons:
            assert set(reasons) <= {"zero_area", "duplicate_row"}
    fixed = by_tile(arms[0])[tile]
    assert sorted(e["reason"] for e in fixed["excluded"]) == ["duplicate_row", "zero_area"]
    assert len(fixed["accepted_ids"]) == 1 and fixed["rule_accepted"] == 3


def test_saturated_tile_is_counted(world, arms):
    for root in arms:
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["counts"]["saturated_tiles"] >= 1
        assert by_tile(root)[world["order"][3]]["saturated"] is True
        assert by_tile(root)[world["order"][3]]["candidates"] == MAX_DET


def test_manifest_records_provenance(world, arms):
    pool_manifest = (world["T0"] / "manifest.json").read_bytes()
    for root in arms:
        m = json.loads((root / "manifest.json").read_text())
        assert m["pool"]["manifest_sha256"] == hashlib.sha256(pool_manifest).hexdigest()
        assert m["pool"]["pool_sha256"] == hashlib.sha256(
            (world["T0"] / "pool.jsonl").read_bytes()).hexdigest()
        assert m["teacher"]["label"] == "T0"
        assert set(m["code"]["source_sha256"]) >= {"cpf_rule.py", "pool_filters.py",
                                                   "dslr_collect.py"}
    cpf = json.loads((arms[1] / "manifest.json").read_text())
    assert cpf["rule"]["config_sha256"] and cpf["backend"]["backend"] == "scripted-midpoint"


def test_groupings_change_groups_not_tiles(world, tmp_path):
    reports = {}
    for grouping in ("tile", "recording", "board"):
        sub = tmp_path / grouping
        sub.mkdir()
        build(world, sub, fixed=False, grouping=grouping)
        groups = rows(sub / "T0_cpf", "groups.jsonl")
        reports[grouping] = groups
        assert [r["tile"] for r in rows(sub / "T0_cpf")] == world["order"]
        assert sum(g["n"] for g in groups) == sum(r["candidates"] for r in rows(sub / "T0_cpf"))
    assert len(reports["tile"]) > len(reports["recording"]) > len(reports["board"]) == 4
    assert all(len(g["tiles"]) >= 1 for g in reports["board"])


def test_build_is_deterministic(world, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    build(world, tmp_path / "a")
    build(world, tmp_path / "b")
    for arm in ("T0_fixed", "T0_cpf"):
        a, b = file_tree(tmp_path / "a" / arm), file_tree(tmp_path / "b" / arm)
        assert {k: v for k, v in a.items()} == b


def test_inputs_are_not_modified(world, tmp_path):
    before = (file_tree(world["T0"]), file_tree(world["train"]), world["split"].read_bytes())
    build(world, tmp_path)
    assert (file_tree(world["T0"]), file_tree(world["train"]),
            world["split"].read_bytes()) == before


# ---------------------------------------------------------------- refusals


def test_error_action_builds_nothing(world, tmp_path):
    with pytest.raises(pf.ArmError) as info:
        build(world, tmp_path, low_n="error")
    assert kinds(info) == {"group_failure"}
    assert not any(p.name.startswith("T0_") for p in tmp_path.iterdir())


def test_tampered_or_partial_pool_is_refused(world, tmp_path):
    copy = tmp_path / "pool"
    shutil.copytree(world["T0"], copy)
    text = (copy / "pool.jsonl").read_text().replace('"saturated":false', '"saturated":true', 1)
    (copy / "pool.jsonl").write_text(text)
    config = write_config(tmp_path / "c.json")
    with pytest.raises(DslrSourceError) as info:
        pf.build_arms(copy, world["train"], world["split"], fixed=("F", tmp_path / "f"),
                      cpf=("C", tmp_path / "c"), cpf_config=config, backend=MidpointGmm())
    assert "pool_hash" in kinds(info)
    partial = tmp_path / "partial"
    partial.mkdir()
    shutil.copy(world["T0"] / "pool.jsonl", partial / "pool.jsonl")
    with pytest.raises(DslrSourceError) as info:
        pf.build_arms(partial, world["train"], world["split"], fixed=("F", tmp_path / "f"))
    assert "pool_entries" in kinds(info)
    assert not (tmp_path / "f").exists() and not (tmp_path / "c").exists()


def test_output_isolation(world, tmp_path):
    config = write_config(tmp_path / "c.json")
    (tmp_path / "taken").mkdir()
    cases = [(("F", tmp_path / "taken"), None, "output_exists"),
             (("F", world["T0"] / "x"), None, "output_overlaps_protected"),
             (("F", world["train"] / "x"), None, "output_overlaps_protected"),
             (("F", tmp_path / "same"), ("C", tmp_path / "same"), "output_overlaps_protected")]
    for fixed, cpf, kind in cases:
        with pytest.raises(pf.ArmError) as info:
            pf.build_arms(world["T0"], world["train"], world["split"], fixed=fixed, cpf=cpf,
                          cpf_config=config if cpf else None, backend=MidpointGmm())
        assert kind in kinds(info)
    with pytest.raises(pf.ArmError) as info:
        pf.build_arms(world["T0"], world["train"], world["split"], cpf=("C", tmp_path / "c"))
    assert kinds(info) == {"config_missing"}


# ---------------------------------------------------------------- verification


def test_verify_shallow_deep_and_fresh(world, arms, tmp_path):
    fixed, cpf = arms
    args = (world["T0"], world["train"], world["split"])
    assert pf.verify_arm(fixed, *args, fresh=True, deep=True)["status"] == "ok"
    assert pf.verify_arm(cpf, *args, deep=True, backend=MidpointGmm())["status"] == "ok"
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm(cpf, *args, deep=True, backend=MidpointGmm(swap=True))
    assert "refit_differs" in kinds(info)
    copy = tmp_path / "with_cache"
    shutil.copytree(fixed, copy, symlinks=True)
    (copy / "labels.cache").write_bytes(b"cache")
    assert pf.verify_arm(copy, *args)["cache_present"] is True
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm(copy, *args, fresh=True)
    assert kinds(info) == {"arm_entries"}


def _resign(root, table):
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["tables"][table]["sha256"] = hashlib.sha256((root / table).read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest))


def _edit_label(root):
    target = next(p for p in sorted((root / "labels").iterdir()) if p.stat().st_size)
    target.write_text(target.read_text().replace("0", "1", 1))


def _drop_accepted_id(root):
    table = [json.loads(x) for x in (root / "accepted.jsonl").read_text().splitlines()]
    row = next(r for r in table if r["accepted_ids"])
    row["accepted_ids"], row["accepted_scores"] = row["accepted_ids"][1:], row["accepted_scores"][1:]
    (root / "accepted.jsonl").write_text("".join(
        json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in table))
    _resign(root, "accepted.jsonl")


def _move_threshold(root):
    lines = (root / "groups.jsonl").read_text().splitlines()
    out = []
    changed = False
    for line in lines:
        row = json.loads(line)
        if not changed and row["status"] == "fallback" and row["reason"] == "low_n":
            row["threshold"] = 0.5
            changed = True
        out.append(json.dumps(row, sort_keys=True, separators=(",", ":")))
    (root / "groups.jsonl").write_text("\n".join(out) + "\n")
    _resign(root, "groups.jsonl")


def _retarget(root):
    link = sorted((root / "images").iterdir())[0]
    other = os.readlink(sorted((root / "images").iterdir())[1])
    link.unlink()
    link.symlink_to(other)


@pytest.mark.parametrize("which,edit,kind", [
    (0, _edit_label, "label_file"),
    (0, _drop_accepted_id, "tile_rows_differ"),
    (1, _move_threshold, "group_decision"),
    (0, _retarget, "image_link"),
    (0, lambda r: (r / "notes.txt").write_text("x"), "arm_entries"),
    (0, lambda r: sorted((r / "labels").iterdir())[0].unlink(), "label_set"),
    (1, lambda r: (r / "groups.jsonl").write_text("{}\n"), "table_hash"),
])
def test_verify_detects_tampering(world, arms, tmp_path, which, edit, kind):
    copy = tmp_path / "copy"
    shutil.copytree(arms[which], copy, symlinks=True)
    edit(copy)
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm(copy, world["T0"], world["train"], world["split"])
    assert kind in kinds(info), kinds(info)


def test_verify_against_another_pool(world, arms):
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm(arms[0], world["T25"], world["train"], world["split"])
    assert kinds(info) == {"pool_differs"}


def test_verify_pair(world, arms, tmp_path):
    fixed, cpf = arms
    args = (world["T0"], world["train"], world["split"])
    assert pf.verify_arm_pair(fixed, cpf, *args)["status"] == "ok"
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm_pair(cpf, fixed, *args)
    assert "policy_roles" in kinds(info)
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm_pair(fixed, fixed, *args)
    assert kinds(info) == {"roots_overlap"}
    build(world, tmp_path, teacher="T25", fixed=False)
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm_pair(fixed, tmp_path / "T25_cpf", *args)
    assert "pool_differs" in kinds(info)


def test_manifest_records_the_config_file_hash(world, tmp_path):
    build(world, tmp_path, fixed=False)
    manifest = json.loads((tmp_path / "T0_cpf" / "manifest.json").read_text())
    assert manifest["rule"]["config_file_sha256"] == hashlib.sha256(
        (tmp_path / "cpf_T0.json").read_bytes()).hexdigest()


def test_verify_set_across_conditions(world, tmp_path):
    a, b, c = (tmp_path / x for x in ("a", "b", "c"))
    for d in (a, b, c):
        d.mkdir()
    build(world, a, teacher="T0", fixed=False)
    build(world, b, teacher="T25", fixed=False)
    build(world, c, teacher="T25", fixed=False, n_min=5)
    args = (world["train"], world["split"])
    ok = pf.verify_arm_set([(a / "T0_cpf", world["T0"]), (b / "T25_cpf", world["T25"])], *args)
    assert ok["status"] == "ok" and ok["policy"] == "cpf"
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm_set([(a / "T0_cpf", world["T0"]), (c / "T25_cpf", world["T25"])], *args)
    assert "rule_differs" in kinds(info)
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm_set([(b / "T25_cpf", world["T25"]), (c / "T25_cpf", world["T25"])], *args)
    assert {"teachers_repeat", "pools_repeat"} <= kinds(info)
    build(world, tmp_path, teacher="T25", cpf=False)
    with pytest.raises(pf.ArmError) as info:
        pf.verify_arm_set([(a / "T0_cpf", world["T0"]), (tmp_path / "T25_fixed", world["T25"])],
                          *args)
    assert "policy_differs" in kinds(info)
    with pytest.raises(pf.ArmError):
        pf.verify_arm_set([(a / "T0_cpf", world["T0"])], *args)


# ---------------------------------------------------------------- CLI


def test_cli_fixed_build_and_cpf_dependency(world, tmp_path, capsys):
    common = ["--pool", str(world["T0"]), "--tiles-root", str(world["train"]),
              "--split", str(world["split"])]
    assert pf.main(["build", *common, "--fixed", f"F={tmp_path / 'f'}"]) == 0
    assert pf.main(["verify", str(tmp_path / "f"), *common, "--fresh", "--deep"]) == 0
    assert pf.main(["build", "--pool", str(world["T25"]), *common[2:], "--fixed",
                    f"G={tmp_path / 'g'}"]) == 0
    assert pf.main(["verify-set", *common[2:], "--member", f"{tmp_path / 'f'}={world['T0']}",
                    "--member", f"{tmp_path / 'g'}={world['T25']}"]) == 0
    config = write_config(tmp_path / "c.json")
    capsys.readouterr()
    code = pf.main(["build", *common, "--cpf", f"C={tmp_path / 'c'}", "--cpf-config",
                    str(config)])
    try:
        import sklearn  # noqa: F401
        assert code == 0
    except ImportError:
        assert code == 2 and "backend_missing" in capsys.readouterr().err
        assert not (tmp_path / "c").exists()
