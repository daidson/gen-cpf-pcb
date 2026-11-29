"""End to end on synthetic data: GT root, six imitation models, verify-set, evaluation.

The imitation detectors know the synthetic geometry from the fixture constants
(never from the GT root): exact boxes on regular fragments, higher-scored boxes
on truncated regions (the pre-filter must suppress them), class-0 boxes that
must be ignored, and boxes on excluded or negative tiles.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

pytest.importorskip("pycocotools")

from eval_fixtures import (  # noqa: E402
    CORNER,
    LABELS,
    ONE,
    RICH,
    SIMPLE,
    SIZE,
    FakeDetector,
    capture,
    collect_config,
    make_cohort,
    make_roots,
    rewrite_predictions,
    standard_decisions,
    write_json,
)
from gen_cpf_pcb import dslr_eval_gt as g  # noqa: E402
from gen_cpf_pcb import dslr_eval_metric as m  # noqa: E402
from gen_cpf_pcb import dslr_test_collect as tc  # noqa: E402
from gen_cpf_pcb.dslr_eval_geometry import RotatedBox, assign_to_tiles  # noqa: E402
from gen_cpf_pcb.dslr_source import DslrSourceError  # noqa: E402
from gen_cpf_pcb.dslr_tiles import tile_name  # noqa: E402

CFG = m.PrefilterConfig(visible_min=0.5, ioa_min=0.5, guard_iou=0.5, max_dets=100)
REC_THRS = np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1)  # COCOeval's own


def kinds(exc_info):
    return {d["kind"] for d in exc_info.value.diagnostics}


def truth(roles):
    """Regular boxes and truncated regions per TEST tile, from the fixture constants."""
    out: dict[str, dict] = {}
    for role, rows in (("rich", RICH), ("simple", SIMPLE), ("corner", CORNER),
                       ("other_archive", ONE)):
        board, rec = roles[role]
        kept, _ = g.deduplicate([RotatedBox(*r, line=i + 1) for i, r in enumerate(rows)])
        tiles = [(tile_name(board, rec, x, y), x, y) for y in (0, 512) for x in (0, 512)]
        records, _ = assign_to_tiles(kept, SIZE, tiles)
        for r in records:
            kind = "regular" if r.visible_fraction >= 0.5 else "regions"
            out.setdefault(r.tile, {"regular": [], "regions": []})[kind].append(list(r.box_tile))
    return out


def make_plan(label, oracle, roles):
    regular = sorted((t, tuple(b)) for t, v in oracle.items() for b in v["regular"])
    drop = {"S0-Fixo": set(regular[1::2]), "S0-CPF": {regular[0]}}.get(label, set())
    excluded = tile_name(*roles["missing"], 0, 0)
    negative = tile_name(*roles["empty"], 0, 0)

    def plan(tile):
        if label == "S25-Fixo":
            return []
        rows = [(0, 0.99, 1, 1, 30, 30)]  # another class, never counted
        if label == "S25-CPF":
            return rows
        v = oracle.get(tile, {"regular": [], "regions": []})
        rows += [(2, 0.9, *b) for b in v["regular"] if (tile, tuple(b)) not in drop]
        rows += [(2, 0.95, *b) for b in v["regions"]]
        if label == "T0" and tile == excluded:
            rows.append((2, 0.99, 100, 100, 200, 200))
        if label == "T25" and tile == negative:
            rows.append((2, 0.97, 100, 100, 200, 200))
        return rows

    return plan


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    roots = make_roots(base / "data")
    decisions = write_json(base / "decisions.json", standard_decisions(roots["roles"]))
    gt = base / "gt"
    g.build_gt(roots["src"], roots["split"], roots["test"], roots["test_sha"], 0.5, "degrees",
               gt, decisions)
    cohort = make_cohort(base / "cohort")
    oracle = truth(roots["roles"])
    preds = base / "predictions"
    preds.mkdir()
    for label in LABELS:
        tc.collect_test(roots["test"], roots["split"], roots["test_sha"], cohort["path"],
                        cohort["sha"], label, cohort["checkpoints"][label],
                        FakeDetector(label, make_plan(label, oracle, roots["roles"])),
                        collect_config(), "e2e_v1", preds / label)
    out = base / "results"
    report = m.evaluate(gt, [preds / x for x in LABELS], cohort["path"], cohort["sha"], CFG,
                        out)
    return {**roots, "gt": gt, "cohort": cohort, "preds": preds, "out": out, "report": report,
            "decisions": decisions, "base": base, "oracle": oracle}


def results(world):
    return json.loads((world["out"] / "results.json").read_text())


def test_six_rows_and_two_deltas(world):
    res = results(world)
    rows = {r["model"]: r for r in res["rows"]}
    assert [r["model"] for r in res["rows"]] == list(LABELS)
    assert res["primary_metric"] == "ap50_95"
    full = (REC_THRS <= 9 / 10).sum() / 101
    expected = {"T0": 1.0, "T25": 10 / 11, "S0-Fixo": 51 / 101, "S0-CPF": full,
                "S25-Fixo": 0.0, "S25-CPF": 0.0}
    for label, value in expected.items():
        assert rows[label]["ap50"] == pytest.approx(value, abs=1e-12), label
        assert rows[label]["ap50_95"] == pytest.approx(value, abs=1e-12), label
        assert rows[label]["ap_status"] == "defined"
    d0, d25 = res["deltas"]
    assert (d0["fixed"], d0["cpf"], d25["fixed"], d25["cpf"]) == (
        "S0-Fixo", "S0-CPF", "S25-Fixo", "S25-CPF")
    assert d0["delta_ap50_95"] == rows["S0-CPF"]["ap50_95"] - rows["S0-Fixo"]["ap50_95"]
    assert d0["delta_ap50_95_pp"] == pytest.approx(100 * (full - 51 / 101), abs=1e-9)
    assert d25["delta_ap50"] == 0.0 and d25["status"] == "defined"
    csv_rows = (world["out"] / "results.csv").read_text().splitlines()
    assert len(csv_rows) == 7 and csv_rows[0].split(",")[:6] == [
        "model", "condition", "role", "ap50_95", "ap50", "ap_status"]
    assert len((world["out"] / "deltas.csv").read_text().splitlines()) == 3


def test_same_eligibility_in_the_six_rows(world):
    rows = results(world)["rows"]
    assert len({r["eligibility_sha256"] for r in rows}) == 1
    assert {(r["eligible_tiles"], r["regular_gt"], r["truncated_regions"]) for r in rows} == {
        (20, 10, 10)}


def test_prefilter_log_and_counts(world):
    rows = {r["model"]: r for r in results(world)["rows"]}
    t0 = rows["T0"]
    assert t0["suppressed"] == 10 and t0["protected_regular"] == 0
    assert t0["ic_on_excluded_tiles"] == 1 and t0["non_ic_dropped"] == 36
    assert t0["ic_evaluated"] == 10 and t0["predictions_beyond_max_dets"] == 0
    assert t0["detector_ceiling"] == 300 and t0["saturated_tiles"] == 0
    assert rows["S25-CPF"]["ic_predictions"] == 0
    assert rows["S25-Fixo"]["candidates_all_classes"] == 0
    log = [json.loads(x) for x in (world["out"] / "prefilter.jsonl").read_text().splitlines()]
    t0_log = [e for e in log if e["model"] == "T0"]
    assert len(t0_log) == 10 and all(e["reason"] == "truncated_region" for e in t0_log)
    assert len({(e["image_id"], e["region"]) for e in t0_log}) == 10


def test_results_verify_and_cli(world, tmp_path, capsys):
    preds = [str(world["preds"] / x) for x in LABELS]
    common = ["--gt", str(world["gt"]), "--predictions", *preds, "--cohort",
              str(world["cohort"]["path"]), "--cohort-sha256", world["cohort"]["sha"]]
    assert m.main(["verify", str(world["out"]), *common]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    cli_out = tmp_path / "results"
    assert m.main(["evaluate", *common, "--visible-min", "0.5", "--ioa-min", "0.5",
                   "--guard-iou", "0.5", "--max-dets", "100", "--out", str(cli_out)]) == 0
    for name in m.TABLES:
        assert (cli_out / name).read_bytes() == (world["out"] / name).read_bytes()
    capsys.readouterr()
    copy = tmp_path / "edited"
    shutil.copytree(world["out"], copy)
    (copy / "results.csv").write_text((copy / "results.csv").read_text().replace("T25", "T26"))
    assert m.main(["verify", str(copy), *common]) == 2
    assert "table_differs" in capsys.readouterr().err
    assert m.main(["evaluate", *common, "--visible-min", "0.5", "--ioa-min", "0.5",
                   "--guard-iou", "0.5", "--max-dets", "100", "--out", str(cli_out)]) == 2


def evaluate_refused(world, tmp_path, roots=None, gt=None, cohort_sha=None, config=CFG):
    with pytest.raises(DslrSourceError) as exc:
        m.evaluate(gt or world["gt"], roots or [world["preds"] / x for x in LABELS],
                   world["cohort"]["path"], cohort_sha or world["cohort"]["sha"], config,
                   tmp_path / "out")
    assert not (tmp_path / "out").exists()
    return kinds(exc)


def test_refuses_partial_other_run_missing_tile_and_mismatched_inputs(world, tmp_path):
    labels = list(LABELS)
    (tmp_path / "staged").mkdir()
    partial = tmp_path / "staged" / "S25-CPF.partial"
    shutil.copytree(world["preds"] / "S25-CPF", partial)
    (partial / "manifest.json").unlink()
    assert evaluate_refused(world, tmp_path, [world["preds"] / x for x in labels[:5]]
                            + [partial]) == {"prediction_entries"}
    other = tmp_path / "S25-CPF"
    tc.collect_test(world["test"], world["split"], world["test_sha"], world["cohort"]["path"],
                    world["cohort"]["sha"], "S25-CPF", world["cohort"]["checkpoints"]["S25-CPF"],
                    FakeDetector("S25-CPF"), collect_config(), "another_run", other)
    assert evaluate_refused(world, tmp_path, [world["preds"] / x for x in labels[:5]]
                            + [other]) == {"set_id_differ"}
    missing = tmp_path / "S0-CPF"
    shutil.copytree(world["preds"] / "S0-CPF", missing)
    records = [json.loads(x) for x in (missing / "predictions.jsonl").read_text().splitlines()]
    rewrite_predictions(missing, records[:-1])
    swapped = [world["preds"] / x if x != "S0-CPF" else missing for x in labels]
    assert evaluate_refused(world, tmp_path, swapped) == {
        "tiles_provenance_differs_from_gt", "tile_sequence_differs_from_gt"}
    assert evaluate_refused(world, tmp_path, [world["preds"] / x for x in labels[:5]]
                            + [world["preds"] / "T0"]) == {"model_repeats"}
    assert evaluate_refused(world, tmp_path, cohort_sha="0" * 64) == {"cohort_not_frozen"}
    assert evaluate_refused(world, tmp_path, config=m.PrefilterConfig(0.6, 0.5, 0.5, 100)) == {
        "visible_min_differs"}


def test_zero_eligible_regular_gt_gives_undefined_ap_and_deltas(world, tmp_path):
    doc = standard_decisions(world["roles"])
    for role in ("rich", "simple", "other_archive"):
        doc["decisions"].append({"capture": capture(world["roles"][role]), "state": "valid",
                                 "action": "exclude", "reason": "sensitivity: no regular GT"})
    gt = tmp_path / "gt"
    g.build_gt(world["src"], world["split"], world["test"], world["test_sha"], 0.5, "degrees",
               gt, write_json(tmp_path / "d.json", doc))
    m.evaluate(gt, [world["preds"] / x for x in LABELS], world["cohort"]["path"],
               world["cohort"]["sha"], CFG, tmp_path / "out")
    res = json.loads((tmp_path / "out/results.json").read_text())
    assert all(r["ap_status"] == "undefined_no_regular_gt" and r["ap50_95"] is None
               and r["ap50"] is None and r["regular_gt"] == 0 for r in res["rows"])
    assert all(d["status"] == "undefined" and d["delta_ap50_95"] is None for d in res["deltas"])
    assert {r["eligible_tiles"] for r in res["rows"]} == {8}  # corner tiles + empty tiles
    csv_line = (tmp_path / "out/results.csv").read_text().splitlines()[1].split(",")
    assert csv_line[3:6] == ["", "", "undefined_no_regular_gt"]


def test_evaluation_reads_no_tile_image(world, tmp_path, monkeypatch):
    import builtins
    import io

    opened = []
    original = builtins.open

    def spy(file, *args, **kwargs):
        opened.append(str(file))
        return original(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)  # pathlib reads through io.open
    m.compute_results(world["gt"], [world["preds"] / x for x in LABELS],
                      world["cohort"]["path"], world["cohort"]["sha"], CFG)
    assert opened and not [p for p in opened if str(world["test"]) in p or p.endswith(".png")]
