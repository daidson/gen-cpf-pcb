"""Pool diagnostics per teacher, grouping and arm (scripted GMM backend)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gen_cpf_pcb import pool_diagnostics as pd
from gen_cpf_pcb.pool_filters import ArmError
from pool_fixtures import MAX_DET, MidpointGmm, build_world, config_dict


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def report(world):
    return pd.diagnose([world["T0"], world["T25"]], world["train"], world["split"],
                       ["tile", "recording", "board"], config_dict(),
                       backend_factory=lambda settings: MidpointGmm())


def pool_rows(root):
    return [json.loads(x) for x in (root / "pool.jsonl").read_text().splitlines()]


def test_report_covers_each_teacher_grouping_and_arm(report):
    assert report["teachers"] == ["T0", "T25"]
    for entry in report["pools"]:
        assert set(entry) == {"teacher", "pool", "pool_summary", "fixed", "cpf"}
        assert list(entry["cpf"]) == ["tile", "recording", "board"]
    assert report["config"]["n_min"] == 4 and "grouping" not in report["config"]
    assert any("informational" in note or "equality alone" in note for note in report["notes"])


def test_pool_summary(world, report):
    entry = report["pools"][0]
    summary = entry["pool_summary"]
    records = pool_rows(world["T0"])
    scores = [c["score"] for r in records for c in r["candidates"]]
    assert summary["tiles"] == len(records) == 23
    assert summary["tiles_without_candidates"] == sum(r["n"] == 0 for r in records)
    assert summary["saturated_tiles"] == sum(r["saturated"] for r in records) >= 1
    assert summary["candidates"] == len(scores) == sum(summary["score_histogram"]["counts"])
    assert summary["candidates_equal_0.25"] >= 1
    assert summary["candidates_at_or_above_0.25"] == sum(np.float32(s) >= np.float32(0.25)
                                                         for s in scores)
    assert summary["max_det"] == MAX_DET


def test_outcomes_are_separated(world, report):
    records = pool_rows(world["T0"])
    tile = report["pools"][0]["cpf"]["tile"]
    outcomes = tile["by_outcome"]
    assert sum(v["groups"] for v in outcomes.values()) == tile["groups"] == 23
    assert outcomes["empty_group"]["groups"] == sum(r["n"] == 0 for r in records)
    assert outcomes["fallback_low_n"]["groups"] == tile["groups_below_n_min"] == sum(
        0 < r["n"] < 4 for r in records)
    assert outcomes["fallback_empty_component"]["groups"] >= 1
    assert outcomes["fit_none_accepted"]["groups"] >= 1
    assert sum(v["candidates"] for v in outcomes.values()) == sum(r["n"] for r in records)
    for v in outcomes.values():
        assert v["accepted"] + v["rejected"] == v["candidates"]
    assert tile["high_equals_middle"]["note"] == "informational only"
    assert tile["groups_with_saturated_tiles"] >= 1


def test_board_grouping_has_fewer_larger_groups(report):
    cpf = report["pools"][0]["cpf"]
    assert cpf["board"]["groups"] == 4 < cpf["recording"]["groups"] < cpf["tile"]["groups"]
    assert cpf["board"]["group_size"]["max"] >= cpf["tile"]["group_size"]["max"]


def test_fixed_counts_do_not_depend_on_grouping(report):
    fixed = report["pools"][0]["fixed"]
    assert fixed["tiles"] == 23 and "groups" not in fixed
    assert fixed["tiles_with_labels"] + fixed["tiles_empty_label"] == fixed["tiles"]
    assert fixed["tiles_all_rejected"] <= fixed["tiles_with_candidates"]


def test_config_file_hash_is_recorded(world):
    out = pd.diagnose([world["T0"]], world["train"], world["split"], ["tile"], config_dict(),
                      backend_factory=lambda s: MidpointGmm(), config_file_sha256="ab" * 32)
    assert out["config_file_sha256"] == "ab" * 32


def test_failing_grouping_is_reported_not_hidden(world):
    out = pd.diagnose([world["T0"]], world["train"], world["split"], ["tile"],
                      config_dict(low_n="error"), backend_factory=lambda s: MidpointGmm())
    entry = out["pools"][0]["cpf"]["tile"]
    assert "failed" in entry and entry["diagnostics"][0]["reason"] == "low_n"


def test_invalid_groupings(world):
    for groupings in ([], ["class"], ["tile", "tile"]):
        with pytest.raises(ArmError):
            pd.diagnose([world["T0"]], world["train"], world["split"], groupings,
                        config_dict(), backend_factory=lambda s: MidpointGmm())


def test_cli_needs_the_sklearn_backend(world, tmp_path, capsys):
    config = tmp_path / "c.json"
    config.write_text(json.dumps(config_dict()))
    code = pd.main(["--pool", str(world["T0"]), "--tiles-root", str(world["train"]),
                    "--split", str(world["split"]), "--cpf-config", str(config),
                    "--grouping", "tile", "--report", str(tmp_path / "r.json")])
    try:
        import sklearn  # noqa: F401
        assert code == 0
    except ImportError:
        assert code == 2 and "backend_missing" in capsys.readouterr().err
        assert not (tmp_path / "r.json").exists()
