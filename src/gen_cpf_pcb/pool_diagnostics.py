"""Diagnostics of TRAIN candidate pools per teacher, grouping and arm (no GT).

For each verified pool the report gives the pool itself (tiles without
candidates, saturation, score histogram, candidates at or above 0.25), the
fixed arm, and the CPF-inspired arm for every requested grouping. Group
outcomes are separated so that different situations are not merged:

* ``empty_group``: no candidate (with tile grouping, every tile without
  candidates); not a fallback;
* ``fallback_low_n``: 0 < n < n_min;
* inadequate fit: ``fallback_fit_error``, ``fallback_not_converged``,
  ``fallback_label_swapped`` and ``fallback_empty_component``; fits used
  despite a flag are counted under ``flags``;
* ``fit_none_accepted``: valid fit whose threshold leaves no candidate
  (strict comparison at the top score);
* ``fit_accepted``.

The number of groups where the high threshold equals the middle threshold is
reported as information only: equality alone does not show a failed fit.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .cpf_rule import FIXED_CONTROL, GROUPINGS, CpfConfig, CpfError, GmmBackend, SklearnGmm
from .dslr_source import DslrSourceError, absolute, canonical_json, check_output_isolated, \
    write_new_file
from .pool_filters import ArmError, backend_decider, code_record, compute_arm, load_config, \
    load_verified_pool

DIAG_SCHEMA = "gen-cpf-pcb/pool-diagnostics/1"
SCORE_EDGES = [round(0.05 * i, 2) for i in range(21)]
OUTCOMES = ("empty_group", "fallback_low_n", "fallback_fit_error", "fallback_not_converged",
            "fallback_label_swapped", "fallback_empty_component", "fit_none_accepted",
            "fit_accepted")
NOTES = [
    "empty_group is not a fallback: the group has no candidate",
    "fallback_low_n counts groups with 0 < n < n_min only",
    "a threshold fallback is not 'accept all': candidates at or below it are rejected",
    "high_equals_middle is informational; equality alone does not show a failed fit",
    "groups with saturated tiles have score lists cut at max_det; read their fits apart",
]


def quantiles(values: Sequence[float]) -> dict | None:
    if not len(values):
        return None
    arr = np.asarray(values, dtype=np.float64)
    q = np.percentile(arr, [10, 25, 50, 75, 90])
    return {"count": int(arr.size), "min": float(arr.min()), "p10": float(q[0]),
            "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]), "p90": float(q[4]),
            "max": float(arr.max())}


def pool_summary(pool) -> dict:
    records = pool.records
    scores = np.array([c["score"] for r in records for c in r["candidates"]], dtype=np.float32)
    hist, _ = np.histogram(scores.astype(np.float64), bins=SCORE_EDGES)
    return {
        "tiles": len(records),
        "tiles_without_candidates": sum(r["n"] == 0 for r in records),
        "saturated_tiles": sum(r["saturated"] for r in records),
        "candidates": int(scores.size),
        "candidates_per_tile": quantiles([r["n"] for r in records]),
        "score": quantiles(scores.astype(np.float64)),
        "score_histogram": {"edges": SCORE_EDGES, "counts": hist.tolist(),
                            "note": "bins [a, b), last bin [0.95, 1.0]"},
        "candidates_at_or_above_0.25": int(np.sum(scores >= np.float32(FIXED_CONTROL))),
        "candidates_equal_0.25": int(np.sum(scores == np.float32(FIXED_CONTROL))),
        "floor_float32": pool.manifest["config"]["conf_floor_float32"],
        "max_det": pool.manifest["backend"]["max_det_effective"],
    }


def grouping_summary(pool, config: CpfConfig, backend: GmmBackend) -> dict:
    arm = compute_arm(pool, "cpf", config, backend_decider(config, backend))
    groups = arm["group_rows"]
    by_outcome = {o: {"groups": 0, "candidates": 0, "accepted": 0, "rejected": 0,
                      "groups_with_saturated_tiles": 0} for o in OUTCOMES}
    flags = {"not_converged_used_fit": 0, "label_swapped_used_fit": 0}
    thresholds, high_equals_middle = [], 0
    for g in groups:
        bucket = by_outcome[g["outcome"]]
        bucket["groups"] += 1
        bucket["candidates"] += g["n"]
        bucket["accepted"] += g["accepted"]
        bucket["rejected"] += g["rejected"]
        bucket["groups_with_saturated_tiles"] += g["saturated_tiles"] > 0
        if g["status"] == "fit":
            thresholds.append(g["threshold"])
            high_equals_middle += g["high_equals_middle"]
            for flag in g["flags"]:
                flags[f"{flag}_used_fit"] += 1
    sizes = [g["n"] for g in groups]
    fitted = by_outcome["fit_accepted"]["groups"] + by_outcome["fit_none_accepted"]["groups"]
    return {
        "grouping": config.grouping,
        "groups": len(groups),
        "group_size": quantiles(sizes),
        "groups_below_n_min": sum(0 < n < config.n_min for n in sizes),
        "groups_with_saturated_tiles": sum(g["saturated_tiles"] > 0 for g in groups),
        "by_outcome": by_outcome,
        "fit_flags": flags,
        "fit_threshold": quantiles(thresholds),
        "high_equals_middle": {"groups": high_equals_middle, "of_fitted_groups": fitted,
                               "note": "informational only"},
        "arm_counts": arm["counts"],
    }


def diagnose(pools: Sequence[Path], tiles_root: Path, split_path: Path,
             groupings: Sequence[str], config_input: dict,
             backend_factory=None, config_file_sha256: str | None = None) -> dict:
    base = CpfConfig.from_dict(config_input)
    if not groupings or any(g not in GROUPINGS for g in groupings) or \
            len(set(groupings)) != len(groupings):
        raise ArmError("groupings must be distinct values of " + ", ".join(GROUPINGS),
                       [{"kind": "invalid_grouping", "groupings": list(groupings)}])
    backend = (backend_factory or SklearnGmm)(base.gmm)
    entries = []
    for pool_root in pools:
        pool = load_verified_pool(pool_root, tiles_root, split_path)
        fixed = compute_arm(pool, "fixed", None, None)
        cpf = {}
        for grouping in groupings:
            config = dataclasses.replace(base, grouping=grouping)
            try:
                cpf[grouping] = grouping_summary(pool, config, backend)
            except CpfError as exc:
                cpf[grouping] = {"grouping": grouping, "failed": str(exc),
                                 "diagnostics": exc.diagnostics}
        entries.append({"teacher": pool.provenance()["teacher"], "pool": pool.provenance(),
                        "pool_summary": pool_summary(pool), "fixed": fixed["counts"],
                        "cpf": cpf})
    teachers = [e["teacher"]["label"] for e in entries]
    return {"schema": DIAG_SCHEMA, "config_input": config_input,
            "config_file_sha256": config_file_sha256,
            "config": {k: v for k, v in base.record().items() if k != "grouping"},
            "groupings": list(groupings), "backend": backend.describe(), "notes": NOTES,
            "teachers": teachers, "pools": entries, "code": code_record()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.pool_diagnostics",
                                     description=__doc__.split("\n\n")[0])
    parser.add_argument("--pool", type=Path, action="append", required=True)
    parser.add_argument("--tiles-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--cpf-config", type=Path, required=True,
                        help="arm config; its grouping is replaced by each --grouping")
    parser.add_argument("--grouping", choices=GROUPINGS, action="append", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        protected = [absolute(args.tiles_root), absolute(args.split), absolute(args.cpf_config),
                     *map(absolute, args.pool)]
        problems = check_output_isolated(args.report, protected)
        if problems:
            raise ArmError("refused report path", problems)
        config_input, _, file_sha = load_config(args.cpf_config)
        report = diagnose(args.pool, args.tiles_root, args.split, args.grouping, config_input,
                          config_file_sha256=file_sha)
        write_new_file(absolute(args.report), canonical_json(report).encode("ascii"))
    except (DslrSourceError, CpfError) as exc:
        sys.stderr.write(json.dumps({"status": "error", "message": str(exc),
                                     "diagnostics": getattr(exc, "diagnostics", [])},
                                    sort_keys=True, ensure_ascii=True, indent=2) + "\n")
        return 2
    summary = {"status": "ok", "report": str(absolute(args.report)),
               "teachers": report["teachers"], "groupings": report["groupings"]}
    sys.stdout.write(canonical_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
