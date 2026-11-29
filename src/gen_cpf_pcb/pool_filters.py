"""Offline filters over a verified candidate pool: one YOLO root per arm.

Both arms of a condition are built from the same verified pool:

* ``fixed``: keeps candidates with ``float32(score) >= float32(0.25)``;
* ``cpf``: the CPF-inspired adaptation of ``cpf_rule`` over groups of
  candidates (tile, recording or board), with the scores of all classes
  together and the configured minimum size and fallback actions.

Arm root (``gen-cpf-pcb/dslr-arm/1``)::

    images/<tile>.png   symlink to the TRAIN tile (absolute path)
    labels/<tile>.txt   YOLO lines "<class> <cx> <cy> <w> <h>", one file per tile,
                        empty when no candidate is kept
    accepted.jsonl      per tile: ids and scores written to the label file, in
                        line order, exclusions with reason, hashes
    groups.jsonl        per group: size, decision, threshold, fallback reason
    manifest.json       pool, tiles and rule provenance, counts, hashes

Label lines hold the float64 ``repr`` of the normalised box computed from the
float32 pool values. Checks are made on the line as Ultralytics parses it
(float32): a row with ``w <= 0`` or ``h <= 0`` is excluded (``zero_area``) and
a row equal to an earlier row of the same tile, in candidate id order, is
excluded (``duplicate_row``), since Ultralytics would drop it silently. The
same exclusion rule applies to both arms.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .cpf_rule import (
    FIXED_CONTROL,
    CpfConfig,
    CpfError,
    GmmBackend,
    GroupDecision,
    SklearnGmm,
    decide_group,
    fixed_accepts,
    strict_above,
)
from .dslr_collect import verify_pool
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
from .dslr_tiles import TILE

ARM_SCHEMA = "gen-cpf-pcb/dslr-arm/1"
ARM_ENTRIES = ("accepted.jsonl", "groups.jsonl", "images", "labels", "manifest.json")
CACHE_ENTRY = "labels.cache"
POLICIES = ("fixed", "cpf")
SOURCE_FILES = ("cpf_rule.py", "pool_filters.py", "pool_diagnostics.py", "dslr_collect.py",
                "ultralytics_detector.py", "dslr_tiles.py", "dslr_source.py", "dslr_split.py")
LABEL_FORMAT = ("'<class> <cx> <cy> <w> <h>\\n', box normalised by 512, float64 repr of values "
                "computed from the float32 pool box")
EXCLUSION_RULE = ("on the float32 parse of each line: w <= 0 or h <= 0 -> zero_area; equal to "
                  "an earlier kept row of the tile (candidate id order) -> duplicate_row")
FIXED_RULE = "float32(score) >= float32(0.25)"


class ArmError(DslrSourceError):
    """Refused input, failed rule or failed arm verification."""


# ---------------------------------------------------------------- pool


@dataclass(frozen=True)
class PoolData:
    root: Path
    manifest: dict
    manifest_sha256: str
    pool_sha256: str
    records: list[dict]
    tiles: dict[str, dict]  # tile -> tiles.jsonl row
    tiles_root: Path  # resolved

    def provenance(self) -> dict:
        return {"path": str(self.root), "manifest_sha256": self.manifest_sha256,
                "pool_sha256": self.pool_sha256,
                "candidates_sha256": self.manifest["candidates_sha256"],
                "tiles": len(self.records), "config": self.manifest["config"],
                "teacher": {"label": self.manifest["teacher"]["label"],
                            "checkpoint_sha256": self.manifest["teacher"]["checkpoint_sha256"]}}


def load_verified_pool(pool_root: Path, tiles_root: Path, split_path: Path) -> PoolData:
    """Verify the pool (lot 3) and parse exactly the bytes whose hash was checked."""
    root = absolute(pool_root)
    verify_pool(root, tiles_root, split_path)
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    data = (root / "pool.jsonl").read_bytes()
    if sha256_bytes(data) != manifest["tables"]["pool.jsonl"]["sha256"]:
        raise ArmError("pool changed after verification", [{"kind": "pool_changed"}])
    records = [json.loads(line) for line in data.decode("ascii").splitlines()]
    troot = absolute(tiles_root).resolve()
    rows = [json.loads(line) for line in (troot / "tiles.jsonl").read_text("ascii").splitlines()]
    return PoolData(root, manifest, sha256_bytes(manifest_bytes), sha256_bytes(data), records,
                    {row["tile"]: row for row in rows}, troot)


def group_key(grouping: str, tile_row: dict) -> str:
    if grouping == "tile":
        return tile_row["tile"]
    if grouping == "recording":
        return f"{tile_row['board']}_{tile_row['recording']}"
    if grouping == "board":
        return tile_row["board"]
    raise ArmError("unknown grouping", [{"kind": "invalid_grouping", "grouping": grouping}])


# ---------------------------------------------------------------- labels


def label_line(cls: int, box: Sequence[float]) -> str:
    x1, y1, x2, y2 = (float(v) for v in box)
    values = ((x1 + x2) / 2 / TILE, (y1 + y2) / 2 / TILE, (x2 - x1) / TILE, (y2 - y1) / TILE)
    return f"{cls} " + " ".join(repr(v) for v in values) + "\n"


def parsed_row(line: str) -> tuple:
    """The row as Ultralytics reads it (float32)."""
    return tuple(np.float32(v) for v in line.split())


def tile_output(accepted: list[dict]) -> tuple[str, list[dict], list[dict]]:
    """Label text, kept candidates and exclusions for one tile (candidate id order)."""
    lines, kept, excluded, seen = [], [], [], set()
    for cand in accepted:
        line = label_line(cand["class"], cand["box"])
        row = parsed_row(line)
        if not all(np.float32(0) <= v <= np.float32(1) for v in row[1:]):
            raise ArmError("label outside [0, 1]", [{"kind": "label_range", "id": cand["id"]}])
        if row[3] <= 0 or row[4] <= 0:
            excluded.append({"id": cand["id"], "reason": "zero_area"})
            continue
        if row in seen:
            excluded.append({"id": cand["id"], "reason": "duplicate_row"})
            continue
        seen.add(row)
        lines.append(line)
        kept.append(cand)
    return "".join(lines), kept, excluded


# ---------------------------------------------------------------- arm computation


Decider = Callable[[str, np.ndarray, list[str], int], GroupDecision]


def compute_arm(pool: PoolData, policy: str, config: CpfConfig | None,
                decider: Decider | None) -> dict:
    """Per-tile rows, group rows, label texts and counts of one arm."""
    records = pool.records
    if policy == "fixed":
        keep = [[fixed_accepts(c["score"]) for c in r["candidates"]] for r in records]
        total = sum(r["n"] for r in records)
        group_rows = [{"group": "all", "rule": FIXED_RULE, "threshold": FIXED_CONTROL,
                       "n": total, "accepted": sum(map(sum, keep)),
                       "rejected": total - sum(map(sum, keep))}]
        keys = ["all"] * len(records)
    elif policy == "cpf":
        keys = [group_key(config.grouping, pool.tiles[r["tile"]]) for r in records]
        members: dict[str, list[int]] = {}
        for index, key in enumerate(keys):
            members.setdefault(key, []).append(index)
        keep = [[False] * r["n"] for r in records]
        group_rows = []
        for key, indices in members.items():  # first appearance in pool order
            scores = np.array([c["score"] for i in indices for c in records[i]["candidates"]],
                              dtype=np.float64)
            tiles = [records[i]["tile"] for i in indices]
            decision = decider(key, scores, tiles, sum(records[i]["saturated"] for i in indices))
            if decision.n != len(scores) or decision.accepted.shape != (len(scores),):
                raise ArmError("decision does not match its group", [{"kind": "decision_size",
                                                                     "group": key}])
            position = 0
            for i in indices:
                for k in range(records[i]["n"]):
                    keep[i][k] = bool(decision.accepted[position])
                    position += 1
            row = decision.record()
            row["tiles"] = tiles
            row["saturated_tiles"] = sum(records[i]["saturated"] for i in indices)
            group_rows.append(row)
    else:
        raise ArmError("unknown policy", [{"kind": "invalid_policy", "policy": policy}])
    tile_rows, labels = [], {}
    counts = {"tiles": len(records), "tiles_with_candidates": 0, "candidates": 0,
              "rule_accepted": 0, "written": 0, "excluded_zero_area": 0,
              "excluded_duplicate_row": 0, "tiles_with_labels": 0, "tiles_empty_label": 0,
              "tiles_all_rejected": 0, "saturated_tiles": 0, "written_in_saturated_tiles": 0,
              "written_by_class": {k: 0 for k in pool.manifest["names"]}}
    for record, mask, key in zip(records, keep, keys):
        accepted = [c for c, ok in zip(record["candidates"], mask) if ok]
        text, kept, excluded = tile_output(accepted)
        labels[record["tile"]] = text
        tile_rows.append({
            "tile": record["tile"], "image": f"images/{record['tile']}.png",
            "file_sha256": record["file_sha256"], "label": f"labels/{record['tile']}.txt",
            "label_sha256": sha256_bytes(text.encode("ascii")), "group": key,
            "candidates": record["n"], "saturated": record["saturated"],
            "rule_accepted": len(accepted), "accepted_ids": [c["id"] for c in kept],
            "accepted_scores": [c["score"] for c in kept], "excluded": excluded})
        counts["tiles_with_candidates"] += record["n"] > 0
        counts["candidates"] += record["n"]
        counts["rule_accepted"] += len(accepted)
        counts["written"] += len(kept)
        for item in excluded:
            counts[f"excluded_{item['reason']}"] += 1
        counts["tiles_with_labels"] += bool(kept)
        counts["tiles_empty_label"] += not kept
        counts["tiles_all_rejected"] += record["n"] > 0 and not accepted
        counts["saturated_tiles"] += record["saturated"]
        counts["written_in_saturated_tiles"] += len(kept) if record["saturated"] else 0
        for cand in kept:
            counts["written_by_class"][str(cand["class"])] += 1
    if policy == "cpf":
        outcomes: dict[str, int] = {}
        for row in group_rows:
            outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
        counts["groups"] = len(group_rows)
        counts["groups_by_outcome"] = dict(sorted(outcomes.items()))
    return {"tile_rows": tile_rows, "group_rows": group_rows, "labels": labels,
            "counts": counts}


def backend_decider(config: CpfConfig, backend: GmmBackend) -> Decider:
    return lambda key, scores, tiles, saturated: decide_group(key, scores, config, backend)


# ---------------------------------------------------------------- building


def _set_digest(pairs) -> str:
    return sha256_bytes("".join(f"{a}\t{b}\n" for a, b in sorted(pairs)).encode("ascii"))


def code_record() -> dict:
    here = Path(__file__).resolve().parent
    return {"source_sha256": {n: sha256_file(here / n) for n in SOURCE_FILES
                              if (here / n).exists()},
            "python": sys.version.split()[0], "numpy": np.__version__}


def _manifest(pool: PoolData, policy: str, name: str, config_input: dict | None,
              config: CpfConfig | None, backend_info: dict | None, arm: dict,
              config_file_sha256: str | None = None) -> dict:
    accepted_text = jsonl_text(arm["tile_rows"])
    groups_text = jsonl_text(arm["group_rows"])
    rule = {"comparison": FIXED_RULE, "threshold": FIXED_CONTROL} if policy == "fixed" else {
        "comparison": "float32(score) > float32(threshold)", "config_input": config_input,
        "config": config.record(), "config_sha256": config.sha256(),
        "config_file_sha256": config_file_sha256,
        "nature": "CPF-inspired adaptation of the PWOOD high rule (specification), applied "
                  "offline to post-NMS candidates; not the PWOOD CPF",
        "group_input_order": "pool order: tiles table order, then candidate rank in the tile"}
    return {
        "schema": ARM_SCHEMA, "arm": name, "policy": policy,
        "teacher": pool.provenance()["teacher"],
        "pool": pool.provenance(),
        "tiles": {**pool.manifest["tiles"], "root": str(pool.tiles_root)},
        "rule": rule, "backend": backend_info,
        "label_format": LABEL_FORMAT, "exclusion_rule": EXCLUSION_RULE,
        "counts": arm["counts"],
        "tables": {"accepted.jsonl": {"sha256": sha256_bytes(accepted_text.encode("ascii")),
                                      "rows": len(arm["tile_rows"])},
                   "groups.jsonl": {"sha256": sha256_bytes(groups_text.encode("ascii")),
                                    "rows": len(arm["group_rows"])}},
        "label_set_sha256": _set_digest((r["tile"], r["label_sha256"])
                                        for r in arm["tile_rows"]),
        "image_set_sha256": _set_digest((r["tile"], r["file_sha256"])
                                        for r in arm["tile_rows"]),
        "code": code_record(),
    }


def _write_arm(pool: PoolData, arm: dict, manifest: dict, out: Path) -> None:
    final = resolved_target(out)
    staging = final.with_name(final.name + ".partial")
    os.mkdir(staging)
    os.mkdir(staging / "images")
    os.mkdir(staging / "labels")
    for row in arm["tile_rows"]:
        tile = row["tile"]
        os.symlink(pool.tiles_root / "images" / f"{tile}.png", staging / "images" / f"{tile}.png")
        write_new_file(staging / "labels" / f"{tile}.txt", arm["labels"][tile].encode("ascii"))
    write_new_file(staging / "accepted.jsonl", jsonl_text(arm["tile_rows"]).encode("ascii"))
    write_new_file(staging / "groups.jsonl", jsonl_text(arm["group_rows"]).encode("ascii"))
    write_new_file(staging / "manifest.json", canonical_json(manifest).encode("ascii"))


def load_config(path: Path) -> tuple[dict, CpfConfig, str]:
    data = Path(path).read_bytes()
    try:
        raw = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ArmError("CPF config is not JSON", [{"kind": "invalid_config",
                                                   "error": str(exc)}]) from None
    return raw, CpfConfig.from_dict(raw), sha256_bytes(data)


def build_arms(pool_root: Path, tiles_root: Path, split_path: Path, *,
               fixed: tuple[str, Path] | None = None, cpf: tuple[str, Path] | None = None,
               cpf_config: Path | None = None, backend: GmmBackend | None = None,
               protect: Sequence[Path] = ()) -> dict:
    """Build the requested arms from ONE verified read of the pool."""
    if fixed is None and cpf is None:
        raise ArmError("nothing to build", [{"kind": "no_arms"}])
    if cpf is not None and cpf_config is None:
        raise ArmError("the CPF arm needs a config file", [{"kind": "config_missing"}])
    config_input = config = config_file_sha = None
    protected = [absolute(tiles_root), absolute(split_path), absolute(pool_root),
                 *map(Path, protect)]
    if cpf is not None:
        config_input, config, config_file_sha = load_config(cpf_config)
        protected.append(absolute(cpf_config))
    outs = [o for o in (fixed, cpf) if o is not None]
    problems = []
    for index, (name, out) in enumerate(outs):
        others = [absolute(o[1]) for j, o in enumerate(outs) if j != index]
        final = resolved_target(out)
        problems += check_output_isolated(out, protected + others)
        problems += [dict(p, kind="staging_" + p["kind"]) for p in check_output_isolated(
            final.with_name(final.name + ".partial"), protected + others)]
        if not isinstance(name, str) or not name:
            problems.append({"kind": "invalid_arm_name", "name": repr(name)})
    if problems:
        raise ArmError("refused output root", problems)
    pool = load_verified_pool(pool_root, tiles_root, split_path)
    reports = {}
    plans = []
    if fixed is not None:
        arm = compute_arm(pool, "fixed", None, None)
        plans.append(("fixed", fixed, arm, _manifest(pool, "fixed", fixed[0], None, None, None,
                                                     arm)))
    if cpf is not None:
        backend = backend or SklearnGmm(config.gmm)
        try:
            arm = compute_arm(pool, "cpf", config, backend_decider(config, backend))
        except CpfError as exc:
            raise ArmError(f"CPF rule failed: {exc}", exc.diagnostics) from None
        plans.append(("cpf", cpf, arm, _manifest(pool, "cpf", cpf[0], config_input, config,
                                                 backend.describe(), arm, config_file_sha)))
    for policy, (name, out), arm, manifest in plans:  # all computed before any write
        _write_arm(pool, arm, manifest, out)
        final = resolved_target(out)
        staging = final.with_name(final.name + ".partial")
        report = verify_arm(staging, pool_root, tiles_root, split_path, fresh=True, deep=False)
        if os.path.lexists(final):
            raise ArmError(f"output appeared during the build; arm left at {staging}",
                           [{"kind": "output_exists", "path": str(final)}])
        os.rename(staging, final)
        reports[policy] = {**report, "root": str(final)}
    return reports


# ---------------------------------------------------------------- verification


def _replay_decider(config: CpfConfig, rows: dict[str, dict], problems: list) -> Decider:
    """Rebuild each decision from groups.jsonl and check it against the config."""

    def decide(key, scores, tiles, saturated):
        row = rows.get(key)
        n = len(scores)
        if row is None or row.get("n") != n or row.get("tiles") != tiles:
            problems.append({"kind": "group_membership", "group": key})
            return GroupDecision(key, n, "empty", None, None, None, np.zeros(n, dtype=bool))
        status, reason, threshold = row.get("status"), row.get("reason"), row.get("threshold")
        if status == "empty":
            ok = n == 0 and reason is None and row.get("action") is None and threshold is None
            mask = np.zeros(n, dtype=bool)
        elif status == "fallback":
            action = config.actions.get(reason)
            ok = action is not None and row.get("action") == action.record() and \
                ((reason == "low_n") == (n < config.n_min)) and n > 0
            if ok and action.kind == "threshold":
                ok = threshold == action.value
                mask = strict_above(scores, action.value)
            elif ok and action.kind == "accept_all":
                ok = threshold is None
                mask = np.ones(n, dtype=bool)
            else:
                ok = ok and threshold is None
                mask = np.zeros(n, dtype=bool)
        elif status == "fit":
            ok = (n >= config.n_min and reason is None and row.get("action") is None
                  and isinstance(threshold, float)
                  and bool(np.any(np.float32(scores) == np.float32(threshold))))
            mask = strict_above(scores, threshold) if ok else np.zeros(n, dtype=bool)
        else:
            ok, mask = False, np.zeros(n, dtype=bool)
        if not ok:
            problems.append({"kind": "group_decision", "group": key})
        decision = GroupDecision(key, n, status, reason, row.get("action"), threshold, mask,
                                 row.get("fit"), row.get("middle"), list(row.get("flags", [])),
                                 row.get("error"))
        return decision

    return decide


def verify_arm(arm_root: Path, pool_root: Path, tiles_root: Path, split_path: Path, *,
               fresh: bool = False, deep: bool = False,
               backend: GmmBackend | None = None) -> dict:
    """Check an arm against its pool and rule.

    The shallow check replays the rule from the recorded group decisions (no
    GMM backend needed). ``deep`` also hashes every image target and, for the
    CPF arm, refits every group with the backend and compares the decisions.
    ``fresh`` refuses a ``labels.cache`` written by training.
    """
    root = absolute(arm_root)
    entries = sorted(os.listdir(root))
    allowed = sorted(ARM_ENTRIES) if fresh else sorted(ARM_ENTRIES + (CACHE_ENTRY,))
    if not set(ARM_ENTRIES) <= set(entries) or not set(entries) <= set(allowed):
        raise ArmError("unexpected arm entries", [{"kind": "arm_entries", "found": entries}])
    manifest = json.loads((root / "manifest.json").read_text("ascii"))
    if manifest.get("schema") != ARM_SCHEMA or manifest.get("policy") not in POLICIES:
        raise ArmError("not an arm manifest", [{"kind": "invalid_arm_manifest"}])
    problems = []
    for table in ("accepted.jsonl", "groups.jsonl"):
        if sha256_file(root / table) != manifest["tables"][table]["sha256"]:
            problems.append({"kind": "table_hash", "table": table})
    if problems:
        raise ArmError("arm tables differ from the manifest", problems)
    pool = load_verified_pool(pool_root, tiles_root, split_path)
    if {k: manifest["pool"][k] for k in ("manifest_sha256", "pool_sha256",
                                          "candidates_sha256")} != \
            {k: pool.provenance()[k] for k in ("manifest_sha256", "pool_sha256",
                                               "candidates_sha256")}:
        raise ArmError("arm was built from another pool", [{"kind": "pool_differs"}])
    tile_rows = [json.loads(x) for x in (root / "accepted.jsonl").read_text("ascii").splitlines()]
    group_rows = [json.loads(x) for x in (root / "groups.jsonl").read_text("ascii").splitlines()]
    policy = manifest["policy"]
    config = None
    if policy == "cpf":
        config = CpfConfig.from_dict(manifest["rule"]["config_input"])
        if config.sha256() != manifest["rule"]["config_sha256"]:
            problems.append({"kind": "config_differs"})
        decider = _replay_decider(config, {r["group"]: r for r in group_rows}, problems)
        expected = compute_arm(pool, "cpf", config, decider)
        if deep:
            backend = backend or SklearnGmm(config.gmm)
            refit = compute_arm(pool, "cpf", config, backend_decider(config, backend))
            if refit["group_rows"] != group_rows:
                problems.append({"kind": "refit_differs"})
    else:
        expected = compute_arm(pool, "fixed", None, None)
    if expected["tile_rows"] != tile_rows:
        problems.append({"kind": "tile_rows_differ"})
    if expected["group_rows"] != group_rows:
        problems.append({"kind": "group_rows_differ"})
    if expected["counts"] != manifest["counts"]:
        problems.append({"kind": "counts_differ"})
    images, labels = root / "images", root / "labels"
    names = [r["tile"] for r in pool.records]
    if sorted(os.listdir(images)) != sorted(f"{t}.png" for t in names):
        problems.append({"kind": "image_set"})
    if sorted(os.listdir(labels)) != sorted(f"{t}.txt" for t in names):
        problems.append({"kind": "label_set"})
    if not problems:
        for row in expected["tile_rows"]:
            link = images / f"{row['tile']}.png"
            target = pool.tiles_root / "images" / f"{row['tile']}.png"
            if not link.is_symlink() or os.readlink(link) != str(target):
                problems.append({"kind": "image_link", "tile": row["tile"]})
            elif deep and sha256_file(target) != row["file_sha256"]:
                problems.append({"kind": "image_hash", "tile": row["tile"]})
            label = labels / f"{row['tile']}.txt"
            if label.is_symlink() or not label.is_file() or \
                    label.read_bytes() != expected["labels"][row["tile"]].encode("ascii"):
                problems.append({"kind": "label_file", "tile": row["tile"]})
    if manifest["label_set_sha256"] != _set_digest((r["tile"], r["label_sha256"])
                                                   for r in tile_rows):
        problems.append({"kind": "label_set_digest"})
    if manifest["image_set_sha256"] != _set_digest((r["tile"], r["file_sha256"])
                                                   for r in tile_rows):
        problems.append({"kind": "image_set_digest"})
    if problems:
        raise ArmError(f"arm verification failed: {len(problems)} problem(s)", problems)
    return {"status": "ok", "arm": manifest["arm"], "policy": policy,
            "teacher": manifest["teacher"]["label"], "tiles": len(tile_rows),
            "written": manifest["counts"]["written"],
            "label_set_sha256": manifest["label_set_sha256"],
            "image_set_sha256": manifest["image_set_sha256"], "deep": deep,
            "cache_present": CACHE_ENTRY in entries}


def verify_arm_pair(fixed_root: Path, cpf_root: Path, pool_root: Path, tiles_root: Path,
                    split_path: Path, *, deep: bool = False, fresh: bool = False,
                    backend: GmmBackend | None = None) -> dict:
    """Fixed and CPF arms of one condition: same pool, images and exclusion rule."""
    a, b = absolute(fixed_root).resolve(), absolute(cpf_root).resolve()
    if a == b or a in b.parents or b in a.parents:
        raise ArmError("arm roots overlap", [{"kind": "roots_overlap"}])
    reports = {"fixed": verify_arm(fixed_root, pool_root, tiles_root, split_path, deep=deep,
                                   fresh=fresh, backend=backend),
               "cpf": verify_arm(cpf_root, pool_root, tiles_root, split_path, deep=deep,
                                 fresh=fresh, backend=backend)}
    manifests = {p: json.loads((absolute(r) / "manifest.json").read_text("ascii"))
                 for p, r in (("fixed", fixed_root), ("cpf", cpf_root))}
    problems = []
    if [manifests[p]["policy"] for p in ("fixed", "cpf")] != ["fixed", "cpf"]:
        problems.append({"kind": "policy_roles"})
    for key in ("pool", "teacher", "tiles", "image_set_sha256", "label_format",
                "exclusion_rule"):
        if manifests["fixed"][key] != manifests["cpf"][key]:
            problems.append({"kind": f"{key}_differs"})
    if problems:
        raise ArmError("arm pair verification failed", problems)
    return {"status": "ok", **reports}


def verify_arm_set(members: Sequence[tuple[Path, Path]], tiles_root: Path,
                   split_path: Path, *, deep: bool = False, fresh: bool = False,
                   backend: GmmBackend | None = None) -> dict:
    """Arms of the same policy across conditions: one rule, backend and code.

    ``members`` are (arm root, pool root) pairs, e.g. S0-CPF with the T0 pool
    and S25-CPF with the T25 pool.
    """
    if len(members) < 2:
        raise ArmError("verify-set needs at least two arms", [{"kind": "too_few_arms"}])
    reports, manifests = [], []
    for arm_root, pool_root in members:
        reports.append(verify_arm(arm_root, pool_root, tiles_root, split_path, deep=deep,
                                  fresh=fresh, backend=backend))
        manifests.append(json.loads((absolute(arm_root) / "manifest.json").read_text("ascii")))
    problems = []
    first = manifests[0]
    for m in manifests[1:]:
        for key in ("policy", "rule", "backend", "code", "label_format", "exclusion_rule",
                    "tiles"):
            if m[key] != first[key]:
                problems.append({"kind": f"{key}_differs", "arm": m["arm"]})
    teachers = [m["teacher"]["checkpoint_sha256"] for m in manifests]
    pools = [m["pool"]["pool_sha256"] for m in manifests]
    if len(set(teachers)) != len(teachers):
        problems.append({"kind": "teachers_repeat"})
    if len(set(pools)) != len(pools):
        problems.append({"kind": "pools_repeat"})
    if problems:
        raise ArmError("arm set verification failed", problems)
    return {"status": "ok", "policy": first["policy"], "arms": reports}


# ---------------------------------------------------------------- CLI


def _member_arg(text: str) -> tuple[Path, Path]:
    arm, sep, pool = text.partition("=")
    if not sep or not arm or not pool:
        raise argparse.ArgumentTypeError("use ARM_ROOT=POOL_ROOT")
    return Path(arm), Path(pool)


def _arm_arg(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError("use NAME=PATH, e.g. S0-CPF=data/dslr_arms_v1/S0-CPF")
    return name, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.pool_filters",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    bld = sub.add_parser("build", help="build fixed and/or CPF arms from one verified pool")
    vfy = sub.add_parser("verify", help="verify one arm")
    vpr = sub.add_parser("verify-pair", help="verify the fixed and CPF arms of one condition")
    vst = sub.add_parser("verify-set", help="verify arms of one policy across conditions")
    vst.add_argument("--tiles-root", type=Path, required=True)
    vst.add_argument("--split", type=Path, required=True)
    vst.add_argument("--member", type=_member_arg, action="append", required=True,
                     help="ARM_ROOT=POOL_ROOT, repeated")
    vst.add_argument("--deep", action="store_true")
    vst.add_argument("--fresh", action="store_true")
    for p in (bld, vfy, vpr):
        p.add_argument("--pool", type=Path, required=True)
        p.add_argument("--tiles-root", type=Path, required=True)
        p.add_argument("--split", type=Path, required=True)
    bld.add_argument("--fixed", type=_arm_arg, help="NAME=OUT for the fixed arm")
    bld.add_argument("--cpf", type=_arm_arg, help="NAME=OUT for the CPF arm")
    bld.add_argument("--cpf-config", type=Path)
    bld.add_argument("--protect", type=Path, action="append", default=[])
    vfy.add_argument("arm", type=Path)
    vpr.add_argument("fixed_arm", type=Path)
    vpr.add_argument("cpf_arm", type=Path)
    for p in (vfy, vpr):
        p.add_argument("--deep", action="store_true")
        p.add_argument("--fresh", action="store_true", help="refuse labels.cache")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            summary = build_arms(args.pool, args.tiles_root, args.split, fixed=args.fixed,
                                 cpf=args.cpf, cpf_config=args.cpf_config, protect=args.protect)
        elif args.command == "verify":
            summary = verify_arm(args.arm, args.pool, args.tiles_root, args.split,
                                 fresh=args.fresh, deep=args.deep)
        elif args.command == "verify-pair":
            summary = verify_arm_pair(args.fixed_arm, args.cpf_arm, args.pool, args.tiles_root,
                                      args.split, deep=args.deep, fresh=args.fresh)
        else:
            summary = verify_arm_set(args.member, args.tiles_root, args.split, deep=args.deep,
                                     fresh=args.fresh)
    except (DslrSourceError, CpfError) as exc:
        sys.stderr.write(json.dumps({"status": "error", "message": str(exc),
                                     "diagnostics": getattr(exc, "diagnostics", [])},
                                    sort_keys=True, ensure_ascii=True, indent=2) + "\n")
        return 2
    sys.stdout.write(canonical_json(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
