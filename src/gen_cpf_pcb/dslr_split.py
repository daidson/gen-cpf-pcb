"""Physical-board split of CVL PCB DSLR, stratified by number of recordings.

The draw uses only the canonical board IDs, the number of recordings of each
board (image and mask present), the seed and the partition sizes. Historical
exposure, IC presence, annotation members, mask coverage, archive names and
member order do not enter it.

Algorithm (version ``gen-cpf-pcb/dslr-split/1``):

1. Stratum of a board = its number of recordings.
2. Quotas: the exact TRAIN share of stratum ``s`` is ``n_train * n_s / N`` as a
   fraction. Each stratum gets the floor of its share. The remaining TRAIN
   places go one each to the strata with the largest fractional remainder
   (Hamilton / largest remainder). Equal remainders are ordered by the sha256
   hex digest of ``"gen-cpf-pcb/dslr-split/1|quota-tie|<seed>|<n_recordings>"``
   (ascending), the same idea as the random tie-break of scikit-learn's
   ``_approximate_mode`` with a recorded hash in place of a generator.
3. Within a stratum, boards are ranked by the sha256 hex digest of
   ``"gen-cpf-pcb/dslr-split/1|board|<seed>|<board_id>"`` (ascending, ASCII,
   then by board number). The first ``train`` boards of the ranking go to
   TRAIN and the rest to TEST.

The result depends on the set of (board, recordings) pairs only, so it is
invariant to file, member and archive order.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from fractions import Fraction
from math import floor
from pathlib import Path
from typing import Mapping, Sequence

from .dslr_source import (
    DslrSourceError,
    absolute,
    board_number,
    canonical_json,
    check_output_isolated,
    inventory_digest,
    inventory_lines,
    list_archives,
    recording_gaps,
    recording_number,
    scan_archives,
    sha256_bytes,
    write_new_file,
)

SPLIT_SCHEMA = "gen-cpf-pcb/dslr-split/1"
HASH_DOMAIN = "gen-cpf-pcb/dslr-split/1"
PARTITIONS = ("train", "test")
BOARD_ID_RE = re.compile(r"pcb[1-9][0-9]*", re.ASCII)
RECORDING_ID_RE = re.compile(r"rec[1-9][0-9]*", re.ASCII)
BOARD_PREIMAGE = HASH_DOMAIN + "|board|<seed>|<board_id>"
QUOTA_PREIMAGE = HASH_DOMAIN + "|quota-tie|<seed>|<n_recordings>"
NOT_IN_DRAW = (
    "historical exposure",
    "IC presence and annotation content",
    "annotation members (names, presence, bytes)",
    "mask coverage and tile counts",
    "archive names, archive order and member order",
)


def board_rank(seed: int, board: str) -> str:
    return sha256_bytes(f"{HASH_DOMAIN}|board|{seed}|{board}".encode("ascii"))


def quota_tie_rank(seed: int, n_recordings: int) -> str:
    return sha256_bytes(f"{HASH_DOMAIN}|quota-tie|{seed}|{n_recordings}".encode("ascii"))


def parse_seed(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DslrSourceError("seed must be a non-negative integer",
                              [{"kind": "invalid_seed", "value": repr(value)}])
    return value


def _check_count(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DslrSourceError(f"{name} must be a non-negative integer",
                              [{"kind": "invalid_partition_size", "name": name,
                                "value": repr(value)}])
    return value


def validate_boards(boards: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """Canonical board -> sorted recordings mapping, or an error."""
    diagnostics = []
    result = {}
    for board, recs in boards.items():
        if not (isinstance(board, str) and BOARD_ID_RE.fullmatch(board)):
            diagnostics.append({"kind": "non_canonical_id", "board": repr(board)})
            continue
        recs = list(recs)
        bad = [r for r in recs if not (isinstance(r, str) and RECORDING_ID_RE.fullmatch(r))]
        if bad or not recs or len(set(recs)) != len(recs):
            diagnostics.append({"kind": "invalid_recordings", "board": board,
                                "recordings": [repr(r) for r in recs]})
            continue
        result[board] = tuple(sorted(recs, key=recording_number))
    if diagnostics:
        raise DslrSourceError("invalid board inventory", diagnostics)
    return result


def allocate_quotas(strata: Mapping[int, int], n_train: int, seed: int) -> list[dict]:
    """TRAIN/TEST counts per stratum by largest remainder with a hashed tie-break."""
    seed = parse_seed(seed)
    total = sum(strata.values())
    if not 0 <= n_train <= total:
        raise DslrSourceError("train size outside [0, number of boards]",
                              [{"kind": "invalid_partition_size", "train": n_train,
                                "boards": total}])
    rows = []
    for n_rec in sorted(strata):
        size = strata[n_rec]
        exact = Fraction(n_train * size, total)
        base = floor(exact)
        rows.append({"n_recordings": n_rec, "boards": size, "exact_train_share": str(exact),
                     "floor": base, "remainder": str(exact - base),
                     "tie_break_sha256": quota_tie_rank(seed, n_rec),
                     "train": base, "extra_place": False})
    missing = n_train - sum(r["train"] for r in rows)
    order = sorted(rows, key=lambda r: (-Fraction(r["remainder"]), r["tie_break_sha256"],
                                        r["n_recordings"]))
    for row in order[:missing]:
        row["train"] += 1
        row["extra_place"] = True
    for row in rows:
        row["test"] = row["boards"] - row["train"]
    return rows


def assign(boards: Mapping[str, Sequence[str]], *, seed: int, n_train: int,
           n_test: int) -> dict:
    """Split manifest for a board inventory. Pure function of its arguments."""
    seed = parse_seed(seed)
    n_train = _check_count("train", n_train)
    n_test = _check_count("test", n_test)
    boards = validate_boards(boards)
    if n_train + n_test != len(boards):
        raise DslrSourceError("train + test must equal the number of boards",
                              [{"kind": "partition_sizes_mismatch", "train": n_train,
                                "test": n_test, "boards": len(boards)}])
    strata = Counter(len(recs) for recs in boards.values())
    quotas = allocate_quotas(strata, n_train, seed)
    quota_by_stratum = {row["n_recordings"]: row["train"] for row in quotas}
    partition: dict[str, str] = {}
    ranks = {board: board_rank(seed, board) for board in boards}
    for n_rec in sorted(strata):
        members = sorted((b for b, recs in boards.items() if len(recs) == n_rec),
                         key=lambda b: (ranks[b], board_number(b)))
        for position, board in enumerate(members):
            partition[board] = "train" if position < quota_by_stratum[n_rec] else "test"
    ordered = sorted(boards, key=board_number)
    assignment_text = "".join(f"{b}\t{partition[b]}\n" for b in ordered)
    return {
        "schema": SPLIT_SCHEMA,
        "unit": "physical board (archive directory pcbN)",
        "seed": seed,
        "partition_sizes": {"train": n_train, "test": n_test},
        "stratify_by": "number of recordings with both image and mask members",
        "not_in_draw": list(NOT_IN_DRAW),
        "rules": {
            "quota": {
                "method": "largest remainder on exact shares n_train * n_s / N",
                "tie_break": "ascending sha256 hex of the preimage, then n_recordings",
                "preimage": QUOTA_PREIMAGE,
                "encoding": "ascii",
            },
            "board_rank": {
                "preimage": BOARD_PREIMAGE,
                "encoding": "ascii",
                "order": "ascending sha256 hex digest, then board number",
                "assignment": "first train-quota boards of each stratum go to train",
            },
        },
        "strata": quotas,
        "inventory": {
            "boards": len(boards),
            "recordings": sum(len(r) for r in boards.values()),
            "digest": inventory_digest(boards),
            "digest_of": "sha256 of lines '<board>\\t<rec>,<rec>,...\\n' in numeric order",
            "recording_gaps": recording_gaps(boards),
        },
        "assignment_digest": sha256_bytes(assignment_text.encode("ascii")),
        "assignment_digest_of": "sha256 of lines '<board>\\t<partition>\\n' in numeric order",
        "boards": [
            {"board": b, "recordings": list(boards[b]), "n_recordings": len(boards[b]),
             "rank_sha256": ranks[b], "partition": partition[b]}
            for b in ordered
        ],
    }


def manifest_boards(manifest: dict) -> dict[str, tuple[str, ...]]:
    return {row["board"]: tuple(row["recordings"]) for row in manifest["boards"]}


def load_split(path: Path) -> tuple[dict, str]:
    """Load a split manifest and check that it equals a fresh recomputation."""
    data = Path(path).read_bytes()
    try:
        manifest = json.loads(data)
    except json.JSONDecodeError as exc:
        raise DslrSourceError("split manifest is not JSON",
                              [{"kind": "invalid_split", "error": str(exc)}]) from None
    if not isinstance(manifest, dict) or manifest.get("schema") != SPLIT_SCHEMA:
        raise DslrSourceError("unexpected split manifest schema",
                              [{"kind": "invalid_split", "schema": repr(
                                  manifest.get("schema") if isinstance(manifest, dict) else None)}])
    try:
        fresh = assign(manifest_boards(manifest), seed=manifest["seed"],
                       n_train=manifest["partition_sizes"]["train"],
                       n_test=manifest["partition_sizes"]["test"])
    except (KeyError, TypeError) as exc:
        raise DslrSourceError("split manifest is incomplete",
                              [{"kind": "invalid_split", "error": repr(exc)}]) from None
    if fresh != manifest:
        differing = sorted(k for k in set(fresh) | set(manifest)
                           if fresh.get(k) != manifest.get(k))
        raise DslrSourceError("split manifest differs from its recomputation",
                              [{"kind": "split_not_reproducible", "fields": differing}])
    return manifest, sha256_bytes(data)


def check_split_against_archives(manifest: dict, archive_dir: Path) -> list[dict]:
    inventory = scan_archives(archive_dir)
    fresh = inventory.boards()
    if inventory_digest(fresh) == manifest["inventory"]["digest"]:
        return []
    recorded = manifest_boards(manifest)
    diagnostics = []
    for board in sorted(set(fresh) | set(recorded), key=board_number):
        if fresh.get(board) != recorded.get(board):
            diagnostics.append({"kind": "inventory_differs_from_split", "board": board,
                                "archives": list(fresh.get(board, ())),
                                "split": list(recorded.get(board, ()))})
    return diagnostics


# ---------------------------------------------------------------- CLI


def _inventory_report(archive_dir: Path) -> dict:
    inventory = scan_archives(archive_dir)
    boards = inventory.boards()
    strata = Counter(len(recs) for recs in boards.values())
    return {
        "archive_dir": str(inventory.archive_dir),
        "archives": [a.name for a in inventory.archives],
        "boards": len(boards),
        "recordings": len(inventory.captures),
        "strata": {str(k): strata[k] for k in sorted(strata)},
        "inventory_digest": inventory_digest(boards),
        "recording_gaps": recording_gaps(boards),
    }


def _write_exclusive(path: Path, text: str, protected: list[Path]) -> None:
    diagnostics = check_output_isolated(path, protected)
    if diagnostics:
        raise DslrSourceError("refused output path", diagnostics)
    write_new_file(absolute(path), text.encode("ascii"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gen_cpf_pcb.dslr_split",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory", help="board/recording inventory and strata; no draw")
    inv.add_argument("--archive-dir", type=Path, required=True)
    inv.add_argument("--report", type=Path)
    asg = sub.add_parser("assign", help="compute the split and write its manifest")
    asg.add_argument("--archive-dir", type=Path, required=True)
    asg.add_argument("--seed", type=int, required=True)
    asg.add_argument("--train", type=int, required=True)
    asg.add_argument("--test", type=int, required=True)
    asg.add_argument("--out", type=Path, required=True)
    chk = sub.add_parser("check", help="recompute a split manifest and compare with archives")
    chk.add_argument("split", type=Path)
    chk.add_argument("--archive-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            report = _inventory_report(args.archive_dir)
            text = canonical_json(report)
            if args.report:
                _write_exclusive(args.report, text, [args.archive_dir])
            sys.stdout.write(text)
        elif args.command == "assign":
            inventory = scan_archives(args.archive_dir)
            manifest = assign(inventory.boards(), seed=args.seed, n_train=args.train,
                              n_test=args.test)
            protected = [args.archive_dir, *list_archives(args.archive_dir)]
            _write_exclusive(args.out, canonical_json(manifest), protected)
            summary = {"status": "ok", "out": str(absolute(args.out)),
                       "assignment_digest": manifest["assignment_digest"],
                       "strata": manifest["strata"]}
            sys.stdout.write(canonical_json(summary))
        else:
            manifest, digest = load_split(args.split)
            diagnostics = check_split_against_archives(manifest, args.archive_dir)
            if diagnostics:
                raise DslrSourceError("archives differ from the split inventory", diagnostics)
            sys.stdout.write(canonical_json({"status": "ok", "split_sha256": digest,
                                             "assignment_digest": manifest["assignment_digest"]}))
    except DslrSourceError as exc:
        sys.stderr.write(json.dumps({"status": "error", "message": str(exc),
                                     "diagnostics": exc.diagnostics}, sort_keys=True,
                                    ensure_ascii=True, indent=2) + "\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
