"""Board split: quotas, hash ranking, order invariance and archive inventory."""

from __future__ import annotations

import hashlib
import json
import random
from fractions import Fraction
from math import ceil, floor

import pytest

from dslr_fixtures import SMALL_LAYOUT, jpeg_bytes, make_dataset, mask_png, write_zip
from gen_cpf_pcb import dslr_split
from gen_cpf_pcb.dslr_source import (
    DslrSourceError,
    canonical_json,
    inventory_digest,
    scan_archives,
)

REAL_STRATUM_SIZES = {3: 23, 4: 31, 5: 111}


def fake_inventory(sizes=REAL_STRATUM_SIZES, seed=0, offset=1000):
    """Fake board IDs with shuffled stratum membership (not the real mapping)."""
    rng = random.Random(seed)
    counts = [n for n, k in sizes.items() for _ in range(k)]
    rng.shuffle(counts)
    return {f"pcb{offset + i}": tuple(f"rec{r}" for r in range(1, n + 1))
            for i, n in enumerate(counts)}


def kinds(exc_info):
    return {d["kind"] for d in exc_info.value.diagnostics}


# ---------------------------------------------------------------- quotas


def test_quotas_for_real_stratum_sizes_use_largest_remainder():
    rows = {r["n_recordings"]: r for r in dslr_split.allocate_quotas(REAL_STRATUM_SIZES, 99, 42)}
    assert [rows[k]["floor"] for k in (3, 4, 5)] == [13, 18, 66]
    assert [Fraction(rows[k]["remainder"]) for k in (3, 4, 5)] == \
        [Fraction(4, 5), Fraction(3, 5), Fraction(3, 5)]
    assert sum(r["train"] for r in rows.values()) == 99
    assert sum(r["test"] for r in rows.values()) == 66
    assert rows[3]["train"] == 14
    # strata 4 and 5 tie at 3/5; the smaller recorded hash takes the last place
    winner = min((4, 5), key=lambda k: hashlib.sha256(
        f"gen-cpf-pcb/dslr-split/1|quota-tie|42|{k}".encode()).hexdigest())
    loser = 9 - winner
    assert rows[winner]["extra_place"] and not rows[loser]["extra_place"]
    assert rows[winner]["train"] == rows[winner]["floor"] + 1
    assert rows[loser]["train"] == rows[loser]["floor"]


def test_quota_tie_break_follows_hash_for_other_seeds():
    for seed in range(20):
        rows = {r["n_recordings"]: r for r in dslr_split.allocate_quotas({4: 5, 5: 5}, 5, seed)}
        winner = min((4, 5), key=lambda k: dslr_split.quota_tie_rank(seed, k))
        assert rows[winner]["train"] == 3 and rows[9 - winner]["train"] == 2


def test_quotas_stay_within_floor_and_ceiling():
    rng = random.Random(7)
    for _ in range(300):
        strata = {k: rng.randint(1, 40) for k in rng.sample(range(1, 9), rng.randint(1, 5))}
        total = sum(strata.values())
        n_train = rng.randint(0, total)
        rows = dslr_split.allocate_quotas(strata, n_train, rng.randint(0, 10**6))
        assert sum(r["train"] for r in rows) == n_train
        for row in rows:
            exact = Fraction(n_train * row["boards"], total)
            assert floor(exact) <= row["train"] <= ceil(exact)
            assert row["train"] + row["test"] == row["boards"]


# ---------------------------------------------------------------- assignment


def test_assignment_sizes_and_hash_ranking_on_fake_ids():
    boards = fake_inventory()
    manifest = dslr_split.assign(boards, seed=42, n_train=99, n_test=66)
    parts = {r["board"]: r["partition"] for r in manifest["boards"]}
    assert sum(p == "train" for p in parts.values()) == 99
    assert sum(p == "test" for p in parts.values()) == 66
    quotas = {r["n_recordings"]: r["train"] for r in manifest["strata"]}
    for n_rec, quota in quotas.items():
        members = [b for b, recs in boards.items() if len(recs) == n_rec]
        ranked = sorted(members, key=lambda b: hashlib.sha256(
            f"gen-cpf-pcb/dslr-split/1|board|42|{b}".encode("ascii")).hexdigest())
        assert {b for b in members if parts[b] == "train"} == set(ranked[:quota])
    for row in manifest["boards"]:
        assert row["rank_sha256"] == hashlib.sha256(
            f"gen-cpf-pcb/dslr-split/1|board|42|{row['board']}".encode()).hexdigest()
    assert manifest["rules"]["board_rank"]["preimage"] == \
        "gen-cpf-pcb/dslr-split/1|board|<seed>|<board_id>"


def test_assignment_is_invariant_to_mapping_and_recording_order():
    boards = fake_inventory()
    reference = canonical_json(dslr_split.assign(boards, seed=42, n_train=99, n_test=66))
    rng = random.Random(3)
    for _ in range(5):
        items = list(boards.items())
        rng.shuffle(items)
        shuffled = {b: tuple(rng.sample(recs, len(recs))) for b, recs in items}
        assert canonical_json(dslr_split.assign(shuffled, seed=42, n_train=99,
                                                n_test=66)) == reference


def test_numeric_board_order_and_ids_not_compared_as_text():
    boards = {"pcb10": ("rec1",), "pcb2": ("rec1",), "pcb1": ("rec1",)}
    manifest = dslr_split.assign(boards, seed=1, n_train=2, n_test=1)
    assert [r["board"] for r in manifest["boards"]] == ["pcb1", "pcb2", "pcb10"]


def test_draw_depends_on_counts_not_recording_names():
    a = {"pcb1": ("rec1", "rec2"), "pcb2": ("rec1", "rec2"), "pcb3": ("rec1", "rec2")}
    b = {"pcb1": ("rec1", "rec3"), "pcb2": ("rec2", "rec5"), "pcb3": ("rec1", "rec2")}
    ma = dslr_split.assign(a, seed=5, n_train=2, n_test=1)
    mb = dslr_split.assign(b, seed=5, n_train=2, n_test=1)
    assert ma["assignment_digest"] == mb["assignment_digest"]
    assert ma["inventory"]["digest"] != mb["inventory"]["digest"]
    assert mb["inventory"]["recording_gaps"] == {"pcb1": ["rec1", "rec3"],
                                                 "pcb2": ["rec2", "rec5"]}


def test_seed_is_recorded_and_changes_the_draw():
    boards = fake_inventory()
    digests = {dslr_split.assign(boards, seed=s, n_train=99, n_test=66)["assignment_digest"]
               for s in (42, 43, 44)}
    assert len(digests) == 3
    assert dslr_split.assign(boards, seed=42, n_train=99, n_test=66)["seed"] == 42


@pytest.mark.parametrize("seed", [True, -1, 1.0, "42", None])
def test_invalid_seed(seed):
    with pytest.raises(DslrSourceError):
        dslr_split.assign({"pcb1": ("rec1",)}, seed=seed, n_train=1, n_test=0)


@pytest.mark.parametrize("boards", [
    {"pcb07": ("rec1",)}, {"PCB1": ("rec1",)}, {"pcb0": ("rec1",)}, {"pcb1": ()},
    {"pcb1": ("rec1", "rec1")}, {"pcb1": ("rec01",)}, {"pcb١": ("rec1",)},
])
def test_invalid_inventory(boards):
    with pytest.raises(DslrSourceError):
        dslr_split.assign(boards, seed=1, n_train=1, n_test=0)


def test_partition_sizes_must_cover_all_boards():
    with pytest.raises(DslrSourceError) as info:
        dslr_split.assign(fake_inventory(), seed=42, n_train=99, n_test=65)
    assert kinds(info) == {"partition_sizes_mismatch"}


def test_load_split_detects_edits(tmp_path):
    manifest = dslr_split.assign(fake_inventory(), seed=42, n_train=99, n_test=66)
    path = tmp_path / "split.json"
    path.write_text(canonical_json(manifest))
    loaded, digest = dslr_split.load_split(path)
    assert loaded == manifest and digest == hashlib.sha256(path.read_bytes()).hexdigest()
    for edit in ("partition", "seed", "rank"):
        tampered = json.loads(path.read_text())
        if edit == "partition":
            row = tampered["boards"][0]
            row["partition"] = "test" if row["partition"] == "train" else "train"
        elif edit == "seed":
            tampered["seed"] = 43
        else:
            tampered["boards"][1]["rank_sha256"] = "0" * 64
        bad = tmp_path / f"split_{edit}.json"
        bad.write_text(json.dumps(tampered))
        with pytest.raises(DslrSourceError) as info:
            dslr_split.load_split(bad)
        assert kinds(info) == {"split_not_reproducible"}


# ---------------------------------------------------------------- archives


def split_text(directory, seed=42, n_train=4, n_test=2):
    boards = scan_archives(directory).boards()
    return canonical_json(dslr_split.assign(boards, seed=seed, n_train=n_train, n_test=n_test))


def test_split_is_invariant_to_archive_layout(tmp_path):
    reference = split_text(make_dataset(tmp_path / "a", SMALL_LAYOUT))
    reversed_members = make_dataset(tmp_path / "b", SMALL_LAYOUT, reverse_members=True)
    renamed = make_dataset(tmp_path / "c", {"z_last.zip": SMALL_LAYOUT["cvl_pcb_dslr_1.zip"],
                                            "a_first.zip": SMALL_LAYOUT["cvl_pcb_dslr_2.zip"]})
    moved = make_dataset(tmp_path / "d", {
        "one.zip": {"pcb10": 3, "pcb5": 4}, "two.zip": {"pcb4": 3, "pcb1": 3},
        "three.zip": {"pcb3": 4, "pcb2": 4}})
    for directory in (reversed_members, renamed, moved):
        assert split_text(directory) == reference


def test_inventory_ignores_annotation_members(tmp_path):
    present = make_dataset(tmp_path / "present", SMALL_LAYOUT, annot="present")
    absent = make_dataset(tmp_path / "absent", SMALL_LAYOUT, annot="absent")
    poisoned = make_dataset(tmp_path / "poisoned", SMALL_LAYOUT, annot="unreadable")
    orphan = make_dataset(tmp_path / "orphan", SMALL_LAYOUT)
    write_zip(orphan / "extra.zip", [("pcb3/rec9-annot.txt", b"1 2 3 4 5\n")])
    texts = {split_text(d) for d in (present, absent, poisoned, orphan)}
    assert len(texts) == 1
    text = texts.pop()
    assert "-annot.txt" not in text and "rec9" not in text and " IC " not in text


def _dataset_with(tmp_path, members, base=True):
    directory = make_dataset(tmp_path / "src", {"base.zip": {"pcb1": 3}}) if base else \
        (tmp_path / "src")
    directory.mkdir(exist_ok=True)
    write_zip(directory / "extra.zip", members)
    return directory


@pytest.mark.parametrize("members,kind", [
    ([("readme.txt", b"x")], "unexpected_member"),
    ([("__MACOSX/pcb2/._rec1.jpg", b"x")], "unexpected_member"),
    ([("pcb2/rec1.JPG", b"x")], "unexpected_member"),
    ([("pcb2/rec1/", None)], "unexpected_member"),
    ([("pcb07/rec1.jpg", b"x"), ("pcb07/rec1-mask.png", b"x")], "non_canonical_id"),
    ([("pcb2/rec01.jpg", b"x")], "non_canonical_id"),
    ([("pcb2/rec1.jpg", b"x")], "incomplete_recording"),
    ([("pcb2/rec1-mask.png", b"x")], "incomplete_recording"),
    ([("pcb1/rec4.jpg", b"x"), ("pcb1/rec4-mask.png", b"x")], "board_in_several_archives"),
    ([("pcb1/", None)], "board_in_several_archives"),
    ([("pcb2/", None)], "board_without_recordings"),
    ([("pcb2/", None), ("pcb2/rec1-annot.txt", b"1 2 3 4 5")], "board_without_recordings"),
])
def test_inventory_error_policy(tmp_path, members, kind):
    directory = _dataset_with(tmp_path, members)
    with pytest.raises(DslrSourceError) as info:
        scan_archives(directory)
    assert kind in kinds(info)


def test_duplicate_member_in_one_archive(tmp_path):
    directory = tmp_path / "src"
    directory.mkdir()
    with pytest.warns(UserWarning):
        write_zip(directory / "dup.zip", [("pcb1/rec1.jpg", jpeg_bytes(1)),
                                          ("pcb1/rec1-mask.png", mask_png()),
                                          ("pcb1/rec1.jpg", jpeg_bytes(2))])
    with pytest.raises(DslrSourceError) as info:
        scan_archives(directory)
    assert "duplicate_member" in kinds(info)


def test_missing_or_empty_archive_dir(tmp_path):
    with pytest.raises(DslrSourceError) as info:
        scan_archives(tmp_path / "nope")
    assert kinds(info) == {"archive_dir_missing"}
    (tmp_path / "empty").mkdir()
    with pytest.raises(DslrSourceError) as info:
        scan_archives(tmp_path / "empty")
    assert kinds(info) == {"no_archives"}


# ---------------------------------------------------------------- CLI


def test_cli_inventory_assign_check(tmp_path, capsys):
    src = make_dataset(tmp_path / "src", SMALL_LAYOUT)
    assert dslr_split.main(["inventory", "--archive-dir", str(src),
                            "--report", str(tmp_path / "inv.json")]) == 0
    report = json.loads((tmp_path / "inv.json").read_text())
    assert report["strata"] == {"3": 3, "4": 3} and report["recordings"] == 21
    assert "partition" not in (tmp_path / "inv.json").read_text()
    out = tmp_path / "split.json"
    args = ["assign", "--archive-dir", str(src), "--seed", "42", "--train", "4", "--test", "2",
            "--out", str(out)]
    assert dslr_split.main(args) == 0
    assert out.read_text() == split_text(src)
    capsys.readouterr()
    assert dslr_split.main(args) == 2  # existing output is refused, not overwritten
    assert "output_exists" in capsys.readouterr().err
    inside = ["assign", "--archive-dir", str(src), "--seed", "42", "--train", "4", "--test",
              "2", "--out", str(src / "split.json")]
    assert dslr_split.main(inside) == 2
    assert not (src / "split.json").exists()
    assert dslr_split.main(["check", str(out), "--archive-dir", str(src)]) == 0
    write_zip(src / "more.zip", [("pcb20/rec1.jpg", b"x"), ("pcb20/rec1-mask.png", b"x")])
    capsys.readouterr()
    assert dslr_split.main(["check", str(out), "--archive-dir", str(src)]) == 2
    assert "inventory_differs_from_split" in capsys.readouterr().err


def test_inventory_digest_is_order_free():
    a = {"pcb2": ("rec2", "rec1"), "pcb10": ("rec1",)}
    b = {"pcb10": ("rec1",), "pcb2": ("rec1", "rec2")}
    assert inventory_digest(a) == inventory_digest(b)
