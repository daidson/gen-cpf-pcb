"""CPU tests for the FICS removal builder on small synthetic trees.

The fixtures mirror the FICS v3 layout: source files under
``FICS/{images,labels}/train``, a ``train_clean`` split made of per-file
symlinks, clean DEV and TEST directories and a split manifest. No test reads
the real dataset.
"""

from __future__ import annotations

import json
import os
import random
import stat
from dataclasses import dataclass
from fractions import Fraction
from math import floor
from pathlib import Path

import pytest

from gen_cpf_pcb import fics_removal as fr

VARIANTS = fr.VARIANTS

# Independent point maps (image coordinates, y down) used to write fixtures.
POINT_MAPS = {
    "normal": lambda x, y: (x, y),
    "fliph": lambda x, y: (1 - x, y),
    "flipv": lambda x, y: (x, 1 - y),
    "rot90": lambda x, y: (1 - y, x),
    "rot180": lambda x, y: (1 - x, 1 - y),
    "rot270": lambda x, y: (y, 1 - x),
}

# First line of s11_front1_crop_00 in each copy of the real FICS v3 TRAIN split.
REAL_SAMPLE = {
    "normal": "0 0.1064453125 0.474609375 0.095703125 0.06640625",
    "fliph": "0 0.8935546875 0.474609375 0.095703125 0.06640625",
    "flipv": "0 0.1064453125 0.525390625 0.095703125 0.06640625",
    "rot90": "0 0.525390625 0.1064453125 0.06640625 0.095703125",
    "rot180": "0 0.8935546875 0.525390625 0.095703125 0.06640625",
    "rot270": "0 0.474609375 0.8935546875 0.06640625 0.095703125",
}


def ref_transform(variant, box):
    x, y, w, h = box
    pts = [POINT_MAPS[variant](*c) for c in ((x - w / 2, y - h / 2), (x + w / 2, y + h / 2))]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys))


def fmt_line(cls, box):
    return " ".join([str(cls)] + [repr(float(v)) for v in box])


def parse_line(text):
    f = text.split()
    return int(f[0]), tuple(float(v) for v in f[1:])


def make_groups(n_groups=16, seed=0):
    rng = random.Random(seed)
    cells = [(i, j) for i in range(2, 15) for j in range(2, 15)]
    groups = {}
    for g in range(n_groups):
        board = "s1" if g % 2 == 0 else "s2"
        photo = "front" if g < n_groups // 2 else "back1"
        k = rng.choice([1, 2, 3, 4, 6, 8])
        rows = []
        for i, j in rng.sample(cells, k):
            cls = rng.choice([0, 0, 0, 1, 1, 1, 2, 2, 4, 5, 6, 7])
            rows.append((cls, (i / 16, j / 16, rng.choice([1, 2, 3]) / 64, rng.choice([1, 2, 3]) / 64)))
        groups[f"{board}_{photo}_crop_{g:02d}"] = rows
    # Four single-object crops of class 3: floor(0.25 * 4) = 1 crop is emptied.
    for g in range(4):
        groups[f"s2_back2_crop_{g:02d}"] = [(3, (0.5, 0.5, 0.25, 0.125))]
    groups["s1_front_crop_99"] = []  # crop without annotations
    return groups


@dataclass
class Tree:
    base: Path
    data: Path
    src_images: Path
    src_labels: Path
    train_images: Path
    train_labels: Path
    dev_images: Path
    dev_labels: Path
    test_images: Path
    test_labels: Path
    split: Path

    def scan(self, **kw):
        return fr.scan_source(train_images=self.train_images, train_labels=self.train_labels,
                              split_manifests=kw.pop("split_manifests", [self.split]),
                              references={"dev": (self.dev_images, self.dev_labels),
                                          "test": (self.test_images, self.test_labels)}, **kw)

    def cli_source_args(self):
        return ["--train-images", str(self.train_images), "--train-labels", str(self.train_labels),
                "--split-manifest", str(self.split), "--dev-images", str(self.dev_images),
                "--dev-labels", str(self.dev_labels), "--test-images", str(self.test_images),
                "--test-labels", str(self.test_labels)]


def write_group(img_dir, lbl_dir, base, rows, *, order=None, trailing=False):
    for v in VARIANTS:
        vrows = [(c, ref_transform(v, b)) for c, b in rows]
        if order is not None:
            vrows = [vrows[i] for i in order(base, v, len(vrows))]
        text = "\n".join(fmt_line(c, b) for c, b in vrows)
        if trailing and vrows:
            text += "\n"
        (lbl_dir / f"{base}_{v}.txt").write_text(text, encoding="utf-8")
        (img_dir / f"{base}_{v}.png").write_bytes(f"fake image {base}_{v}".encode())


def make_tree(base: Path, groups=None, *, order=None, trailing=False, train_boards=("s1", "s2"),
              dev_boards=("s3",), test_boards=("s4",), per_class=None) -> Tree:
    groups = make_groups() if groups is None else groups
    data = base / "data"
    src_i, src_l = data / "FICS" / "images" / "train", data / "FICS" / "labels" / "train"
    for d in (src_i, src_l):
        d.mkdir(parents=True)
    for b, rows in groups.items():
        write_group(src_i, src_l, b, rows, order=order, trailing=trailing)
    tr_i, tr_l = data / "train_clean" / "images", data / "train_clean" / "labels"
    tr_i.mkdir(parents=True)
    tr_l.mkdir(parents=True)
    for f in sorted(src_i.iterdir()):
        os.symlink(f, tr_i / f.name)
    for f in sorted(src_l.iterdir()):
        os.symlink(f, tr_l / f.name)
    refs = {}
    for name, board, rows in (("dev", "s3", [(2, (0.5, 0.5, 0.25, 0.25)), (2, (0.5, 0.5, 0.25, 0.25))]),
                              ("test", "s4", [(0, (0.25, 0.25, 0.125, 0.125))])):
        ri, rl = data / name / "images", data / name / "labels"
        ri.mkdir(parents=True)
        rl.mkdir(parents=True)
        write_group(ri, rl, f"{board}_front_crop_00", rows)
        refs[name] = (ri, rl)
    split = data / "split_manifest.json"
    split.write_text(json.dumps({"seed": 42, "split_unit": "s-number", "train_boards": list(train_boards),
                                 "dev_boards": list(dev_boards), "test_boards": list(test_boards),
                                 "per_class": per_class or {"ic": {"train": 1}}}), encoding="utf-8")
    return Tree(base=base, data=data, src_images=src_i, src_labels=src_l, train_images=tr_i, train_labels=tr_l,
                dev_images=refs["dev"][0], dev_labels=refs["dev"][1], test_images=refs["test"][0],
                test_labels=refs["test"][1], split=split)


def codes(exc_info):
    return {d["code"] for d in exc_info.value.diagnostics}


def snapshot(root: Path):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            st = os.lstat(p)
            entry = (st.st_mode, st.st_mtime_ns, st.st_size)
            if p.is_symlink():
                entry += (os.readlink(p),)
            elif p.is_file():
                entry += (fr.sha256_file(p),)
            out[str(p)] = entry
    return out


@pytest.fixture
def tree(tmp_path):
    return make_tree(tmp_path)


# --------------------------------------------------------------------------
# Geometry convention


def test_transforms_match_independent_reference():
    rng = random.Random(1)
    for _ in range(200):
        box = (rng.randint(8, 56) / 64, rng.randint(8, 56) / 64, rng.randint(1, 8) / 64, rng.randint(1, 8) / 64)
        for v in VARIANTS:
            assert fr.transform_box(v, box) == pytest.approx(ref_transform(v, box), abs=1e-12)


def test_transform_convention_matches_real_fics_sample():
    cls, box = parse_line(REAL_SAMPLE["normal"])
    for v in VARIANTS:
        c2, b2 = parse_line(REAL_SAMPLE[v])
        assert c2 == cls
        assert fr.residual(fr.transform_box(v, box), b2) == 0.0


def test_transform_algebra():
    box = (0.2, 0.7, 0.1, 0.3)
    t = fr.transform_box
    assert t("rot90", t("rot270", box)) == pytest.approx(box)
    assert t("rot90", t("rot90", box)) == pytest.approx(t("rot180", box))
    assert t("fliph", t("flipv", box)) == pytest.approx(t("rot180", box))


def test_ultralytics_rule_mirror():
    p = os.path.join(os.sep, "x", "images", "y", "images", "a.b.png")
    assert fr.ultralytics_label_path(p) == os.path.join(os.sep, "x", "images", "y", "labels", "a.b.txt")
    utils = pytest.importorskip("ultralytics.data.utils")
    assert utils.img2label_paths([p]) == [fr.ultralytics_label_path(p)]


# --------------------------------------------------------------------------
# Identity and grouping


def test_scan_counts_identities(tree):
    src = tree.scan()
    groups = make_groups()
    assert len(src.groups) == len(groups)
    assert len(src.images) == len(src.labels) == 6 * len(groups)
    assert len(src.identities) == sum(len(r) for r in groups.values())
    assert src.matching["max_residual"] == 0.0
    assert src.matching["groups_with_reordered_lines"] == 0
    ident = src.identities[0]
    assert ident.id == f"{ident.base}#{ident.lines['normal'][0]}"
    assert set(ident.lines) == set(VARIANTS)


def test_permuted_lines_matched_by_geometry(tmp_path):
    def order(base, v, n):
        idx = list(range(n))
        if v != "normal":
            random.Random(f"{base}{v}").shuffle(idx)
        return idx

    t = make_tree(tmp_path, order=order)
    src = t.scan()
    assert src.matching["groups_with_reordered_lines"] > 0
    for ident in src.identities:
        cls, box = parse_line(ident.normal_text)
        for v in VARIANTS:
            (line_idx,) = ident.lines[v]
            text = src.labels[src.groups[ident.base][v]].lines[line_idx]
            c2, b2 = parse_line(text)
            assert c2 == cls and fr.residual(ref_transform(v, box), b2) == 0.0

    out = tmp_path / "out" / "r025"
    fr.build_condition(src, rate="0.25", seed=7, out_root=out)
    rows = [json.loads(x) for x in (out / fr.FILES_TABLE).read_text().splitlines()]
    by_id = {i.id: i for i in src.identities}
    for r in rows:
        expected = sorted(
            (by_id[i].cls, ref_transform(r["variant"], parse_line(by_id[i].normal_text)[1]))
            for i in r["label"]["removed_ids"])
        src_lines = src.labels[r["stem"]].lines
        got = sorted(parse_line(src_lines[i]) for i in r["label"]["removed_lines"])
        assert expected == got


def _single(tmp_path, rows_by_variant, base="s1_front_crop_00"):
    """Tree whose only group has explicit per-variant label text."""
    t = make_tree(tmp_path, {base: [(0, (0.5, 0.5, 0.125, 0.125))], "s2_front_crop_00": []})
    for v, text in rows_by_variant.items():
        target = t.src_labels / f"{base}_{v}.txt"
        if text is None:
            target.unlink()
            (t.src_images / f"{base}_{v}.png").unlink()
            (t.train_labels / f"{base}_{v}.txt").unlink()
            (t.train_images / f"{base}_{v}.png").unlink()
        else:
            target.write_text(text, encoding="utf-8")
    return t


def _variant_texts(rows):
    return {v: "\n".join(fmt_line(c, ref_transform(v, b)) for c, b in rows) for v in VARIANTS}


def test_near_tie_in_normal_fails(tmp_path):
    rows = [(0, (0.5, 0.5, 0.125, 0.125)), (0, (0.5 + 1 / 2048, 0.5, 0.125, 0.125))]
    t = _single(tmp_path, _variant_texts(rows))
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert codes(e) == {"ambiguous_near_duplicate"}


def test_near_candidate_in_variant_fails(tmp_path):
    texts = _variant_texts([(0, (0.5, 0.5, 0.125, 0.125))])
    texts["rot90"] = fmt_line(0, (0.5 + 5e-4, 0.5, 0.125, 0.125))
    t = _single(tmp_path, texts)
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert codes(e) == {"ambiguous_match"}


def test_missing_variant_fails(tmp_path):
    t = _single(tmp_path, {"rot270": None})
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert codes(e) == {"group_incomplete"}
    assert e.value.diagnostics[0]["missing_variants"] == ["rot270"]


def test_missing_image_fails(tree):
    (tree.train_images / "s1_front_crop_00_flipv.png").unlink()
    with pytest.raises(fr.FicsRemovalError) as e:
        tree.scan()
    assert "missing_image" in codes(e)


def test_row_count_mismatch_fails(tmp_path):
    rows = [(0, (0.25, 0.25, 0.125, 0.125)), (1, (0.75, 0.75, 0.125, 0.125))]
    texts = _variant_texts(rows)
    texts["flipv"] = texts["flipv"].split("\n")[0]
    t = _single(tmp_path, texts)
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert codes(e) == {"row_count_mismatch"}


def test_class_mismatch_fails(tmp_path):
    texts = _variant_texts([(0, (0.25, 0.25, 0.125, 0.125))])
    texts["rot90"] = "1" + texts["rot90"][1:]
    t = _single(tmp_path, texts)
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert codes(e) == {"class_mismatch"}


def test_wrong_rotation_convention_fails(tmp_path):
    box = (0.25, 0.375, 0.125, 0.0625)
    texts = _variant_texts([(0, box)])
    texts["rot90"] = fmt_line(0, ref_transform("rot270", box))
    t = _single(tmp_path, texts)
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert codes(e) == {"unmatched"}


DUP_ROWS = [(0, (0.25, 0.25, 0.125, 0.125)), (2, (0.5, 0.5, 1.0, 1.0)), (2, (0.5, 0.5, 1.0, 1.0))]


def test_duplicate_rows_fail_by_default(tmp_path):
    t = _single(tmp_path, _variant_texts(DUP_ROWS))
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert codes(e) == {"duplicate_rows"}
    assert e.value.diagnostics[0]["group"] == "s1_front_crop_00"
    assert e.value.diagnostics[0]["lines"] == [1, 2]


def test_duplicate_rows_merge_removes_all_copies(tmp_path):
    groups = make_groups()
    groups["s1_front_crop_00"] = DUP_ROWS
    t = make_tree(tmp_path, groups)
    src = t.scan(duplicate_rows="merge")
    merged = [i for i in src.identities if i.multiplicity == 2]
    assert [i.id for i in merged] == ["s1_front_crop_00#1+2"]
    assert all(merged[0].lines[v] == (1, 2) for v in VARIANTS)
    seed = next(s for s in range(500) if "s1_front_crop_00#1+2" in
                {i for ids in fr.select_identities(src.identities, Fraction(1, 4), s).values() for i in ids})
    plan = fr.plan_condition(src, "0.25", seed)
    for v in VARIANTS:
        fp = plan.files[f"s1_front_crop_00_{v}"]
        assert {1, 2} <= set(fp.removed_lines)
    tot = plan.totals
    assert tot["rows_removed"] == 6 * (tot["selected"] + 1)
    assert tot["rate_rows"] != tot["rate_identities"]
    assert tot["rate_rows"] <= 0.25


@pytest.mark.parametrize("text,code", [
    ("0 0.5 0.5 0.1", "bad_columns"),
    ("9 0.5 0.5 0.1 0.1", "class_out_of_range"),
    ("x 0.5 0.5 0.1 0.1", "bad_class"),
    ("0 nan 0.5 0.1 0.1", "bad_number"),
    ("0 1.5 0.5 0.1 0.1", "coordinate_out_of_range"),
    ("0 0.5 0.5 0 0.1", "coordinate_out_of_range"),
    ("0 0.5 0.5 0.1 0.1\n\n0 0.25 0.25 0.1 0.1", "blank_line"),
])
def test_malformed_labels_fail(tmp_path, text, code):
    t = _single(tmp_path, {"normal": text})
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert code in codes(e)


def test_board_outside_train_split_fails(tmp_path):
    groups = make_groups()
    groups["s3_front_crop_00"] = [(0, (0.5, 0.5, 0.125, 0.125))]
    t = make_tree(tmp_path, groups)
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    d = [x for x in e.value.diagnostics if x["code"] == "board_not_in_train_split"]
    assert d and d[0]["listed_in"] == "dev_boards"


def test_absent_train_board_fails(tmp_path):
    t = make_tree(tmp_path, train_boards=("s1", "s2", "s5"))
    with pytest.raises(fr.FicsRemovalError) as e:
        t.scan()
    assert codes(e) == {"train_board_absent"}


def test_unexpected_entries_fail(tree):
    (tree.train_labels / "notes.txt").write_text("x")
    (tree.train_images / "s1_front_crop_00_rot45.png").write_bytes(b"x")
    with pytest.raises(fr.FicsRemovalError) as e:
        tree.scan()
    assert codes(e) == {"unexpected_entry"}
    assert len(e.value.diagnostics) == 2


def test_split_manifest_copies(tree, tmp_path):
    data = json.loads(tree.split.read_text())
    swapped = dict(data, per_class={"ic": {"train": 2}})
    copy = tmp_path / "copy_manifest.json"
    copy.write_text(json.dumps(swapped))
    src = tree.scan(split_manifests=[tree.split, copy])
    assert src.split["per_class_entries_differing_between_manifests"] == ["ic"]
    assert len(src.split["manifests"]) == 2
    bad = tmp_path / "bad_manifest.json"
    bad.write_text(json.dumps(dict(data, train_boards=["s1"])))
    with pytest.raises(fr.FicsRemovalError) as e:
        tree.scan(split_manifests=[tree.split, bad])
    assert "split_manifest_disagreement" in codes(e)


# --------------------------------------------------------------------------
# Rate, seed and selection


@pytest.mark.parametrize("value", ["-0.01", "nan", "inf", "0.2500001", "0.3", "abc", "", True, "1/4"])
def test_rate_validation(value):
    with pytest.raises(fr.FicsRemovalError):
        fr.parse_rate(value)


def test_rate_parsing_is_exact():
    assert fr.parse_rate("0.25") == Fraction(1, 4)
    assert fr.parse_rate(0.1) == Fraction(1, 10)
    assert fr.parse_rate("0") == 0
    # float arithmetic gives floor(0.036 * 750) == 26; the exact quota is 27.
    assert floor(0.036 * 750) == 26
    assert floor(fr.parse_rate("0.036") * 750) == 27


@pytest.mark.parametrize("value", [None, "-1", "1.5", True, -3, "seed"])
def test_seed_must_be_explicit_integer(value):
    with pytest.raises(fr.FicsRemovalError):
        fr.parse_seed(value)


def test_selection_is_stratified_floored_and_nested(tree):
    src = tree.scan()
    n_k = {}
    for i in src.identities:
        n_k[i.cls] = n_k.get(i.cls, 0) + 1
    sel10 = fr.select_identities(src.identities, Fraction(1, 10), 3)
    sel25 = fr.select_identities(src.identities, Fraction(1, 4), 3)
    for cls, n in n_k.items():
        assert len(sel25[cls]) == floor(n / 4)
        assert len(sel10[cls]) == floor(n / 10)
        assert set(sel10[cls]) <= set(sel25[cls])
        assert all(i in {x.id for x in src.identities if x.cls == cls} for i in sel25[cls])
    plan = fr.plan_condition(src, "0.25", 3)
    assert plan.totals["rate_identities"] <= 0.25 and plan.totals["rate_rows"] <= 0.25
    assert plan.per_class["3"]["selected"] == 1
    shuffled = list(src.identities)
    random.Random(0).shuffle(shuffled)
    assert fr.select_identities(shuffled, Fraction(1, 4), 3) == sel25
    assert any(fr.select_identities(src.identities, Fraction(1, 4), s) != sel25 for s in range(4, 10))


def test_zero_rate_selects_nothing(tree):
    plan = fr.plan_condition(tree.scan(), "0", 3)
    assert plan.totals["selected"] == 0 and plan.totals["rows_removed"] == 0


# --------------------------------------------------------------------------
# Build


def test_zero_rate_build_is_byte_identical(tree, tmp_path):
    src = tree.scan()
    out = tmp_path / "out" / "r000"
    m = fr.build_condition(src, rate="0", seed=3, out_root=out)
    assert m["removal"]["selected_ids"] == []
    for stem, lf in src.labels.items():
        assert (out / "labels" / f"{stem}.txt").read_bytes() == lf.raw
    assert fr.verify_root(out, fresh=True, deep=True)["status"] == "ok"


def test_removal_build_outputs(tree, tmp_path):
    src = tree.scan()
    out = tmp_path / "out" / "r025"
    m = fr.build_condition(src, rate="0.25", seed=3, out_root=out)
    assert sorted(os.listdir(out)) == sorted(fr.OUTPUT_ENTRIES + (fr.DEV_MIRROR,))
    assert sorted(os.listdir(out / "images")) == sorted(os.listdir(tree.train_images))
    for name in os.listdir(out / "images"):
        link = out / "images" / name
        assert link.is_symlink() and Path(os.readlink(link)) == (tree.src_images / name).resolve()
    emptied = 0
    for stem, lf in src.labels.items():
        out_file = out / "labels" / f"{stem}.txt"
        assert out_file.is_file() and not out_file.is_symlink()
        out_lines, _ = fr.split_lines(out_file.read_bytes())
        it = iter(lf.lines)
        assert all(any(ln == s for s in it) for ln in out_lines)  # ordered subsequence
        if lf.rows and not out_lines:
            emptied += 1
            assert out_file.read_bytes() == b""
    assert emptied >= 6 and emptied % 6 == 0
    assert m["output"]["label_files_emptied_by_removal"] == emptied
    assert m["output"]["groups_emptied_by_removal"] == emptied // 6
    removed = [i for i in src.identities if i.id in set(m["removal"]["selected_ids"])]
    for v in VARIANTS:
        for ident in removed:
            stem = src.groups[ident.base][v]
            rec = [json.loads(x) for x in (out / fr.FILES_TABLE).read_text().splitlines()
                   if json.loads(x)["stem"] == stem][0]
            assert set(ident.lines[v]) <= set(rec["label"]["removed_lines"])
    yaml = (out / fr.DATA_YAML).read_text()
    assert "train: images" in yaml and "val: dev/images" in yaml
    assert str(tree.dev_images) not in yaml


def test_manifest_is_deterministic(tree, tmp_path):
    a, b = tmp_path / "out" / "a", tmp_path / "elsewhere" / "b"
    fr.build_condition(tree.scan(), rate="0.25", seed=11, out_root=a)
    fr.build_condition(tree.scan(), rate="0.25", seed=11, out_root=b)
    for name in (fr.MANIFEST_NAME, fr.FILES_TABLE, fr.IDENTITIES_TABLE):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    assert (a / fr.DATA_YAML).read_text().replace(str(a), "R") == (b / fr.DATA_YAML).read_text().replace(str(b), "R")
    m = json.loads((a / fr.MANIFEST_NAME).read_text())
    assert "time" not in json.dumps(m["builder"]).lower()


def test_pair_shares_images_and_identities(tree, tmp_path):
    src = tree.scan()
    r0, r25 = tmp_path / "out" / "r000", tmp_path / "out" / "r025"
    fr.build_condition(src, rate="0", seed=11, out_root=r0)
    fr.build_condition(src, rate="0.25", seed=11, out_root=r25)
    res = fr.verify_pair(r0, r25)
    assert res["nested_selection"] is True
    assert res["cache_files"][0] != res["cache_files"][1]
    with pytest.raises(fr.FicsRemovalError):
        fr.verify_pair(r0, r0)


def test_sources_preserved_and_read_only(tree, tmp_path):
    files = [p for p in tree.data.rglob("*") if not p.is_symlink() and p.is_file()]
    dirs = [p for p in tree.data.rglob("*") if p.is_dir() and not p.is_symlink()] + [tree.data]
    for p in files:
        p.chmod(0o444)
    for d in dirs:
        d.chmod(0o555)
    try:
        before = snapshot(tree.data)
        fr.build_condition(tree.scan(), rate="0.25", seed=5, out_root=tmp_path / "out" / "r025")
        assert snapshot(tree.data) == before
    finally:
        for d in dirs:
            d.chmod(0o755)
        for p in files:
            p.chmod(0o644)


def test_existing_output_is_refused_and_kept(tree, tmp_path):
    src = tree.scan()
    out = tmp_path / "out" / "r025"
    out.mkdir(parents=True)
    (out / "keep.txt").write_text("mine")
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.build_condition(src, rate="0.25", seed=5, out_root=out)
    assert codes(e) == {"output_exists"}
    assert (out / "keep.txt").read_text() == "mine"
    other = tmp_path / "out" / "r010"
    (tmp_path / "out" / "r010.partial").mkdir()
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.build_condition(src, rate="0.1", seed=5, out_root=other)
    assert codes(e) == {"output_exists"} and not other.exists()


@pytest.mark.parametrize("where", ["train_labels", "src_labels", "data", "dev_images"])
def test_output_must_be_isolated(tree, where):
    target = getattr(tree, where) / "new_root"
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.build_condition(tree.scan(), rate="0.25", seed=5, out_root=target)
    assert codes(e) == {"output_not_isolated"}
    assert not target.exists()


def test_failed_validation_writes_nothing(tmp_path):
    t = _single(tmp_path, _variant_texts(DUP_ROWS))
    out = tmp_path / "out" / "r025"
    with pytest.raises(fr.FicsRemovalError):
        fr.build_condition(t.scan(), rate="0.25", seed=5, out_root=out)
    assert not (tmp_path / "out").exists()


# --------------------------------------------------------------------------
# Verification and binding


@pytest.fixture
def built(tree, tmp_path):
    out = tmp_path / "out" / "r025"
    fr.build_condition(tree.scan(), rate="0.25", seed=5, out_root=out)
    return tree, out


def test_verify_detects_edited_label(built):
    _, out = built
    f = sorted((out / "labels").iterdir())[0]
    f.write_text(f.read_text() + "\n0 0.5 0.5 0.1 0.1")
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.verify_root(out)
    assert "label_hash_mismatch" in codes(e)


def test_verify_detects_retargeted_image(built):
    tree, out = built
    link = sorted((out / "images").iterdir())[0]
    link.unlink()
    os.symlink(sorted(tree.src_images.iterdir())[-1], link)
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.verify_root(out)
    assert "image_target_changed" in codes(e)


@pytest.mark.parametrize("cache", ["labels.cache", "dev/labels.cache"])
def test_cache_file_policy(built, cache):
    _, out = built
    (out / cache).write_bytes(b"x")
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.verify_root(out, fresh=True)
    assert codes(e) == {"cache_present"}
    res = fr.verify_root(out)
    assert [w["code"] for w in res["warnings"]] == ["cache_present"]


def test_dev_mirror_is_private_and_clean(built, tmp_path):
    tree, out = built
    dev = out / fr.DEV_MIRROR
    assert not dev.is_symlink() and not (dev / "images").is_symlink() and not (dev / "labels").is_symlink()
    assert sorted(os.listdir(dev / "images")) == sorted(os.listdir(tree.dev_images))
    for f in tree.dev_labels.iterdir():
        mirrored = dev / "labels" / f.name
        assert mirrored.is_file() and not mirrored.is_symlink()
        assert mirrored.read_bytes() == f.read_bytes()
    m = json.loads((out / fr.MANIFEST_NAME).read_text())
    assert m["output"]["dev_mirror"]["label_set_sha256"] == m["reference_splits"]["dev"]["label_set_sha256"]
    utils = pytest.importorskip("ultralytics.data.utils")
    for base in (out, out.resolve()):
        imgs = sorted(str(base / "dev" / "images" / n) for n in os.listdir(dev / "images"))
        labels = utils.img2label_paths(imgs)
        assert all(Path(lbl).parent == base / "dev" / "labels" and Path(lbl).is_file() for lbl in labels)
        assert Path(labels[0]).parent.with_suffix(".cache") == base / "dev" / "labels.cache"
    other = tmp_path / "out" / "r000"
    fr.build_condition(tree.scan(), rate="0", seed=5, out_root=other)
    assert (other / "dev" / "labels").resolve() != (dev / "labels").resolve()
    assert fr.verify_pair(other, out)["val_cache_files"][0] != fr.verify_pair(other, out)["val_cache_files"][1]


def test_verify_detects_edited_dev_mirror(built):
    _, out = built
    f = sorted((out / "dev" / "labels").iterdir())[0]
    f.write_text("")
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.verify_root(out)
    assert "dev_mirror_labels_changed" in codes(e)


def test_verify_detects_extra_output_and_source_change(built):
    tree, out = built
    (out / "labels" / "extra.txt").write_text("")
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.verify_root(out)
    assert "unexpected_output_files" in codes(e)
    (out / "labels" / "extra.txt").unlink()
    victim = sorted(tree.src_labels.iterdir())[0]
    victim.write_text(victim.read_text() + "\n0 0.5 0.5 0.1 0.1")
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.verify_root(out)
    assert "source_label_changed" in codes(e)


def test_deep_verify_detects_new_source_group(built):
    tree, out = built
    assert fr.verify_root(out, deep=True)["status"] == "ok"
    write_group(tree.src_images, tree.src_labels, "s1_front_crop_77", [(0, (0.5, 0.5, 0.1, 0.1))])
    for v in VARIANTS:
        os.symlink(tree.src_images / f"s1_front_crop_77_{v}.png", tree.train_images / f"s1_front_crop_77_{v}.png")
        os.symlink(tree.src_labels / f"s1_front_crop_77_{v}.txt", tree.train_labels / f"s1_front_crop_77_{v}.txt")
    assert fr.verify_root(out)["status"] == "ok"  # the recorded files are unchanged
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.verify_root(out, deep=True)
    assert "deep_manifest_mismatch" in codes(e)


def test_directory_symlink_layout_is_rejected(built, tmp_path):
    tree, out = built
    trap = tmp_path / "trap"
    trap.mkdir()
    for name in os.listdir(out):
        if name != "images":
            os.symlink(out / name, trap / name)
    os.symlink(tree.train_images, trap / "images")
    with pytest.raises(fr.FicsRemovalError) as e:
        fr.verify_root(trap)
    assert "layout_not_real_directory" in codes(e)


def test_ultralytics_binds_each_image_to_condition_labels(built):
    utils = pytest.importorskip("ultralytics.data.utils")
    _, out = built
    rows = {json.loads(x)["image"]["name"]: json.loads(x) for x in (out / fr.FILES_TABLE).read_text().splitlines()}
    for base in (out, out.resolve()):
        imgs = sorted(str(base / "images" / n) for n in os.listdir(out / "images"))
        for img, lbl in zip(imgs, utils.img2label_paths(imgs)):
            r = rows[os.path.basename(img)]
            assert Path(lbl) == base / "labels" / f"{r['stem']}.txt"
            assert fr.sha256_file(lbl) == r["label"]["out_sha256"]
    assert Path(utils.img2label_paths([str(out / "images" / "x.png")])[0]).parent.with_suffix(".cache") \
        == out / "labels.cache"


# --------------------------------------------------------------------------
# Command line


def test_cli_plan_build_verify(tree, tmp_path, capsys):
    report = tmp_path / "reports" / "plan.json"
    before = snapshot(tree.data)
    assert fr.main(["plan", *tree.cli_source_args(), "--rate", "0.25", "--seed", "9", "--report", str(report)]) == 0
    assert snapshot(tree.data) == before
    assert sorted(p.name for p in (tmp_path / "reports").iterdir()) == ["plan.json"]
    rep = json.loads(report.read_text())
    assert rep["status"] == "ok" and rep["dry_run"] is True
    assert fr.main(["plan", *tree.cli_source_args(), "--rate", "0.25", "--seed", "9",
                    "--report", str(report)]) == 2  # no overwrite
    out0, out25 = tmp_path / "out" / "r000", tmp_path / "out" / "r025"
    assert fr.main(["build", *tree.cli_source_args(), "--rate", "0", "--seed", "9", "--out", str(out0)]) == 0
    assert fr.main(["build", *tree.cli_source_args(), "--rate", "0.25", "--seed", "9", "--out", str(out25)]) == 0
    assert json.loads((out25 / fr.MANIFEST_NAME).read_text())["removal"]["selected_ids"] == \
        rep["manifest"]["removal"]["selected_ids"]
    capsys.readouterr()
    assert fr.main(["verify", str(out0), str(out25)]) == 0
    res = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in res] == ["ok", "ok", "ok"]


def test_cli_plan_reports_duplicates(tmp_path, capsys):
    t = _single(tmp_path, _variant_texts(DUP_ROWS))
    report = tmp_path / "reports" / "fail.json"
    args = ["plan", *t.cli_source_args(), "--rate", "0.25", "--seed", "9", "--report", str(report)]
    assert fr.main(args) == 2
    rep = json.loads(report.read_text())
    assert rep["status"] == "failed" and rep["codes"] == {"duplicate_rows": 1}
    report2 = tmp_path / "reports" / "merge.json"
    assert fr.main(args[:-1] + [str(report2), "--duplicate-rows", "merge"]) == 0


def test_cli_rejects_report_inside_inputs(tree):
    report = tree.train_labels / "plan.json"
    assert fr.main(["plan", *tree.cli_source_args(), "--rate", "0.25", "--seed", "9", "--report", str(report)]) == 2
    assert not report.exists()


def test_module_is_project_local():
    here = Path(__file__).resolve().parents[1] / "src" / "gen_cpf_pcb" / "fics_removal.py"
    assert Path(fr.__file__).resolve() == here
