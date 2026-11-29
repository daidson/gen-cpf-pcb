"""Tile generator: geometry, policies, annotation independence, roots and verification."""

from __future__ import annotations

import ast
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from dslr_fixtures import (
    H,
    SMALL_LAYOUT,
    W,
    file_tree,
    jpeg_bytes,
    make_dataset,
    mask_png,
    mpo_bytes,
    write_zip,
)
from gen_cpf_pcb import dslr_tiles
from gen_cpf_pcb.dslr_source import (
    ArchiveReader,
    DslrSourceError,
    MemberRef,
    canonical_json,
    scan_archives,
)
from gen_cpf_pcb.dslr_split import assign

SRC = Path(dslr_tiles.__file__).resolve().parent
HALF = dslr_tiles.TILE_AREA // 2


def kinds(exc_info):
    return {d["kind"] for d in exc_info.value.diagnostics}


def write_split(src: Path, path: Path, seed=42, n_train=4, n_test=2) -> Path:
    boards = scan_archives(src).boards()
    path.write_text(canonical_json(assign(boards, seed=seed, n_train=n_train, n_test=n_test)))
    return path


@pytest.fixture
def dataset(tmp_path):
    src = make_dataset(tmp_path / "src", SMALL_LAYOUT)
    return src, write_split(src, tmp_path / "split.json")


@pytest.fixture
def opened(monkeypatch):
    names = []
    original = zipfile.ZipFile.open

    def recording(self, name, mode="r", *args, **kwargs):
        if mode == "r":  # fixture writes go through open(..., "w") and are not reads
            names.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
        return original(self, name, mode, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", recording)
    return names


def one_board(tmp_path, mask=None, image=None, n_rec=1, name="src"):
    src = make_dataset(tmp_path / name, {"a.zip": {"pcb1": n_rec}}, mask=mask, image=image)
    return src, write_split(src, tmp_path / f"{name}_split.json", n_train=1, n_test=0)


def snapshot(root: Path) -> dict:
    return {str(p): (p.is_dir(), p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


def png_chunks(data: bytes) -> list[str]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, offset = [], 8
    while offset < len(data):
        length, = struct.unpack(">I", data[offset:offset + 4])
        chunks.append(data[offset + 4:offset + 8].decode("ascii"))
        offset += 12 + length
    return chunks


# ---------------------------------------------------------------- geometry


@pytest.mark.parametrize("size,count", [((1100, 700), 2), ((1024, 512), 2), ((511, 2000), 0),
                                        ((4928, 3280), 54), ((512, 512), 1)])
def test_grid_is_anchored_at_origin_without_overlap(size, count):
    positions = dslr_tiles.grid_positions(*size)
    assert len(positions) == count
    assert all(x % 512 == 0 and y % 512 == 0 for x, y in positions)
    assert all(x + 512 <= size[0] and y + 512 <= size[1] for x, y in positions)
    if size == (4928, 3280):
        assert positions[0] == (0, 0) and positions[-1] == (4096, 2560)
        assert (4928 % 512, 3280 % 512) == (320, 208)


def test_accept_threshold_is_inclusive_at_half():
    assert dslr_tiles.accepted(HALF) and not dslr_tiles.accepted(HALF - 1)
    assert dslr_tiles.accepted(dslr_tiles.TILE_AREA) and not dslr_tiles.accepted(0)


@pytest.mark.parametrize("extra,kept", [(None, False), (128, True), (127, False), (255, True)])
def test_board_level_is_128_and_coverage_is_exact(extra, kept):
    # 256 x 512 board in the first tile, minus one pixel, plus one pixel of value `extra`
    points = [(0, 0, 0)] + ([(300, 10, extra)] if extra is not None else [])
    luminance, info = dslr_tiles.decode_mask(mask_png(rects=((0, 0, 256, 512),),
                                                      points=points))
    count, = dslr_tiles.tile_counts(luminance, [(0, 0)])[0]
    assert count == HALF - 1 + (extra is not None and extra >= 128)
    assert dslr_tiles.accepted(count) is kept


# ---------------------------------------------------------------- mask and image policy


def test_mask_policy_accepts_l_and_opaque_la():
    _, info = dslr_tiles.decode_mask(mask_png(mode="LA"))
    assert info["mask_mode"] == "LA" and info["mask_alpha"] == "opaque"
    _, info = dslr_tiles.decode_mask(mask_png())
    assert info["mask_mode"] == "L" and info["mask_alpha"] == "absent"
    assert info["board_pixels"] == 800 * H


@pytest.mark.parametrize("data,kind", [
    (mask_png(mode="LA", alpha=254), "mask_alpha_not_opaque"),
    (mask_png(mode="RGB"), "mask_mode"),
    (mask_png(mode="1"), "mask_mode"),
    (jpeg_bytes(5, mode="L"), "mask_not_png"),
])
def test_mask_policy_rejections(data, kind):
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.decode_mask(data)
    assert kind in kinds(info)


def test_mask_intermediate_limit_is_one_percent():
    size = (100, 100)
    ok = mask_png(rects=(), size=size, points=[(i % 100, i // 100, 77) for i in range(100)])
    _, info = dslr_tiles.decode_mask(ok)
    assert info["mask_intermediate_pixels"] == 100
    bad = mask_png(rects=(), size=size, points=[(i % 100, i // 100, 77) for i in range(101)])
    with pytest.raises(DslrSourceError) as exc:
        dslr_tiles.decode_mask(bad)
    assert kinds(exc) == {"mask_not_binary"}


@pytest.mark.parametrize("image,kind", [
    (lambda b, r: jpeg_bytes(7, mode="L"), "image_mode"),
    (lambda b, r: jpeg_bytes(7, orientation=6), "exif_orientation"),
    (lambda b, r: mask_png(mode="RGB"), "image_format"),
    (lambda b, r: jpeg_bytes(7)[:20000], "decode_error"),
    (lambda b, r: b"not an image", "decode_error"),
])
def test_image_policy_fails_before_anything_is_written(tmp_path, image, kind):
    src, split = one_board(tmp_path, image=image)
    before = snapshot(tmp_path)
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    assert kind in kinds(info)
    assert snapshot(tmp_path) == before


def test_exif_orientation_1_is_accepted(tmp_path):
    src, split = one_board(tmp_path, image=lambda b, r: jpeg_bytes(7, orientation=1),
                           mask=lambda b, r: mask_png(rects=((0, 0, W, H),)))
    report = dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    assert report["tiles"] == 2


def test_mask_size_mismatch(tmp_path):
    src, split = one_board(tmp_path, mask=lambda b, r: mask_png(size=(W, H - 1)))
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    assert kinds(info) == {"mask_size_mismatch"}


def test_all_capture_problems_are_reported_together(tmp_path):
    masks = {"rec1": mask_png(mode="RGB"), "rec2": mask_png(), "rec3": mask_png(mode="LA",
                                                                              alpha=0)}
    src, split = one_board(tmp_path, n_rec=3, mask=lambda b, r: masks[r])
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    assert {(d["capture"], d["kind"]) for d in info.value.diagnostics} == {
        ("pcb1_rec1", "mask_mode"), ("pcb1_rec3", "mask_alpha_not_opaque")}
    assert not (tmp_path / "train").exists() and not (tmp_path / "train.partial").exists()


def test_mpo_uses_primary_frame(tmp_path):
    src, split = one_board(tmp_path, image=lambda b, r: mpo_bytes(9))
    dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    record = json.loads((tmp_path / "train/captures.jsonl").read_text().splitlines()[0])
    assert record["image_format"] == "MPO" and record["image_frames"] == 2
    primary = Image.open(io.BytesIO(mpo_bytes(9)))
    primary.load()
    with Image.open(tmp_path / "train/images/pcb1_rec1_x00000_y00000.png") as tile:
        assert tile.tobytes() == primary.crop((0, 0, 512, 512)).tobytes()


# ---------------------------------------------------------------- annotation independence


def test_train_and_test_roots_do_not_depend_on_annotation_members(tmp_path, opened):
    results = {}
    for mode in ("present", "absent", "unreadable"):
        work = tmp_path / "work"
        if work.exists():
            shutil.rmtree(work)
        src = make_dataset(work / "src", SMALL_LAYOUT, annot=mode)
        split = write_split(src, work / "split.json")
        dslr_tiles.build_partition(src, split, "train", work / "train")
        dslr_tiles.build_partition(src, split, "test", work / "test")
        dslr_tiles.verify_pair(work / "train", work / "test", split)
        dslr_tiles.verify_root(work / "train", archive_dir=src, split_path=split)
        results[mode] = (split.read_bytes(), file_tree(work / "train"), file_tree(work / "test"))
    assert results["present"] == results["absent"] == results["unreadable"]
    assert opened and not [n for n in opened if "annot" in n]
    # the sentinel is armed: reading a poisoned member raises
    with zipfile.ZipFile(tmp_path / "work/src/cvl_pcb_dslr_1.zip") as bundle:
        with pytest.raises(NotImplementedError):
            bundle.read("pcb1/rec1-annot.txt")


def test_train_outputs_hold_no_annotation_reference(dataset, tmp_path):
    src, split = dataset
    dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    for name, data in file_tree(tmp_path / "train").items():
        if name.endswith(".png"):
            continue
        text = data.decode("ascii")
        assert "-annot" not in text and "IC pcb" not in text
    assert not (tmp_path / "train/labels").exists()
    manifest = json.loads((tmp_path / "train/manifest.json").read_text())
    assert manifest["labels"].startswith("none")


def test_reader_refuses_annotation_members(dataset):
    src, _ = dataset
    archive = src / "cvl_pcb_dslr_1.zip"
    with ArchiveReader() as reader:
        for ref, kind in ((MemberRef(archive, "pcb1/rec1-annot.txt", 1), "annotation"),
                          (MemberRef(archive, "pcb1/rec1-annot.txt", 1), "image"),
                          (MemberRef(archive, "pcb1/rec1-annot.txt", 1), "mask"),
                          (MemberRef(archive, "pcb1/rec1.jpg", 1), "mask")):
            with pytest.raises(DslrSourceError) as info:
                reader.read(ref, kind)
            assert kinds(info) == {"refused_member_kind"}


def test_tile_modules_do_not_import_the_evaluation_parser():
    for name in ("dslr_source.py", "dslr_split.py", "dslr_tiles.py"):
        tree = ast.parse((SRC / name).read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
                imported |= {alias.name for alias in node.names}
        assert not any("eval" in item or "fics" in item for item in imported), (name, imported)
    code = ("import sys, gen_cpf_pcb.dslr_tiles; "
            "print(sorted(m for m in sys.modules if m.startswith('gen_cpf_pcb')))")
    env = dict(os.environ, PYTHONPATH=str(SRC.parent))
    loaded = subprocess.run([sys.executable, "-s", "-B", "-c", code], env=env, check=True,
                            capture_output=True, text=True).stdout
    assert "dslr_eval_geometry" not in loaded and "dslr_tiles" in loaded


# ---------------------------------------------------------------- outputs


def test_build_train_root_contents(dataset, tmp_path):
    src, split = dataset
    report = dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    root = tmp_path / "train"
    assert sorted(os.listdir(root)) == sorted(dslr_tiles.OUTPUT_ENTRIES)
    manifest = json.loads((root / "manifest.json").read_text())
    captures = [json.loads(x) for x in (root / "captures.jsonl").read_text().splitlines()]
    tiles = [json.loads(x) for x in (root / "tiles.jsonl").read_text().splitlines()]
    split_data = json.loads(split.read_text())
    train_boards = [r["board"] for r in split_data["boards"] if r["partition"] == "train"]
    assert manifest["partition"] == "train"
    assert manifest["split"]["boards"] == train_boards
    assert manifest["split"]["seed"] == 42
    assert manifest["rules"] == dslr_tiles.RULES
    assert {c["board"] for c in captures} == set(train_boards)
    assert report["tiles"] == len(tiles) == manifest["counts"]["tiles"]
    for record in captures:
        assert (record["grid_cols"], record["grid_rows"]) == (2, 1)
        assert (record["residual_right_px"], record["residual_bottom_px"]) == (76, 188)
        # bottom-strip board (300 x 188) and right-strip board (70 x 100) are dropped
        assert record["board_pixels_in_residual_strips"] == 300 * 188 + 70 * 100
        assert record["board_pixels"] == (record["board_pixels_in_kept_tiles"]
                                          + record["board_pixels_in_rejected_tiles"]
                                          + record["board_pixels_in_residual_strips"])
        assert len(record["image_sha256"]) == len(record["mask_sha256"]) == 64
        assert record["archive"].endswith(".zip") and record["image_member"].endswith(".jpg")
    second = {(t["board"], t["recording"]): t["board_pixels"] for t in tiles if t["x"] == 512}
    assert set(second.values()) <= {300 * 512, 256 * 512}
    assert HALF in second.values()  # exactly half coverage is kept
    for tile in tiles:
        assert tile["coverage"] == tile["board_pixels"] / 262144 >= 0.5
        assert (tile["width"], tile["height"], tile["y"]) == (512, 512, 0)
        assert tile["tile"] == f"{tile['board']}_{tile['recording']}_x{tile['x']:05d}_y00000"


def test_tiles_equal_crops_of_the_decoded_source(dataset, tmp_path):
    src, split = dataset
    dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    tiles = [json.loads(x) for x in (tmp_path / "train/tiles.jsonl").read_text().splitlines()]
    sources = {}
    for archive in src.glob("*.zip"):
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if name.endswith(".jpg"):
                    sources[name] = bundle.read(name)
    for tile in tiles:
        image = Image.open(io.BytesIO(sources[tile["image_member"]]))
        image.load()
        data = (tmp_path / "train" / tile["file"]).read_bytes()
        assert png_chunks(data) == ["IHDR", "IDAT", "IEND"] or \
            set(png_chunks(data)) == {"IHDR", "IDAT", "IEND"}
        with Image.open(io.BytesIO(data)) as png:
            assert png.mode == "RGB" and png.size == (512, 512)
            pixels = png.tobytes()
        x, y = tile["x"], tile["y"]
        assert pixels == image.crop((x, y, x + 512, y + 512)).tobytes()
        assert pixels != image.crop((x + 1, y, x + 513, y + 512)).tobytes()


def test_build_is_deterministic(dataset, tmp_path):
    src, split = dataset
    dslr_tiles.build_partition(src, split, "train", tmp_path / "a")
    dslr_tiles.build_partition(src, split, "train", tmp_path / "b")
    assert file_tree(tmp_path / "a") == file_tree(tmp_path / "b")


def test_sources_and_split_are_not_modified(dataset, tmp_path):
    src, split = dataset
    before = snapshot(src), split.read_bytes(), {p: os.stat(p).st_mtime_ns for p in
                                                 src.iterdir()}
    dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    dslr_tiles.build_partition(src, split, "test", tmp_path / "test")
    after = snapshot(src), split.read_bytes(), {p: os.stat(p).st_mtime_ns for p in
                                                src.iterdir()}
    assert before == after


def test_captures_without_tiles_are_recorded_not_excluded(tmp_path):
    masks = {"rec1": mask_png(rects=()), "rec2": mask_png(rects=((0, 0, 100, 100),))}
    src, split = one_board(tmp_path, n_rec=2, mask=lambda b, r: masks[r])
    dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    manifest = json.loads((tmp_path / "train/manifest.json").read_text())
    assert manifest["counts"]["captures_without_tiles"] == ["pcb1_rec1", "pcb1_rec2"]
    assert manifest["counts"]["boards_without_tiles"] == ["pcb1"]
    assert manifest["counts"]["tiles"] == 0 and manifest["split"]["boards"] == ["pcb1"]
    assert os.listdir(tmp_path / "train/images") == []


# ---------------------------------------------------------------- isolation


def test_output_isolation(dataset, tmp_path):
    src, split = dataset
    dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    (tmp_path / "occupied").mkdir()
    (tmp_path / "staged.partial").mkdir()
    (tmp_path / "link").symlink_to(src)
    cases = [
        (tmp_path / "occupied", {}, "output_exists"),
        (tmp_path, {}, "output_exists"),
        (tmp_path / "staged", {}, "staging_output_exists"),
        (src / "test", {}, "output_overlaps_protected"),
        (tmp_path / "link" / "test", {}, "output_overlaps_protected"),
        (tmp_path / "train" / "test", {"protect": [tmp_path / "train"]},
         "output_overlaps_protected"),
        (tmp_path / "missing" / "test", {}, "output_parent_missing"),
    ]
    for out, kwargs, kind in cases:
        before = snapshot(tmp_path)
        with pytest.raises(DslrSourceError) as info:
            dslr_tiles.build_partition(src, split, "test", out, **kwargs)
        assert kind in kinds(info), (out, kinds(info))
        assert snapshot(tmp_path) == before


def test_split_must_match_archives(dataset, tmp_path):
    src, split = dataset
    write_zip(src / "late.zip", [("pcb40/rec1.jpg", jpeg_bytes(40)),
                                 ("pcb40/rec1-mask.png", mask_png())])
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    assert kinds(info) == {"inventory_differs_from_split"}


def test_edited_split_is_refused(dataset, tmp_path):
    src, split = dataset
    data = json.loads(split.read_text())
    data["boards"][0]["partition"] = "test" if data["boards"][0]["partition"] == "train" \
        else "train"
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(data))
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.build_partition(src, edited, "train", tmp_path / "train")
    assert kinds(info) == {"split_not_reproducible"}


# ---------------------------------------------------------------- verification


@pytest.fixture
def built(dataset, tmp_path):
    src, split = dataset
    dslr_tiles.build_partition(src, split, "train", tmp_path / "train")
    dslr_tiles.build_partition(src, split, "test", tmp_path / "test")
    return src, split, tmp_path / "train", tmp_path / "test"


def _tampered(root: Path, tmp_path: Path, action) -> Path:
    copy = tmp_path / f"copy_{len(list(tmp_path.glob('copy_*')))}"
    shutil.copytree(root, copy)
    action(copy)
    return copy


def _first_tile(root: Path) -> Path:
    return sorted((root / "images").iterdir())[0]


@pytest.mark.parametrize("action,kind", [
    (lambda r: _first_tile(r).write_bytes(_first_tile(r).read_bytes()[:-1] + b"\0"),
     "file_hash"),
    (lambda r: (r / "images/extra.png").write_bytes(b"x"), "unlisted_file"),
    (lambda r: _first_tile(r).unlink(), "missing_file"),
    (lambda r: (r / "labels").mkdir(), "root_entries"),
    (lambda r: (r / "images.cache").write_bytes(b""), "root_entries"),
    (lambda r: (r / "tiles.jsonl").write_text((r / "tiles.jsonl").read_text() + "\n"),
     "table_hash"),
])
def test_verify_detects_tampering(built, tmp_path, action, kind):
    _, _, train, _ = built
    assert dslr_tiles.verify_root(train)["status"] == "ok"
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.verify_root(_tampered(train, tmp_path, action))
    assert kind in kinds(info)


def test_verify_detects_reencoded_pixels(built, tmp_path):
    _, _, train, _ = built

    def recolor(root):
        path = _first_tile(root)
        with Image.open(path) as image:
            changed = image.point(lambda v: v ^ 1)
        path.unlink()
        changed.save(path, format="PNG")
        rows = (root / "tiles.jsonl").read_text().splitlines()
        # keep the file hash consistent so only the pixel check can catch it
        import hashlib
        fixed = []
        for line in rows:
            row = json.loads(line)
            if row["file"] == f"images/{path.name}":
                row["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            fixed.append(row)
        text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                       for r in fixed)
        (root / "tiles.jsonl").write_text(text)
        manifest = json.loads((root / "manifest.json").read_text())
        manifest["tables"]["tiles.jsonl"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        manifest["image_set_sha256"] = hashlib.sha256("".join(
            f"{r['file']}\t{r['file_sha256']}\n" for r in sorted(
                fixed, key=lambda r: (r["file"], r["file_sha256"]))).encode()).hexdigest()
        (root / "manifest.json").write_text(json.dumps(manifest))

    copy = _tampered(train, tmp_path, recolor)
    assert dslr_tiles.verify_root(copy, deep=False)["status"] == "ok"
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.verify_root(copy)
    assert kinds(info) == {"pixel_hash"}


def test_verify_recheck_against_sources(built, tmp_path):
    src, split, train, _ = built
    report = dslr_tiles.verify_root(train, archive_dir=src, split_path=split)
    assert report["sources_rechecked"]
    manifest = json.loads((train / "manifest.json").read_text())
    board = manifest["split"]["boards"][0]
    archive = next(a for a in src.glob("*.zip")
                   if f"{board}/rec1.jpg" in zipfile.ZipFile(a).namelist())
    with zipfile.ZipFile(archive) as bundle:
        members = [(i.filename, None if i.is_dir() else bundle.read(i.filename))
                   for i in bundle.infolist()]
    archive.unlink()
    write_zip(archive, [(n, jpeg_bytes(999) if n == f"{board}/rec1.jpg" else d)
                        for n, d in members])
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.verify_root(train, archive_dir=src, split_path=split)
    assert "capture_record_differs" in kinds(info)


def test_verify_with_other_split(built, tmp_path):
    src, _, train, _ = built
    other = write_split(src, tmp_path / "other.json", seed=7)
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.verify_root(train, split_path=other)
    assert "split_differs" in kinds(info)


def test_verify_pair(built, tmp_path):
    src, split, train, test = built
    report = dslr_tiles.verify_pair(train, test, split)
    assert report["status"] == "ok"
    assert report["train"]["boards"] == 4 and report["test"]["boards"] == 2
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.verify_pair(train, train, split)
    assert kinds(info) == {"roots_overlap"}
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.verify_pair(test, train, split)
    assert "partition_role" in kinds(info)
    other_split = write_split(src, tmp_path / "other.json", seed=7)
    dslr_tiles.build_partition(src, other_split, "test", tmp_path / "test_other")
    with pytest.raises(DslrSourceError) as info:
        dslr_tiles.verify_pair(train, tmp_path / "test_other", split)
    assert "split_differs" in kinds(info)


# ---------------------------------------------------------------- survey and CLI


def test_survey_counts_and_level_sensitivity(tmp_path):
    near = mask_png(rects=((0, 0, 256, 512),), points=[(0, 0, 100)])  # 131071 at >=128
    masks = {"rec1": near, "rec2": mask_png(rects=())}
    src, _ = one_board(tmp_path, n_rec=2, mask=lambda b, r: masks[r])
    report = dslr_tiles.survey(src, decode=True)
    assert report["captures"] == 2 and report["tiles_kept"] == 0
    assert report["decision_changes_vs_level_128"] == {"level_1": 1, "level_255": 0}
    assert report["boards_without_tiles"] == ["pcb1"]
    assert report["captures_without_tiles"] == ["pcb1_rec1", "pcb1_rec2"]
    assert report["images_decoded"] and "image_sha256" in report["capture_records"][0]
    assert "partition" not in json.dumps(report)


def test_cli_end_to_end(dataset, tmp_path, capsys):
    src, split = dataset
    main = dslr_tiles.main
    assert main(["survey", "--archive-dir", str(src), "--report", str(tmp_path / "s.json")]) == 0
    assert main(["plan", "--archive-dir", str(src), "--split", str(split), "--partition",
                 "test", "--report", str(tmp_path / "p.json")]) == 0
    assert json.loads((tmp_path / "p.json").read_text())["partition"] == "test"
    for partition in ("train", "test"):
        assert main(["build", "--archive-dir", str(src), "--split", str(split), "--partition",
                     partition, "--out", str(tmp_path / partition)]) == 0
    assert main(["verify", str(tmp_path / "train"), "--split", str(split), "--archive-dir",
                 str(src)]) == 0
    assert main(["verify-pair", str(tmp_path / "train"), str(tmp_path / "test"), "--split",
                 str(split)]) == 0
    capsys.readouterr()
    assert main(["build", "--archive-dir", str(src), "--split", str(split), "--partition",
                 "train", "--out", str(tmp_path / "train")]) == 2
    assert "output_exists" in capsys.readouterr().err
    assert main(["survey", "--archive-dir", str(src), "--report", str(src / "r.json")]) == 2
    assert not (src / "r.json").exists()
