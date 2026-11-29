"""Synthetic DSLR archives, tile roots and cohort for the evaluation tests.

Images are 1100 x 1100, so each recording has a 2 x 2 grid of whole 512 px
tiles at x, y in {0, 512} and 76 px residual strips on the right and at the
bottom. The default mask covers the whole image, so the four tiles are kept.
No real data is used.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np

from dslr_fixtures import UNSUPPORTED_METHOD, jpeg_bytes, mask_png, write_zip
from gen_cpf_pcb import dslr_collect as dc
from gen_cpf_pcb import dslr_test_collect as _tc
from gen_cpf_pcb.dslr_source import canonical_json, sha256_file
from gen_cpf_pcb.dslr_split import assign
from gen_cpf_pcb.dslr_tiles import build_partition

SIZE = (1100, 1100)
EVAL_LAYOUT = {
    "cvl_pcb_dslr_1.zip": {"pcb1": 2, "pcb2": 2, "pcb3": 2, "pcb4": 2},
    "cvl_pcb_dslr_2.zip": {"pcb5": 2, "pcb6": 2, "pcb7": 2, "pcb8": 2},
}
N_TRAIN, N_TEST = 3, 5
POISON = "poison"  # annotation member whose compression method makes every read fail
NAMES = {0: "ceramic_capacitor", 1: "resistor_smd", 2: "ic", 3: "diode", 4: "inductor",
         5: "electrolytic_capacitor", 6: "led", 7: "tantalum_capacitor"}
TRAIN_DATA = {
    "T0": "data/fics_removal_v1/r000_s271126/data.yaml",
    "T25": "data/fics_removal_v1/r025_s271126/data.yaml",
    "S0-Fixo": "coordination/gen1_data_v1/S0-Fixo.yaml",
    "S0-CPF": "coordination/gen1_data_v1/S0-CPF.yaml",
    "S25-Fixo": "coordination/gen1_data_v1/S25-Fixo.yaml",
    "S25-CPF": "coordination/gen1_data_v1/S25-CPF.yaml",
}
LABELS = tuple(TRAIN_DATA)

# Rich recording, lines 1..12 (cx cy w h angle), see test_dslr_eval_gt for the expected
# fragments of every line.
RICH = (
    (100, 100, 60, 40, 0),     # L1 inside tile (0, 0): regular
    (512, 300, 100, 40, 0),    # L2 halves on both sides of x = 512: v = 0.5 twice, regular
    (500, 500, 80, 80, 0),     # L3 corner of four tiles: four truncated regions
    (800, 520, 60, 100, 0),    # L4 crosses y = 512: truncated 0.42 above, regular 0.58 below
    (20, 700, 80, 40, 0),      # L5 crosses the left image border: v = 1 of the clamped box
    (1040, 200, 60, 40, 0),    # L6 mostly in the right residual strip: truncated 14/60
    (1060, 1060, 40, 40, 0),   # L7 inside the residual corner: no tile
    (100, 100, 60, 40, 0),     # L8 identical to L1: dropped
    (300, 150, 60, 30, 30),    # L9 rotated 30 degrees: regular
    (300, 150, 60, 30, 210),   # L10 same rectangle as L9 (angle + 180): dropped
    (300, 400, 80, 20, 90),    # L11 90 degrees, w and h swap: regular
    (1200, 300, 20, 20, 0),    # L12 outside the image
)
SIMPLE = ((200, 200, 50, 50, 0), (700, 700, 50, 50, 0))
CORNER = ((500, 500, 80, 80, 0),)
ONE = ((200, 200, 50, 50, 0),)
MALFORMED = b"100 100 60 40\nabc 1 2 3 4\n10 10 5 5 0\n"
ROLES = ("rich", "simple", "corner", "empty", "missing", "unreadable", "malformed",
         "duplicate_source", "zero_tiles", "other_archive")


def annotation(rows, marking: str = "IC") -> bytes:
    return "".join(" ".join(str(v) for v in row) + f" {marking}\n" for row in rows).encode()


def layout_boards(layout=EVAL_LAYOUT) -> dict[str, tuple[str, ...]]:
    return {board: tuple(f"rec{r}" for r in range(1, n + 1))
            for boards in layout.values() for board, n in boards.items()}


def eval_split(layout=EVAL_LAYOUT, n_train=N_TRAIN, n_test=N_TEST) -> dict:
    return assign(layout_boards(layout), seed=42, n_train=n_train, n_test=n_test)


def partition_recordings(split: dict, partition: str) -> list[tuple[str, str]]:
    return [(row["board"], rec) for row in split["boards"] if row["partition"] == partition
            for rec in row["recordings"]]


def board_archive(layout=EVAL_LAYOUT) -> dict[str, str]:
    return {board: archive for archive, boards in layout.items() for board in boards}


def poison_members(path: Path, names: set[str]) -> None:
    """Unsupported compression method in both headers of the named members."""
    data = bytearray(path.read_bytes())
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as bundle:
        infos = [i for i in bundle.infolist() if i.filename in names]
        start = bundle.start_dir
    for info in infos:
        struct.pack_into("<H", data, info.header_offset + 8, UNSUPPORTED_METHOD)
    offset = start
    while data[offset:offset + 4] == b"PK\x01\x02":
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", data, offset + 28)
        name = bytes(data[offset + 46:offset + 46 + name_len]).decode("ascii")
        if name in names:
            struct.pack_into("<H", data, offset + 10, UNSUPPORTED_METHOD)
        offset += 46 + name_len + extra_len + comment_len
    path.write_bytes(bytes(data))


def build_archives(directory: Path, annotations: dict, masks: dict | None = None,
                   extra: dict | None = None, layout=EVAL_LAYOUT) -> Path:
    """``annotations[(board, rec)]``: bytes, POISON, or absent (no member)."""
    directory.mkdir(parents=True)
    masks, extra = masks or {}, extra or {}
    full = mask_png(rects=((0, 0, *SIZE),), size=SIZE)
    for archive, boards in layout.items():
        members, poisoned = [], set()
        for board, n in boards.items():
            members.append((f"{board}/", None))
            for r in range(1, n + 1):
                rec = f"rec{r}"
                key = (board, rec)
                name = f"{board}/{rec}-annot.txt"
                value = annotations.get(key)
                if value == POISON:
                    members.append((name, b"10 10 5 5 0\n"))
                    poisoned.add(name)
                elif value is not None:
                    members.append((name, value))
                members.append((f"{board}/{rec}-mask.png", masks.get(key, full)))
                members.append((f"{board}/{rec}.jpg",
                                jpeg_bytes(int(board[3:]) * 100 + r, size=SIZE)))
        members += extra.get(archive, [])
        path = directory / archive
        write_zip(path, members)
        if poisoned:
            poison_members(path, poisoned)
    return directory


def role_annotations(split: dict, layout=EVAL_LAYOUT) -> tuple[dict, dict, dict, dict]:
    """Annotations, masks and extra members for the ten TEST roles; TRAIN poisoned."""
    test = partition_recordings(split, "test")
    assert len(test) == len(ROLES)
    roles = dict(zip(ROLES, test))
    annotations = {key: POISON for key in partition_recordings(split, "train")}
    annotations.update({
        roles["rich"]: annotation(RICH),
        roles["simple"]: annotation(SIMPLE),
        roles["corner"]: annotation(CORNER),
        roles["empty"]: b"\n   \n",
        roles["unreadable"]: POISON,
        roles["malformed"]: MALFORMED,
        roles["duplicate_source"]: annotation(ONE),
        roles["zero_tiles"]: annotation(ONE),
    })
    masks = {roles["zero_tiles"]: mask_png(rects=(), size=SIZE)}
    owner = board_archive(layout)
    other = {a: [n for n in layout if n != a][0] for a in layout}
    extra: dict[str, list] = {}
    board, rec = roles["duplicate_source"]
    extra.setdefault(other[owner[board]], []).append(
        (f"{board}/{rec}-annot.txt", annotation(ONE)))
    board, rec = roles["other_archive"]
    extra.setdefault(other[owner[board]], []).append(
        (f"{board}/{rec}-annot.txt", annotation(ONE)))
    return annotations, masks, extra, roles


def capture(key: tuple[str, str]) -> str:
    return f"{key[0]}_{key[1]}"


def make_roots(base: Path, annotations=None, masks=None, extra=None) -> dict:
    split = eval_split()
    roles = None
    if annotations is None:
        annotations, masks, extra, roles = role_annotations(split)
    src = build_archives(base / "src", annotations, masks, extra)
    split_path = base / "split.json"
    split_path.write_text(canonical_json(split))
    build_partition(src, split_path, "train", base / "train")
    build_partition(src, split_path, "test", base / "test", protect=[base / "train"])
    return {"src": src, "split": split_path, "train": base / "train", "test": base / "test",
            "test_sha": sha256_file(base / "test" / "manifest.json"),
            "train_sha": sha256_file(base / "train" / "manifest.json"), "roles": roles,
            "base": base}


def standard_decisions(roles: dict) -> dict:
    return {"schema": "gen-cpf-pcb/dslr-eval-decisions/1", "decisions": [
        {"capture": capture(roles["empty"]), "state": "empty", "action": "negative_confirmed",
         "reason": "explicit empty file; synthetic", "evidence": "fixture"},
        {"capture": capture(roles["missing"]), "state": "missing", "action": "exclude",
         "reason": "no annotation member"},
        {"capture": capture(roles["unreadable"]), "state": "unreadable", "action": "exclude",
         "reason": "member cannot be read"},
        {"capture": capture(roles["malformed"]), "state": "malformed", "action": "exclude",
         "reason": "lines 1 and 2 do not parse"},
        {"capture": capture(roles["duplicate_source"]), "state": "duplicate_source",
         "action": "exclude", "reason": "member in two archives"},
    ]}


def write_json(path: Path, obj) -> Path:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))
    return path


# ---------------------------------------------------------------- cohort and detector


def make_cohort(base: Path) -> dict:
    """Six fake checkpoint files and a cohort manifest with the real schema."""
    base.mkdir(parents=True, exist_ok=True)
    cohort, files = {}, {}
    for label in LABELS:
        ckpt = base / f"{label}.pt"
        ckpt.write_bytes(f"fake weights {label}".encode())
        sha = sha256_file(ckpt)
        rel = f"runs/fake/{label}/weights/best.pt"
        files[label] = ckpt
        cohort[label] = {"checkpoint": rel, "sha256": sha, "epochs_logged": 1,
                         "file_sha256": {rel: sha,
                                         f"runs/fake/{label}/args.yaml": "0" * 64,
                                         TRAIN_DATA[label]: "1" * 64}}
    manifest = {"schema": "gen-cpf-pcb-eval-checkpoints-v1", "cohort": cohort,
                "shared_inputs": {}}
    path = base / "cohort.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return {"path": path, "sha": sha256_file(path), "checkpoints": files}


def detections(rows):
    """``rows``: (class, score, x1, y1, x2, y2) -> float32 arrays."""
    if not rows:
        return (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
    arr = np.asarray(rows, dtype=np.float64)
    return (arr[:, 2:6].astype(np.float32), arr[:, 1].astype(np.float32),
            arr[:, 0].astype(np.float32))


class FakeDetector:
    """Imitation of the adapter: ``plan(tile_name)`` gives (class, score, x1, y1, x2, y2)."""

    def __init__(self, label: str, plan=None, max_det: int = 300, floor: float = 0.01,
                 names=None, train_data=None, respond=None, on_call=None):
        self.label, self.plan = label, plan or (lambda tile: [])
        self.max_det, self.floor = max_det, floor
        self.names = dict(NAMES if names is None else names)
        self.train_data = train_data if train_data is not None else \
            f"/abs/Projeto/{TRAIN_DATA.get(label, 'x.yaml')}"
        self.respond, self.on_call = respond, on_call
        self.calls: list[list[str]] = []

    def describe(self):
        return {"backend": "fake", "backend_version": "1", "names": dict(self.names),
                "max_det_effective": self.max_det,
                "conf_floor_float32": float(np.float32(self.floor)),
                "checkpoint_meta": {"train_data": self.train_data}}

    def predict_batch(self, images):
        paths = [item.path for item in images]
        assert all(item.rgb.shape == (512, 512, 3) for item in images)
        self.calls.append(paths)
        if self.on_call:
            self.on_call(len(self.calls), paths)
        out = []
        for p in paths:
            boxes, scores, classes = detections(self.plan(Path(p).stem))
            out.append(dc.RawDetections(p, (512, 512), boxes, scores, classes))
        return self.respond(out) if self.respond else out


def collect_config(**changes) -> dc.CollectionConfig:
    base = dict(imgsz=640, conf_floor=0.01, iou=0.7, max_det=300, class_policy="all",
                nms="class-aware", device="cpu", batch=1)
    base.update(changes)
    return dc.CollectionConfig(**base)


def rewrite_predictions(root: Path, records: list[dict], **manifest_changes) -> None:
    """Rewrite a predictions root consistently (another run, not a corrupted file)."""
    manifest = json.loads((root / "manifest.json").read_text())
    text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in records)
    (root / "predictions.jsonl").write_text(text)
    names = {int(k): v for k, v in manifest["names"].items()}
    counts = _tc._empty_counts(names)
    cand = hashlib.sha256()
    for r in records:
        _tc._count(counts, r["candidates"], manifest["ceiling"]["max_det_effective"])
        for c in r["candidates"]:
            cand.update(dc.candidate_line(c).encode())
    manifest["counts"] = counts
    manifest["candidates_sha256"] = cand.hexdigest()
    manifest["tables"]["predictions.jsonl"] = {"sha256": hashlib.sha256(text.encode())
                                               .hexdigest(), "rows": len(records)}
    for key, value in manifest_changes.items():
        manifest[key] = value
    manifest["tiles"]["tiles"] = len(records)
    (root / "manifest.json").write_text(canonical_json(manifest))
