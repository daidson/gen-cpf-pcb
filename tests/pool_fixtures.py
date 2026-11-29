"""Synthetic verified pools and a scripted GMM backend for the filter tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from dslr_fixtures import SMALL_LAYOUT, make_dataset
from gen_cpf_pcb import dslr_collect as dc
from gen_cpf_pcb import dslr_tiles
from gen_cpf_pcb.cpf_rule import REFERENCE_EQUIVALENT, FitResult
from gen_cpf_pcb.dslr_source import canonical_json, scan_archives
from gen_cpf_pcb.dslr_split import assign

MAX_DET = 8
FLOOR = 0.01
BELOW_025 = float(np.nextafter(np.float32(0.25), np.float32(0)))


def det(*items):
    """items: (score, class, (x1, y1, x2, y2))."""
    boxes = np.array([b for _, _, b in items], np.float32).reshape(-1, 4)
    scores = np.array([s for s, _, _ in items], np.float32)
    classes = np.array([c for _, c, _ in items], np.float32)
    return boxes, scores, classes


def generic(tile: str, max_det: int = MAX_DET, salt: str = ""):
    digest = hashlib.sha256((salt + tile).encode()).digest()
    n = min(digest[0] % (max_det + 2), max_det)
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    xy = rng.uniform(0, 400, size=(n, 2))
    wh = rng.uniform(5, 100, size=(n, 2))
    items = [(float(rng.uniform(0.02, 1.0)), int(rng.integers(0, 8)),
              (xy[i, 0], xy[i, 1], xy[i, 0] + wh[i, 0], xy[i, 1] + wh[i, 1])) for i in range(n)]
    return det(*items)


DESIGNED = {
    0: lambda: det(),  # empty tile
    1: lambda: det((0.25, 2, (10, 10, 60, 40)), (BELOW_025, 2, (100, 10, 150, 40)),
                   (0.9, 0, (200, 200, 260, 250))),  # fixed boundary
    2: lambda: det(*[(0.3, 1, (10 + 40 * i, 10, 40 + 40 * i, 30)) for i in range(3)],
                   *[(0.7, 1, (10 + 40 * i, 100, 40 + 40 * i, 130)) for i in range(3)]),  # ties
    3: lambda: det(*[(0.1 + 0.1 * i, i % 8, (10 + 50 * i, 300, 50 + 50 * i, 340))
                     for i in range(MAX_DET)]),  # saturated
    4: lambda: det((0.95, 3, (100, 100, 100, 150)),  # zero width
                   (0.8, 4, (300, 300, 340, 330)), (0.6, 4, (300, 300, 340, 330))),  # same row
    5: lambda: det((0.5, 0, (10, 10, 30, 30)), (0.4, 1, (50, 50, 80, 80))),  # low n
    6: lambda: det(*[(0.5, 5, (10 + 30 * i, 400, 30 + 30 * i, 420)) for i in range(5)]),  # equal
}


def designed_plan(order: list[str]):
    index = {tile: i for i, tile in enumerate(order)}

    def plan(tile):
        i = index[tile]
        return DESIGNED[i]() if i in DESIGNED else generic(tile)

    return plan


class Detector:
    def __init__(self, plan, train_data):
        self.plan, self.train_data = plan, train_data

    def describe(self):
        return {"backend": "fake", "backend_version": "1",
                "names": {i: f"c{i}" for i in range(8)}, "max_det_effective": MAX_DET,
                "conf_floor_float32": float(np.float32(FLOOR)),
                "checkpoint_meta": {"train_data": self.train_data}}

    def predict_batch(self, images):
        return [dc.RawDetections(item.path, (512, 512), *self.plan(Path(item.path).stem))
                for item in images]


def collection_config():
    return dc.CollectionConfig(imgsz=640, conf_floor=FLOOR, iou=0.7, max_det=MAX_DET,
                               class_policy="all", nms="class-aware", device="cpu", batch=8)


def build_world(base: Path) -> dict:
    src = make_dataset(base / "src", SMALL_LAYOUT)
    split = base / "split.json"
    split.write_text(canonical_json(assign(scan_archives(src).boards(), seed=42, n_train=4,
                                           n_test=2)))
    dslr_tiles.build_partition(src, split, "train", base / "train")
    order = [json.loads(x)["tile"] for x in (base / "train/tiles.jsonl").read_text().splitlines()]
    world = {"src": src, "split": split, "train": base / "train", "order": order}
    for teacher, plan, data in (
            ("T0", designed_plan(order), "x/r000_s271126/data.yaml"),
            ("T25", lambda t: generic(t, salt="t25"), "x/r025_s271126/data.yaml")):
        ckpt = base / f"{teacher}.pt"
        ckpt.write_bytes(f"weights {teacher}".encode())
        dc.collect(base / "train", split, Detector(plan, data), collection_config(), teacher,
                   ckpt, base / f"pool_{teacher}")
        world[teacher] = base / f"pool_{teacher}"
    return world


def config_dict(grouping="tile", **changes) -> dict:
    data = json.loads(json.dumps(REFERENCE_EQUIVALENT))
    data["grouping"] = grouping
    for key, value in changes.items():
        if key in data["actions"]:
            data["actions"][key] = value
        else:
            data[key] = value
    return data


class MidpointGmm:
    """Scripted backend: component 1 = scores above the midpoint of min and max.

    The mixture log-density is -(s - mean1)^2, so the high threshold is the
    component-1 score closest to the component-1 mean (first one on ties).
    """

    def __init__(self, converged=True, swap=False, fail=False):
        self.converged, self.swap, self.fail = converged, swap, fail
        self.calls = 0

    def describe(self):
        return {"backend": "scripted-midpoint", "converged": self.converged, "swap": self.swap}

    def fit(self, scores):
        self.calls += 1
        if self.fail:
            raise ValueError("scripted failure")
        s = np.asarray(scores, dtype=np.float64)
        labels = (s > (s.min() + s.max()) / 2).astype(np.int64)
        m1 = float(s[labels == 1].mean()) if labels.any() else float(s.max())
        m0 = float(s[labels == 0].mean()) if (labels == 0).any() else float(s.min())
        means = (m1, m0) if self.swap else (m0, m1)
        w1 = float(labels.mean())
        return FitResult(means, (0.01, 0.01), (1 - w1, w1), self.converged, 7, -1.5, labels,
                         -(s - m1) ** 2)


def config_from(**kwargs):
    from gen_cpf_pcb.cpf_rule import CpfConfig

    return CpfConfig.from_dict(config_dict(**kwargs))
