"""Minimal adapter from the installed Ultralytics package to the collector contract.

Importing this module sets ``YOLO_OFFLINE=true`` for the current process before
Ultralytics is imported, so the package skips its DNS check and usage events.
Ultralytics, torch and torchvision are imported only when a detector is built.

Backend behaviour recorded from Ultralytics 8.4.48 (``utils/nms.py``,
``models/yolo/detect/predict.py``), in order:

1. prefilter: keep anchors whose best class score is ``> conf`` (strict,
   float32 tensor comparison);
2. class policy: one row per anchor with its best class (``multi_label`` is
   False in prediction); no class filter (``classes=None``);
3. pre-NMS cap: keep the ``max_nms = 30000`` highest scores; the adapter
   refuses image sizes whose anchor count exceeds it, so the cap cannot act;
4. NMS: torchvision ``nms`` on boxes offset by ``class * max_wh`` (class-aware)
   or without offset (``agnostic_nms=True``), with ``iou``;
5. keep the first ``max_det`` indices, which NMS returns by descending score;
6. if the batch exceeds ``2.0 + 0.05 * batch`` seconds, Ultralytics logs
   "NMS time limit" and leaves the remaining images empty; the collector
   turns that warning into a failure;
7. boxes are scaled back from the letterboxed input to the tile and clipped.

Input: a list of file paths would be reopened by Ultralytics with PIL and the
results would carry generic names (``image0.jpg``). The adapter therefore
passes the collector's verified pixels as BGR uint8 arrays (the order
Ultralytics assumes for numpy input), which Ultralytics processes as one batch
in list order. Each result's ``orig_img`` is compared with the array sent at
the same position before the tile path is attached.
"""

from __future__ import annotations

import os

os.environ["YOLO_OFFLINE"] = "true"

import logging  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Iterable, Sequence  # noqa: E402

import numpy as np  # noqa: E402

from .dslr_collect import (  # noqa: E402
    BACKEND_LOGGER,
    CollectionConfig,
    CollectorError,
    RawDetections,
    TileImage,
    float32_value,
)

MAX_NMS = 30000
NMS_ORDER = [
    "prefilter best-class score > conf (strict, float32)",
    "best class per anchor (multi_label=False), no class filter",
    "pre-NMS cap max_nms=30000 (inactive: anchors <= 30000 checked)",
    "torchvision.ops.nms with class offset (class-aware) or without (agnostic), iou threshold",
    "keep first max_det by descending score",
    "scale boxes to the tile and clip",
]


def results_to_raw(results: Iterable, paths: Sequence[str]) -> list[RawDetections]:
    """Convert Ultralytics ``Results`` (duck-typed) to ``RawDetections``, by position."""
    results = list(results)
    if len(results) != len(paths):
        raise CollectorError("backend returned a different number of results",
                             [{"kind": "backend_result_count", "sent": len(paths),
                               "received": len(results)}])
    out = []
    for result, path in zip(results, paths):
        data = np.asarray(result.boxes.data.cpu().numpy())
        if data.ndim != 2 or data.shape[1] != 6:
            raise CollectorError("unexpected detection array",
                                 [{"kind": "backend_shape", "shape": list(data.shape)}])
        if data.dtype != np.float32:
            raise CollectorError("unexpected detection dtype",
                                 [{"kind": "backend_dtype", "dtype": str(data.dtype)}])
        height, width = (int(v) for v in result.orig_shape[:2])
        out.append(RawDetections(path=str(path), image_shape=(height, width),
                                 boxes=data[:, :4], scores=data[:, 4], classes=data[:, 5]))
    return out


class UltralyticsDetector:
    """Detector backed by ``ultralytics.YOLO``; one ``predict`` call per batch."""

    def __init__(self, checkpoint: Path | str, config: CollectionConfig, project: Path):
        config.validate()
        if not Path(checkpoint).is_file():  # never let a bare name reach asset download
            raise CollectorError("checkpoint not found", [{"kind": "checkpoint_missing",
                                                           "path": str(checkpoint)}])
        import torch
        import torchvision  # makes Ultralytics use torchvision.ops.nms consistently
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG
        from ultralytics.utils import LOGGER, ONLINE

        if ONLINE:
            raise CollectorError("Ultralytics is in online mode", [{"kind": "backend_online"}])
        if LOGGER.name != BACKEND_LOGGER:
            raise CollectorError("unexpected Ultralytics logger name",
                                 [{"kind": "backend_logger", "name": LOGGER.name}])
        if not LOGGER.isEnabledFor(logging.WARNING):  # e.g. YOLO_VERBOSE=False sets ERROR
            raise CollectorError("Ultralytics logger drops warnings; the NMS time-limit "
                                 "guard would be blind",
                                 [{"kind": "backend_logger_level",
                                   "level": logging.getLevelName(LOGGER.getEffectiveLevel())}])
        self.config = config
        self.model = YOLO(str(checkpoint))
        if self.model.task != "detect":
            raise CollectorError("checkpoint is not a detection model",
                                 [{"kind": "backend_task", "task": self.model.task}])
        if getattr(self.model.model, "end2end", False):
            raise CollectorError("end-to-end models use another NMS path",
                                 [{"kind": "backend_end2end"}])
        strides = [int(s) for s in self.model.model.stride]
        anchors = sum((config.imgsz // s) ** 2 for s in strides)
        if anchors > MAX_NMS:
            raise CollectorError("image size exceeds the backend pre-NMS cap",
                                 [{"kind": "backend_max_nms", "anchors": anchors}])
        self.max_det = config.max_det if config.max_det is not None else int(DEFAULT_CFG.max_det)
        self.kwargs = dict(
            imgsz=config.imgsz, conf=config.conf_floor, iou=config.iou, max_det=self.max_det,
            device=config.device, agnostic_nms=config.nms == "agnostic", classes=None,
            half=False, augment=False, batch=config.batch, verbose=False, stream=False,
            save=False, save_txt=False, save_conf=False, save_crop=False, show=False,
            visualize=False, project=str(Path(project).resolve()), name="backend_unused",
            exist_ok=False)
        ckpt = getattr(self.model, "ckpt", None) or {}
        train_args = ckpt.get("train_args") or {}
        cuda = torch.cuda.is_available() and config.device not in ("cpu", "mps")
        self._describe = {
            "backend": "ultralytics",
            "backend_version": ultralytics.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if cuda else None,
            "device": config.device,
            "device_name": torch.cuda.get_device_name(int(config.device.split(",")[0]))
            if cuda and config.device.split(",")[0].isdigit() else config.device,
            "offline": True,
            "logger_level": logging.getLevelName(LOGGER.getEffectiveLevel()),
            "names": {int(k): str(v) for k, v in self.model.names.items()},
            "max_det_effective": self.max_det,
            "max_det_source": "requested" if config.max_det is not None else
            "backend default (ultralytics DEFAULT_CFG.max_det)",
            "conf_floor_float32": float32_value(config.conf_floor),
            "strides": strides,
            "anchors": anchors,
            "max_nms": MAX_NMS,
            "nms_time_limit_s": 2.0 + 0.05 * config.batch,
            "input": "in-memory BGR uint8 arrays, one forward pass per collector batch",
            "nms_order": NMS_ORDER,
            "predict_kwargs": {k: v for k, v in self.kwargs.items() if k != "project"},
            "python": sys.version.split()[0],
            "checkpoint_meta": {
                "task": self.model.task,
                "epoch": ckpt.get("epoch"),
                "date": ckpt.get("date"),
                "saved_with": ckpt.get("version"),
                "train_data": train_args.get("data"),
                "train_imgsz": train_args.get("imgsz"),
                "train_seed": train_args.get("seed"),
            },
        }

    def describe(self) -> dict:
        return dict(self._describe)

    def predict_batch(self, images: Sequence[TileImage]) -> list[RawDetections]:
        arrays = [np.ascontiguousarray(item.rgb[:, :, ::-1]) for item in images]
        results = self.model.predict(source=arrays, **self.kwargs)
        for position, (result, sent) in enumerate(zip(results, arrays)):
            if not np.array_equal(np.asarray(result.orig_img), sent):
                raise CollectorError("backend result does not match the image sent",
                                     [{"kind": "backend_order", "position": position}])
        return results_to_raw(results, [item.path for item in images])
