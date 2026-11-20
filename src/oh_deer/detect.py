"""Find the deer box with MegaDetector v6 (ONNX) when an input row has none.

The training boxes look like MegaDetector output, one box per image (docs/DETECTOR.md). On the
4,880 training images, MDv6 RT-DETR-c's top animal box matches the GT box (IoU >= 0.5) 99.75% of the
time, and classifying its crops is as accurate as classifying the given boxes. So predict takes the
top-scoring animal box, and ``deer_count`` comes from :func:`oh_deer.extras.count_deer` on all of them.

The graph comes from ``scripts/export_mdv6.py``. A detector folder holds ``detector.json`` and the
``.onnx`` file. Needs the onnx extra (numpy, onnxruntime). No torch.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from oh_deer.onnx_model import preload_cuda, providers_for, sha256

ANIMAL = 0
# Default for ``predict --min-score``: below this, a box is not a deer. Every one of the 4,880 training
# images has an animal box at 0.5 or more (docs/EXTRAS.md, deer count), so the default costs them nothing
# while empty frames (wind, vehicles, people) score lower on real cameras.
MIN_SCORE = 0.5


@dataclass
class Detection:
    """The top animal box (normalized ``xywh``, the training CSV's ``bbox_*`` order) and its score,
    plus every animal box at or above the minimum score (default :data:`MIN_SCORE`) as ``[x0, y0, x1, y1, score, class]`` in pixels,
    the input to :func:`oh_deer.extras.count_deer`. ``box`` is None when there is no such box."""

    box: tuple[float, float, float, float] | None
    score: float
    dets: list[list[float]] = field(default_factory=list)


def select(labels, boxes, scores, width: int, height: int, min_score: float = MIN_SCORE) -> Detection:
    """One image's raw detections (``labels``, ``boxes`` xyxy px, ``scores``) to a :class:`Detection`.
    Animal boxes under ``min_score`` are dropped; the rest are clipped to the frame, and empty ones dropped."""
    dets = []
    for lab, b, s in zip(labels, boxes, scores):
        if int(lab) != ANIMAL or float(s) < min_score:
            continue
        x0, y0 = min(max(float(b[0]), 0.0), width), min(max(float(b[1]), 0.0), height)
        x1, y1 = min(max(float(b[2]), 0.0), width), min(max(float(b[3]), 0.0), height)
        if x1 > x0 and y1 > y0:
            dets.append([x0, y0, x1, y1, float(s), ANIMAL])
    dets.sort(key=lambda d: -d[4])
    if not dets:
        return Detection(None, 0.0, [])
    x0, y0, x1, y1, s, _ = dets[0]
    return Detection((x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height), s, dets)


SAME_DEER_IOU = 0.5  # boxes overlapping more than this are the same deer (extras.COUNT_NMS_IOU)


def _iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def distinct_boxes(detection: Detection, width: int, height: int,
                   exclude: Sequence[Sequence[float]] = ()) -> list[tuple[tuple[float, ...], float]]:
    """One normalized ``xywh`` box (with its score) per detected deer, best first: overlapping
    detections are merged, and deer that a box in ``exclude`` (normalized ``xywh``, e.g. the image's
    CSV boxes) already covers are dropped. The n-th boxless row of an image takes the n-th box."""
    kept: list[tuple[tuple[float, ...], float]] = []
    for x0, y0, x1, y1, score, _ in detection.dets:  # already sorted by score
        box = (x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height)
        if any(_iou_xywh(box, k) > SAME_DEER_IOU for k, _ in kept):
            continue
        if any(_iou_xywh(box, e) > SAME_DEER_IOU for e in exclude):
            continue
        kept.append((box, score))
    return kept


class OnnxDetector:
    """Load ``detector.json`` (or its folder). ``device="cuda"`` falls back to the CPU if the CUDA
    provider can't load. With ``verify`` (the default) the graph must match its manifest sha256.
    ``min_score`` is the lowest score an animal box needs to count as a deer."""

    def __init__(self, path: Path | str, device: str = "cpu", threads: int | None = None, verify: bool = True,
                 min_score: float = MIN_SCORE):
        import onnxruntime as ort

        path = Path(path)
        manifest = path / "detector.json" if path.is_dir() else path
        self.root = manifest.parent
        self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
        graph = self.root / self.manifest["onnx"]
        if verify and sha256(graph) != self.manifest["sha256"]:
            raise ValueError(f"{graph}: sha256 does not match {manifest}")
        if not 0.0 < min_score <= 1.0:
            raise ValueError(f"min_score must be in (0, 1], got {min_score}")
        self.min_score = float(min_score)
        self.size = int(self.manifest["input"]["size"])
        if device in ("cuda", "gpu"):
            preload_cuda()
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(graph), opts, providers=list(providers_for(device)))
        self.provider = self.session.get_providers()[0]

    def preprocess(self, image: Image.Image):
        """The whole frame as ``3 x S x S`` float32 in [0, 1]: torchvision's ``Resize((S, S))`` on a PIL
        image (bilinear) then ``ToTensor``, as in docs/DETECTOR.md."""
        import numpy as np

        im = image.convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0

    def detect(self, images: Sequence[Image.Image]) -> list[Detection]:
        import numpy as np

        if not images:
            return []
        x = np.stack([self.preprocess(im) for im in images])
        sizes = np.asarray([[im.width, im.height] for im in images], dtype=np.int64)
        labels, boxes, scores = self.session.run(None, {"images": x, "orig_sizes": sizes})
        return [select(lab, box, sc, im.width, im.height, self.min_score)
                for lab, box, sc, im in zip(labels, boxes, scores, images)]
