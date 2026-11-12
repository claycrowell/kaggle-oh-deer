"""Run the classifier (an ONNX model folder) with ONNX Runtime: no torch needed.

A model folder holds ``model.json``, the ``*.onnx`` graph(s) it lists and ``bias.json``.
:class:`OnnxClassifier` takes crops (the padded box crops from :mod:`oh_deer.crops`), averages the
softmax across graphs (if the folder lists several) and, for uncertain crops, with the mirrored
crop's, and turns probabilities into labels with the young bias (per season when the month is known).

Mirror modes (``mirror=``): ``auto`` (the default) runs the mirrored pass only on crops whose call is
close, where the top two classes are less than :data:`MIRROR_MARGIN` apart in log probability after
the young bias. ``always`` mirrors every crop, and ``never`` mirrors none. ``auto`` gave the same
accuracy as ``always`` while mirroring about 1 crop in 6, so the CPU time is a little over half.

Needs the onnx extra (numpy, onnxruntime).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from oh_deer.bias import CLASSES, CLS3_PAIRS, YOUNG, young_bias

GPU = ("CUDAExecutionProvider", "CPUExecutionProvider")
CPU = ("CPUExecutionProvider",)
MIRROR_MODES = ("auto", "always", "never")
MIRROR_MARGIN = 1.5  # log-probability gap between the top two classes below which ``auto`` mirrors


def biased_logp(proba, bias: dict | None, months: Sequence[int | None] | None = None):
    """``log proba`` with the young bias added per row (season bias when the month is known)."""
    import numpy as np

    logp = np.log(np.clip(np.asarray(proba, dtype=np.float64), 1e-9, 1.0))
    months = [None] * len(logp) if months is None else list(months)
    if len(months) != len(logp):
        raise ValueError(f"{len(months)} months for {len(logp)} rows")
    if bias is not None:
        logp[:, YOUNG] += [young_bias(bias, m) for m in months]
    return logp


def needs_mirror(proba, bias: dict | None, months: Sequence[int | None] | None = None,
                 margin: float = MIRROR_MARGIN):
    """Boolean mask of rows whose call is close: top-two gap in :func:`biased_logp` below ``margin``."""
    import numpy as np

    top2 = np.sort(biased_logp(proba, bias, months), axis=1)[:, -2:]
    return (top2[:, 1] - top2[:, 0]) < margin


def preprocess(image: Image.Image | Path | str, size: int, mean: Sequence[float], std: Sequence[float]):
    """A crop as a normalized ``3 x size x size`` float32 array, the same as training's test transform
    (bicubic resize, ``ToTensor``, ``Normalize``)."""
    import numpy as np

    if not isinstance(image, Image.Image):
        with Image.open(image) as im:
            return preprocess(im.convert("RGB"), size, mean, std)
    im = image.convert("RGB").resize((size, size), Image.BICUBIC)
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (x - np.asarray(mean, np.float32)[:, None, None]) / np.asarray(std, np.float32)[:, None, None]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def preload_cuda() -> None:
    """Load the CUDA/cuDNN DLLs from the nvidia-* (or torch) wheels, so the CUDA provider can start."""
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass


def providers_for(device: str) -> Sequence[str]:
    if device == "cpu":
        return CPU
    if device in ("cuda", "gpu"):
        return GPU
    raise ValueError(f"device must be cpu or cuda, got {device!r}")


class OnnxClassifier:
    """Load ``model.json`` (or its folder) and its member graphs.

    ``device="cuda"`` falls back to the CPU if the CUDA provider can't load; :attr:`providers` says
    which one each member got. ``mirror`` is one of :data:`MIRROR_MODES`; ``None`` means ``auto`` when
    the manifest's ``hflip_tta`` is on (the default) and ``never`` when it is off. ``hflip`` is the older
    switch: ``True`` means ``always`` and ``False`` means ``never``. The manifest may set ``mirror_margin``.
    :attr:`n_crops` and :attr:`n_mirrored` count the crops seen and mirrored. With ``verify`` (the
    default) every chosen graph and ``bias.json`` must match its manifest sha256.
    """

    def __init__(self, path: Path | str, device: str = "cpu", hflip: bool | None = None,
                 members: Sequence[int] | None = None, threads: int | None = None, verify: bool = True,
                 mirror: str | None = None):
        import onnxruntime as ort

        path = Path(path)
        manifest = path / "model.json" if path.is_dir() else path
        self.root = manifest.parent
        self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
        if self.manifest["classes"] != list(CLASSES):
            raise ValueError(f"{manifest}: classes {self.manifest['classes']} != {list(CLASSES)}")
        bias = self.manifest.get("bias")
        chosen = self.manifest["members"] if members is None else [self.manifest["members"][i] for i in members]
        if verify:
            for entry in [*chosen, *([bias] if bias else [])]:
                name = entry.get("onnx") or entry["file"]
                if sha256(self.root / name) != entry["sha256"]:
                    raise ValueError(f"{self.root / name}: sha256 does not match {manifest}")
        self.bias = json.loads((self.root / bias["file"]).read_text(encoding="utf-8")) if bias else None
        inp = self.manifest["input"]
        self.size, self.mean, self.std = inp["size"], inp["mean"], inp["std"]
        if mirror is None and hflip is not None:
            mirror = "always" if hflip else "never"
        if mirror is None:
            mirror = "auto" if self.manifest.get("hflip_tta", True) else "never"
        if mirror not in MIRROR_MODES:
            raise ValueError(f"mirror must be one of {MIRROR_MODES}, got {mirror!r}")
        self.mirror = mirror
        self.hflip = mirror != "never"
        self.mirror_margin = float(self.manifest.get("mirror_margin", MIRROR_MARGIN))
        self.n_crops = self.n_mirrored = 0
        if device in ("cuda", "gpu"):
            preload_cuda()
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        providers = list(providers_for(device))
        self.sessions = [ort.InferenceSession(str(self.root / m["onnx"]), opts, providers=providers) for m in chosen]
        self.providers = [s.get_providers()[0] for s in self.sessions]

    def preprocess(self, image):
        return preprocess(image, self.size, self.mean, self.std)

    def _members_mean(self, x):
        return sum(sess.run(["proba"], {"image": x})[0] for sess in self.sessions) / len(self.sessions)

    def predict_batch(self, x, months: Sequence[int | None] | None = None):
        """Mean softmax over members for a preprocessed ``N x 3 x S x S`` batch, averaged with the
        mirrored crop's on the rows :attr:`mirror` selects. ``months`` (one per row) feed the ``auto``
        check, which uses the same young bias as :meth:`labels`."""
        import numpy as np

        x = np.ascontiguousarray(x, dtype=np.float32)
        proba = self._members_mean(x)
        if self.mirror == "always":
            chosen = np.ones(len(x), dtype=bool)
        elif self.mirror == "auto":
            chosen = needs_mirror(proba, self.bias, months, self.mirror_margin)
        else:
            chosen = np.zeros(len(x), dtype=bool)
        self.n_crops += len(x)
        self.n_mirrored += int(chosen.sum())
        if chosen.any():
            proba = proba.copy()
            proba[chosen] = (proba[chosen] + self._members_mean(np.ascontiguousarray(x[chosen][..., ::-1]))) / 2
        return proba

    def predict_proba(self, images: Sequence, batch_size: int = 8, months: Sequence[int | None] | None = None):
        """``N x 3`` probabilities (:data:`oh_deer.bias.CLASSES` order) for crops (PIL images or paths).

        ``months`` (one per crop, ``None`` when unknown) let ``auto`` mirroring use the season bias."""
        import numpy as np

        if months is not None and len(months) != len(images):
            raise ValueError(f"{len(months)} months for {len(images)} crops")
        out = [self.predict_batch(np.stack([self.preprocess(im) for im in images[i:i + batch_size]]),
                                  None if months is None else months[i:i + batch_size])
               for i in range(0, len(images), batch_size)]
        return np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)

    def labels(self, proba, months: Sequence[int | None] | None = None) -> list[tuple[str, str]]:
        """``(antler_status, age_status)`` per row: argmax after adding the young bias to log p(young).

        Each row uses its season's bias when its month is given, else the global bias; with no bias
        JSON, plain argmax.
        """
        return [CLS3_PAIRS[CLASSES[i]] for i in biased_logp(proba, self.bias, months).argmax(1)]
