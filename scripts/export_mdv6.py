"""Export MegaDetector v6 RT-DETR-c to ONNX for ``oh-deer predict --detector`` (:mod:`oh_deer.detect`).

One-off, run by us, not by users: predict only needs the exported folder and onnxruntime.

Uses the RT-DETRv2 code (lyuwenyu, Apache-2.0) vendored in PytorchWildlife (MIT) at
``PytorchWildlife/models/detection/rtdetr_apache/rtdetrv2_pytorch``. PytorchWildlife itself is not
imported, because it pulls in AGPL Ultralytics. Weights ``MDV6-apa-rtdetr-c.pth`` (CC-BY-4.0):
https://zenodo.org/records/15398270

Usage:
    uv run --extra detector-export python scripts/export_mdv6.py \
        --rtdetr-src <rtdetrv2_pytorch dir> --weights MDV6-apa-rtdetr-c.pth -o models/mdv6_rtdetr_c

The graph takes ``images`` (float32 ``N x 3 x 640 x 640``, RGB in [0, 1], a plain bilinear resize of
the whole frame) and ``orig_sizes`` (int64 ``N x 2``, width and height in pixels). It returns
``labels`` (int64 ``N x 300``, 0 animal, 1 person, 2 vehicle), ``boxes`` (float32 ``N x 300 x 4``,
``x0 y0 x1 y1`` in pixels) and ``scores`` (float32 ``N x 300``). ``detector.json`` holds the input
spec, class names, sha256, licenses and the parity check against the torch model.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oh_deer.onnx_model import sha256  # noqa: E402

CONFIGS = {"c": "rtdetrv2_r18vd_120e_megadetector.yml", "e": "rtdetrv2_r101vd_6x_megadetector.yml"}
SIZE = 640
CLASS_NAMES = ["animal", "person", "vehicle"]


def build(rtdetr_src: Path, weights: Path, variant: str):
    import torch

    # The RT-DETR config module imports SummaryWriter for training logs only; skip tensorboard.
    sys.modules.setdefault("torch.utils.tensorboard", types.SimpleNamespace(SummaryWriter=None))
    sys.path.insert(0, str(rtdetr_src.resolve()))
    from src.core import YAMLConfig

    config = rtdetr_src / "configs" / "rtdetrv2" / CONFIGS[variant]
    cfg = YAMLConfig(str(config), PResNet={"pretrained": False})  # weights come from the checkpoint
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    cfg.model.load_state_dict(ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"])

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, orig_sizes):
            return self.post(self.model(images), orig_sizes)

    return Detector().eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtdetr-src", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--variant", choices=sorted(CONFIGS), default="c")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("-o", "--output", required=True, type=Path)
    args = ap.parse_args()

    import numpy as np
    import onnxruntime as ort
    import torch

    model = build(args.rtdetr_src, args.weights, args.variant)
    args.output.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output / f"mdv6_rtdetr_{args.variant}.onnx"
    torch.manual_seed(0)
    x = torch.rand(2, 3, SIZE, SIZE)
    sizes = torch.tensor([[1600, 1200], [640, 480]], dtype=torch.int64)
    torch.onnx.export(
        model, (x, sizes), str(onnx_path), opset_version=args.opset, dynamo=False,
        input_names=["images", "orig_sizes"], output_names=["labels", "boxes", "scores"],
        dynamic_axes={"images": {0: "n"}, "orig_sizes": {0: "n"}, "labels": {0: "n"}, "boxes": {0: "n"},
                      "scores": {0: "n"}},
    )

    # Parity on the export inputs: same top boxes and scores from torch and ONNX Runtime.
    with torch.inference_mode():
        t_labels, t_boxes, t_scores = (v.numpy() for v in model(x, sizes))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    o_labels, o_boxes, o_scores = sess.run(None, {"images": x.numpy(), "orig_sizes": sizes.numpy()})
    parity = {
        "max_abs_score": float(np.abs(np.sort(t_scores, -1) - np.sort(o_scores, -1)).max()),
        "top1_box_max_abs_px": float(np.abs(t_boxes[:, 0] - o_boxes[:, 0]).max()),
        "top1_label_equal": bool((t_labels[:, 0] == o_labels[:, 0]).all()),
    }
    manifest = {
        "format": 1,
        "name": f"MegaDetector v6 RT-DETR-{args.variant}",
        "onnx": onnx_path.name,
        "sha256": sha256(onnx_path),
        "input": {"size": SIZE, "resize": "bilinear", "scale": "0-1", "mean": None, "std": None},
        "classes": CLASS_NAMES,
        "license": {
            "weights": "CC-BY-4.0, MDV6-apa-rtdetr-c, https://zenodo.org/records/15398270 (Microsoft AI for Good)",
            "code": "RT-DETRv2 (lyuwenyu), Apache-2.0; vendored copy from PytorchWildlife (MIT)",
        },
        "source_weights_sha256": sha256(args.weights),
        "parity": parity,
    }
    (args.output / "detector.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(parity))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
