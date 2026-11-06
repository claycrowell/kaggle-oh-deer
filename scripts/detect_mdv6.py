"""Run MegaDetector v6 RT-DETR (MDV6-apa-rtdetr-c/-e, Apache-2.0) over the training images.

Uses the RT-DETRv2 code (lyuwenyu, Apache-2.0) vendored in PytorchWildlife (MIT) at
``PytorchWildlife/models/detection/rtdetr_apache/rtdetrv2_pytorch``; PytorchWildlife itself is
not imported (it pulls in AGPL Ultralytics). Weights: https://zenodo.org/records/15398270

Usage: python scripts/detect_mdv6.py --rtdetr-src <rtdetrv2_pytorch dir> --weights MDV6-apa-rtdetr-c.pth
       -o runs/detect/mdv6_rtdetr_c.jsonl
Same JSONL as detect_rfdetr.py. Class ids: 0 animal, 1 person, 2 vehicle.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oh_deer.data import load_records  # noqa: E402

CONFIGS = {"c": "rtdetrv2_r18vd_120e_megadetector.yml", "e": "rtdetrv2_r101vd_6x_megadetector.yml"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtdetr-src", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--variant", choices=sorted(CONFIGS), default="c")
    ap.add_argument("--truth", default="data/raw/Snapshot_WI-Oh_Deer_data-v2.csv")
    ap.add_argument("--images", default="data/raw/Snapshot_WI-Oh_Deer_Photos/Deer")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    import torch
    import torchvision.transforms as T

    import types

    # The RT-DETR config module imports SummaryWriter for training logs only; skip tensorboard.
    sys.modules.setdefault("torch.utils.tensorboard", types.SimpleNamespace(SummaryWriter=None))
    sys.path.insert(0, str(Path(args.rtdetr_src).resolve()))
    from src.core import YAMLConfig

    config = Path(args.rtdetr_src) / "configs" / "rtdetrv2" / CONFIGS[args.variant]
    cfg = YAMLConfig(str(config), PResNet={"pretrained": False})  # weights come from the checkpoint
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    cfg.model.load_state_dict(ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = cfg.model.deploy().to(device).eval()
    post = cfg.postprocessor.deploy().to(device)
    transform = T.Compose([T.Resize((640, 640)), T.ToTensor()])  # same preprocessing as PytorchWildlife

    names = [r.filename for r in load_records(Path(args.truth))]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["filename"] for line in out.read_text().splitlines() if line.strip()}
    todo = [n for n in names if n not in done]
    print(f"{len(todo)} images to run ({len(done)} already done)", flush=True)

    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fh, torch.inference_mode():
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i : i + args.batch_size]
            images = [Image.open(Path(args.images) / n).convert("RGB") for n in batch]
            x = torch.stack([transform(im) for im in images]).to(device)
            sizes = torch.tensor([[im.width, im.height] for im in images], device=device)
            labels, boxes, scores = post(model(x), sizes)
            for name, im, lab, box, scr in zip(batch, images, labels, boxes, scores):
                keep = scr >= args.threshold
                dets = [
                    [round(float(v), 1) for v in b] + [round(float(s), 4), int(c)]
                    for b, s, c in zip(box[keep].tolist(), scr[keep].tolist(), lab[keep].tolist())
                ]
                fh.write(json.dumps({"filename": name, "w": im.width, "h": im.height, "dets": dets}) + "\n")
            fh.flush()
            n = i + len(batch)
            if n % 400 < args.batch_size:
                print(f"{n}/{len(todo)}  {n / (time.time() - t0):.1f} img/s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
