"""Check the ONNX detector (``oh_deer.detect``) on the training images: its top animal box vs the GT
box, and vs the torch MDv6 run from docs/DETECTOR.md when that JSONL is given. Training images only;
nothing here touches test data.

Usage: uv run --extra onnx python scripts/validate_detector.py --detector models/mdv6_rtdetr_c \
           [--torch-jsonl runs/detect/mdv6_rtdetr_c.jsonl] [--limit 500] [-o runs/detect/onnx_check.jsonl]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oh_deer.data import load_records  # noqa: E402
from oh_deer.detect import OnnxDetector, select  # noqa: E402
from oh_deer.extras import _iou, count_deer  # noqa: E402


def _xyxy(box, w, h):
    x, y, bw, bh = box
    return [x * w, y * h, (x + bw) * w, (y + bh) * h]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--truth", default="data/raw/Snapshot_WI-Oh_Deer_data-v2.csv")
    ap.add_argument("--images", default="data/raw/Snapshot_WI-Oh_Deer_Photos/Deer")
    ap.add_argument("--torch-jsonl", help="detect_mdv6.py output to compare against.")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("-o", "--output", help="JSONL of per-image results.")
    args = ap.parse_args()

    det = OnnxDetector(args.detector, device=args.device, threads=args.threads)
    records = load_records(Path(args.truth))[: args.limit]
    ref = {}
    if args.torch_jsonl:
        for line in Path(args.torch_jsonl).read_text().splitlines():
            r = json.loads(line)
            ref[r["filename"]] = select([d[5] for d in r["dets"]], [d[:4] for d in r["dets"]],
                                        [d[4] for d in r["dets"]], r["w"], r["h"])
    ious, ref_ious, same_count, missing, times = [], [], 0, 0, []
    out = open(args.output, "w", encoding="utf-8") if args.output else None
    for rec in records:
        with Image.open(Path(args.images) / rec.filename) as im:
            image = im.convert("RGB")
        t0 = time.perf_counter()
        d = det.detect([image])[0]
        times.append(time.perf_counter() - t0)
        w, h = image.size
        gt = _xyxy(rec.bbox, w, h)
        iou = _iou(_xyxy(d.box, w, h), gt) if d.box else 0.0
        missing += d.box is None
        ious.append(iou)
        row = {"filename": rec.filename, "iou_gt": round(iou, 4), "score": round(d.score, 4), "count": count_deer(d.dets)}
        if rec.filename in ref:
            r = ref[rec.filename]
            ref_iou = _iou(_xyxy(d.box, w, h), _xyxy(r.box, w, h)) if d.box and r.box else float(d.box == r.box)
            ref_ious.append(ref_iou)
            same_count += count_deer(d.dets) == count_deer(r.dets)
            row["iou_torch"] = round(ref_iou, 4)
        if out:
            out.write(json.dumps(row) + "\n")
    n = len(ious)
    report = {
        "images": n, "device": det.provider, "no_box": missing,
        "iou_gt_ge_0.5": sum(i >= 0.5 for i in ious) / n, "iou_gt_ge_0.75": sum(i >= 0.75 for i in ious) / n,
        "iou_gt_ge_0.9": sum(i >= 0.9 for i in ious) / n, "median_iou_gt": statistics.median(ious),
        "ms_per_image_p50": 1000 * statistics.median(times),
        "ms_per_image_p95": 1000 * sorted(times)[int(0.95 * (n - 1))],
    }
    if ref_ious:
        report |= {"torch_compared": len(ref_ious), "iou_torch_ge_0.99": sum(i >= 0.99 for i in ref_ious) / len(ref_ious),
                   "iou_torch_min": min(ref_ious), "count_equal": same_count / len(ref_ious)}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
