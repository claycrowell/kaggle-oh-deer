"""Validate oh_deer.extras on the training set (numbers for docs/EXTRAS.md).

    uv run python scripts/validate_extras.py \
        --detections runs/detect/mdv6_rtdetr_c.jsonl -o runs/extras

Training images only, and only numerically: nothing here displays an image. Writes
``extras_train.csv`` (one row per image) and ``validation.json``, and prints markdown tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from oh_deer import extras as X
from oh_deer.data import load_locations, load_records


def _utc_fixed(hours: int):
    return lambda local: (local + timedelta(hours=hours)).replace(tzinfo=timezone.utc)


# Candidate readings of the camera clock. The sharper IR/colour split by sun elevation wins.
CLOCKS = {"central (CST/CDT)": X.central_to_utc, "CST all year": _utc_fixed(6),
          "CDT all year": _utc_fixed(5)}


def best_threshold(pairs: list[tuple[float, bool]]) -> tuple[float, float]:
    """Elevation threshold that best separates IR (below) from colour (above), and its accuracy."""
    pairs = sorted(pairs)
    n_color = sum(not ir for _, ir in pairs)
    best = (n_color, pairs[0][0] - 1)  # everything above the threshold: all colour correct
    correct = n_color
    for elev, ir in pairs:
        correct += 1 if ir else -1
        if correct > best[0]:
            best = (correct, elev)
    return best[1], best[0] / len(pairs)


def table(head: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--truth", default="data/raw/Snapshot_WI-Oh_Deer_data-v2.csv")
    ap.add_argument("--locations", default="data/raw/Snapshot_WI-Oh_Deer_locs-v2.csv")
    ap.add_argument("--images", default="data/raw/Snapshot_WI-Oh_Deer_Photos/Deer")
    ap.add_argument("--detections", help="MDv6 JSONL from scripts/detect_mdv6.py (for deer_count).")
    ap.add_argument("--limit", type=int)
    ap.add_argument("-o", "--output", default="runs/extras")
    args = ap.parse_args(argv)

    records = load_records(Path(args.truth))[: args.limit]
    locs = load_locations(Path(args.locations))
    images = Path(args.images)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dets = {}
    if args.detections:
        for line in Path(args.detections).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                dets[d["filename"]] = d

    rows, times = [], []
    for i, rec in enumerate(records):
        path = images / rec.filename
        t0 = time.perf_counter()
        ex = X.extras(path, rec, location=locs[rec.location],
                      detections=dets[rec.filename]["dets"] if rec.filename in dets else None)
        times.append((time.perf_counter() - t0) * 1e3)
        with Image.open(path) as im:
            im.draft("RGB", (400, 300))
            diff = X.channel_diff(im)
            local = X.exif_datetime(im)
        rows.append({"filename": rec.filename, "month": rec.month, "year": rec.year,
                     "cls3": rec.cls3, "trigger": rec.trigger, "channel_diff": round(diff, 3),
                     "exif_month": local.month if local else None,
                     "exif_year": local.year if local else None, **ex})
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(records)}", file=sys.stderr)

    with open(out / "extras_train.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    report: dict = {"n_images": len(rows)}
    by_name = {r["filename"]: r for r in rows}
    md = []

    # --- capture mode: the channel-difference histogram should be bimodal with a wide gap.
    edges = [0, 0.5, 1, 2, 3, 5, 10, 20, 1e9]
    hist = Counter()
    for r in rows:
        for lo, hi in zip(edges, edges[1:]):
            if lo <= r["channel_diff"] < hi:
                hist[(lo, hi)] += 1
    report["channel_diff_hist"] = {f"{lo}-{hi}": hist[(lo, hi)] for lo, hi in zip(edges, edges[1:])}
    md.append("### Channel difference histogram\n\n" + table(
        ["mean channel diff (0-255)", "images"],
        [[f"{lo} – {hi if hi < 1e9 else '∞'}", hist[(lo, hi)]] for lo, hi in zip(edges, edges[1:])]))
    ir_rate = sum(r["capture_mode"] == "ir" for r in rows) / len(rows)
    report["ir_rate"] = ir_rate

    # --- clock reading and IR vs sun elevation.
    # Also fitted separately on DST-period and standard-time frames. In each period the central
    # reading equals one of the fixed ones, so the right reading must beat the other one there.
    clock_rows = []
    for name, to_utc in CLOCKS.items():
        pairs, is_dst = [], []
        for rec in records:
            stamp = by_name[rec.filename]["datetime"]
            if not stamp:
                continue
            local = datetime.fromisoformat(stamp)
            loc = locs[rec.location]
            elev = X.solar_elevation(to_utc(local), loc["lat"], loc["lon"])
            pairs.append((elev, by_name[rec.filename]["capture_mode"] == "ir"))
            is_dst.append(X.central_to_utc(local).hour - local.hour in (5, -19))
        thr, acc = best_threshold(pairs)
        split = {}
        for label, want in (("dst", True), ("standard", False)):
            sub = [(e, ir) for (e, ir), d in zip(pairs, is_dst) if d == want]
            split[label] = (best_threshold(sub)[1], len(sub))
        clock_rows.append([name, f"{thr:.1f}°", f"{acc:.4f}", f"{split['dst'][0]:.4f}",
                           f"{split['standard'][0]:.4f}"])
        report.setdefault("clocks", {})[name] = {
            "threshold": thr, "accuracy": acc, "n": len(pairs),
            "accuracy_dst": split["dst"][0], "n_dst": split["dst"][1],
            "accuracy_standard": split["standard"][0], "n_standard": split["standard"][1]}
    md.append("### Which clock? IR-vs-elevation split\n\n" + table(
        ["clock reading", "best IR threshold", "accuracy", "DST period", "standard time"], clock_rows))

    bins = [(-90, -12), (-12, -6), (-6, -3), (-3, 0), (0, 3), (3, 6), (6, 10), (10, 20), (20, 90)]
    bin_rows = []
    for lo, hi in bins:
        sel = [r for r in rows if r["sun_elevation"] is not None and lo <= r["sun_elevation"] < hi]
        n_ir = sum(r["capture_mode"] == "ir" for r in sel)
        bin_rows.append([f"{lo}° – {hi}°", len(sel), n_ir, f"{n_ir / len(sel):.3f}" if sel else "–"])
    report["ir_by_elevation"] = bin_rows
    md.append("### IR share by sun elevation (central clock)\n\n" + table(
        ["sun elevation", "images", "IR", "IR share"], bin_rows))

    cross = Counter((r["light"], r["capture_mode"]) for r in rows)
    report["light_x_mode"] = {f"{a}/{b}": n for (a, b), n in cross.items()}
    md.append("### light x capture_mode\n\n" + table(
        ["light", "ir", "color", "IR share"],
        [[lt, cross[(lt, "ir")], cross[(lt, "color")],
          f"{cross[(lt, 'ir')] / max(1, cross[(lt, 'ir')] + cross[(lt, 'color')]):.3f}"]
         for lt in ("day", "twilight", "night")]))
    report["light_source"] = dict(Counter(r["light_source"] for r in rows))

    # --- season: CSV month vs EXIF month.
    month_agree = sum(r["month"] == r["exif_month"] for r in rows)
    year_agree = sum(r["year"] == r["exif_year"] for r in rows)
    report["season"] = {"csv_vs_exif_month_agree": month_agree, "csv_vs_exif_year_agree": year_agree,
                        "dist": dict(Counter(r["season"] for r in rows))}
    md.append(f"### Season\n\nCSV month = EXIF month on {month_agree}/{len(rows)}; "
              f"year on {year_agree}/{len(rows)}.\n\n" + table(
                  ["season", "images", "antlered", "antlerless adult", "young"],
                  [[s, sum(r["season"] == s for r in rows)]
                   + [sum(r["season"] == s and r["cls3"] == c for r in rows)
                      for c in ("antlered", "antlerless_adult", "young")]
                   for s in ("winter", "spring", "summer", "fall")]))

    # --- deer count from the detector at several thresholds.
    if dets:
        count_rows = []
        report["count"] = {}
        for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            counts = {}
            gt_kept = 0
            for rec in records:
                d = dets[rec.filename]
                counts[rec.filename] = X.count_deer(d["dets"], min_score=thr)
                kept = [b for b in d["dets"] if b[4] >= thr]
                gt = rec.pixel_box((d["w"], d["h"]))
                gt_xyxy = (gt.x0, gt.y0, gt.x1, gt.y1)
                gt_kept += any(X._iou(b, gt_xyxy) >= 0.5 for b in kept)
            dist = Counter(min(c, 4) for c in counts.values())
            trig = defaultdict(list)
            for rec in records:
                trig[rec.trigger].append(counts[rec.filename])
            multi = [v for v in trig.values() if len(v) > 1]
            consistent = sum(len(set(v)) == 1 for v in multi)
            by_cls = {c: [counts[r.filename] for r in records if r.cls3 == c]
                      for c in ("antlered", "antlerless_adult", "young")}
            multi_rate = {c: sum(n > 1 for n in v) / max(1, len(v)) for c, v in by_cls.items()}
            report["count"][thr] = {"dist": {str(k): v for k, v in sorted(dist.items())},
                                    "gt_box_counted": gt_kept, "burst_consistent": consistent,
                                    "bursts": len(multi), "multi_rate_by_class": multi_rate}
            count_rows.append([thr, dist[0], dist[1], dist[2], dist[3], dist[4],
                               f"{gt_kept / len(records):.4f}", f"{consistent}/{len(multi)}",
                               *(f"{multi_rate[c]:.3f}" for c in by_cls)])
        md.append("### Deer count (MDv6 RT-DETR-c, NMS IoU 0.5)\n\n" + table(
            ["min score", "0", "1", "2", "3", "4+", "GT box counted", "burst-consistent",
             ">1 deer: antlered", "antlerless adult", "young"], count_rows))

    times.sort()
    report["ms_per_image"] = {"p50": statistics.median(times), "p95": times[int(0.95 * (len(times) - 1))],
                              "mean": statistics.fmean(times)}
    md.append(f"### Cost\n\n`extras(path, ...)` p50 {report['ms_per_image']['p50']:.1f} ms, "
              f"p95 {report['ms_per_image']['p95']:.1f} ms per image (JPEG open + draft decode + EXIF).")

    (out / "validation.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out / "validation.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
