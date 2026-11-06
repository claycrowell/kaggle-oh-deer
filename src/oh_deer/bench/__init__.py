"""``oh-deer bench``: speed and efficiency numbers for the judged inference path.

The parent process only uses the stdlib and Pillow. Model export and every
(backend, device) measurement run in child processes; see ``worker.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from oh_deer import __version__
from oh_deer.bench.stats import human_bytes

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
BACKENDS = ("torch", "onnx")
DEVICES = ("cpu", "cuda")
WORKER_TIMEOUT_S = 900


def list_images(folder: Path) -> list[Path]:
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f"oh-deer bench: no .jpg/.jpeg/.png images in {folder}")
    return images


def make_synthetic_images(
    folder: Path, count: int, size: tuple[int, int] = (1920, 1080), seed: int = 0
) -> list[Path]:
    """Write ``count`` smooth random JPEGs, roughly as costly to decode as camera frames."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    paths = []
    for i in range(count):
        small = Image.frombytes("RGB", (32, 18), rng.randbytes(32 * 18 * 3))
        path = folder / f"synthetic_{i:04d}.jpg"
        small.resize(size, Image.BICUBIC).save(path, quality=90)
        paths.append(path)
    return paths


def _csv(choices: tuple[str, ...]):
    def parse(value: str) -> list[str]:
        items = [v.strip() for v in value.split(",") if v.strip()]
        bad = [v for v in items if v not in choices]
        if bad or not items:
            raise argparse.ArgumentTypeError(f"choose from {','.join(choices)}; got {value!r}")
        return items

    return parse


def add_arguments(parser: argparse.ArgumentParser) -> None:
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path, help="Folder of images to time (not test images).")
    src.add_argument("--synthetic", type=int, metavar="N", help="Time N generated 1920x1080 JPEGs.")
    parser.add_argument("--backends", type=_csv(BACKENDS), default=list(BACKENDS),
                        help="Comma-separated: torch,onnx (default: both).")
    parser.add_argument("--devices", type=_csv(DEVICES), default=list(DEVICES),
                        help="Comma-separated: cpu,cuda (default: both; unavailable ones are skipped).")
    parser.add_argument("--torch-model", type=Path,
                        help="TorchScript file. Default: export the built-in dummy model.")
    parser.add_argument("--onnx-model", type=Path,
                        help="ONNX file. Default: export the built-in dummy model.")
    parser.add_argument("--ensemble", type=int, default=1, metavar="K",
                        help="Average K models per image: K sessions of the given model, so speed, "
                             "memory and size match an ensemble of K models (default 1).")
    parser.add_argument("--input-size", type=int, default=448, help="Square model input (default 448).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for throughput (default 16).")
    parser.add_argument("--passes", type=int, default=3, help="Passes over the images (default 3).")
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up calls per shape (default 3).")
    parser.add_argument("--threads", type=int, help="CPU threads for torch/ONNX Runtime (default: library's).")
    parser.add_argument("-o", "--output", type=Path,
                        help="JSON results file. Default: runs/bench/bench-<UTC time>.json")


def _run_child(args: list[str]) -> subprocess.CompletedProcess:
    # UTF-8 so a library printing emoji to a Windows pipe can't crash the child.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=WORKER_TIMEOUT_S, env=env,
    )


def _export_dummy(out_dir: Path, input_size: int) -> dict:
    proc = _run_child(["-m", "oh_deer.bench.dummy", str(out_dir), "--input-size", str(input_size)])
    info_path = out_dir / "models.json"
    if proc.returncode != 0 or not info_path.exists():
        raise SystemExit(
            "oh-deer bench: exporting the dummy model failed (needs torch, onnx, onnxscript):\n"
            + proc.stderr[-2000:]
        )
    return json.loads(info_path.read_text())


def _run_worker(cfg: dict, work: Path) -> dict:
    name = f"{cfg['backend']}-{cfg['device']}"
    cfg_path, out_path = work / f"{name}.cfg.json", work / f"{name}.result.json"
    cfg_path.write_text(json.dumps(cfg))
    try:
        proc = _run_child(["-m", "oh_deer.bench.worker", str(cfg_path), str(out_path)])
    except subprocess.TimeoutExpired:
        return {"backend": cfg["backend"], "device": cfg["device"], "status": "error",
                "reason": f"worker timed out after {WORKER_TIMEOUT_S} s"}
    if out_path.exists():
        return json.loads(out_path.read_text())
    return {"backend": cfg["backend"], "device": cfg["device"], "status": "error",
            "reason": f"worker exited {proc.returncode}: {proc.stderr[-2000:]}"}


def _git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=Path(__file__).parent, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def run_bench(args: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory(prefix="oh-deer-bench-") as tmp:
        work = Path(tmp)
        if args.synthetic is not None:
            if args.synthetic < 1:
                raise SystemExit("oh-deer bench: --synthetic needs at least 1 image")
            images = make_synthetic_images(work / "images", args.synthetic)
            image_source = f"synthetic:{args.synthetic}x1920x1080"
        else:
            images = list_images(args.images)
            image_source = str(args.images)

        # With no model given, time the built-in dummy. With one given, backends that have no
        # model are skipped rather than silently timing the dummy next to the real model.
        models = {"torch_model": args.torch_model, "onnx_model": args.onnx_model}
        dummy = None
        if args.torch_model is None and args.onnx_model is None:
            dummy = _export_dummy(work / "models", args.input_size)
            models = {k: Path(dummy[k]) for k in models}

        results = []
        for backend in args.backends:
            for device in args.devices:
                cfg = {
                    "backend": backend, "device": device,
                    "torch_model": str(models["torch_model"]) if models["torch_model"] else None,
                    "onnx_model": str(models["onnx_model"]) if models["onnx_model"] else None,
                    "images": [str(p) for p in images], "input_size": args.input_size,
                    "batch_size": args.batch_size, "passes": args.passes,
                    "warmup": args.warmup, "threads": args.threads, "ensemble": args.ensemble,
                }
                results.append(_run_worker(cfg, work))

    # Temp-dir paths are meaningless once it is gone; keep only the file name.
    for r in results:
        if dummy and r.get("model_path"):
            r["model_path"] = Path(r["model_path"]).name

    return {
        "meta": {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "oh_deer_version": __version__,
            "git_sha": _git_sha(),
            "model": "dummy" if dummy else "user",
            "dummy_params": dummy["params"] if dummy else None,
            "images": image_source,
            "image_count": len(images),
            "input_size": args.input_size,
            "ensemble": args.ensemble,
            "batch_size": args.batch_size,
            "passes": args.passes,
            "warmup": args.warmup,
            "threads": args.threads,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "results": results,
    }


def format_table(report: dict) -> str:
    head = ("backend", "device", "models", "img/s", "infer img/s", "p50 ms", "p95 ms",
            "peak RAM", "peak VRAM", "model")
    rows = [head]
    notes = []
    rough = False
    for r in report["results"]:
        if r["status"] != "ok":
            notes.append(f"{r['backend']}/{r['device']}: {r['status']} ({r.get('reason')})")
            continue
        vram = human_bytes(r["peak_vram_bytes"])
        if r.get("vram_method") == "nvml-device-delta":
            vram, rough = vram + " ~", True
        rows.append((
            r["backend"], r["device"], str(r.get("ensemble", 1)), f"{r['throughput_ips']:.1f}",
            f"{r['infer_throughput_ips']:.1f}", f"{r['latency_ms']['p50']:.1f}",
            f"{r['latency_ms']['p95']:.1f}", human_bytes(r["peak_rss_bytes"]),
            vram, human_bytes(r["model_size_bytes"]),
        ))
    widths = [max(len(row[i]) for row in rows) for i in range(len(head))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    if rough:
        notes.append("~ VRAM is the whole GPU's growth during the run; other programs add noise.")
    return "\n".join(lines + notes)


def run(args: argparse.Namespace) -> int:
    if args.ensemble < 1:
        raise SystemExit("oh-deer bench: --ensemble needs at least 1 model")
    t0 = time.perf_counter()
    report = run_bench(args)
    report["meta"]["wall_s"] = round(time.perf_counter() - t0, 2)
    out = args.output or Path("runs") / "bench" / (
        "bench-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(format_table(report))
    print(f"\nWrote {out}")
    return 0 if any(r["status"] == "ok" for r in report["results"]) else 1
