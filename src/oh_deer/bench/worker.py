"""Measure one (backend, device) config. Runs in its own process.

``python -m oh_deer.bench.worker CONFIG.json RESULT.json``

A fresh process per config keeps peak RAM and VRAM honest: nothing a previous backend
allocated or imported is counted against the next one.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from oh_deer.bench.stats import peak_rss_bytes, summarize

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class Skip(Exception):
    """The config can't run on this machine (missing library, no GPU, ...)."""


def decode(path: str, size: int) -> np.ndarray:
    """Read an image and turn it into a normalized CHW float32 array."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (x - MEAN) / STD


class GpuMemorySampler:
    """Polls GPU memory in a thread and keeps the peak.

    Prefers this process's own usage from NVML (``method = "nvml-process"``). Windows WDDM
    drivers don't report per-process usage, so there it falls back to the whole device's
    usage above the starting level (``"nvml-device-delta"``). That fallback is rough: other
    programs using the GPU leak into it. Needs ``nvidia-ml-py``; reports ``None`` without it.
    """

    def __init__(self, index: int = 0, interval_s: float = 0.005) -> None:
        self.interval_s = interval_s
        self.method: str | None = None
        self._pid = os.getpid()
        self._proc_peak: int | None = None
        self._dev_base = self._dev_peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            self._nvml = None

    def _sample(self) -> None:
        nvml, h = self._nvml, self._handle
        self._dev_peak = max(self._dev_peak, nvml.nvmlDeviceGetMemoryInfo(h).used)
        try:
            procs = nvml.nvmlDeviceGetComputeRunningProcesses(h)
        except nvml.NVMLError:
            return
        for proc in procs:
            if proc.pid == self._pid and isinstance(proc.usedGpuMemory, int):
                self._proc_peak = max(self._proc_peak or 0, proc.usedGpuMemory)

    def start(self) -> GpuMemorySampler:
        if self._nvml is not None:
            self._dev_base = self._dev_peak = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def stop(self) -> int | None:
        if self._thread is None:
            return None
        self._stop.set()
        self._thread.join()
        self._sample()
        if self._proc_peak is not None:
            self.method = "nvml-process"
            return self._proc_peak
        self.method = "nvml-device-delta"
        return self._dev_peak - self._dev_base


def load_torch(cfg: dict):
    try:
        import torch
    except ImportError as exc:
        raise Skip("torch is not installed") from exc
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise Skip("torch reports no CUDA device")
    if cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    device = torch.device(cfg["device"])
    t0 = time.perf_counter()
    models = [torch.jit.load(cfg["torch_model"], map_location=device).eval()
              for _ in range(cfg.get("ensemble", 1))]
    load_s = time.perf_counter() - t0

    def infer(batch: np.ndarray):
        with torch.inference_mode():
            x = torch.from_numpy(batch).to(device)
            # Copying the outputs back to the host also waits for the GPU to finish.
            return average([[o.cpu().numpy() for o in _as_list(m(x))] for m in models])

    info = {
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "params": sum(p.numel() for p in models[0].parameters()),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return infer, load_s, info, cfg["torch_model"]


def load_onnx(cfg: dict):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise Skip("onnxruntime is not installed") from exc
    if cfg["device"] == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise Skip("CUDAExecutionProvider unavailable (install onnxruntime-gpu)")
        if hasattr(ort, "preload_dlls"):
            # Loads CUDA/cuDNN from the nvidia-* wheels: pip install "onnxruntime-gpu[cuda,cudnn]".
            ort.preload_dlls()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    if cfg.get("threads"):
        opts.intra_op_num_threads = cfg["threads"]
    t0 = time.perf_counter()
    sessions = [ort.InferenceSession(cfg["onnx_model"], sess_options=opts, providers=providers)
                for _ in range(cfg.get("ensemble", 1))]
    load_s = time.perf_counter() - t0
    active = sessions[0].get_providers()[0]
    if cfg["device"] == "cuda" and active != "CUDAExecutionProvider":
        raise Skip(f"ONNX Runtime fell back to {active}")
    inp = sessions[0].get_inputs()[0]
    dtype = np.float16 if inp.type == "tensor(float16)" else np.float32

    def infer(batch: np.ndarray):
        feed = {inp.name: batch.astype(dtype, copy=False)}
        return average([s.run(None, feed) for s in sessions])

    info = {"onnxruntime_version": ort.__version__, "provider": active, "input_type": inp.type}
    if cfg.get("threads"):
        info["threads"] = cfg["threads"]
    return infer, load_s, info, cfg["onnx_model"]


LOADERS = {"torch": load_torch, "onnx": load_onnx}


def _as_list(out) -> list:
    return list(out) if isinstance(out, (list, tuple)) else [out]


def average(outputs: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Mean of each output across ensemble members (a no-op for one member)."""
    if len(outputs) == 1:
        return outputs[0]
    return [np.mean([member[i] for member in outputs], axis=0) for i in range(len(outputs[0]))]


def model_size_bytes(path: str) -> int:
    """Size of the model file plus any ONNX external-data file next to it."""
    p = Path(path)
    total = p.stat().st_size
    for extra in (p.with_suffix(p.suffix + ".data"), p.with_suffix(".data")):
        if extra.exists():
            total += extra.stat().st_size
    return total


def measure(cfg: dict) -> dict:
    if not cfg[f"{cfg['backend']}_model"]:
        raise Skip(f"no --{cfg['backend']}-model given")
    images: list[str] = cfg["images"]
    size, bs, passes = cfg["input_size"], cfg["batch_size"], cfg["passes"]
    sampler = GpuMemorySampler().start() if cfg["device"] == "cuda" else None

    t0 = time.perf_counter()
    infer, load_s, info, model_path = LOADERS[cfg["backend"]](cfg)
    startup_s = time.perf_counter() - t0

    # Warm up every shape we time (batch of 1, batch of bs, and the last partial batch):
    # lazy init, cuDNN autotune.
    first = decode(images[0], size)
    for n in sorted({1, bs, len(images) % bs} - {0}):
        for _ in range(cfg["warmup"]):
            infer(np.stack([first] * n))

    # Latency: one image at a time, decode + infer, as a user running on a folder sees it.
    lat_ms, dec_ms, inf_ms = [], [], []
    for _ in range(passes):
        for path in images:
            a = time.perf_counter()
            x = decode(path, size)[None]
            b = time.perf_counter()
            infer(x)
            c = time.perf_counter()
            lat_ms.append((c - a) * 1e3)
            dec_ms.append((b - a) * 1e3)
            inf_ms.append((c - b) * 1e3)

    # Throughput: batches of bs. Decode is single-threaded here, as in the simplest predict loop.
    n_done, infer_s = 0, 0.0
    t_tp = time.perf_counter()
    for _ in range(passes):
        for i in range(0, len(images), bs):
            batch = np.stack([decode(p, size) for p in images[i : i + bs]])
            a = time.perf_counter()
            infer(batch)
            infer_s += time.perf_counter() - a
            n_done += len(batch)
    total_s = time.perf_counter() - t_tp

    result = {
        "status": "ok",
        "model_path": model_path,
        "model_size_bytes": model_size_bytes(model_path) * cfg.get("ensemble", 1),
        "ensemble": cfg.get("ensemble", 1),
        "startup_s": round(startup_s, 3),
        "load_s": round(load_s, 3),
        "latency_ms": summarize(lat_ms),
        "decode_ms": summarize(dec_ms),
        "infer_ms": summarize(inf_ms),
        "throughput_ips": round(n_done / total_s, 2),
        "infer_throughput_ips": round(n_done / infer_s, 2),
        "images_timed": n_done,
        "peak_rss_bytes": peak_rss_bytes(),
        "peak_vram_bytes": None,
        **info,
    }
    if sampler:
        result["nvml_vram_bytes"] = sampler.stop()
        result["nvml_vram_method"] = sampler.method
        result["peak_vram_bytes"] = result["nvml_vram_bytes"]
        result["vram_method"] = sampler.method
    if cfg["device"] == "cuda" and cfg["backend"] == "torch":
        import torch

        # torch's own allocator peak is exact for torch (it excludes the ~0.3-0.5 GB CUDA
        # context), so it beats a device-wide delta when that's all NVML can give us.
        result["torch_cuda_max_reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["torch_cuda_max_allocated_bytes"] = torch.cuda.max_memory_allocated()
        if result.get("vram_method") != "nvml-process":
            result["peak_vram_bytes"] = result["torch_cuda_max_reserved_bytes"]
            result["vram_method"] = "torch-reserved"
    return result


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg_path, out_path = Path(argv[0]), Path(argv[1])
    cfg = json.loads(cfg_path.read_text())
    base = {"backend": cfg["backend"], "device": cfg["device"], "batch_size": cfg["batch_size"],
            "ensemble": cfg.get("ensemble", 1)}
    try:
        result = {**base, **measure(cfg)}
    except Skip as exc:
        result = {**base, "status": "skipped", "reason": str(exc)}
    except Exception as exc:  # report, don't crash the whole bench
        result = {
            **base,
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    result["python"] = platform.python_version()
    out_path.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
