# Speed and efficiency benchmark

Inference speed (15 points) and efficiency (10 points) are judged on the inference path.
`oh-deer bench` measures that path the same way every time, so models can be compared by their
JSON results rather than by impressions.

## Install and run

```bash
uv sync --extra bench
# For ONNX Runtime on an NVIDIA GPU, swap the CPU wheel for the GPU one plus its CUDA runtime:
pip uninstall -y onnxruntime && pip install "onnxruntime-gpu[cuda,cudnn]"

oh-deer bench --synthetic 64                 # built-in dummy model, generated 1920x1080 JPEGs
oh-deer bench --images path/to/train/images  # real frames (never test images)
oh-deer bench --images imgs --torch-model model.pt --onnx-model model.onnx --devices cpu
```

Each run prints a table and writes JSON to `runs/bench/bench-<UTC time>.json` (git-ignored), or
to the path given with `-o`.

| Flag | Default | Meaning |
|---|---|---|
| `--images DIR` / `--synthetic N` | (one is required) | Images to time |
| `--backends` | `torch,onnx` | Which runtimes |
| `--devices` | `cpu,cuda` | Unavailable devices are reported as `skipped`, not errors |
| `--torch-model` | dummy | TorchScript file (`torch.jit.save`) |
| `--onnx-model` | dummy | ONNX file. Its first input must take an `N×3×S×S` float32 batch |
| `--input-size` | 448 | Square input side S |
| `--batch-size` | 16 | Batch size for the throughput pass |
| `--passes` | 3 | Passes over the image set |
| `--warmup` | 3 | Untimed calls per input shape before timing |
| `--threads` | library default | CPU threads for torch / ONNX Runtime |
| `--ensemble K` | 1 | Load K copies of the model and average their outputs, so speed, RAM and size match a ensemble of K models |

If you pass only one of `--torch-model` and `--onnx-model`, the other backend is skipped. It
does not fall back to the dummy, because that would put a dummy row next to the real model.

## What is measured

Each (backend, device) pair runs in its **own Python process**, so one backend's imports and
allocations never count against the next. Per pair:

| JSON field | Meaning |
|---|---|
| `latency_ms` | p50/p95/mean/min/max per image at batch 1: decode + resize + normalize + infer, outputs copied to the host. This is what a user running `predict` on a folder waits for |
| `decode_ms`, `infer_ms` | The same latency split into its two parts |
| `throughput_ips` | Images/s at `--batch-size`, including single-threaded decode |
| `infer_throughput_ips` | Images/s for the model calls alone in that pass |
| `startup_s`, `load_s` | Import the runtime and load the model, and load alone |
| `peak_rss_bytes` | Peak resident memory of the worker process (Windows peak working set, `ru_maxrss` elsewhere) |
| `peak_vram_bytes`, `vram_method` | See below |
| `model_size_bytes` | Model file on disk, plus any ONNX external-data file |
| `params` | Parameter count (torch only) |

`meta` records the machine, versions, git SHA and arguments.

**VRAM.** `vram_method` says where the number came from:

- `nvml-process`: this process's own usage, from NVML. This is exact. Linux drivers provide it.
- `torch-reserved`: `torch.cuda.max_memory_reserved()`. This is exact for torch's allocator but
  excludes the CUDA context (about 0.3–0.5 GB).
- `nvml-device-delta`: how much the whole GPU's usage grew during the run. Windows WDDM drivers
  don't report per-process usage, so ONNX Runtime on Windows gets only this. Other programs
  using the GPU leak into it. The table marks it with `~`.


## Results

CPU and GPU timings for the shipped classifier and detector, and for `predict` end to end, are
added here once the release models are frozen.
