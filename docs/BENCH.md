# Speed and efficiency benchmark

Speed (up to 10 points, self-reported as the total seconds to predict the final dataset) and
efficiency (up to 10 points) are judged on the inference path.
`oh-deer bench` measures that path the same way every time, so models can be compared by their
JSON results rather than by impressions.

## Install and run

```bash
uv sync --extra bench
# For ONNX Runtime on an NVIDIA GPU, swap the CPU wheel for the GPU one plus its CUDA runtime:
uv pip uninstall onnxruntime && uv pip install "onnxruntime-gpu[cuda,cudnn]"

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
| `--ensemble K` | 1 | Load K copies of the model and average their outputs, so speed, RAM and size match an ensemble of K models |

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


## Results: shipped classifier, 2026-11-03

These results are for v1.0, which mirrored every deer. Since v1.1, `predict` mirrors only close calls
by default; see [Selective mirror (v1.1)](#selective-mirror-v11-2026-11-12) below.

The model is the shipped DINOv2-L/14 classifier at 448 px: `dinov2_l448.onnx`, 1.22 GB, with mirrored-image averaging on
(`hflip_tta: true` in `model.json`), which is what `predict` ran by default in v1.0. We also measured three
variants made from the same weights. They are **not shipped**:

- **fp32, no hflip:** the same file with `hflip_tta: false`, so one forward pass per deer instead of two.
- **fp16:** exported in half precision from the same weights, 608 MB. It runs on the GPU only. It passed
  the same parity check as the fp32 file: the largest probability difference was 0.0006 on 32 crops.
- **int8:** ONNX Runtime's int8 quantization with per-tensor weights, 311 MB, for CPU.

Machine: AMD Ryzen 9 3900X (12 cores, 24 threads), RTX 2080 Ti 11 GB (driver 610.88), Windows 11,
Python 3.14.3, ONNX Runtime 1.31.0. The machine was otherwise idle.

### `predict` end to end

`oh-deer predict` ran on real competition frames (never test images) with a CSV that gives the
year, month and location. Each row is one deer.

- **GPU:** 200 rows.
- **CPU:** the first 100 of those rows.
- **"With box":** the CSV gives the deer box.
- **"No box":** the box columns were removed, so MegaDetector v6 finds the deer first.

Times are wall-clock for the whole command divided by the number of rows. They include Python
startup, model loading, JPEG decoding, cropping, the extras and writing the CSV, so they are what a
user actually waits for.

| device | model | hflip | box | s per deer | deer per s | labels same as shipped default |
|---|---|---|---|---|---|---|
| CPU | **fp32 (shipped)** | **on** | CSV | **4.00** | 0.25 | (reference) |
| CPU | fp32 | off | CSV | 2.04 | 0.49 | 99/100 |
| CPU | int8 | on | CSV | 3.10 | 0.32 | 97/100 |
| CPU | fp32 (shipped) | on | detector | 4.24 | 0.24 | 98/100 |
| GPU | **fp32 (shipped)** | **on** | CSV | **0.253** | 4.0 | (reference) |
| GPU | fp32 | off | CSV | 0.152 | 6.6 | 198/200 |
| GPU | fp16 | on | CSV | 0.118 | 8.5 | 200/200 |
| GPU | fp16 | off | CSV | 0.082 | 12.2 | 198/200 |
| GPU | fp32 (shipped) | on | detector | 0.295 | 3.4 | 198/200 |
| GPU | fp16 | on | detector | 0.156 | 6.4 | 197/200 |

The last column compares each run's antler and age labels with the shipped default on the same
device. CPU and GPU fp32 with hflip gave identical labels on all 100 shared rows, with a largest
probability difference below 0.0001.

### Model only (`oh-deer bench`)

The model alone was timed on 32 real frames with the classifier's ONNX file:

- **Latency:** one image at a time, without hflip, so one forward pass. Decode is the JPEG
  decode plus resize.
- **Throughput:** batch 8 on CPU, batch 16 on GPU. That pass also includes decoding.

```bash
oh-deer bench --images bench_images32 --onnx-model models/dinov2_l448/dinov2_l448.onnx --devices cpu --batch-size 8 --passes 1
oh-deer bench --images bench_images32 --onnx-model dinov2_l448.fp16.onnx --devices cuda
```

| device | model | on disk | p50 ms | p95 ms | infer p50 ms | decode p50 ms | img/s | img/s (model only) | peak RAM | peak VRAM | load s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU | **fp32 (shipped)** | 1.22 GB | 1,667 | 1,764 | 1,638 | 28 | 0.57 | 0.57 | 4.27 GB | – | 2.2 |
| CPU | int8 | 311 MB | 1,621 | 1,653 | 1,595 | 26 | 0.60 | 0.61 | 1.72 GB | – | 1.0 |
| GPU | **fp32 (shipped)** | 1.22 GB | 113 | 122 | 90 | 23 | 8.7 | 10.9 | 1.69 GB | ~9.8 GB | 1.9 |
| GPU | fp16 | 608 MB | 60 | 63 | 38 | 22 | 18.7 | 32.9 | 1.11 GB | ~5.5 GB | 1.5 |

The detector, MegaDetector v6 (RT-DETR-c), is a separate 80 MB ONNX file, `mdv6_rtdetr_c.onnx`.
It loads only when a row has no box.

### What this tells us

1. **The shipped default takes about 4 s per deer on a desktop CPU and 0.25 s on a GPU.** About half
   of that is the second, mirrored pass: turning hflip off halves the time on both devices and
   changed 1–2 labels in 100.
2. **No GPU is needed, and RAM is the main requirement.** On CPU the classifier peaks at about
   4.3 GB of RAM.
3. **On the GPU, fp16 is about 2× faster and gave the same labels.** End to end it was 0.118 vs
   0.253 s per deer with hflip, with the same labels on all 200 rows and the largest probability
   difference 0.0016. It also halves the file to 608 MB.
4. **On the CPU, int8 saves memory but not model time.** Model-only latency is 1.62 vs 1.67 s,
   with 311 MB on disk vs 1.22 GB and 1.7 vs 4.3 GB of RAM. End to end, int8 took 3.10 vs 4.00 s
   per deer. That gap is bigger than the model-only bench explains, and we have not tracked it
   down, so treat the bench row as the controlled number. int8 changed 3 of 100 labels.
5. **Finding the box costs little.** The detector adds about 0.04 s per deer on the GPU and 0.24 s
   on the CPU, including loading it once.
6. **GPU VRAM numbers are rough.** Windows reports only whole-GPU growth (the `~`). That includes
   ONNX Runtime's memory arena, which grows to fit batch 16. It is not the model's minimum.


## Selective mirror (v1.1), 2026-11-12

Averaging each crop with its mirror image improves accuracy slightly, but it runs the model twice.
The mirror only matters when the call is close. So since v1.1, `predict --mirror auto` (the
default) runs the mirrored pass only when the top two classes are less than 1.5 apart in log
probability, after the season-aware young threshold. `--mirror always` is the v1.0 behavior, and
`--mirror never` skips the mirror.

Same machine as above, with ONNX Runtime 1.31.1 on the GPU. The times are end-to-end `predict`
wall clock per deer, measured the same way as above. The rows were photos the classifier had not
been trained on, because on its own training photos it is more confident and mirrors fewer deer.
The GPU run covered all of those photos, and the CPU run the first 100 of them.

| device | `--mirror` | deer mirrored | s per deer | labels same as `always` |
|---|---|---|---|---|
| CPU | always (v1.0) | 100% | 4.31 | (reference) |
| CPU | **auto (default)** | **14%** | **2.10** | **100/100** |
| CPU | never | 0% | 2.28 | 100/100 |
| GPU | always (v1.0) | 100% | 0.214 | (reference) |
| GPU | **auto (default)** | **17%** | **0.140** | **all** |
| GPU | never | 0% | 0.122 | 98.7% |

- **`auto` gave the same labels as `always` on every photo, on both devices,** at about half the CPU
  time and two thirds of the GPU time. `never` changed 1.3% of labels on the GPU, and lowered the
  competition's macro F1 by 0.007.
- On the CPU, `never` came out slower than `auto`. That is run-to-run noise, about 10%, and the
  two are within it.
- **On the shipped model's own training photos,** `auto` mirrored 10% of 4,880 deer on the GPU and
  gave the same labels as `always` on all of them. It took 0.15 vs 0.24 s per deer. On the CPU, it
  took 2.46 vs 4.73 s per deer over 100 photos, with the same labels.

### No box: the detector finds the deer (v1.1), 2026-11-16

Same photos and settings as the table above, with `--mirror auto`, but with the box columns removed
from the CSV, so MegaDetector v6 finds each deer before it is classified.

| device | box | s per deer | labels same as with the CSV box |
|---|---|---|---|
| CPU | CSV | 2.10 | (reference) |
| CPU | **detector** | **2.73** | 98/100 |
| GPU | CSV | 0.140 | (reference) |
| GPU | **detector** | **0.228** | 98.9% |

- **Finding the box costs about 0.6 s per deer on the CPU and 0.09 s on the GPU,** including loading
  the detector once. That is more than the v1.0 table's +0.24 s and +0.04 s, which were measured on
  different rows (the shipped model's training photos). These newer numbers are the ones to plan on.
- **The competition score is unchanged:** detector boxes scored the same as the CSV boxes, within
  0.001 on the competition's macro F1.

### macOS on Apple Silicon (v1.1), 2026-11-20

A MacBook Air (13-inch, Apple M5, 24 GB, macOS Tahoe 26.7.3) ran `uv run predict.py <folder>` on the
CPU with the stock locked environment. The 61 photos came from the owner's own trail camera, not
from the competition. There was no CSV, so every box came from the detector.

| machine | photos | deer mirrored (`auto`) | s per deer |
|---|---|---|---|
| MacBook Air, M5 (CPU) | 61, own camera | 67% | **1.3** |
| Ryzen 9 3900X (CPU), table above | 100, competition | 12% | 2.73 |

- **The laptop was about twice as fast as the desktop CPU,** even though it mirrored far more deer.
  On competition photos, where far fewer deer get the mirrored pass, it should be faster still.
- **The high mirror rate is about the photos, not the Mac.** On a camera the model wasn't trained
  on, more calls are close, so more deer get the second pass.

## Final dataset (v1.1), 2026-11-27 to 2026-12-01

The competition's scoring set: 1,410 images, with a CSV giving every row a box, the month and the
camera location, so the detector never loads. One `predict` run per machine, timed for the whole
command, using the stock settings plus `--locations` and `--submission`:

```bash
time uv run predict.py Snapshot_WI-Oh_Deer_Photos_Test/Deer --csv Snapshot_WI-Oh_Deer_test-v1u.csv \
    --locations Snapshot_WI-Oh_Deer_locs-v2.csv -o test_predictions.csv --submission submission.csv
```

| machine | device | total | per image |
|---|---|---|---|
| **MacBook Air 13-inch, Apple M5, 24 GB, macOS Tahoe 26.7.3** | **CPU** | **1,195 s (19 min 54 s)** | **0.85 s** |
| Ryzen 9 3900X, 12 cores, Windows 11 | CPU | 3,716 s (61 min 54 s) | 2.6 s |
| Ryzen 9 3900X + RTX 2080 Ti | **GPU** (`--device cuda`), fresh clone per the README | **198 s (3 min 18 s)** | **0.14 s** |
| Ryzen 9 3900X + RTX 2080 Ti | GPU, an earlier run (onnxruntime-gpu 1.31.1) | 271 s | 0.19 s |

- **All four `submission.csv` files are byte-identical.** Between the Mac and the desktop CPU, the
  largest probability difference was 0.00001.
- `--mirror auto` gave 191 of the 1,410 deer (14%) a mirrored second pass.
- The desktop CPU ran at 2.6 s per image here against 2.1 s in the v1.1 table above. That table timed
  100 images on an otherwise idle machine; this was a single long run.
