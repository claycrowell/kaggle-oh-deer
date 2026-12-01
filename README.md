# kaggle-oh-deer

Our tool for the Kaggle hackathon [Snapshot WI: Oh Deer](https://www.kaggle.com/competitions/snapshot-wi-oh-deer)
(UW–Madison ML+X with the Wisconsin DNR's Snapshot Wisconsin). For each deer in a trail camera image it predicts:

- **Antlers:** `ANTLERED` or `ANTLERLESS`
- **Age:** `ADULT` or `YOUNG`

It also predicts, for every image:

- **Capture mode:** infrared or color
- **Light:** day, twilight or night
- **Deer count**
- **Season**

It runs on CPU with ONNX Runtime. There's no torch, and a GPU is optional.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). There is no install step: the first `uv run` builds the exact
locked environment in `.venv`, without touching your system Python.

```bash
git clone https://github.com/claycrowell/kaggle-oh-deer && cd kaggle-oh-deer
# The models (1.2 GB) are in the latest GitHub release, not in git. Download and unzip them here:
curl -LO https://github.com/claycrowell/kaggle-oh-deer/releases/latest/download/kaggle-oh-deer-models.zip
unzip kaggle-oh-deer-models.zip
#   -> models/dinov2_l448/     classifier (model.json, ONNX graph, bias.json)
#   -> models/mdv6_rtdetr_c/   deer detector (detector.json, ONNX graph)
uv run predict.py path/to/images -o predictions.csv
```

On Windows, use `tar -xf kaggle-oh-deer-models.zip` instead of `unzip`. Unzip from the repo folder:
double-clicking the zip in a file browser usually extracts it into your Downloads folder instead.

That's all: the detector finds the deer in each image and the classifier labels it.

### Reproduce our competition submission

With the competition data unzipped in `data/`:

```bash
uv run predict.py data/Snapshot_WI-Oh_Deer_Photos_Test/Deer \
  --csv data/Snapshot_WI-Oh_Deer_test-v1u.csv \
  --locations data/Snapshot_WI-Oh_Deer_locs-v2.csv \
  -o test_predictions.csv --submission submission.csv
```

This writes `submission.csv` (`filename,antler_status,age_status`, one row per image). On a MacBook Air
(M5) CPU it takes about 20 minutes for the 1,410 images. Add `--device cuda` after the GPU setup below for about
3 minutes. Every machine we tried gave a byte-identical file.

### With a CSV

```bash
uv run predict.py path/to/images --csv rows.csv -o predictions.csv
```

`rows.csv` has one row per deer: `filename`, plus the competition's normalized box columns
`bbox_origin_x`, `bbox_origin_y`, `bbox_width` and `bbox_height`. A row without a box gets one from the
detector. `month` and `camera_location_seq_no` are used when present. The month falls back to the
image's EXIF timestamp. `--locations` takes the competition's locations CSV (camera latitude and
longitude, for the light prediction).

### Output

`--submission submission.csv` also writes the competition's submission file: exactly `filename`,
`antler_status` and `age_status`, one row per image.

The main output keeps every input column and adds:

| column | meaning |
|---|---|
| `antler_status`, `age_status` | the labels |
| `p_antlered`, `p_antlerless_adult`, `p_young` | class probabilities |
| `box_source`, `det_score` | `csv`, `detector` or `full_frame`, plus the detector's score |
| `capture_mode`, `light`, `light_source`, `sun_elevation`, `datetime`, `deer_count`, `count_source`, `season` | the extras ([docs/EXTRAS.md](docs/EXTRAS.md)) |
| `month_used`, `month_source` | the month behind the season-aware decision, and where it came from (`csv`, `exif`, `none`) |
| `status`, `note` | `ok`, `full_frame` (no box and no deer detected, so the whole image was classified) or `error` (unreadable image, majority-class labels) |

A bad row never stops the run. It is flagged in `status`/`note` and logged to stderr.

### GPU

```bash
uv sync                                   # build the environment first (a fresh clone has none)
uv pip uninstall onnxruntime
uv pip install "onnxruntime-gpu[cuda,cudnn]"
uv run --no-sync predict.py path/to/images --device cuda -o predictions.csv
```

`--no-sync` keeps `uv` from putting the CPU build back. The first line of output says whether it runs
on the GPU or the CPU.

Install only one ONNX Runtime package. With both installed, the CPU one wins and CUDA silently
goes missing.

**Faster on a GPU:** the release also has `kaggle-oh-deer-models-fp16.zip` (608 MB), a half-precision
copy of the same classifier. Unzip it at the repo root, which gives `models/dinov2_l448_fp16/`, and run:

```bash
uv run --no-sync predict.py path/to/images --device cuda --model models/dinov2_l448_fp16 -o predictions.csv
```

On an RTX 2080 Ti, mirroring every deer, it took 0.12 s per deer instead of 0.25 s. It gave the same
labels as the default model on all 200 rows we compared (see [docs/BENCH.md](docs/BENCH.md)). It is for
NVIDIA GPUs only; on the CPU, use the default model.

### Docker (CPU)

```bash
docker build -t oh-deer .
docker run --rm -v "$PWD/images:/data" oh-deer /data -o /data/predictions.csv
```

## How it works

1. **Find the deer.** Use the box from the CSV, or MegaDetector v6 (RT-DETR-c, exported to ONNX) takes its
   top animal box. A box needs a score of at least 0.5 (`--min-score`); an image with none is flagged as
   having no deer. See [docs/DETECTOR.md](docs/DETECTOR.md).
2. **Crop.** A padded square crop around the box, from the full-resolution frame.
3. **Classify.** A fine-tuned DINOv2 ViT-L/14 at 448 px scores three classes: antlered adult,
   antlerless adult and young. When the call is close (about 1 deer in 6), the crop's mirror image is
   scored too and the two are averaged. On photos the model was not trained on, that gave the same
   labels as mirroring every deer in about half the CPU time (2.1 vs 4.3 s per deer).
   `--mirror always` mirrors every deer; `--mirror never` mirrors none.
4. **Decide.** The young class has a season-aware decision threshold (`bias.json`), which uses the
   image's month when known.
5. **Extras.** These come from the pixels, the EXIF timestamp, the sun position and the detections.

The training code is not part of this repository.

## Develop

```bash
uv run pytest                                  # tests (synthetic images; no competition data needed)
uv run --extra bench oh-deer bench --synthetic 64   # speed, memory and model size, see docs/BENCH.md
```

## Rules we hold ourselves to

- No person or AI assistant looked at or labeled the competition's test images; only the tool itself
  processed them (competition rule 4b).
- Every dependency and set of weights is permissively licensed and allows commercial use. There is no
  AGPL, NC or share-alike code or weights.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Credits

- Detector weights: MegaDetector v6 `MDV6-apa-rtdetr-c` from Microsoft AI for Good
  ([Zenodo 15398270](https://zenodo.org/records/15398270)), CC-BY-4.0. Model code: RT-DETRv2 by
  lyuwenyu, Apache-2.0, as vendored in PytorchWildlife (MIT). We use it only for the ONNX export.
- Classifier backbone: [DINOv2](https://github.com/facebookresearch/dinov2) (Meta), Apache-2.0.
- Data: Snapshot Wisconsin, Wisconsin Department of Natural Resources.
