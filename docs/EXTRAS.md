# Extras: capture mode, light, deer count, season

`oh_deer.extras.extras(image_or_path, row, location=None, detections=None)` returns the same
keys for every image, with `None` where a value can't be derived. A missing, empty or NaN field
in `row` counts as absent, and an unreadable EXIF block gives `datetime = None` instead of an error.

| key | values | source |
|---|---|---|
| `capture_mode` | `ir` / `color` | Pixels. IR night frames are stored as RGB with R = G = B |
| `light` | `day` / `twilight` / `night` | Sun elevation from the EXIF time (see `light_source`) |
| `light_source` | `sun` / `sun_centroid` / `capture_mode_override` / `capture_mode` | Where `light` came from, below |
| `sun_elevation` | degrees | NOAA solar calculator (public domain, no new dependency) |
| `datetime` | ISO local time | EXIF `DateTimeOriginal`, else `DateTime` |
| `deer_count` | int | Detector output (`count_source = detector`), else the row's boxes (`boxes`) |
| `count_source` | `detector` / `boxes` | |
| `season` | `winter` / `spring` / `summer` / `fall` | Meteorological season from the row's month, else EXIF |

`light_source`:

- `sun`: sun elevation at the camera location (`location` argument or the row's `lat`/`lon`).
- `sun_centroid`: no location, so the Wisconsin centroid (44.6N, 89.9W) is used. Every camera
  is within 3.3° of sun elevation of it, and day/night flips on 1.3% of minutes over a year,
  all within about 20 min of sunrise or sunset.
- `capture_mode_override`: the pixels clearly contradict the sun, so the pixels win. IR with the
  sun above 10° gives `night`, and colour with the sun below -10° gives `day`. A frame is either
  from a wrong clock or a scene dark enough to trigger IR.
- `capture_mode`: no timestamp, so IR gives `night` and colour gives `day`.

Twilight is civil twilight: sun between 0° and -6°. Camera clocks are read as US Central time
with DST (see below).

## Validation on the training set

All 4,880 training images, numbers only (nothing is displayed). Reproduce with:

```bash
uv run python scripts/validate_extras.py --detections runs/detect/mdv6_rtdetr_c.jsonl -o runs/extras
```

The detections file comes from `scripts/detect_mdv6.py` (MDv6 RT-DETR-c).
Below is the script's `validation.md` output from that run, with camera locations given, so
`light_source` is `sun` on 4,809 frames and `capture_mode_override` on 71 (1.5%).

### Channel difference histogram

| mean channel diff (0-255) | images |
|---|---|
| 0 – 0.5 | 2563 |
| 0.5 – 1 | 0 |
| 1 – 2 | 0 |
| 2 – 3 | 1 |
| 3 – 5 | 10 |
| 5 – 10 | 147 |
| 10 – 20 | 661 |
| 20 – ∞ | 1498 |

### Which clock? IR-vs-elevation split

| clock reading | best IR threshold | accuracy | DST period | standard time |
|---|---|---|---|---|
| central (CST/CDT) | 3.0° | 0.9303 | 0.9322 | 0.9337 |
| CST all year | -0.4° | 0.9027 | 0.8930 | 0.9337 |
| CDT all year | 1.2° | 0.9303 | 0.9322 | 0.9292 |

### IR share by sun elevation (central clock)

| sun elevation | images | IR | IR share |
|---|---|---|---|
| -90° – -12° | 1749 | 1743 | 0.997 |
| -12° – -6° | 295 | 278 | 0.942 |
| -6° – -3° | 140 | 124 | 0.886 |
| -3° – 0° | 188 | 148 | 0.787 |
| 0° – 3° | 174 | 90 | 0.517 |
| 3° – 6° | 163 | 53 | 0.325 |
| 6° – 10° | 255 | 63 | 0.247 |
| 10° – 20° | 519 | 36 | 0.069 |
| 20° – 90° | 1397 | 28 | 0.020 |

### light x capture_mode

| light | ir | color | IR share |
|---|---|---|---|
| day | 205 | 2243 | 0.084 |
| twilight | 270 | 58 | 0.823 |
| night | 2088 | 16 | 0.992 |

### Season

CSV month = EXIF month on 4880/4880; year on 4880/4880.

| season | images | antlered | antlerless adult | young |
|---|---|---|---|---|
| winter | 740 | 165 | 515 | 60 |
| spring | 841 | 83 | 718 | 40 |
| summer | 1466 | 348 | 466 | 652 |
| fall | 1833 | 868 | 741 | 224 |

### Deer count (MDv6 RT-DETR-c, NMS IoU 0.5)

| min score | 0 | 1 | 2 | 3 | 4+ | GT box counted | burst-consistent | >1 deer: antlered | antlerless adult | young |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 0 | 4521 | 288 | 55 | 16 | 1.0000 | 119/128 | 0.056 | 0.079 | 0.086 |
| 0.4 | 0 | 4656 | 183 | 36 | 5 | 1.0000 | 123/128 | 0.027 | 0.052 | 0.060 |
| 0.5 | 0 | 4713 | 143 | 21 | 3 | 0.9998 | 124/128 | 0.018 | 0.038 | 0.049 |
| 0.6 | 0 | 4745 | 116 | 18 | 1 | 0.9998 | 126/128 | 0.014 | 0.030 | 0.043 |
| 0.7 | 2 | 4775 | 89 | 14 | 0 | 0.9996 | 126/128 | 0.010 | 0.023 | 0.033 |
| 0.8 | 6 | 4794 | 70 | 10 | 0 | 0.9988 | 127/128 | 0.007 | 0.016 | 0.032 |

### Cost

`extras(path, ...)` p50 12.7 ms, p95 20.8 ms per image (JPEG open + draft decode + EXIF).

## Reading the tables

- **IR detection is clean.** Channel difference is bimodal: 2,563 images under 0.5 and the next
  one at 2-3, so the 2.0 threshold has a wide margin.
- **Camera clocks are US Central with DST.** Over all frames, central and CDT-all-year tie
  (0.930), because a fitted threshold can absorb a fixed 1 h shift. Fitted within each period,
  the central reading is the only one that is best in both. In DST months (3,552 frames) it
  scores 0.932 against 0.893 for CST, and in standard time (1,328 frames) 0.934 against 0.929
  for CDT. The winter margin is small, about 6 frames.
- **light vs IR disagrees mostly near the horizon.** Cameras switch to IR on their own light
  sensor, not the sun, so IR share falls from 0.89 at -6° to -3° down to 0.33 at 3° to 6°.
  After the override, 8.4% of `day` frames are still IR (sun 0-10°, canopy, overcast).
- **deer_count needs a detector.** The competition CSV has one box per image, so a box count is
  always 1. With MDv6 at score >= 0.5 the GT box is counted on 99.98% of images and 124 of 128
  bursts agree on the count. Young deer appear most often in multi-deer frames (fawn + doe).
- **Season** agrees between CSV month and EXIF month on 4,880 / 4,880 images.
- **Cost** was measured while an ONNX scoring job had the CPU busy. The idle figure was about 8 ms.
