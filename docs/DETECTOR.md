# Detector

When an input row has no box, or there is no CSV at all, `predict` finds the deer with
**MegaDetector v6 RT-DETR-c** and uses its top-scoring animal box. Rows that already have a box keep
it.

## Why MegaDetector v6

The competition's boxes look like MegaDetector output: one box per image, with `bbox_confidence` in
0.950–0.992. On all 4,880 training images, the shipped ONNX MDv6 RT-DETR-c's top animal box agrees with the
given box:

| | IoU ≥ 0.5 | IoU ≥ 0.75 | IoU ≥ 0.9 | median IoU |
|---|---|---|---|---|
| MDv6 RT-DETR-c | 99.75% | 99.57% | 97.77% | 0.984 |

- It is just as good on infrared night frames (99.77%) and day frames (99.74%).
- All 12 misses are multi-deer frames, where the given box is the detector's *second* box, also at
  high confidence.
- 3.4% of frames have more than one deer at score ≥ 0.5. In 93% of those, the given box is MDv6's top
  box.
- Classifying detector crops instead of the given-box crops costs no measurable accuracy: with every
  box removed, the classifier's score on images it was not trained on matched its score with the
  given boxes to within 0.001.

## How it runs

- `scripts/export_mdv6.py` exports the model to ONNX once, including its postprocessor (top 300
  queries). `predict` then needs only onnxruntime: no torch and no PytorchWildlife, which pulls in AGPL
  code.
- Preprocessing: a bilinear resize of the whole frame to 640x640, scaled to [0, 1].
- **Selection:** the top-scoring `animal` box with score ≥ 0.5 (`--min-score`), clipped to the frame.
  With no such box, the row is classified as a full frame and flagged (`status` = `full_frame`).
  Every one of the 4,880 training images has an animal box at 0.5 or more, so the default loses none
  of them. On a real camera, empty frames (wind, vehicles, people) usually score lower. Lower it to
  catch distant or half-hidden deer, at the cost of more false boxes. If several rows of one image have no box,
  they take distinct deer in score order. Deer the CSV already boxes are skipped.
- **Deer count:** the animal boxes with score ≥ 0.5, after overlap suppression (IoU 0.5), and at
  least 1 when a box was used. It is used when none of the image's rows has its own box.
- **Export parity**, torch vs ONNX Runtime: max |Δscore| 3.3e-6, and top-1 boxes within 1e-4 px.
- **Speed:** 165 ms per image p50 on CPU (decode excluded). See [BENCH.md](BENCH.md).

`scripts/validate_detector.py` reproduces the box agreement on the training images.

## Licenses

- Weights: `MDV6-apa-rtdetr-c` from [Zenodo 15398270](https://zenodo.org/records/15398270), CC-BY-4.0.
- Code: RT-DETRv2 (lyuwenyu), Apache-2.0, as vendored in PytorchWildlife (MIT). It is used only for
  the export.
