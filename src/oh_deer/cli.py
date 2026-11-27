"""Command-line entry point: ``oh-deer predict`` and ``oh-deer bench``.

:func:`main` takes an optional ``extension``, a module with ``add_commands(sub)`` and ``run(args)``,
which adds more subcommands to the same ``oh-deer`` command.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from oh_deer import __version__, bench
from oh_deer.data import load_locations

DEFAULT_DETECTOR = "models/mdv6_rtdetr_c"
MODELS_HINT = ("The models are not in git: download kaggle-oh-deer-models.zip from "
               "https://github.com/claycrowell/kaggle-oh-deer/releases/latest and unzip it in the repo folder, "
               "so that models/ sits next to predict.py.")


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _score(text: str) -> float:
    value = float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {value}")
    return value


def build_parser(extension=None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oh-deer",
        description="Predict antlers (antlered/antlerless) and age (adult/young) for deer images.",
    )
    parser.add_argument("--version", action="version", version=f"oh-deer {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="Predict labels for the deer boxes in a folder of images.")
    predict.add_argument("images", help="Folder of images to classify.")
    predict.add_argument("--csv",
                         help="Rows to label: filename + bbox_origin_x/y, bbox_width/height (normalized); "
                              "month and camera_location_seq_no are used when present. Without it, "
                              "every image in the folder is one row and the detector finds the deer.")
    predict.add_argument("--detector",
                         help="Detector folder from scripts/export_mdv6.py (MegaDetector v6), default "
                              f"{DEFAULT_DETECTOR}. It finds the box for rows that have none, and loads only "
                              "when a row needs it.")
    predict.add_argument("--min-score", type=_score, default=None, metavar="S",
                         help="Lowest detector score (0-1) that counts as a deer, default 0.5. Images whose best "
                              "box scores lower are classified as a full frame and flagged in the status column.")
    predict.add_argument("--no-detector", action="store_true",
                         help="Never run the detector: rows without a box are classified as a full frame.")
    predict.add_argument("--model", default="models/dinov2_l448",
                         help="Classifier folder (model.json, ONNX graph, bias.json).")
    predict.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    predict.add_argument("--mirror", choices=("auto", "always", "never"),
                         help="Mirrored second pass: auto (default) only for deer whose call is close, "
                              "always for every deer (twice the model time), or never.")
    predict.add_argument("--batch-size", type=_positive_int, default=8)
    predict.add_argument("--locations", help="Locations CSV (camera lat/lon for the light extra).")
    predict.add_argument("--no-extras", action="store_true", help="Skip the extra per-image predictions.")
    predict.add_argument("-o", "--output", default="predictions.csv", help="CSV file to write.")
    predict.add_argument("--submission", metavar="CSV",
                         help="Also write the competition's submission file (filename, antler_status, age_status; "
                              "one row per image), e.g. submission.csv.")

    bench.add_arguments(
        sub.add_parser("bench", help="Time inference speed, memory and model size (see docs/BENCH.md).")
    )

    if extension is not None:
        extension.add_commands(sub)
    return parser


def device_note(manifest: dict, providers) -> str | None:
    """A warning when the model and the device don't match: the fp16 classifier is for NVIDIA GPUs."""
    if manifest.get("dtype") == "fp16" and "CUDAExecutionProvider" not in providers:
        return ("this is the fp16 GPU model but it is running on the CPU; use --device cuda, "
                "or the fp32 model (models/dinov2_l448) on the CPU")
    return None


def _find(path: str) -> Path:
    """``path`` as given; a relative path that doesn't exist from here is also tried from the repo root,
    so the default model folders work wherever ``predict`` is run from."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    root = Path(__file__).resolve().parents[2] / p
    return root if root.exists() else p


def _predict(args: argparse.Namespace) -> int:
    from oh_deer.onnx_model import OnnxClassifier
    import time

    from oh_deer.predict import (Progress, _box, predict_rows, read_rows, report, rows_from_folder,
                                 write_predictions, write_submission)

    started = time.perf_counter()

    if args.no_detector and args.detector:
        raise ValueError("--detector and --no-detector contradict each other; pass one")
    args.model = str(_find(args.model))
    args.detector = str(_find(args.detector or DEFAULT_DETECTOR))
    if args.no_detector and not args.csv:
        raise ValueError("--no-detector needs --csv with boxes")
    rows = (read_rows(Path(args.csv), boxes_required=args.no_detector) if args.csv
            else rows_from_folder(Path(args.images)))
    need_detector = not args.no_detector and any(_box(r) is None for r in rows)
    if need_detector and not Path(args.detector).exists():
        raise ValueError(f"some rows have no box and there is no detector at {args.detector}; "
                         "pass --detector, or --no-detector to classify those rows as a full frame. "
                         + MODELS_HINT)
    if not Path(args.model).exists():
        raise ValueError(f"no classifier at {args.model}. {MODELS_HINT}")
    classifier = OnnxClassifier(Path(args.model), device=args.device, mirror=args.mirror)
    if note := device_note(classifier.manifest, classifier.providers):
        print(f"oh-deer predict: {note}", file=sys.stderr)
    detector = None
    if need_detector:
        from oh_deer.detect import OnnxDetector

        kwargs = {} if args.min_score is None else {"min_score": args.min_score}
        detector = OnnxDetector(Path(args.detector), device=args.device, **kwargs)
    locations = load_locations(Path(args.locations)) if args.locations else None
    device = "GPU" if any("CUDA" in p for p in classifier.providers) else "CPU"
    what = f"{len(rows)} deer listed in {args.csv}" if args.csv else f"{len(rows)} images in {args.images}"
    print(f"Labeling {what} on the {device}...", file=sys.stderr)
    progress = Progress(len(rows), unit="deer" if args.csv else "images")
    try:
        out = predict_rows(classifier, Path(args.images), rows, with_extras=not args.no_extras,
                           locations=locations, batch_size=args.batch_size, detector=detector,
                           progress=progress, row_numbers=bool(args.csv))
    finally:
        progress.close()
    write_predictions(Path(args.output), out)
    mirrored = (classifier.n_mirrored, classifier.n_crops) if classifier.mirror == "auto" else None
    print(report(out, args.output, time.perf_counter() - started, mirrored))
    if args.submission:
        n = write_submission(Path(args.submission), out)
        print(f"  Submission:   {n} rows -> {args.submission}")
    return 0


def main(argv: list[str] | None = None, extension=None) -> int:
    args = build_parser(extension).parse_args(argv)
    if args.command == "bench":
        return bench.run(args)
    if args.command == "predict":
        try:
            return _predict(args)
        except Exception as exc:  # bad rows are handled per row; this is model or run failure (incl. onnxruntime's)
            print(f"oh-deer predict: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    if extension is not None:
        return extension.run(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
