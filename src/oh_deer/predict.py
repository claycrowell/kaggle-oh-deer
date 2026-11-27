"""``oh-deer predict``: a folder of images plus a CSV of deer boxes in, one labeled row per box out.

Without boxes, a detector (:class:`oh_deer.detect.OnnxDetector`, MegaDetector v6) finds them: rows
whose box is missing get the image's top animal box (``box_source`` is ``detector``), and with no
CSV at all every image in the folder becomes one row.

Each row's box (normalized ``xywh``, the training CSV's ``bbox_*`` columns) is cropped exactly as
training cropped it, run through an exported model (:class:`oh_deer.onnx_model.OnnxClassifier`) and
labeled with the young bias for its month. The month comes from the CSV, else the image's EXIF
timestamp, else the global bias is used; ``month_source`` says which. Extras
(:func:`oh_deer.extras.extras`) are added per row unless switched off. A bad row (unreadable image,
missing box with no detector) is labeled with a fallback and flagged in ``status``/``note``; it never
stops the run.

Needs the onnx extra. No torch.
"""

from __future__ import annotations

import csv
import io
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from PIL import Image, ImageFile

from oh_deer.bias import CLASSES
from oh_deer.crops import crop_box, to_pixel_box

ImageFile.LOAD_TRUNCATED_IMAGES = True  # trail camera JPEGs are sometimes truncated

BOX_COLUMNS = ("bbox_origin_x", "bbox_origin_y", "bbox_width", "bbox_height")
CROP_JPEG_QUALITY = 95  # the model saw crops read back from JPEG at this quality
TRAIN_CROP_SIZE = 448  # crop size when the manifest has no input.crop_size; crops are made at this size,
# then resized to the model's input size (OnnxClassifier.preprocess resizes).
FULL_FRAME = (0.0, 0.0, 1.0, 1.0)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
FALLBACK_LABELS = ("ANTLERLESS", "ADULT")  # the majority class (2,440 of 4,880 training images)


def _missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return str(value).strip().lower() in ("", "nan", "none")


def _float(value) -> float | None:
    """A finite float, else None (missing, unparsable, NaN or inf)."""
    if _missing(value):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _month(value) -> int | None:
    x = _float(value)
    if x is None:
        return None
    month = int(x)
    return month if 1 <= month <= 12 else None


def _box(row: Mapping[str, str]) -> tuple[float, ...] | None:
    """The row's normalized xywh box, or None if a value is missing or the box is empty."""
    box = tuple(_float(row.get(c)) for c in BOX_COLUMNS)
    if any(v is None for v in box) or box[2] <= 0 or box[3] <= 0:
        return None
    return box


def read_rows(path: Path, boxes_required: bool = True) -> list[dict[str, str]]:
    """Input CSV rows. Needs ``filename``, and the ``bbox_*`` columns unless ``boxes_required`` is off
    (a detector fills them in); everything else is optional."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        needed = ("filename", *BOX_COLUMNS) if boxes_required else ("filename",)
        missing = [c for c in needed if c not in (reader.fieldnames or [])]
        if missing:
            hint = "; boxes are required without --detector" if boxes_required else ""
            raise ValueError(f"{path}: missing column(s) {missing}{hint}")
        return list(reader)


def rows_from_folder(images_dir: Path) -> list[dict[str, str]]:
    """One row per image under ``images_dir`` (recursive, sorted), for a run with no CSV."""
    names = sorted(p.relative_to(images_dir).as_posix() for p in images_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not names:
        raise ValueError(f"{images_dir}: no {'/'.join(IMAGE_SUFFIXES)} images")
    return [{"filename": n} for n in names]


def training_crop(image: Image.Image, box_xywh: Sequence[float], size: int, pad: float) -> Image.Image:
    """The crop training saw: padded square, resized, then a JPEG round trip (q95) like the crop cache."""
    crop = crop_box(image, to_pixel_box(box_xywh, "xywh", image.size, normalized=True), size=size, pad=pad)
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=CROP_JPEG_QUALITY)
    buf.seek(0)
    with Image.open(buf) as im:
        return im.convert("RGB")


def exif_month(image: Image.Image) -> int | None:
    from oh_deer.extras import exif_datetime

    when = exif_datetime(image)
    return when.month if when is not None else None


def _warn(index: int | None, name: str, message: str) -> None:
    """One line on stderr per problem row: ``row N (file)`` for CSV input (N is the CSV line), else the file."""
    where = name if index is None else f"row {index + 2} ({name})"
    print(f"{CLEAR_LINE}note: {where}: {message}", file=sys.stderr)


# Wipes a progress line (see :class:`Progress`) before a note is printed over it.
CLEAR_LINE = ""


class Progress:
    """A one-line ``N of M deer done`` counter on stderr, redrawn in place; silent when stderr
    isn't a terminal (logs and pipes stay clean)."""

    def __init__(self, total: int, stream=None, live: bool | None = None, unit: str = "deer"):
        global CLEAR_LINE
        self.total, self.stream, self.unit = total, stream or sys.stderr, unit
        self.live = self.stream.isatty() if live is None else live
        CLEAR_LINE = "\r" + " " * 48 + "\r" if self.live else ""

    def __call__(self, done: int) -> None:
        if self.live:
            print(f"\r  {done} of {self.total} {self.unit} done", end="", file=self.stream, flush=True)

    def close(self) -> None:
        global CLEAR_LINE
        if self.live:
            print(CLEAR_LINE, end="", file=self.stream, flush=True)
        CLEAR_LINE = ""


def _load(images_dir: Path, name: str, row: Mapping[str, str], n_boxes: int, with_extras: bool,
          locations: Mapping[int, Mapping] | None, detector=None, csv_boxes: Sequence = ()):
    """Decode one image, read its EXIF month, detect its deer (when ``detector`` is given) and work out
    its extras.

    With a detector, the deer not already covered by ``csv_boxes`` (the image's own boxes) become the
    image's candidate boxes, best first. When the image has no CSV box at all, ``deer_count`` comes from
    the detections, and is at least 1 when a box was found; if the detector failed it is left empty.
    Returns ``(image, exif month, candidate boxes or None, extras or None, note)``; raises if the image
    is unreadable."""
    from oh_deer.detect import distinct_boxes
    from oh_deer.extras import extras

    with Image.open(images_dir / name) as im:
        im.load()
        image = im.copy()
    notes = []
    detection = candidates = None
    if detector is not None:
        try:
            detection = detector.detect([image.convert("RGB")])[0]
            candidates = distinct_boxes(detection, image.width, image.height, exclude=csv_boxes)
        except Exception as e:  # fall back to the whole frame rather than lose the row
            notes.append(f"detector failed: {e}")
    boxless = not csv_boxes
    extra = None
    if with_extras:
        loc_id = _float(row.get("camera_location_seq_no"))
        loc = locations.get(int(loc_id)) if locations and loc_id is not None else None
        dets = detection.dets if boxless and detection is not None else None
        try:
            extra = extras(image, {**row, "n_boxes": n_boxes}, location=loc, detections=dets)
        except Exception as e:  # extras are a bonus; never lose the labels over them
            notes.append(f"extras failed: {e}")
        if extra is not None and boxless and detector is not None:
            if detection is None:  # the detector failed: no count, rather than one made up from rows
                extra["deer_count"], extra["count_source"] = None, "none"
            elif candidates and not extra.get("deer_count"):
                extra["deer_count"] = 1  # a weak (score < count threshold) box was still used as the deer
    return image, exif_month(image), candidates, extra, "; ".join(notes)


def predict_rows(classifier, images_dir: Path, rows: Sequence[Mapping[str, str]], *, with_extras: bool = True,
                 locations: Mapping[int, Mapping] | None = None, batch_size: int = 8, detector=None,
                 progress=None, row_numbers: bool = True) -> list[dict]:
    """Label every row. Rows keep their order; input columns pass through, predictions are appended.

    A row with no usable box gets a box from ``detector``, written into its ``bbox_*`` columns with
    ``box_source=detector`` and ``det_score``; the detector runs only on images that need it. The
    first boxless row of an image gets the best-scoring deer, the next one the next deer, and deer
    already boxed in the CSV are skipped.

    One bad row never stops the run. ``status`` is ``ok``; ``full_frame`` when the row has no box and
    none was detected (the whole image is classified instead); or ``error`` when the image can't be
    read, which gets :data:`FALLBACK_LABELS`. ``note`` says why. Only errors are also logged to stderr
    (as ``row N (file)`` with ``row_numbers``, else by file name); full-frame rows are counted in
    :func:`report` instead, since a folder can have many empty frames. ``progress``, if given, is called with
    the number of rows finished so far.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    size = classifier.manifest["input"].get("crop_size", TRAIN_CROP_SIZE)
    pad = classifier.manifest["input"].get("crop_pad", 0.15)
    n_boxes = Counter(row["filename"] for row in rows)
    needs_box = {row["filename"] for row in rows if _box(row) is None}
    csv_boxes: dict[str, list] = {}
    for row in rows:
        if (b := _box(row)) is not None:
            csv_boxes.setdefault(row["filename"], []).append(b)
    taken: Counter = Counter()  # boxless rows of each image so far; the n-th one takes the n-th deer
    out: list[dict] = []
    crops, months, pending = [], [], []
    cache: dict[str, tuple[Image.Image, int | None, dict | None, str] | Exception] = {}
    finished = 0

    def done(n: int) -> None:
        nonlocal finished
        finished += n
        if progress is not None:
            progress(finished)

    for i, row in enumerate(rows):
        where = i if row_numbers else None
        name = row["filename"]
        if name not in cache:
            cache.clear()  # rows are usually grouped by image; keep one decoded image in memory
            try:
                cache[name] = _load(images_dir, name, row, n_boxes[name], with_extras, locations,
                                    detector=detector if name in needs_box else None,
                                    csv_boxes=csv_boxes.get(name, ()))
            except Exception as e:
                cache[name] = e
        loaded = cache[name]
        csv_month = _month(row.get("month"))
        crop, status, note, found = None, "ok", "", {}
        if isinstance(loaded, Exception):
            note = f"image unreadable: {loaded}"
        else:
            image, month_exif, candidates, extra, note = loaded
            box, found["box_source"] = _box(row), "csv"
            k = taken[name] if box is None else 0
            if box is None:
                taken[name] += 1
            if box is None and candidates and k < len(candidates):
                box, score = candidates[k]
                found = {"box_source": "detector", "det_score": round(score, 4),
                         **{c: round(v, 6) for c, v in zip(BOX_COLUMNS, box)}}
            elif box is None:
                why = ("box missing or empty" if candidates is None
                       else "no deer detected" if k == 0 else "more boxless rows than detected deer")
                box, status, note = FULL_FRAME, "full_frame", "; ".join(filter(None, [why, note]))
                found["box_source"] = "full_frame"
            try:
                crop = training_crop(image, box, size, pad)
            except Exception as e:
                note = f"crop failed: {e}"
        if crop is None:
            _warn(where, name, f"{note}; fallback labels")
            antler, age = FALLBACK_LABELS
            out.append({**row, "antler_status": antler, "age_status": age, "status": "error", "note": note,
                        "month_used": csv_month, "month_source": "csv" if csv_month else "none"})
            done(1)
            continue
        crops.append(crop)
        month, source = (csv_month, "csv") if csv_month else (month_exif, "exif") if month_exif else (None, "none")
        months.append(month)
        rec = {**row, **found, "status": status, "note": note, "month_used": month, "month_source": source,
               **({} if extra is None else extra)}
        out.append(rec)
        pending.append(rec)
        if len(crops) >= batch_size * 8:
            _flush(classifier, crops, months, pending, batch_size, done)
    _flush(classifier, crops, months, pending, batch_size, done)
    return out


def _flush(classifier, crops: list, months: list, pending: list[dict], batch_size: int, done=None) -> None:
    """Classify the pending crops a batch at a time, fill in their rows, and report each batch to ``done``."""
    for start in range(0, len(crops), batch_size):
        chunk, chunk_months = crops[start:start + batch_size], months[start:start + batch_size]
        proba = classifier.predict_proba(chunk, batch_size=batch_size, months=chunk_months)
        labels = classifier.labels(proba, chunk_months)
        for rec, p, (antler, age) in zip(pending[start:start + batch_size], proba, labels, strict=True):
            rec["antler_status"], rec["age_status"] = antler, age
            for c, v in zip(CLASSES, p):
                rec[f"p_{c}"] = round(float(v), 5)
        if done is not None:
            done(len(chunk))
    crops.clear()
    months.clear()
    pending.clear()


def write_predictions(path: Path, rows: Sequence[Mapping]) -> None:
    lead = ["filename", "antler_status", "age_status"]
    cols = lead + [c for c in dict.fromkeys(k for r in rows for k in r) if c not in lead]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


SUBMISSION_COLUMNS = ("filename", "antler_status", "age_status")


def write_submission(path: Path, rows: Sequence[Mapping]) -> int:
    """The competition's ``submission.csv``: exactly ``filename,antler_status,age_status``, one row per image
    (the first row of an image with several), in input order. Returns the number of rows written."""
    seen: dict[str, Mapping] = {}
    for r in rows:
        seen.setdefault(r["filename"], r)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(SUBMISSION_COLUMNS)
        w.writerows([r[c] for c in SUBMISSION_COLUMNS] for r in seen.values())
    return len(seen)


LABEL_NAMES = {("ANTLERED", "ADULT"): "antlered adult", ("ANTLERLESS", "ADULT"): "antlerless adult",
               ("ANTLERLESS", "YOUNG"): "young", ("ANTLERED", "YOUNG"): "antlered young"}


def _duration(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    return f"{m} min {s} s" if m else f"{seconds:.1f} s"


def report(rows: Sequence[Mapping], output: Path | str, seconds: float | None = None,
           mirrored: tuple[int, int] | None = None) -> str:
    """The end-of-run summary ``predict`` prints: counts per label, where boxes and months came from,
    and any problem rows (details are in the CSV's ``status``/``note`` columns)."""
    ok = [r for r in rows if r.get("status") != "error"]
    deer = [r for r in ok if r.get("status") != "full_frame"]  # full-frame rows are a whole-image guess
    images = len({r["filename"] for r in rows})
    head = f"Labeled {len(deer)} deer in {images} image{'s' * (images != 1)}"
    if seconds is not None and rows:
        unit = "image" if images == len(rows) else "row"
        head += f" in {_duration(seconds)} ({seconds / len(rows):.1f} s per {unit})"
    lines = [f"{head}. Results: {output}", ""]
    labels = Counter((r["antler_status"], r["age_status"]) for r in deer)
    width = max([len(v) for v in LABEL_NAMES.values()])
    for key, name in LABEL_NAMES.items():
        if labels[key] or key != ("ANTLERED", "YOUNG"):
            lines.append(f"  {name:<{width}}  {labels[key]:>5}")
    lines.append("")

    def parts(counts: Counter, names: Mapping[str, str]) -> str:
        return ", ".join(f"{counts[k]} {v}" for k, v in names.items() if counts[k])

    boxes = Counter(r.get("box_source", "none") for r in ok)
    lines.append("  Deer boxes:   " + parts(boxes, {"csv": "from your CSV", "detector": "found by the detector",
                                                      "full_frame": "with no deer found (whole image used)"}))
    months = Counter(r.get("month_source", "none") for r in ok)
    lines.append("  Month:        " + parts(months, {"csv": "from your CSV", "exif": "from the photo timestamp",
                                                      "none": "unknown (no season adjustment)"}))
    if mirrored is not None and mirrored[1]:
        lines.append(f"  Close calls:  {mirrored[0]} of {mirrored[1]} deer got a second, mirrored look")
    errors = sum(r.get("status") == "error" for r in rows)
    full = boxes["full_frame"]
    problems = [f"{errors} image{'s' * (errors != 1)} could not be read (given default labels)"] if errors else []
    if full:
        problems.append(f"{full} with no deer detected")
    lines.append("  Problems:     " + ("; ".join(problems) + ". See the status and note columns."
                                       if problems else "none"))
    return "\n".join(lines)
