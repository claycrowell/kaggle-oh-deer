import csv
import random

import pytest
from PIL import Image

from oh_deer import predict as P
from oh_deer.bias import CLASSES, CLS3_PAIRS
from oh_deer.cli import main
from oh_deer.crops import CropRequest, build_crop_cache, to_pixel_box


def _image(path, stamp: str | None = "2024:06:21 12:30:00", seed=0, size=(320, 240)):
    rng = random.Random(seed)
    im = Image.frombytes("RGB", (16, 12), rng.randbytes(16 * 12 * 3)).resize(size, Image.BICUBIC)
    exif = Image.Exif()
    if stamp:
        exif[306] = stamp
    im.save(path, quality=90, exif=exif)
    return path


def _row(name, month="", box=("0.25", "0.2", "0.4", "0.5"), **extra):
    return {"filename": name, "month": month, **dict(zip(P.BOX_COLUMNS, box)), **extra}


class FakeClassifier:
    """Stands in for OnnxClassifier: proba from the crop's mean red, labels by plain argmax."""

    size = 32
    manifest = {"input": {"crop_pad": 0.15, "crop_size": 32}}

    def __init__(self):
        self.seen_months = []
        self.proba_months = []

    def predict_proba(self, images, batch_size=8, months=None):
        import numpy as np

        self.proba_months.extend(months)
        out = []
        for im in images:
            assert im.size == (self.size, self.size)
            r = float(np.asarray(im)[..., 0].mean()) / 255.0
            out.append([r, (1 - r) / 2, (1 - r) / 2])
        return np.asarray(out, dtype=np.float32)

    def labels(self, proba, months=None):
        self.seen_months.extend(months)
        return [CLS3_PAIRS[CLASSES[int(p.argmax())]] for p in proba]


def test_read_rows_needs_boxes(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("filename,month\na.jpg,7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bbox_origin_x"):
        P.read_rows(path)


def test_month_parsing():
    assert P._month("7") == 7
    assert P._month("7.0") == 7
    assert P._month(7.0) == 7
    for bad in (None, "", "nan", float("nan"), "13", "0"):
        assert P._month(bad) is None


def test_training_crop_matches_crop_cache(tmp_path):
    """predict must see the same pixels training read back from the crop cache."""
    src = _image(tmp_path / "a.jpg")
    box_xywh = (0.25, 0.2, 0.4, 0.5)
    with Image.open(src) as im:
        im.load()
        live = P.training_crop(im, box_xywh, size=64, pad=0.15)
        box = to_pixel_box(box_xywh, "xywh", im.size, normalized=True)
    [cached] = build_crop_cache([CropRequest("a", src, box)], tmp_path / "cache", size=64, pad=0.15)
    with Image.open(cached) as im:
        assert im.convert("RGB").tobytes() == live.tobytes()


def test_predict_rows_month_sources_and_order(tmp_path):
    _image(tmp_path / "a.jpg", stamp="2024:06:21 12:30:00", seed=1)
    _image(tmp_path / "b.jpg", stamp=None, seed=2)
    rows = [_row("a.jpg", month="9"), _row("a.jpg", box=("0.5", "0.5", "0.2", "0.2")),
            _row("b.jpg"), _row("b.jpg", month="12.0")]
    clf = FakeClassifier()
    out = P.predict_rows(clf, tmp_path, rows, batch_size=1)
    assert [r["filename"] for r in out] == ["a.jpg", "a.jpg", "b.jpg", "b.jpg"]
    assert [(r["month_used"], r["month_source"]) for r in out] == [(9, "csv"), (6, "exif"), (None, "none"), (12, "csv")]
    assert clf.seen_months == [9, 6, None, 12]
    assert clf.proba_months == [9, 6, None, 12]  # the mirror check sees the same months
    for r in out:
        assert (r["antler_status"], r["age_status"]) in CLS3_PAIRS.values()
        assert abs(sum(r[f"p_{c}"] for c in CLASSES) - 1) < 1e-4
        assert {"capture_mode", "light", "season"} <= set(r)


def test_predict_rows_without_extras(tmp_path):
    _image(tmp_path / "a.jpg")
    out = P.predict_rows(FakeClassifier(), tmp_path, [_row("a.jpg")], with_extras=False)
    assert "capture_mode" not in out[0] and out[0]["month_source"] == "exif"


def test_write_predictions_leads_with_labels(tmp_path):
    rows = [{"month": 7, "filename": "a.jpg", "age_status": "YOUNG", "antler_status": "ANTLERLESS", "x": 1},
            {"filename": "b.jpg", "antler_status": "ANTLERED", "age_status": "ADULT", "y": 2}]
    path = tmp_path / "out" / "p.csv"
    P.write_predictions(path, rows)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames[:3] == ["filename", "antler_status", "age_status"]
        assert {"month", "x", "y"} <= set(reader.fieldnames)
        assert [r["filename"] for r in reader] == ["a.jpg", "b.jpg"]


def test_cli_predict_reports_missing_model(tmp_path, capsys):
    rows = tmp_path / "rows.csv"
    rows.write_text("filename," + ",".join(P.BOX_COLUMNS) + "\na.jpg,0,0,1,1\n", encoding="utf-8")
    rc = main(["predict", str(tmp_path), "--csv", str(rows), "--model", str(tmp_path / "nope")])
    assert rc == 1
    assert "oh-deer predict" in capsys.readouterr().err


def test_bad_rows_never_stop_the_run(tmp_path, capsys):
    _image(tmp_path / "a.jpg", seed=3)
    (tmp_path / "broken.jpg").write_bytes(b"not a jpeg")
    rows = [_row("a.jpg", month="July"),
            _row("missing.jpg", month="10"),
            _row("broken.jpg"),
            _row("a.jpg", box=("0.1", "", "0.2", "0.2")),
            _row("a.jpg", box=("0.1", "nan", "0.2", "0.2"), month="inf"),
            _row("a.jpg", box=("0.1", "0.1", "0", "0.2")),
            {"filename": "a.jpg", "bbox_origin_x": "0.1", "bbox_origin_y": None, "bbox_width": None,
             "bbox_height": None}]  # a short CSV line
    out = P.predict_rows(FakeClassifier(), tmp_path, rows, batch_size=2)
    assert [r["status"] for r in out] == ["ok", "error", "error", "full_frame", "full_frame", "full_frame",
                                          "full_frame"]
    assert out[0]["month_source"] == "exif"  # "July" is not a month number
    assert out[1]["month_used"] == 10 and out[1]["month_source"] == "csv"
    for r in out:
        assert (r["antler_status"], r["age_status"]) in CLS3_PAIRS.values()
    for r in out[1:3]:
        assert (r["antler_status"], r["age_status"]) == P.FALLBACK_LABELS and "p_young" not in r
    err = capsys.readouterr().err
    assert "row 3 (missing.jpg): image unreadable" in err and "row 4 (broken.jpg)" in err
    assert "row 5 (a.jpg)" not in err  # full-frame rows are counted in the report, not logged one by one


def test_unordered_rows_keep_their_own_probabilities(tmp_path):
    _image(tmp_path / "a.jpg", seed=4)
    _image(tmp_path / "b.jpg", seed=5)
    rows = [_row("a.jpg"), _row("b.jpg"), _row("a.jpg"), _row("missing.jpg"), _row("b.jpg")]
    batched = P.predict_rows(FakeClassifier(), tmp_path, rows, batch_size=1)
    single = [P.predict_rows(FakeClassifier(), tmp_path, [r])[0] for r in rows]
    assert [r.get("p_antlered") for r in batched] == [r.get("p_antlered") for r in single]


def test_deer_count_uses_rows_per_image(tmp_path):
    _image(tmp_path / "a.jpg")
    _image(tmp_path / "b.jpg", seed=6)
    rows = [_row("a.jpg"), _row("a.jpg", box=("0.5", "0.5", "0.2", "0.2")), _row("b.jpg")]
    out = P.predict_rows(FakeClassifier(), tmp_path, rows)
    assert [r["deer_count"] for r in out] == [2, 2, 1]


def test_cli_predict_rejects_nonpositive_batch_size(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["predict", str(tmp_path), "--csv", "rows.csv", "--batch-size", "0"])
    assert exc.value.code == 2


SECOND_DEER = ((0.7, 0.7, 0.2, 0.2), 0.8)


class FakeDetector:
    """Stands in for OnnxDetector's model: fixed raw animal boxes (normalized xywh, score) per image,
    turned into a Detection by the real :func:`oh_deer.detect.select`. ``fail`` makes it raise."""

    def __init__(self, box=(0.1, 0.2, 0.3, 0.4), score=0.9, second=False, deer=None, fail=False, min_score=0.5):
        self.deer = deer if deer is not None else ([] if box is None else [(box, score)] + ([SECOND_DEER] if second else []))
        self.fail, self.calls, self.min_score = fail, [], min_score

    def detect(self, images):
        from oh_deer.detect import select

        if self.fail:
            raise RuntimeError("CUDA out of memory")
        out = []
        for im in images:
            self.calls.append(im.size)
            w, h = im.size
            boxes = [[x * w, y * h, (x + bw) * w, (y + bh) * h] for (x, y, bw, bh), _ in self.deer]
            out.append(select([0] * len(self.deer), boxes, [sc for _, sc in self.deer], w, h, self.min_score))
        return out


def test_read_rows_without_boxes_when_a_detector_fills_them(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("filename,month\na.jpg,7\n", encoding="utf-8")
    assert P.read_rows(path, boxes_required=False) == [{"filename": "a.jpg", "month": "7"}]
    with pytest.raises(ValueError, match="filename"):
        (tmp_path / "bad.csv").write_text("name\na.jpg\n", encoding="utf-8")
        P.read_rows(tmp_path / "bad.csv", boxes_required=False)


def test_rows_from_folder_lists_images_recursively(tmp_path):
    _image(tmp_path / "b.jpg")
    (tmp_path / "sub").mkdir()
    _image(tmp_path / "sub" / "a.JPG")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert P.rows_from_folder(tmp_path) == [{"filename": "b.jpg"}, {"filename": "sub/a.JPG"}]
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no .jpg"):
        P.rows_from_folder(tmp_path / "empty")


def test_detector_box_fills_rows_without_one(tmp_path):
    _image(tmp_path / "a.jpg", seed=7)
    _image(tmp_path / "b.jpg", seed=8)
    det = FakeDetector(box=(0.25, 0.2, 0.4, 0.5))
    rows = [{"filename": "a.jpg", "month": "7"}, _row("b.jpg")]
    out = P.predict_rows(FakeClassifier(), tmp_path, rows, detector=det)
    assert len(det.calls) == 1  # b.jpg has its own box; the detector only runs where it's needed
    assert out[0]["box_source"] == "detector" and out[0]["status"] == "ok" and out[0]["det_score"] == 0.9
    assert [out[0][c] for c in P.BOX_COLUMNS] == [0.25, 0.2, 0.4, 0.5]
    assert out[1]["box_source"] == "csv" and "det_score" not in out[1]
    # The detected box crops exactly like the same box given in the CSV.
    same = P.predict_rows(FakeClassifier(), tmp_path, [_row("a.jpg", month="7")])[0]
    assert out[0]["p_antlered"] == same["p_antlered"]


def test_no_detection_classifies_the_whole_frame(tmp_path, capsys):
    _image(tmp_path / "a.jpg")
    out = P.predict_rows(FakeClassifier(), tmp_path, [{"filename": "a.jpg"}], detector=FakeDetector(box=None))
    assert out[0]["status"] == "full_frame" and out[0]["box_source"] == "full_frame"
    assert "no deer detected" in out[0]["note"] and "no deer detected" not in capsys.readouterr().err


def test_deer_count_comes_from_detections_when_no_row_has_a_box(tmp_path):
    _image(tmp_path / "a.jpg")
    _image(tmp_path / "b.jpg", seed=9)
    rows = [{"filename": "a.jpg"}, _row("b.jpg")]
    out = P.predict_rows(FakeClassifier(), tmp_path, rows, detector=FakeDetector(second=True))
    assert (out[0]["deer_count"], out[0]["count_source"]) == (2, "detector")
    assert (out[1]["deer_count"], out[1]["count_source"]) == (1, "boxes")


def test_boxless_rows_of_one_image_take_different_deer(tmp_path):
    _image(tmp_path / "b.jpg", seed=10)
    rows = [{"filename": "b.jpg"}, {"filename": "b.jpg"}, {"filename": "b.jpg"}]
    out = P.predict_rows(FakeClassifier(), tmp_path, rows, detector=FakeDetector(second=True))
    assert [r[P.BOX_COLUMNS[0]] for r in out[:2]] == [0.1, 0.7]  # best deer first, then the next
    assert [r["det_score"] for r in out[:2]] == [0.9, 0.8]
    assert out[2]["status"] == "full_frame" and "more boxless rows than detected deer" in out[2]["note"]
    assert [r["deer_count"] for r in out] == [2, 2, 2]


def test_detector_skips_deer_the_csv_already_boxes(tmp_path):
    _image(tmp_path / "c.jpg", seed=11)
    boxed = _row("c.jpg", box=("0.1", "0.2", "0.3", "0.4"))  # the detector's top deer
    out = P.predict_rows(FakeClassifier(), tmp_path, [boxed, {"filename": "c.jpg"}], detector=FakeDetector(second=True))
    assert out[0]["box_source"] == "csv"
    assert out[1]["box_source"] == "detector" and out[1][P.BOX_COLUMNS[0]] == 0.7
    only = P.predict_rows(FakeClassifier(), tmp_path, [boxed, {"filename": "c.jpg"}], detector=FakeDetector())
    assert only[1]["status"] == "full_frame" and "no deer detected" in only[1]["note"]


def test_weak_detection_still_counts_one_deer(tmp_path):
    _image(tmp_path / "a.jpg")
    out = P.predict_rows(FakeClassifier(), tmp_path, [{"filename": "a.jpg"}],
                         detector=FakeDetector(score=0.3, min_score=0.2))
    assert out[0]["box_source"] == "detector" and out[0]["det_score"] == 0.3
    assert (out[0]["deer_count"], out[0]["count_source"]) == (1, "detector")


def test_detection_under_the_default_min_score_is_no_deer(tmp_path):
    _image(tmp_path / "a.jpg")
    out = P.predict_rows(FakeClassifier(), tmp_path, [{"filename": "a.jpg"}], detector=FakeDetector(score=0.3))
    assert out[0]["status"] == "full_frame" and out[0]["box_source"] == "full_frame"
    assert "no deer detected" in out[0]["note"] and out[0]["deer_count"] == 0


def test_failed_detector_leaves_no_made_up_count(tmp_path, capsys):
    _image(tmp_path / "a.jpg")
    out = P.predict_rows(FakeClassifier(), tmp_path, [{"filename": "a.jpg"}], detector=FakeDetector(fail=True))
    assert out[0]["status"] == "full_frame" and "detector failed: CUDA out of memory" in out[0]["note"]
    assert (out[0]["deer_count"], out[0]["count_source"]) == (None, "none")


def test_progress_counts_every_row_and_report_reads_plainly(tmp_path, capsys):
    _image(tmp_path / "a.jpg", seed=6)
    rows = [_row("a.jpg"), _row("missing.jpg"), _row("a.jpg", box=("0.1", "0.1", "0", "0.2"))]
    seen = []
    out = P.predict_rows(FakeClassifier(), tmp_path, rows, batch_size=1, progress=seen.append, row_numbers=False)
    assert seen[-1] == len(rows) and seen == sorted(seen)
    err = capsys.readouterr().err
    assert "note: missing.jpg: image unreadable" in err and "row " not in err
    text = P.report(out, "out.csv", seconds=6.0, mirrored=(1, 2))
    assert text.startswith("Labeled 1 deer in 2 images in 6.0 s (2.0 s per row). Results: out.csv")
    assert "1 from your CSV" in text and "1 with no deer found (whole image used)" in text
    assert "1 of 2 deer got a second, mirrored look" in text
    assert "1 image could not be read" in text and "1 with no deer detected" in text
    assert "unknown" not in text  # the unreadable image's month isn't counted


def test_submission_has_exactly_the_competition_columns_one_row_per_image(tmp_path):
    rows = [{"filename": "a.jpg", "antler_status": "ANTLERED", "age_status": "ADULT", "p_young": 0.1},
            {"filename": "b.jpg", "antler_status": "ANTLERLESS", "age_status": "YOUNG", "status": "full_frame"},
            {"filename": "a.jpg", "antler_status": "ANTLERLESS", "age_status": "ADULT"}]
    out = tmp_path / "sub" / "submission.csv"
    assert P.write_submission(out, rows) == 2
    assert out.read_text(encoding="utf-8") == (
        "filename,antler_status,age_status\na.jpg,ANTLERED,ADULT\nb.jpg,ANTLERLESS,YOUNG\n")


def test_report_without_problems():
    rows = [{"filename": "a.jpg", "antler_status": "ANTLERED", "age_status": "ADULT", "status": "ok",
             "box_source": "detector", "month_source": "exif"}]
    text = P.report(rows, "o.csv")
    assert "Labeled 1 deer in 1 image. Results: o.csv" in text
    assert "1 found by the detector" in text and "1 from the photo timestamp" in text
    assert text.rstrip().endswith("Problems:     none")
