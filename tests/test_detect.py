from pathlib import Path

import pytest
from PIL import Image

from oh_deer.detect import ANIMAL, MIN_SCORE, OnnxDetector, select
from oh_deer.extras import count_deer

MODEL = Path(__file__).resolve().parents[1] / "models" / "mdv6_rtdetr_c"


def test_select_takes_the_top_animal_box_normalized():
    labels = [1, ANIMAL, ANIMAL, 2]
    boxes = [[0, 0, 100, 100], [100, 50, 300, 250], [10, 10, 20, 20], [0, 0, 400, 300]]
    scores = [0.99, 0.8, 0.95, 0.99]  # person and vehicle never win
    d = select(labels, boxes, scores, 400, 300)
    assert d.box == pytest.approx((10 / 400, 10 / 300, 10 / 400, 10 / 300))
    assert d.score == pytest.approx(0.95)
    assert [x[4] for x in d.dets] == pytest.approx([0.95, 0.8])


def test_select_clips_to_the_frame_and_drops_weak_or_empty_boxes():
    d = select([ANIMAL, ANIMAL, ANIMAL], [[-5, -5, 50, 60], [10, 10, 10, 40], [0, 0, 5, 5]],
               [0.9, 0.95, MIN_SCORE / 2], 100, 100)
    assert d.box == pytest.approx((0, 0, 0.5, 0.6))
    assert len(d.dets) == 1


def test_select_min_score_is_adjustable():
    args = ([ANIMAL, ANIMAL], [[0, 0, 10, 10], [20, 20, 40, 40]], [0.3, 0.6], 100, 100)
    assert [d[4] for d in select(*args).dets] == pytest.approx([0.6])  # default 0.5
    assert [d[4] for d in select(*args, min_score=0.2).dets] == pytest.approx([0.6, 0.3])
    assert select(*args, min_score=0.7).box is None


def test_select_with_nothing_found():
    d = select([ANIMAL], [[0, 0, 10, 10]], [0.01], 100, 100)
    assert d.box is None and d.score == 0.0 and d.dets == []


def test_dets_feed_count_deer():
    d = select([ANIMAL] * 3, [[0, 0, 50, 50], [1, 1, 50, 50], [60, 60, 90, 90]], [0.9, 0.85, 0.7], 100, 100)
    assert count_deer(d.dets) == 2  # the near-duplicate box is one deer


@pytest.mark.skipif(not (MODEL / "detector.json").exists(), reason="exported detector not present")
def test_exported_detector_runs_on_cpu():
    det = OnnxDetector(MODEL)
    out = det.detect([Image.new("RGB", (320, 240), (90, 110, 70)), Image.new("RGB", (160, 120))])
    assert len(out) == 2
    for d in out:
        assert d.box is None or all(0 <= v <= 1 for v in d.box)


def test_detector_rejects_a_changed_graph(tmp_path):
    (tmp_path / "g.onnx").write_bytes(b"not a graph")
    (tmp_path / "detector.json").write_text('{"onnx": "g.onnx", "sha256": "0", "input": {"size": 640}}',
                                            encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        OnnxDetector(tmp_path)
