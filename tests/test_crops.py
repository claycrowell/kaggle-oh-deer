import random
from dataclasses import astuple

import pytest
from PIL import Image

from oh_deer.crops import (
    Box,
    CropRequest,
    build_crop_cache,
    crop_box,
    crop_cache_dir,
    crop_filename,
    pad_box,
    square_region,
    to_pixel_box,
)

IMG = (1000, 600)  # width, height


@pytest.mark.parametrize(
    ("values", "fmt", "normalized", "expected"),
    [
        ((100, 50, 300, 250), "xyxy", False, Box(100, 50, 300, 250)),
        ((100, 50, 200, 200), "xywh", False, Box(100, 50, 300, 250)),
        ((200, 150, 200, 200), "cxcywh", False, Box(100, 50, 300, 250)),
        ((0.1, 0.25, 0.3, 0.5), "xyxy", True, Box(100, 150, 300, 300)),
        ((0.1, 0.25, 0.2, 0.25), "xywh", True, Box(100, 150, 300, 300)),
    ],
)
def test_to_pixel_box_formats(values, fmt, normalized, expected):
    assert astuple(to_pixel_box(values, fmt, IMG, normalized=normalized)) == pytest.approx(astuple(expected))


@pytest.mark.parametrize(
    ("values", "fmt"), [((1, 2, 3), "xyxy"), ((10, 10, 5, 20), "xyxy"), ((0, 0, 1, 1), "yolo")]
)
def test_to_pixel_box_rejects_bad_input(values, fmt):
    with pytest.raises(ValueError):
        to_pixel_box(values, fmt, IMG)


def test_pad_box_grows_each_side_by_pad():
    padded = pad_box(Box(400, 200, 600, 300), IMG, pad=0.1, square=False)
    assert astuple(padded) == pytest.approx(astuple(Box(380, 190, 620, 310)))


def test_pad_box_square_uses_longer_side():
    padded = pad_box(Box(400, 200, 600, 300), IMG, pad=0.0, square=True)
    assert astuple(padded) == pytest.approx(astuple(Box(400, 150, 600, 350)))


def test_pad_zero_keeps_box():
    box = Box(400, 200, 600, 300)
    assert pad_box(box, IMG, pad=0.0, square=False) == box


def test_pad_box_shifts_off_left_and_top_edges_without_shrinking():
    padded = pad_box(Box(0, 0, 100, 100), IMG, pad=0.2)
    assert astuple(padded) == pytest.approx(astuple(Box(0, 0, 140, 140)))


def test_pad_box_shifts_off_right_and_bottom_edges_without_shrinking():
    padded = pad_box(Box(900, 500, 1000, 600), IMG, pad=0.2)
    assert astuple(padded) == pytest.approx(astuple(Box(860, 460, 1000, 600)))


def test_pad_box_larger_than_image_is_clipped_to_image():
    # A 500 px tall box padded to a 700 px square cannot fit a 600 px tall image.
    padded = pad_box(Box(300, 50, 700, 550), IMG, pad=0.2)
    assert padded.y0 == 0 and padded.y1 == 600
    assert padded.width == pytest.approx(700)
    assert 0 <= padded.x0 and padded.x1 <= 1000


def test_pad_box_rejects_negative_pad():
    with pytest.raises(ValueError):
        pad_box(Box(0, 0, 10, 10), IMG, pad=-0.1)


def _quadrant_image():
    """Left half red, right half blue."""
    image = Image.new("RGB", IMG, (255, 0, 0))
    image.paste((0, 0, 255), (500, 0, 1000, 600))
    return image


def test_crop_box_is_square_at_requested_size():
    crop = crop_box(_quadrant_image(), Box(450, 100, 550, 200), size=224, pad=0.15)
    assert crop.size == (224, 224)
    assert crop.mode == "RGB"
    assert crop.getpixel((10, 112))[0] > 200  # left side red
    assert crop.getpixel((213, 112))[2] > 200  # right side blue


def test_crop_box_letterboxes_when_box_exceeds_image():
    crop = crop_box(_quadrant_image(), Box(300, 50, 700, 550), size=100, pad=0.2)
    assert crop.size == (100, 100)
    assert crop.getpixel((50, 1)) == (0, 0, 0)  # fill above the clipped image
    assert crop.getpixel((50, 98)) == (0, 0, 0)  # and below it


def test_build_crop_cache_writes_and_reuses(tmp_path):
    src = tmp_path / "img.jpg"
    _quadrant_image().save(src)
    requests = [
        CropRequest("img_0", src, Box(100, 100, 200, 200)),
        CropRequest("img_1", src, Box(600, 100, 700, 200)),
    ]
    paths = build_crop_cache(requests, tmp_path / "cache", size=64, pad=0.1)
    assert [p.name for p in paths] == [crop_filename(r.key, r.box) for r in requests]
    assert [p.name.split("_")[1] for p in paths] == ["0", "1"]
    assert not list(paths[0].parent.glob("*.tmp"))
    assert all(p.parent == crop_cache_dir(tmp_path / "cache", 64, 0.1) for p in paths)
    with Image.open(paths[0]) as crop:
        assert crop.size == (64, 64)

    mtime = paths[0].stat().st_mtime_ns
    build_crop_cache(requests, tmp_path / "cache", size=64, pad=0.1)
    assert paths[0].stat().st_mtime_ns == mtime


def test_crop_cache_dir_separates_settings(tmp_path):
    assert crop_cache_dir(tmp_path, 448, 0.15) != crop_cache_dir(tmp_path, 448, 0.2)
    assert crop_cache_dir(tmp_path, 448, 0.15).name == "crops_s448_p15"


def _random_fitting_boxes(rng, image_size, pad, n):
    """Random boxes whose padded square fits inside ``image_size``."""
    w, h = image_size
    boxes = []
    while len(boxes) < n:
        bw = rng.uniform(2, w / 2)
        bh = rng.uniform(2, h / 2)
        if max(bw, bh) * (1 + 2 * pad) > min(w, h):
            continue
        x0 = rng.uniform(0, w - bw)
        y0 = rng.uniform(0, h - bh)
        boxes.append(Box(x0, y0, x0 + bw, y0 + bh))
    return boxes


def test_square_region_is_exactly_square_when_box_fits():
    rng = random.Random(0)
    frame = (1920, 1080)
    for box in _random_fitting_boxes(rng, frame, 0.15, 2000):
        x0, y0, x1, y1 = square_region(box, frame, pad=0.15)
        assert x1 - x0 == y1 - y0, box
        assert 0 <= x0 and 0 <= y0 and x1 <= frame[0] and y1 <= frame[1], box


def test_crop_of_fitting_box_has_no_fill_pixels():
    rng = random.Random(1)
    frame = (640, 360)
    image = Image.new("RGB", frame, (255, 255, 255))
    for box in _random_fitting_boxes(rng, frame, 0.15, 300):
        crop = crop_box(image, box, size=64, pad=0.15)
        assert min(lo for lo, _ in crop.getextrema()) == 255, box


def test_crop_filename_changes_with_box():
    assert crop_filename("img", Box(0, 0, 10, 10)) != crop_filename("img", Box(0, 0, 10, 11))
    assert crop_filename("img", Box(0, 0, 10, 10)) == crop_filename("img", Box(0, 0, 10, 10))


def test_build_crop_cache_ignores_leftover_temp_file(tmp_path):
    src = tmp_path / "img.jpg"
    _quadrant_image().save(src)
    request = CropRequest("img_0", src, Box(100, 100, 200, 200))
    out_dir = crop_cache_dir(tmp_path / "cache", 64, 0.1)
    out_dir.mkdir(parents=True)
    leftover = out_dir / (crop_filename(request.key, request.box) + ".tmp")
    leftover.write_bytes(b"truncated")

    (path,) = build_crop_cache([request], tmp_path / "cache", size=64, pad=0.1)
    with Image.open(path) as crop:
        assert crop.size == (64, 64)
    assert not leftover.exists()


def test_build_crop_cache_tolerates_truncated_jpeg(tmp_path):
    full = tmp_path / "full.jpg"
    _quadrant_image().save(full)
    src = tmp_path / "truncated.jpg"
    data = full.read_bytes()
    src.write_bytes(data[: len(data) * 2 // 3])
    (path,) = build_crop_cache([CropRequest("cut", src, Box(100, 100, 200, 200))], tmp_path / "cache", size=32)
    with Image.open(path) as crop:
        assert crop.size == (32, 32)
