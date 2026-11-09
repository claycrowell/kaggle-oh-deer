"""Full-resolution padded crops around deer boxes.

Boxes come in through :func:`to_pixel_box`, which accepts the common layouts in pixel or
normalized units.
Everything after that works on pixel ``Box`` values.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageFile

# Trail-camera JPEGs are sometimes truncated; decode what is there rather than fail.
ImageFile.LOAD_TRUNCATED_IMAGES = True

BOX_FORMATS = ("xyxy", "xywh", "cxcywh")


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates; ``x1``/``y1`` are exclusive."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


def to_pixel_box(
    values: Sequence[float],
    fmt: str,
    image_size: tuple[int, int],
    normalized: bool = False,
) -> Box:
    """Convert a 4-number box in ``fmt`` to a pixel ``Box``.

    ``image_size`` is ``(width, height)``. With ``normalized=True`` the values are
    fractions of the image size.
    """
    if fmt not in BOX_FORMATS:
        raise ValueError(f"unknown box format {fmt!r}; expected one of {BOX_FORMATS}")
    if len(values) != 4:
        raise ValueError(f"box needs 4 values, got {len(values)}")
    a, b, c, d = (float(v) for v in values)
    if normalized:
        w, h = image_size
        a, b, c, d = a * w, b * h, c * w, d * h
    if fmt == "xywh":
        box = Box(a, b, a + c, b + d)
    elif fmt == "cxcywh":
        box = Box(a - c / 2, b - d / 2, a + c / 2, b + d / 2)
    else:
        box = Box(a, b, c, d)
    if box.width <= 0 or box.height <= 0:
        raise ValueError(f"degenerate box {values!r} in format {fmt!r}")
    return box


def _fit_span(lo: float, hi: float, limit: int) -> tuple[float, float]:
    """Shift ``[lo, hi)`` inside ``[0, limit)`` without shrinking it, then clip what still overhangs."""
    if lo < 0:
        hi, lo = hi - lo, 0.0
    if hi > limit:
        lo, hi = lo - (hi - limit), float(limit)
    return max(lo, 0.0), hi


def pad_box(
    box: Box,
    image_size: tuple[int, int],
    pad: float = 0.15,
    square: bool = True,
) -> Box:
    """Grow ``box`` by ``pad`` of its size on every side and keep it inside the image.

    With ``square=True`` the shorter side is grown to match the longer one, so a later
    resize keeps the deer's aspect ratio. A box that would cross an image edge is shifted
    back inside rather than cut, so antler tips near the edge keep their context. Only a
    box larger than the image itself gets clipped.
    """
    if pad < 0:
        raise ValueError("pad must be >= 0")
    w, h = image_size
    half_w = box.width * (1 + 2 * pad) / 2
    half_h = box.height * (1 + 2 * pad) / 2
    if square:
        half_w = half_h = max(half_w, half_h)
    cx = (box.x0 + box.x1) / 2
    cy = (box.y0 + box.y1) / 2
    x0, x1 = _fit_span(cx - half_w, cx + half_w, w)
    y0, y1 = _fit_span(cy - half_h, cy + half_h, h)
    return Box(x0, y0, x1, y1)


def square_region(
    box: Box,
    image_size: tuple[int, int],
    pad: float = 0.15,
) -> tuple[int, int, int, int]:
    """Integer ``(x0, y0, x1, y1)`` crop region for ``box`` padded to a square.

    The side is rounded once and both axes reuse it, so any padded square that fits the
    frame comes out exactly square. Only an axis shorter than the side is clamped to the
    whole frame.
    """
    w, h = image_size
    padded = pad_box(box, image_size, pad=pad, square=True)
    side = max(round(max(padded.width, padded.height)), 1)
    region = []
    for lo, limit in ((padded.x0, w), (padded.y0, h)):
        span = min(side, limit)
        start = min(max(round(lo), 0), limit - span)
        region.append((start, start + span))
    (x0, x1), (y0, y1) = region
    return x0, y0, x1, y1


def crop_box(
    image: Image.Image,
    box: Box,
    size: int = 448,
    pad: float = 0.15,
    fill: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """Return a ``size`` x ``size`` RGB crop of ``box`` from the full-resolution ``image``.

    If the padded square had to be clipped (box larger than the image), the crop is
    letterboxed with ``fill`` instead of stretched.
    """
    region = image.crop(square_region(box, image.size, pad=pad))
    if region.mode != "RGB":
        region = region.convert("RGB")
    rw, rh = region.size
    if rw != rh:
        side = max(rw, rh)
        canvas = Image.new("RGB", (side, side), fill)
        canvas.paste(region, ((side - rw) // 2, (side - rh) // 2))
        region = canvas
    return region.resize((size, size), Image.Resampling.BICUBIC)


@dataclass(frozen=True)
class CropRequest:
    """One crop to cache: ``key`` names the output file and must be unique per box."""

    key: str
    image_path: Path
    box: Box


def crop_cache_dir(root: Path, size: int, pad: float) -> Path:
    """Directory for crops made with these settings, so different settings never share a cache."""
    return Path(root) / f"crops_s{size}_p{round(pad * 100):02d}"


def crop_filename(key: str, box: Box) -> str:
    """``<key>_<box hash>.jpg``, so a changed box never reuses a stale crop."""
    coords = ",".join(f"{v:.1f}" for v in (box.x0, box.y0, box.x1, box.y1))
    return f"{key}_{hashlib.sha1(coords.encode()).hexdigest()[:8]}.jpg"


def build_crop_cache(
    requests: Iterable[CropRequest],
    root: Path,
    size: int = 448,
    pad: float = 0.15,
    overwrite: bool = False,
) -> list[Path]:
    """Write a JPEG crop per request under :func:`crop_cache_dir`; return the paths in order.

    Existing crops are reused unless ``overwrite`` is set. Each crop is written to a temp
    file and moved into place, so a killed run never leaves a truncated JPEG to reuse.
    Each source image is opened once even when it has several boxes, as long as its
    requests are adjacent.
    """
    out_dir = crop_cache_dir(root, size, pad)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    open_path: Path | None = None
    image: Image.Image | None = None
    try:
        for req in requests:
            out = out_dir / crop_filename(req.key, req.box)
            paths.append(out)
            if out.exists() and not overwrite:
                continue
            if req.image_path != open_path:
                if image is not None:
                    image.close()
                image = Image.open(req.image_path)
                open_path = req.image_path
            tmp = out.with_name(out.name + ".tmp")
            crop_box(image, req.box, size=size, pad=pad).save(tmp, format="JPEG", quality=95)
            os.replace(tmp, out)
    finally:
        if image is not None:
            image.close()
    return paths
