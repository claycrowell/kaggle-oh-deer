"""Extra per-image predictions: capture mode, light, deer count and season.

``extras(image, row)`` returns the same keys for every image (``None`` where a value can't be
derived), so the predict path can write them straight into CSV columns. Validation on the
training set is in docs/EXTRAS.md; ``scripts/validate_extras.py`` reproduces it.

- ``capture_mode``: ``"ir"`` or ``"color"``. IR night frames are stored as RGB with R == G == B,
  so a small mean channel difference means IR.
- ``light``: ``"day"``, ``"twilight"`` or ``"night"`` from the sun's elevation, when the EXIF
  timestamp is known: at the camera if a location is given, else at the Wisconsin centroid
  (``light_source = "sun_centroid"``; every camera is within 3.3 degrees of it). When the pixels
  clearly disagree (IR with the sun well up, colour with it well down), the pixels win
  (``"capture_mode_override"``). Without a timestamp, IR -> night and colour -> day.
- ``deer_count``: animal detections above a score threshold when detector output is given,
  else the number of boxes the input row carries.
- ``season``: meteorological season (Dec-Feb winter, ...) from the row's month, else EXIF.

Sun position is the NOAA solar calculator algorithm (public domain), so there is no extra
dependency or licence to track.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageChops, ImageFile, ImageStat

ImageFile.LOAD_TRUNCATED_IMAGES = True  # trail-camera JPEGs are sometimes truncated

KEYS = ("capture_mode", "light", "light_source", "sun_elevation", "datetime", "deer_count",
        "count_source", "season")

# Mean |R-G|, |G-B|, |R-B| at 200x150, in 0-255 units. IR frames measure ~0, colour frames
# 5-40 (docs/EXTRAS.md has the training-set histogram).
IR_MAX_CHANNEL_DIFF = 2.0
GRAY_SIZE = (200, 150)

# Sun elevation bands in degrees. Civil twilight ends at -6.
DAY_MIN_ELEVATION = 0.0
TWILIGHT_MIN_ELEVATION = -6.0

# Every camera is in Wisconsin. Using its centroid moves the sun by at most 3.3 degrees.
WI_CENTROID = (44.6, -89.9)
# Beyond these the pixels beat the clock: IR with the sun this high is a wrong clock or a dark
# scene, and so is colour with the sun this far down (docs/EXTRAS.md).
IR_OVERRIDE_MIN_ELEVATION = 10.0
COLOR_OVERRIDE_MAX_ELEVATION = -10.0

COUNT_MIN_SCORE = 0.5
COUNT_NMS_IOU = 0.5

SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}

_EXIF_DATETIME = 306
_EXIF_IFD = 0x8769
_EXIF_DATETIME_ORIGINAL = 36867


# --- capture mode -------------------------------------------------------------------------

def channel_diff(image: Image.Image) -> float:
    """Mean absolute difference between RGB channels at 200x150, in 0-255 units."""
    small = image.convert("RGB").resize(GRAY_SIZE, Image.BILINEAR, reducing_gap=2.0)
    r, g, b = small.split()
    pairs = ((r, g), (g, b), (r, b))
    return sum(ImageStat.Stat(ImageChops.difference(x, y)).mean[0] for x, y in pairs) / 3


def capture_mode(image: Image.Image) -> str:
    return "ir" if channel_diff(image) < IR_MAX_CHANNEL_DIFF else "color"


# --- timestamp and sun --------------------------------------------------------------------

def exif_datetime(image: Image.Image) -> datetime | None:
    """The camera's local clock time from EXIF (``DateTimeOriginal``, else ``DateTime``).

    ``None`` when it is missing or unreadable: a malformed EXIF block must not stop a predict run.
    """
    try:
        exif = image.getexif()
        raw = exif.get_ifd(_EXIF_IFD).get(_EXIF_DATETIME_ORIGINAL) or exif.get(_EXIF_DATETIME)
        if not raw:
            return None
        return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except Exception:  # noqa: BLE001 - PIL raises many types on corrupt EXIF
        return None


def _nth_sunday(year: int, month: int, n: int) -> int:
    first = datetime(year, month, 1).weekday()  # Monday = 0
    return 1 + (6 - first) % 7 + 7 * (n - 1)


def central_to_utc(local: datetime) -> datetime:
    """US Central clock time (CST/CDT, post-2007 DST rules) to aware UTC."""
    y = local.year
    dst_start = datetime(y, 3, _nth_sunday(y, 3, 2), 2)
    dst_end = datetime(y, 11, _nth_sunday(y, 11, 1), 2)
    offset = 5 if dst_start <= local < dst_end else 6
    return (local + timedelta(hours=offset)).replace(tzinfo=timezone.utc)


def solar_elevation(when_utc: datetime, lat: float, lon: float) -> float:
    """Sun elevation above the horizon in degrees (no refraction), NOAA solar calculator."""
    if when_utc.tzinfo is not None:
        when_utc = when_utc.astimezone(timezone.utc).replace(tzinfo=None)
    jd = (when_utc - datetime(2000, 1, 1, 12)).total_seconds() / 86400 + 2451545.0
    jc = (jd - 2451545.0) / 36525
    mean_long = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360
    mean_anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    m = math.radians(mean_anom)
    center = (math.sin(m) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
              + math.sin(2 * m) * (0.019993 - 0.000101 * jc) + math.sin(3 * m) * 0.000289)
    omega = math.radians(125.04 - 1934.136 * jc)
    app_long = mean_long + center - 0.00569 - 0.00478 * math.sin(omega)
    obliq = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
    obliq = math.radians(obliq + 0.00256 * math.cos(omega))
    decl = math.asin(math.sin(obliq) * math.sin(math.radians(app_long)))
    y = math.tan(obliq / 2) ** 2
    l0 = math.radians(mean_long)
    eq_time = 4 * math.degrees(
        y * math.sin(2 * l0) - 2 * ecc * math.sin(m) + 4 * ecc * y * math.sin(m) * math.cos(2 * l0)
        - 0.5 * y * y * math.sin(4 * l0) - 1.25 * ecc * ecc * math.sin(2 * m)
    )
    minutes = when_utc.hour * 60 + when_utc.minute + when_utc.second / 60
    hour_angle = math.radians(((minutes + eq_time + 4 * lon) % 1440) / 4 - 180)
    phi = math.radians(lat)
    cos_zenith = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(hour_angle)
    return 90 - math.degrees(math.acos(max(-1.0, min(1.0, cos_zenith))))


def light_from_elevation(elevation: float) -> str:
    if elevation >= DAY_MIN_ELEVATION:
        return "day"
    return "twilight" if elevation >= TWILIGHT_MIN_ELEVATION else "night"


def pixel_override(elevation: float, mode: str) -> str | None:
    """The light the pixels force when they clearly contradict the sun, else ``None``."""
    if mode == "ir" and elevation > IR_OVERRIDE_MIN_ELEVATION:
        return "night"
    if mode == "color" and elevation < COLOR_OVERRIDE_MAX_ELEVATION:
        return "day"
    return None


# --- deer count ---------------------------------------------------------------------------

def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def count_deer(detections: Sequence[Sequence[float]], min_score: float = COUNT_MIN_SCORE,
               nms_iou: float = COUNT_NMS_IOU, animal_class: int | None = 0) -> int:
    """Count detections ``[x1, y1, x2, y2, score(, class)]`` above ``min_score`` after greedy NMS.

    This is the detector hook: MegaDetector v6 output (class 0 = animal) as written by
    ``scripts/detect_mdv6.py`` and :class:`oh_deer.detect.Detection` ``dets`` plug in directly. ``animal_class=None`` keeps every class.
    """
    boxes = sorted(
        (d for d in detections
         if d[4] >= min_score and (animal_class is None or len(d) < 6 or int(d[5]) == animal_class)),
        key=lambda d: d[4], reverse=True,
    )
    kept: list[Sequence[float]] = []
    for d in boxes:
        if all(_iou(d, k) < nms_iou for k in kept):
            kept.append(d)
    return len(kept)


# --- season -------------------------------------------------------------------------------

def season(month: int | None) -> str | None:
    return SEASONS.get(month) if month else None


# --- per image ----------------------------------------------------------------------------

def _missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return isinstance(value, str) and value.strip().lower() in ("", "nan", "none", "null")


def _get(row, *names):
    """First present value of ``names`` in ``row``; ``None``, ``""`` and NaN count as missing."""
    for name in names:
        value = row.get(name) if isinstance(row, Mapping) else getattr(row, name, None)
        if not _missing(value):
            return value
    return None


def extras(image: Image.Image | str | Path, row: Mapping | object | None = None, *,
           location: Mapping | None = None,
           detections: Sequence[Sequence[float]] | None = None) -> dict:
    """All extras for one image.

    ``image`` is a PIL image or a path. ``row`` is the image's input-CSV row (a mapping or a
    ``Record``); ``month`` and, if present, ``lat``/``lon`` and ``n_boxes`` are read from it.
    ``location`` (``{"lat", "lon"}``, e.g. from ``load_locations``) overrides the row's
    coordinates. ``detections`` is detector output for the count (see ``count_deer``).
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            im.draft("RGB", (GRAY_SIZE[0] * 2, GRAY_SIZE[1] * 2))  # JPEG DCT downscale: ~5x faster
            return extras(im, row, location=location, detections=detections)

    row = row if row is not None else {}
    out = dict.fromkeys(KEYS)
    out["capture_mode"] = capture_mode(image)

    local = exif_datetime(image)
    lat = _get(location, "lat") if location else _get(row, "lat")
    lon = _get(location, "lon") if location else _get(row, "lon")
    if local is not None:
        out["datetime"] = local.isoformat()
        source = "sun"
        if lat is None or lon is None:
            (lat, lon), source = WI_CENTROID, "sun_centroid"
        elevation = solar_elevation(central_to_utc(local), float(lat), float(lon))
        out["sun_elevation"] = round(elevation, 1)
        out["light"], out["light_source"] = light_from_elevation(elevation), source
        if (forced := pixel_override(elevation, out["capture_mode"])) is not None:
            out["light"], out["light_source"] = forced, "capture_mode_override"
    else:
        out["light"] = "night" if out["capture_mode"] == "ir" else "day"
        out["light_source"] = "capture_mode"

    if detections is not None:
        out["deer_count"], out["count_source"] = count_deer(detections), "detector"
    else:
        n = _get(row, "n_boxes")
        if n is None and _get(row, "bbox", "bbox_width") is not None:
            n = 1  # the competition CSV has one box per row
        if n is not None:
            out["deer_count"], out["count_source"] = int(n), "boxes"

    month = _get(row, "month")
    out["season"] = season(int(float(month)) if month is not None else (local.month if local else None))
    return out
