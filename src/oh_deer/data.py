"""Load the competition's ground-truth and location files.

Schema (``Snapshot_WI-Oh_Deer_data-v2.csv``, one row per image):
``filename, year, month, bbox_origin_x, bbox_origin_y, bbox_width, bbox_height,
bbox_confidence, antler_status, age_status, camera_location_seq_no``. Boxes are
MegaDetector-style: normalised ``xywh`` with the origin at the top-left corner.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from oh_deer.crops import Box, to_pixel_box

ANTLER_LABELS = ("ANTLERED", "ANTLERLESS")
AGE_LABELS = ("ADULT", "YOUNG")


@dataclass(frozen=True)
class Record:
    """One labelled image. ``antler``/``age`` are ``None`` for unlabelled rows."""

    filename: str
    year: int
    month: int
    bbox: tuple[float, float, float, float]
    bbox_confidence: float
    location: int
    antler: str | None = None
    age: str | None = None

    @property
    def trigger(self) -> str:
        """Burst id: the filename without its frame letter (``...7580756A.jpg`` -> ``...7580756``)."""
        stem = Path(self.filename).stem
        return stem[:-1] if stem[-1:].isalpha() else stem

    @property
    def cls3(self) -> str | None:
        """The three classes the two targets collapse to: every young deer is antlerless."""
        if self.antler is None or self.age is None:
            return None
        if self.antler == "ANTLERED":
            return "antlered"
        return "young" if self.age == "YOUNG" else "antlerless_adult"

    def pixel_box(self, image_size: tuple[int, int]) -> Box:
        return to_pixel_box(self.bbox, "xywh", image_size, normalized=True)


def _label(value: str | None, allowed: tuple[str, ...], column: str) -> str | None:
    if value is None or value == "":
        return None
    value = value.strip().upper()
    if value not in allowed:
        raise ValueError(f"{column}: unexpected label {value!r}; expected one of {allowed}")
    return value


def load_records(path: Path) -> list[Record]:
    """Read the ground-truth CSV. Label columns may be absent (an unlabelled test file)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    records = [
        Record(
            filename=r["filename"],
            year=int(r["year"]),
            month=int(r["month"]),
            bbox=(
                float(r["bbox_origin_x"]),
                float(r["bbox_origin_y"]),
                float(r["bbox_width"]),
                float(r["bbox_height"]),
            ),
            bbox_confidence=float(r["bbox_confidence"]),
            location=int(r["camera_location_seq_no"]),
            antler=_label(r.get("antler_status"), ANTLER_LABELS, "antler_status"),
            age=_label(r.get("age_status"), AGE_LABELS, "age_status"),
        )
        for r in rows
    ]
    if len({rec.filename for rec in records}) != len(records):
        raise ValueError(f"{path}: duplicate filenames; expected one row per image")
    return records


def load_locations(path: Path) -> dict[int, dict[str, object]]:
    """``camera_location_seq_no`` -> ``{"grid": dnr_grid_id, "lat": ..., "lon": ...}``."""
    with open(path, newline="", encoding="utf-8") as fh:
        return {
            int(r["camera_location_seq_no"]): {
                "grid": r["dnr_grid_id"],
                "lat": float(r["ll_lat_dd_centroid_amt"]),
                "lon": float(r["ll_long_dd_centroid_amt"]),
            }
            for r in csv.DictReader(fh)
        }
