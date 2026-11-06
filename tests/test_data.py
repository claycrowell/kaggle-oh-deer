from pathlib import Path

import pytest

from oh_deer.data import load_locations, load_records

HEADER = (
    "filename,year,month,bbox_origin_x,bbox_origin_y,bbox_width,bbox_height,"
    "bbox_confidence,antler_status,age_status,camera_location_seq_no\n"
)


def write(tmp_path: Path, body: str, header: str = HEADER) -> Path:
    path = tmp_path / "data.csv"
    path.write_text(header + body, encoding="utf-8")
    return path


def test_load_records_parses_labels_and_derived_fields(tmp_path):
    path = write(
        tmp_path,
        "SSWI000000027884533B.jpg,2022,6,0.25,0.5,0.5,0.25,0.966,ANTLERLESS,YOUNG,83029\n"
        "SSWI000000007580756A.jpg,2018,10,0.0,0.0,1.0,1.0,0.95,ANTLERED,ADULT,48642\n",
    )
    young, buck = load_records(path)
    assert young.trigger == "SSWI000000027884533"
    assert young.cls3 == "young" and buck.cls3 == "antlered"
    assert young.location == 83029 and young.month == 6
    box = young.pixel_box((1600, 1200))
    assert (box.x0, box.y0, box.x1, box.y1) == (400, 600, 1200, 900)


def test_unlabelled_rows_are_allowed(tmp_path):
    header = HEADER.replace(",antler_status,age_status", "")
    path = write(tmp_path, "a.jpg,2020,1,0.1,0.1,0.2,0.2,0.97,1\n", header)
    (rec,) = load_records(path)
    assert rec.antler is None and rec.age is None and rec.cls3 is None


def test_unknown_label_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unexpected label"):
        load_records(write(tmp_path, "a.jpg,2020,1,0.1,0.1,0.2,0.2,0.97,SPIKE,ADULT,1\n"))


def test_duplicate_filenames_are_refused(tmp_path):
    row = "a.jpg,2020,1,0.1,0.1,0.2,0.2,0.97,ANTLERED,ADULT,1\n"
    with pytest.raises(ValueError, match="duplicate"):
        load_records(write(tmp_path, row + row))


def test_load_locations(tmp_path):
    path = tmp_path / "locs.csv"
    path.write_text(
        "camera_location_seq_no,dnr_grid_id,ll_lat_dd_centroid_amt,ll_long_dd_centroid_amt\n"
        "48642,ELKBR001,44.3712675,-90.6955644\n",
        encoding="utf-8",
    )
    assert load_locations(path) == {
        48642: {"grid": "ELKBR001", "lat": 44.3712675, "lon": -90.6955644}
    }
