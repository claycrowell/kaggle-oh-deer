import random
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image

from oh_deer import extras as X
from oh_deer.data import Record

MADISON = (43.07, -89.40)


def _noise(mode_ir: bool, size=(320, 240), seed=0) -> Image.Image:
    """Smooth random image; IR frames are grey stored as RGB (R == G == B)."""
    rng = random.Random(seed)
    small = Image.frombytes("RGB", (16, 12), rng.randbytes(16 * 12 * 3)).resize(size, Image.BICUBIC)
    return small.convert("L").convert("RGB") if mode_ir else small


def _jpeg(tmp_path, ir: bool, stamp: str | None = "2024:06:21 22:30:00", name="x.jpg"):
    im = _noise(ir)
    exif = Image.Exif()
    if stamp:
        exif[306] = stamp
    exif[271] = "CAMERA ID(201500911), Temp(64), picture type(1), and picture # sequence (1/3)"
    path = tmp_path / name
    im.save(path, quality=90, exif=exif)
    return path


def test_capture_mode_separates_grey_and_colour(tmp_path):
    assert X.capture_mode(_noise(True)) == "ir"
    assert X.capture_mode(_noise(False)) == "color"
    # JPEG chroma noise on a grey frame stays well under the threshold.
    with Image.open(_jpeg(tmp_path, ir=True)) as im:
        assert X.channel_diff(im) < 0.5


def test_exif_datetime(tmp_path):
    with Image.open(_jpeg(tmp_path, ir=False)) as im:
        assert X.exif_datetime(im) == datetime(2024, 6, 21, 22, 30)
    with Image.open(_jpeg(tmp_path, ir=False, stamp=None, name="n.jpg")) as im:
        assert X.exif_datetime(im) is None
    with Image.open(_jpeg(tmp_path, ir=False, stamp="0000:00:00 00:00:00", name="z.jpg")) as im:
        assert X.exif_datetime(im) is None


@pytest.mark.parametrize(("local", "utc_hour"), [
    (datetime(2024, 3, 10, 1, 59), 7),   # CST, just before the spring change
    (datetime(2024, 3, 10, 3, 0), 8),    # CDT
    (datetime(2024, 7, 1, 12, 0), 17),
    (datetime(2024, 11, 3, 0, 59), 5),   # CDT, before the autumn change
    (datetime(2024, 11, 3, 2, 0), 8),    # CST
    (datetime(2024, 12, 31, 23, 0), 5),  # next UTC day
])
def test_central_to_utc(local, utc_hour):
    utc = X.central_to_utc(local)
    assert utc.tzinfo == timezone.utc
    assert utc.hour == utc_hour


def test_solar_elevation_noon_matches_geometry():
    # Highest sun of the June solstice at Madison: 90 - lat + 23.44 = 70.37 degrees.
    day = datetime(2024, 6, 21, tzinfo=timezone.utc)
    peak = max(X.solar_elevation(day + timedelta(minutes=m), *MADISON) for m in range(24 * 60))
    assert peak == pytest.approx(90 - MADISON[0] + 23.44, abs=0.1)
    # Equinox at the equator: the sun passes (nearly) overhead.
    eq = datetime(2024, 3, 20, tzinfo=timezone.utc)
    assert max(X.solar_elevation(eq + timedelta(minutes=m), 0.0, 0.0) for m in range(24 * 60)) > 89


def test_solar_elevation_sunrise_madison():
    # Published sunrise for Madison on 2024-06-21 is 5:17 CDT (10:17 UTC). At sunrise the
    # geometric elevation is about -0.83 degrees (refraction + the sun's radius).
    elev = X.solar_elevation(datetime(2024, 6, 21, 10, 17, tzinfo=timezone.utc), *MADISON)
    assert elev == pytest.approx(-0.83, abs=0.5)
    assert X.solar_elevation(datetime(2024, 6, 21, 5, 0, tzinfo=timezone.utc), *MADISON) < -18


@pytest.mark.parametrize(("elev", "light"), [(30, "day"), (0, "day"), (-0.1, "twilight"),
                                             (-6, "twilight"), (-6.1, "night"), (-50, "night")])
def test_light_bands(elev, light):
    assert X.light_from_elevation(elev) == light


def test_count_deer_threshold_nms_and_class():
    dets = [
        [0, 0, 100, 100, 0.95, 0],
        [5, 5, 100, 100, 0.60, 0],      # duplicate of the first box: suppressed
        [300, 300, 400, 420, 0.90, 0],  # second deer
        [600, 0, 700, 80, 0.30, 0],     # below threshold
        [800, 0, 900, 80, 0.99, 1],     # person: not counted
    ]
    assert X.count_deer(dets) == 2
    assert X.count_deer(dets, min_score=0.2) == 3
    assert X.count_deer(dets, animal_class=None) == 3
    assert X.count_deer([]) == 0


def test_season_meteorological():
    assert [X.season(m) for m in (12, 1, 3, 6, 8, 9, 11)] == [
        "winter", "winter", "spring", "summer", "summer", "fall", "fall"]
    assert X.season(None) is None


def test_extras_with_location_uses_sun(tmp_path):
    # 22:30 CDT on the solstice at Madison: sun ~ -14 degrees -> night.
    path = _jpeg(tmp_path, ir=True)
    out = X.extras(path, {"month": 6}, location={"lat": MADISON[0], "lon": MADISON[1]})
    assert set(out) == set(X.KEYS)
    assert out["capture_mode"] == "ir"
    assert out["light"] == "night" and out["light_source"] == "sun"
    assert out["sun_elevation"] < -6
    assert out["datetime"] == "2024-06-21T22:30:00"
    assert out["season"] == "summer"
    assert out["deer_count"] is None and out["count_source"] is None


def test_extras_without_timestamp_uses_capture_mode(tmp_path):
    out = X.extras(_jpeg(tmp_path, ir=True, stamp=None))
    assert out["light"] == "night" and out["light_source"] == "capture_mode"
    assert out["sun_elevation"] is None and out["season"] is None
    out = X.extras(_jpeg(tmp_path, ir=False, stamp=None, name="c.jpg"))
    assert out["light"] == "day" and out["light_source"] == "capture_mode"


def test_extras_without_location_uses_wisconsin_centroid(tmp_path):
    # Noon CDT in June: the sun is high anywhere in the state.
    path = _jpeg(tmp_path, ir=False, stamp="2024:06:21 12:00:00")
    out = X.extras(path)
    assert out["light"] == "day" and out["light_source"] == "sun_centroid"
    assert out["sun_elevation"] == pytest.approx(
        X.solar_elevation(X.central_to_utc(datetime(2024, 6, 21, 12)), *X.WI_CENTROID), abs=0.05)
    assert out["season"] == "summer"  # from EXIF
    # NaN coordinates (pandas rows) count as missing, not as a location.
    nan = float("nan")
    assert X.extras(path, {"lat": nan, "lon": nan, "month": nan}) == out


@pytest.mark.parametrize(("ir", "stamp", "light", "source"), [
    (True, "2024:06:21 12:00:00", "night", "capture_mode_override"),    # IR, sun ~65 degrees up
    (False, "2024:06:21 23:59:00", "day", "capture_mode_override"),     # colour, sun ~-20 degrees
    (True, "2024:06:21 06:00:00", "day", "sun_centroid"),               # IR, sun ~6 degrees: no override
    (False, "2024:06:21 21:20:00", "twilight", "sun_centroid"),         # colour, sun ~-5: no override
])
def test_extras_pixels_override_clear_contradictions(tmp_path, ir, stamp, light, source):
    out = X.extras(_jpeg(tmp_path, ir=ir, stamp=stamp))
    assert (out["light"], out["light_source"]) == (light, source), out["sun_elevation"]


def test_extras_tolerates_bad_exif_and_float_month(tmp_path):
    path = _jpeg(tmp_path, ir=True)
    with Image.open(path) as im:
        im.getexif = lambda: (_ for _ in ()).throw(SyntaxError("broken EXIF"))
        out = X.extras(im, {"month": "7.0"})
    assert set(out) == set(X.KEYS)
    assert out["datetime"] is None and out["light_source"] == "capture_mode"
    assert out["season"] == "summer"


def test_extras_count_and_record_row(tmp_path):
    path = _jpeg(tmp_path, ir=True, stamp="2023:01:05 03:00:00")
    rec = Record("x.jpg", 2023, 12, (0.1, 0.1, 0.2, 0.2), 0.97, 1)
    out = X.extras(path, rec)
    assert out["deer_count"] == 1 and out["count_source"] == "boxes"
    assert out["season"] == "winter"  # the row's month wins over EXIF
    out = X.extras(path, {"n_boxes": "3", "lat": 44.4, "lon": -90.7})
    assert out["deer_count"] == 3 and out["light_source"] == "sun" and out["light"] == "night"
    out = X.extras(path, rec, detections=[[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.8, 0]])
    assert out["deer_count"] == 2 and out["count_source"] == "detector"


def test_extras_path_and_image_agree(tmp_path):
    for ir in (True, False):
        path = _jpeg(tmp_path, ir=ir, name=f"{ir}.jpg")
        with Image.open(path) as im:
            assert X.extras(path) == X.extras(im)
