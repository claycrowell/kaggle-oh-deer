import pytest

from oh_deer import __version__
from oh_deer.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_predict_without_boxes_needs_a_detector(tmp_path, capsys):
    from PIL import Image

    Image.new("RGB", (32, 24)).save(tmp_path / "a.jpg")
    assert main(["predict", str(tmp_path), "--detector", str(tmp_path / "nope")]) == 1
    err = capsys.readouterr().err
    assert "no detector at" in err and "kaggle-oh-deer-models.zip" in err
    assert main(["predict", str(tmp_path), "--no-detector"]) == 1
    assert "--no-detector needs --csv" in capsys.readouterr().err


def test_predict_with_boxes_never_loads_the_detector(tmp_path, capsys):
    rows = tmp_path / "rows.csv"
    rows.write_text("filename,bbox_origin_x,bbox_origin_y,bbox_width,bbox_height\na.jpg,0,0,1,1\n", encoding="utf-8")
    assert main(["predict", str(tmp_path), "--csv", str(rows), "--detector", str(tmp_path / "nope"),
                 "--model", str(tmp_path / "no-model")]) == 1
    err = capsys.readouterr().err
    assert "no detector" not in err and "no classifier at" in err and "no-model" in err
    assert "releases/latest" in err


def test_min_score_must_be_a_fraction(capsys):
    from oh_deer.cli import build_parser

    assert build_parser().parse_args(["predict", "x", "--min-score", "0.3"]).min_score == 0.3
    for bad in ("0", "1.5", "-0.2"):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["predict", "x", "--min-score", bad])


def test_predict_rejects_detector_with_no_detector(tmp_path, capsys):
    assert main(["predict", str(tmp_path), "--detector", "d", "--no-detector", "--csv", "x.csv"]) == 1
    assert "contradict" in capsys.readouterr().err


def test_default_model_folders_are_found_from_anywhere(tmp_path, monkeypatch):
    from pathlib import Path

    from oh_deer.cli import _find

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    assert _find("src/oh_deer") == repo / "src" / "oh_deer"  # missing here, present at the repo root
    assert _find("nope/at/all") == Path("nope/at/all")


def test_fp16_model_on_cpu_gets_a_note():
    from oh_deer.cli import device_note

    assert "--device cuda" in device_note({"dtype": "fp16"}, ["CPUExecutionProvider"])
    assert device_note({"dtype": "fp16"}, ["CUDAExecutionProvider"]) is None
    assert device_note({"dtype": "fp32"}, ["CPUExecutionProvider"]) is None
    assert device_note({}, ["CPUExecutionProvider"]) is None
