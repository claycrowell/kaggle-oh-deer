import json
import os
import time

import pytest

from oh_deer.bench import format_table, list_images, make_synthetic_images
from oh_deer.bench.stats import human_bytes, peak_rss_bytes, percentile, summarize
from oh_deer.cli import main

# Wall-clock budget for the CPU smoke bench. It takes 15-25 s on an idle desktop; the budget leaves
# room for a busy machine. OH_DEER_SMOKE_MAX_S overrides it, and 0 disables the check.
SMOKE_MAX_S = float(os.environ.get("OH_DEER_SMOKE_MAX_S", "120"))


def test_percentile_matches_linear_interpolation():
    xs = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(xs, 0) == 1.0
    assert percentile(xs, 50) == 3.0
    assert percentile(xs, 100) == 5.0
    assert percentile(xs, 95) == pytest.approx(4.8)
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarize_keys():
    s = summarize([1.0, 2.0, 3.0])
    assert s == {"p50": 2.0, "p95": 2.9, "mean": 2.0, "min": 1.0, "max": 3.0}


def test_human_bytes():
    assert human_bytes(None) == "-"
    assert human_bytes(512) == "512 B"
    assert human_bytes(1536) == "1.5 KB"
    assert human_bytes(3 * 1024**3) == "3.00 GB"


def test_peak_rss_is_positive():
    assert peak_rss_bytes() > 1024 * 1024


def test_synthetic_images_round_trip(tmp_path):
    from PIL import Image

    paths = make_synthetic_images(tmp_path, 3, size=(64, 48))
    assert list_images(tmp_path) == paths
    with Image.open(paths[0]) as im:
        assert im.size == (64, 48)


def test_list_images_empty_folder_exits(tmp_path):
    with pytest.raises(SystemExit, match="no .jpg"):
        list_images(tmp_path)


def test_bad_backend_is_rejected(capsys):
    with pytest.raises(SystemExit):
        main(["bench", "--synthetic", "1", "--backends", "tensorflow"])
    assert "choose from torch,onnx" in capsys.readouterr().err


def test_format_table_lists_skips():
    report = {"results": [{"backend": "onnx", "device": "cuda", "status": "skipped",
                           "reason": "no GPU"}]}
    assert "onnx/cuda: skipped (no GPU)" in format_table(report)


def test_bench_smoke_cpu(tmp_path):
    """The whole harness on 4 synthetic images, CPU only, within ``SMOKE_MAX_S``."""
    for mod in ("torch", "onnxruntime", "onnx", "onnxscript", "numpy"):
        pytest.importorskip(mod)
    out = tmp_path / "bench.json"
    t0 = time.perf_counter()
    rc = main(["bench", "--synthetic", "4", "--devices", "cpu", "--passes", "1",
               "--warmup", "1", "--batch-size", "2", "-o", str(out)])
    elapsed = time.perf_counter() - t0
    assert rc == 0
    report = json.loads(out.read_text())
    by_backend = {r["backend"]: r for r in report["results"]}
    assert set(by_backend) == {"torch", "onnx"}
    for r in by_backend.values():
        assert r["status"] == "ok", r.get("reason")
        assert r["device"] == "cpu"
        assert r["images_timed"] == 4
        assert r["throughput_ips"] > 0
        assert 0 < r["latency_ms"]["p50"] <= r["latency_ms"]["p95"]
        assert r["peak_rss_bytes"] > 0
        assert r["model_size_bytes"] > 0
    assert report["meta"]["model"] == "dummy"
    if SMOKE_MAX_S:
        assert elapsed < SMOKE_MAX_S, f"smoke bench took {elapsed:.1f} s (budget {SMOKE_MAX_S:g} s)"


def test_average_ensemble_outputs():
    np = pytest.importorskip("numpy")
    from oh_deer.bench.worker import average

    a = [np.array([[0.2, 0.8]]), np.array([[1.0]])]
    b = [np.array([[0.6, 0.4]]), np.array([[3.0]])]
    assert average([a]) is a
    mean = average([a, b])
    assert np.allclose(mean[0], [[0.4, 0.6]]) and np.allclose(mean[1], [[2.0]])


def test_bench_ensemble_smoke_cpu(tmp_path):
    """--ensemble K loads K sessions: K x the model size, still runs end to end."""
    for mod in ("torch", "onnxruntime", "onnx", "onnxscript", "numpy"):
        pytest.importorskip(mod)
    out = tmp_path / "bench.json"
    rc = main(["bench", "--synthetic", "2", "--backends", "onnx", "--devices", "cpu", "--passes", "1",
               "--warmup", "1", "--batch-size", "2", "--ensemble", "3", "-o", str(out)])
    assert rc == 0
    report = json.loads(out.read_text())
    (r,) = report["results"]
    assert r["status"] == "ok", r.get("reason")
    assert r["ensemble"] == 3 and report["meta"]["ensemble"] == 3
    assert r["images_timed"] == 2


def test_bench_rejects_empty_ensemble():
    with pytest.raises(SystemExit, match="at least 1 model"):
        main(["bench", "--synthetic", "1", "--ensemble", "0"])
