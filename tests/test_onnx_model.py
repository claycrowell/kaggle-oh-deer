"""The mirror modes of OnnxClassifier, with fake ONNX sessions (no model files needed)."""

import numpy as np
import pytest

from oh_deer import onnx_model as om

BIAS = {"global_bias": 0.0, "season_bias": {"summer": 0.0, "sep": 0.0, "off": -3.0}}


class FakeSession:
    """Plain crops score by their first pixel; mirrored crops (last pixel first) score differently."""

    def __init__(self):
        self.calls = []

    def run(self, names, feeds):
        x = feeds["image"]
        self.calls.append(len(x))
        v = x[:, 0, 0, 0]
        p = np.stack([v, 1 - v, np.full_like(v, 0.05)], axis=1)
        return [p / p.sum(1, keepdims=True)]


def _classifier(mirror, bias=BIAS):
    clf = object.__new__(om.OnnxClassifier)
    clf.sessions, clf.bias, clf.mirror = [FakeSession()], bias, mirror
    clf.mirror_margin, clf.n_crops, clf.n_mirrored = om.MIRROR_MARGIN, 0, 0
    return clf


def _batch(first, last):
    """``N x 3 x 2 x 2`` crops whose top-left pixel is ``first`` and top-right pixel is ``last``."""
    x = np.zeros((len(first), 3, 2, 2), np.float32)
    x[:, 0, 0, 0], x[:, 0, 0, 1] = first, last
    return x


def test_needs_mirror_uses_the_biased_top_two_gap():
    proba = np.array([[0.90, 0.05, 0.05],   # confident: gap log(18) ~ 2.9
                      [0.45, 0.40, 0.15],   # close: gap ~ 0.12
                      [0.40, 0.05, 0.55]])  # young by 0.32 in summer; off-season -3 makes antlered win by 2.1
    assert om.needs_mirror(proba, BIAS, [7, 7, 7]).tolist() == [False, True, True]
    assert om.needs_mirror(proba, BIAS, [7, 7, 11]).tolist() == [False, True, False]
    assert om.needs_mirror(proba, None).tolist() == [False, True, True]
    with pytest.raises(ValueError):
        om.needs_mirror(proba, BIAS, [7])


def test_auto_mirrors_only_close_calls():
    x = _batch(first=[0.95, 0.5], last=[0.2, 0.9])
    auto, always, never = _classifier("auto"), _classifier("always"), _classifier("never")
    pa, pw, pn = auto.predict_batch(x, [7, 7]), always.predict_batch(x, [7, 7]), never.predict_batch(x)
    assert np.allclose(pa[0], pn[0])  # confident: plain pass only
    assert np.allclose(pa[1], pw[1]) and not np.allclose(pa[1], pn[1])  # close: averaged with the mirror
    assert (auto.n_crops, auto.n_mirrored) == (2, 1) and (always.n_mirrored, never.n_mirrored) == (2, 0)
    assert auto.sessions[0].calls == [2, 1]  # the mirrored pass runs on the chosen row only
    assert never.sessions[0].calls == [2]


def test_always_matches_the_old_mean_of_both_passes():
    x = _batch(first=[0.95, 0.5, 0.1], last=[0.2, 0.9, 0.6])
    clf = _classifier("always")
    s = clf.sessions[0]
    old = (s.run(["proba"], {"image": x})[0] + s.run(["proba"], {"image": np.ascontiguousarray(x[..., ::-1])})[0]) / 2
    assert np.allclose(clf.predict_batch(x), old)


def test_labels_use_the_same_bias():
    clf = _classifier("auto")
    proba = np.array([[0.3, 0.2, 0.5]] * 2)
    assert clf.labels(proba, [7, 11]) == [("ANTLERLESS", "YOUNG"), ("ANTLERED", "ADULT")]
