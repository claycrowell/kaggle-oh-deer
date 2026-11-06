import math

import pytest

from oh_deer.bias import CLASSES, CLS3_PAIRS, SEASONS, YOUNG, predict, season_of, young_bias

CONFIG = {"global_bias": -1.0, "season_bias": {"summer": 0.0, "sep": 1.25, "off": -2.75}}


def test_classes_and_labels():
    assert CLASSES == ("antlered", "antlerless_adult", "young") and CLASSES[YOUNG] == "young"
    assert ("ANTLERED", "YOUNG") not in CLS3_PAIRS.values()


def test_every_month_has_one_season():
    months = sorted(m for ms in SEASONS.values() for m in ms)
    assert months == list(range(1, 13))
    assert season_of(7) == "summer" and season_of(9) == "sep" and season_of(1) == "off"
    with pytest.raises(ValueError):
        season_of(13)


def test_bias_shifts_only_young():
    logp = [math.log(0.3), math.log(0.3), math.log(0.4)]
    assert predict(logp, 0.0) == ("ANTLERLESS", "YOUNG")
    assert predict(logp, -1.0) == ("ANTLERED", "ADULT")  # ties go to the first class


def test_young_bias_lookup():
    assert young_bias(CONFIG) == -1.0
    for unknown in (None, "", float("nan")):
        assert young_bias(CONFIG, unknown) == -1.0
    assert young_bias(CONFIG, 9) == 1.25 and young_bias(CONFIG, "7") == 0.0 and young_bias(CONFIG, 12.0) == -2.75
