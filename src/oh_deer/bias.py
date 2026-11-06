"""Turn the model's 3-class probabilities into antler and age labels.

The model outputs ``p(antlered)``, ``p(antlerless_adult)`` and ``p(young)``. A shipped bias
(``bias.json`` next to the model) is added to ``log p(young)`` before the argmax, with one value
per season block when the image's month is known and a global value otherwise.

Pure Python.
"""

from __future__ import annotations

from collections.abc import Sequence

CLS3_PAIRS = {
    "antlered": ("ANTLERED", "ADULT"),
    "antlerless_adult": ("ANTLERLESS", "ADULT"),
    "young": ("ANTLERLESS", "YOUNG"),
}
CLASSES = tuple(sorted(CLS3_PAIRS))
YOUNG = CLASSES.index("young")

SEASONS = {"summer": (6, 7, 8), "sep": (9,), "off": (10, 11, 12, 1, 2, 3, 4, 5)}


def season_of(month: int) -> str:
    for name, months in SEASONS.items():
        if month in months:
            return name
    raise ValueError(f"month {month!r} is not 1-12")


def predict(logp: Sequence[float], bias: float) -> tuple[str, str]:
    """``(antler_status, age_status)`` for log-probabilities in :data:`CLASSES` order."""
    shifted = [v + bias if i == YOUNG else v for i, v in enumerate(logp)]
    return CLS3_PAIRS[CLASSES[max(range(len(shifted)), key=shifted.__getitem__)]]


def young_bias(config: dict, month: int | None = None) -> float:
    """The young bias to apply for one image: the season one when ``month`` is known, else the global one.

    ``None``, ``""`` and NaN (a blank CSV cell read by pandas) count as unknown; ``"7"`` and ``7.0`` are July.
    """
    if month is None or month == "" or month != month:
        return float(config["global_bias"])
    return float(config["season_bias"][season_of(int(float(month)))])
