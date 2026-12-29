"""Measurement uncertainty per metric (± one standard deviation, same unit as the metric).

Filled from the accuracy study in ACCURACY.md (synthetic-camera test of the 3D fit plus
stroke-to-stroke repeatability). `None` means not measured yet: the app then shows no ±.
"""

from __future__ import annotations

import json
from pathlib import Path

_FILE = Path(__file__).with_name("uncertainty.json")


def _load() -> dict[str, dict]:
    if _FILE.exists():
        return json.loads(_FILE.read_text())
    return {}


_TABLE = _load()


def metric_uncertainty(key: str, value: float) -> float | None:
    """Absolute ± for a metric value. Entries can be absolute ("abs") and/or relative ("rel")."""
    e = _TABLE.get(key)
    if not e or value is None or not (abs(float(value)) < float("inf")):
        return None
    a = float(e.get("abs", 0.0))
    r = float(e.get("rel", 0.0)) * abs(float(value))
    return round((a * a + r * r) ** 0.5, 4)
