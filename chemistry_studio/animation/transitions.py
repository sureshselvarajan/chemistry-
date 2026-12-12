"""Easing and blending helpers (pure Python/numpy)."""
from __future__ import annotations

import numpy as np


def linear(t: float) -> float:
    return float(np.clip(t, 0.0, 1.0))


def smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3 - 2 * t)


def ease_in_out_cubic(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 4 * t**3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


EASINGS = {"linear": linear, "smoothstep": smoothstep, "cubic": ease_in_out_cubic}


def get_easing(name: str):
    if name not in EASINGS:
        raise KeyError(f"Unknown easing {name!r}. Available: {sorted(EASINGS)}")
    return EASINGS[name]


def progress(frame: int, start: int, end: int, easing: str = "smoothstep") -> float:
    """0 before `start`, 1 after `end`, eased in between."""
    if end <= start:
        return 1.0 if frame >= end else 0.0
    return get_easing(easing)((frame - start) / (end - start))


def interpolate_positions(a, b, t: float) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a + (b - a) * float(t)
