"""Camera path generators (Blender convention: Z up). Pure numpy."""
from __future__ import annotations

import math

import numpy as np

from .transitions import get_easing

DEFAULT_FOV_DEG = 39.6  # horizontal FOV of a 50 mm lens on a 36 mm sensor


def fit_radius(extent: float, fov_deg: float = DEFAULT_FOV_DEG, margin: float = 1.35) -> float:
    """Distance at which an object of size `extent` fills the frame / margin."""
    return margin * extent / (2 * math.tan(math.radians(fov_deg) / 2))


def orbit_path(center, radius, elevation_deg, start_az_deg, end_az_deg, n_frames,
               easing: str = "smoothstep") -> np.ndarray:
    """Camera positions (n_frames, 3) circling `center`. `radius` may be a float
    or an array of length n_frames (for a dolly in/out while orbiting)."""
    c = np.asarray(center, float)
    ease = get_easing(easing)
    rad = np.broadcast_to(np.asarray(radius, float), (n_frames,))
    el = math.radians(elevation_deg)
    out = np.zeros((n_frames, 3))
    for i in range(n_frames):
        t = ease(i / max(n_frames - 1, 1))
        az = math.radians(start_az_deg + (end_az_deg - start_az_deg) * t)
        r = rad[i]
        out[i] = c + r * np.array([math.cos(el) * math.cos(az),
                                   math.cos(el) * math.sin(az),
                                   math.sin(el)])
    return out


def radius_path(start: float, end: float, n_frames: int, easing: str = "smoothstep") -> np.ndarray:
    ease = get_easing(easing)
    return np.array([start + (end - start) * ease(i / max(n_frames - 1, 1))
                     for i in range(n_frames)])


def static_target(center, n_frames: int) -> np.ndarray:
    return np.tile(np.asarray(center, float), (n_frames, 1))
