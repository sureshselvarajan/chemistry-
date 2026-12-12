"""Motion generators. All of these are ILLUSTRATIVE animations, not molecular
dynamics: they move atoms along prescribed paths for visual effect."""
from __future__ import annotations

import numpy as np

from chemistry_studio.core import geometry as geo
from .transitions import get_easing


def rotation_angles(n_frames: int, revolutions: float = 1.0, easing: str = "linear") -> np.ndarray:
    """Angle in degrees for each frame (n_frames,). Last frame is < full turn
    for linear easing so a loop does not repeat the first pose."""
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    ease = get_easing(easing)
    t = np.array([ease(i / n_frames) for i in range(n_frames)])
    return t * 360.0 * revolutions


def rotate_over_time(positions, axis, angles_deg, origin=None) -> np.ndarray:
    """Rotate a rigid set of points by each angle. Returns (n_frames, n_atoms, 3)."""
    pts = geo.as_points(positions)
    o = pts.mean(axis=0) if origin is None else np.asarray(origin, float)
    return np.stack([geo.rotate_points(pts, axis, a, o) for a in angles_deg])


def breathing_vibration(positions, n_frames: int, fps: float, frequency_hz: float = 1.0,
                        amplitude: float = 0.04) -> np.ndarray:
    """Illustrative symmetric 'breathing': every atom oscillates radially about
    the centroid. NOT a computed normal mode and not to scale in time/amplitude."""
    pts = geo.as_points(positions)
    c = pts.mean(axis=0)
    d = pts - c
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    unit = np.divide(d, norms, out=np.zeros_like(d), where=norms > 1e-12)
    t = np.arange(n_frames) / fps
    wave = np.sin(2 * np.pi * frequency_hz * t)[:, None, None]
    return pts[None] + amplitude * wave * unit[None]


def thermal_motion(base_positions, amplitude_per_frame, fps: float, seed: int = 0,
                   n_waves: int = 3, speed_hz: float = 1.5) -> np.ndarray:
    """Smooth, deterministic pseudo-random wobble around lattice sites.
    amplitude_per_frame: (n_frames,) displacement scale in angstrom.
    ILLUSTRATIVE ONLY: not thermal vibration computed from physics."""
    base = geo.as_points(base_positions)
    amp = np.asarray(amplitude_per_frame, float)
    n_frames, n_atoms = len(amp), len(base)
    rng = np.random.default_rng(seed)
    freqs = rng.uniform(0.4, 1.0, size=(n_atoms, 3, n_waves)) * speed_hz
    phases = rng.uniform(0, 2 * np.pi, size=(n_atoms, 3, n_waves))
    t = (np.arange(n_frames) / fps)[:, None, None, None]
    wobble = np.sin(2 * np.pi * freqs[None] * t + phases[None]).sum(axis=-1) / n_waves
    return base[None] + amp[:, None, None] * wobble * 1.5
