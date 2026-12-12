"""Pure-numpy 3D geometry helpers. Units: angstrom and degrees."""
from __future__ import annotations

import numpy as np


def as_points(points) -> np.ndarray:
    arr = np.asarray(points, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {arr.shape}")
    return arr


def distance(p, q) -> float:
    return float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))


def angle_degrees(a, center, b) -> float:
    """Angle a-center-b in degrees (0..180)."""
    u = np.asarray(a, float) - np.asarray(center, float)
    v = np.asarray(b, float) - np.asarray(center, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        raise ValueError("Angle undefined: a point coincides with the centre")
    cosang = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosang)))


def rotation_matrix(axis, angle_deg: float) -> np.ndarray:
    """Rodrigues rotation matrix about `axis` (right-handed)."""
    ax = np.asarray(axis, float)
    n = np.linalg.norm(ax)
    if n == 0:
        raise ValueError("Rotation axis must be non-zero")
    x, y, z = ax / n
    t = np.radians(angle_deg)
    c, s = np.cos(t), np.sin(t)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) * c + (1 - c) * np.outer([x, y, z], [x, y, z]) + s * k


def rotate_points(points, axis, angle_deg: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    pts = as_points(points)
    o = np.asarray(origin, float)
    return (pts - o) @ rotation_matrix(axis, angle_deg).T + o


def translate_points(points, vector) -> np.ndarray:
    return as_points(points) + np.asarray(vector, float)


def centroid(points) -> np.ndarray:
    return as_points(points).mean(axis=0)


def arc_points(center, p1, p2, radius: float, n: int = 16) -> np.ndarray:
    """Points on a circular arc of `radius` around `center`, sweeping from the
    direction of p1 to the direction of p2 (the smaller angle). Shape (n, 3)."""
    c = np.asarray(center, float)
    u = np.asarray(p1, float) - c
    v = np.asarray(p2, float) - c
    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)
    omega = np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))
    if omega < 1e-9:
        return np.tile(c + radius * u, (n, 1))
    ts = np.linspace(0.0, 1.0, n)
    if abs(np.pi - omega) < 1e-6:
        raise ValueError("Arc undefined for a 180 degree angle")
    pts = [(np.sin((1 - t) * omega) * u + np.sin(t * omega) * v) / np.sin(omega) for t in ts]
    return c + radius * np.array(pts)
