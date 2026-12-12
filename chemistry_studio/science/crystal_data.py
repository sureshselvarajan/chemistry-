"""Crystallographic reference data and lattice generation.

alpha-gallium (the stable solid at ambient pressure): orthorhombic, space group
Cmce (No. 64, older symbol Cmca), 8 atoms per conventional cell on Wyckoff
site 8f (0, y, z). Values below were entered from recall of the standard
literature (Bradley 1935; Sharma & Donohue 1962) and MUST be checked against
the original papers or a database (e.g. ICSD/COD) before publication. The unit
tests check them for internal consistency (shortest Ga-Ga contact ~2.48 A - the Ga2 'dimer' - followed by shells near
2.70, 2.73 and 2.79 A, matching the known alpha-Ga environment).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OrthorhombicStructure:
    name: str
    symbol: str
    a: float            # angstrom
    b: float
    c: float
    y: float            # fractional coordinates of Wyckoff 8f (0, y, z)
    z: float
    space_group: str
    melting_point_c: float
    source: str


ALPHA_GALLIUM = OrthorhombicStructure(
    name="alpha-gallium", symbol="Ga",
    a=4.5192, b=7.6586, c=4.5258, y=0.1549, z=0.0810,
    space_group="Cmce (No. 64)", melting_point_c=29.7646,
    source="Bradley 1935 / Sharma & Donohue 1962 (entered from recall; verify)",
)


def fractional_sites(s: OrthorhombicStructure) -> np.ndarray:
    """The 8 fractional positions of one conventional cell (Cmce, site 8f)."""
    y, z = s.y, s.z
    base = np.array([
        [0.0, y, z],
        [0.0, 0.5 - y, 0.5 + z],
        [0.0, -y, -z],
        [0.0, 0.5 + y, 0.5 - z],
    ])
    sites = np.vstack([base, base + np.array([0.5, 0.5, 0.0])])
    return sites % 1.0


def dimer_grouped_sites(s: OrthorhombicStructure) -> np.ndarray:
    """The same 8 sites, but each one is paired with its short-contact partner
    using the nearest periodic image (no wrapping), so every Ga2 pair sits
    together inside a finite supercell. Pairs are returned adjacent: rows 2k, 2k+1."""
    frac = fractional_sites(s)
    cell = np.array([s.a, s.b, s.c])
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    used: set[int] = set()
    out: list[np.ndarray] = []
    for i in range(len(frac)):
        if i in used:
            continue
        best = (np.inf, None, None)
        for j in range(len(frac)):
            if j == i or j in used:
                continue
            for sh in shifts:
                d = np.linalg.norm((frac[j] + sh - frac[i]) * cell)
                if d < best[0]:
                    best = (d, j, sh)
        _, j, sh = best
        used.update((i, j))
        out += [frac[i], frac[j] + sh]
    return np.array(out)


def supercell_positions(s: OrthorhombicStructure, nx: int, ny: int, nz: int) -> np.ndarray:
    """Cartesian positions (angstrom) of an nx x ny x nz supercell, shape (8*nx*ny*nz, 3).
    Atoms are ordered so that Ga2 pairs are adjacent (rows 2k, 2k+1)."""
    if min(nx, ny, nz) < 1:
        raise ValueError("Supercell repeats must be >= 1")
    frac = dimer_grouped_sites(s)
    cell = np.array([s.a, s.b, s.c])
    out = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                out.append((frac + np.array([i, j, k])) * cell)
    return np.vstack(out)


def cell_volume(s: OrthorhombicStructure) -> float:
    return s.a * s.b * s.c


def nearest_neighbour_distance(s: OrthorhombicStructure) -> float:
    """Shortest interatomic distance using periodic images (angstrom)."""
    frac = fractional_sites(s)
    cell = np.array([s.a, s.b, s.c])
    best = np.inf
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    for p in frac:
        for q in frac:
            for sh in shifts:
                d = np.linalg.norm((q + sh - p) * cell)
                if 1e-6 < d < best:
                    best = d
    return float(best)
