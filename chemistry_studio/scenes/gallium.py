"""Second demonstration: gallium, alpha-Ga lattice warming through its melting point.

HONESTY NOTE: lattice geometry comes from crystallographic data
(science/crystal_data.py). The wobble and the melting are ILLUSTRATIVE
animation, not a molecular-dynamics or physical simulation."""
from __future__ import annotations

import numpy as np

from chemistry_studio.animation.camera import fit_radius, orbit_path, radius_path
from chemistry_studio.animation.motion import thermal_motion
from chemistry_studio.animation.transitions import smoothstep
from chemistry_studio.science.crystal_data import ALPHA_GALLIUM, supercell_positions
from .base_scene import Caption, SceneSpec

T_START_C, T_END_C = 15.0, 45.0
MELT_WINDOW_S = 3.0
LIQUID_AMPLITUDE = 0.5      # angstrom, illustrative
BOND_CUTOFF = 2.6           # angstrom: picks out the short Ga-Ga (dimer) contacts


def build_gallium_scene(duration_s: float = 20.0, fps: int = 24,
                        repeats: tuple[int, int, int] = (3, 2, 3), seed: int = 7) -> SceneSpec:
    s = ALPHA_GALLIUM
    n = int(round(duration_s * fps))
    lattice = supercell_positions(s, *repeats)
    center = lattice.mean(axis=0)
    lattice = lattice - center
    m = len(lattice)

    # bonds between nearest neighbours (the Ga2 pairs, stored adjacent) at t = 0
    d = np.linalg.norm(lattice[:, None] - lattice[None], axis=2)
    ii, jj = np.where(np.triu((d > 1e-6) & (d < BOND_CUTOFF)))
    bonds = [(int(a), int(b), 1) for a, b in zip(ii, jj)]

    temps = np.linspace(T_START_C, T_END_C, n)
    tm = s.melting_point_c
    melt_frame = int(np.searchsorted(temps, tm))
    win = int(MELT_WINDOW_S * fps)
    prog = np.array([smoothstep((f - melt_frame) / max(win, 1)) for f in range(n)])
    solid_amp = 0.04 + 0.08 * np.clip((temps - T_START_C) / (tm - T_START_C), 0, 1)
    amp = solid_amp * (1 - prog) + LIQUID_AMPLITUDE * prog
    positions = thermal_motion(lattice, amp, fps, seed=seed)

    extent = float(np.ptp(lattice, axis=0).max())
    r0 = fit_radius(extent, margin=1.25)
    cam = orbit_path((0, 0, 0), radius_path(r0 * 1.1, r0 * 0.95, n), 24.0, -65.0, 95.0, n)
    tgt = np.zeros((n, 3))

    t = lambda sec: int(round(sec * fps))
    captions = [
        Caption(0, n, "Gallium (Ga)", "title"),
        Caption(0, n, "Simplified atoms-on-lattice model. Motion is illustrative, NOT a molecular dynamics simulation", "note"),
        Caption(0, n, "alpha-Ga: orthorhombic, Cmce, a=4.519 b=7.659 c=4.526 A (bonds: short Ga-Ga pairs)", "info"),
    ]
    for f in range(0, n, 6):
        phase = "solid" if f < melt_frame else ("melting" if f < melt_frame + win else "liquid")
        captions.append(Caption(f, min(f + 6, n),
                                f"T = {temps[f]:.1f} C   {phase}   (melting point {tm:.1f} C)", "status"))
    bond_scale = 1.0 - prog
    return SceneSpec(
        name="gallium", fps=fps, n_frames=n,
        atom_symbols=["Ga"] * m, atom_positions=positions, bonds=bonds,
        camera_positions=cam, camera_targets=tgt, bond_scale=bond_scale, captions=captions,
        scene_radius=r0, atom_radius_scale=0.55, bond_radius=0.12, fstop=8.0,
        kind_note="Lattice from crystallographic data; thermal motion and melting are illustrative",
    )
