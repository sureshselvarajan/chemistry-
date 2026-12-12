"""First demonstration: rotating water molecule (experimental gas-phase geometry)."""
from __future__ import annotations

import numpy as np

from chemistry_studio.animation.camera import fit_radius, orbit_path, radius_path, static_target
from chemistry_studio.animation.motion import breathing_vibration, rotate_over_time, rotation_angles
from chemistry_studio.core.geometry import arc_points
from chemistry_studio.science import molecular_data
from chemistry_studio.science.chemistry_validation import validate_molecule
from .base_scene import Caption, FloatingLabel, Polyline, SceneSpec


def build_water_scene(duration_s: float = 12.0, fps: int = 24, vibration: bool = False) -> SceneSpec:
    n = int(round(duration_s * fps))
    mol = molecular_data.water()
    validate_molecule(mol).raise_if_failed()
    # Stand the molecule up: bisector (+y) -> +z, so it spins like a turntable about Z.
    mol = mol.centered().rotated((1, 0, 0), 90.0)
    base = mol.positions
    positions = rotate_over_time(base, (0, 0, 1), rotation_angles(n, 1.0), origin=(0, 0, 0))
    if vibration:  # illustrative breathing, applied on top of the rotation
        wobble = breathing_vibration(base, n, fps, 1.0, 0.03) - base[None]
        positions = positions + wobble
    h_idx = [i for i, a in enumerate(mol.atoms) if a.symbol == "H"]
    o_idx = [i for i, a in enumerate(mol.atoms) if a.symbol == "O"][0]

    center = np.array([0.0, 0.0, 0.0])
    r0 = fit_radius(2.2)
    cam = orbit_path(center, radius_path(r0 * 1.25, r0 * 0.9, n), 18.0, -70.0, -20.0, n)
    tgt = static_target(center, n)

    labels = []
    for i, a in enumerate(mol.atoms):
        off = np.array([0.0, 0.0, 0.62 if a.symbol == "O" else 0.45])
        labels.append(FloatingLabel(a.symbol, positions[:, i, :] + off, size=0.3))
    mid = np.array([arc_points(positions[f, o_idx], positions[f, h_idx[0]],
                               positions[f, h_idx[1]], 0.38, 18) for f in range(n)])
    arc_mid = mid[:, 9, :]
    bis = arc_mid - positions[:, o_idx, :]
    bis = bis / np.linalg.norm(bis, axis=1, keepdims=True)
    labels.append(FloatingLabel("104.5 deg", positions[:, o_idx, :] + bis * 0.72, size=0.17,
                                color=(1.0, 0.85, 0.3)))

    t = lambda frac: max(1, int(round(frac * n)))   # timings scale with duration
    captions = [
        Caption(0, t(0.33), "Water  H2O", "title"),
        Caption(t(0.33), t(0.75), "O-H bond 0.958 A   H-O-H angle 104.5 deg", "info"),
        Caption(t(0.33), n, "Experimental gas-phase geometry (NIST CCCBDB)", "note"),
        Caption(0, t(0.33), "Ball-and-stick model - not electron density", "note"),
    ]
    return SceneSpec(
        name="water_molecule", fps=fps, n_frames=n,
        atom_symbols=mol.symbols, atom_positions=positions,
        bonds=[(b.a, b.b, b.order) for b in mol.bonds],
        camera_positions=cam, camera_targets=tgt,
        captions=captions, labels=labels,
        polylines=[Polyline("angle_arc", mid, 0.015, (1.0, 0.85, 0.3), start=t(0.25), end=n)],
        scene_radius=r0, atom_radius_scale=0.55, bond_radius=0.07, fstop=2.8,
        kind_note="Geometry measured (gas phase); animation is illustrative",
    )
