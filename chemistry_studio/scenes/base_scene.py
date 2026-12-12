"""SceneSpec: everything the Blender renderer needs, as plain data.

The science/animation code builds a SceneSpec (per-frame positions already
computed); the Blender side only draws it. The JSON written by `to_json` is the
only interface between the two."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from chemistry_studio.animation.lighting import get_preset
from chemistry_studio.core.materials import BOND_MATERIAL, material_for, visual_radius

CAPTION_SLOTS = ("title", "note", "info", "status")


class SceneError(ValueError):
    """Raised when a SceneSpec is inconsistent."""


@dataclass
class Caption:
    start: int           # first frame shown (inclusive)
    end: int             # last frame shown (exclusive)
    text: str
    slot: str = "title"


@dataclass
class FloatingLabel:
    text: str
    positions: np.ndarray          # (n_frames, 3) world position
    start: int = 0
    end: int | None = None
    size: float = 0.25             # world units (angstrom scale)
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass
class Polyline:
    name: str
    points: np.ndarray             # (n_frames, n_points, 3)
    radius: float = 0.02
    color: tuple[float, float, float] = (1.0, 0.85, 0.2)
    start: int = 0
    end: int | None = None


@dataclass
class SceneSpec:
    name: str
    fps: int
    n_frames: int
    atom_symbols: list[str]
    atom_positions: np.ndarray      # (n_frames, n_atoms, 3) angstrom
    bonds: list[tuple[int, int, int]]
    camera_positions: np.ndarray    # (n_frames, 3)
    camera_targets: np.ndarray      # (n_frames, 3)
    bond_scale: np.ndarray | None = None   # (n_frames,) 0 hides bonds
    captions: list[Caption] = field(default_factory=list)
    labels: list[FloatingLabel] = field(default_factory=list)
    polylines: list[Polyline] = field(default_factory=list)
    lighting: str = "documentary"
    scene_radius: float = 3.0       # drives light distance/power
    atom_radius_scale: float = 0.55
    bond_radius: float = 0.07
    fstop: float = 4.0
    kind_note: str = "Illustrative visualization"

    def validate(self) -> None:
        n, m = self.n_frames, len(self.atom_symbols)
        if n < 1 or self.fps < 1:
            raise SceneError("n_frames and fps must be >= 1")
        if self.atom_positions.shape != (n, m, 3):
            raise SceneError(f"atom_positions shape {self.atom_positions.shape} != {(n, m, 3)}")
        for name in ("camera_positions", "camera_targets"):
            if getattr(self, name).shape != (n, 3):
                raise SceneError(f"{name} must have shape ({n}, 3)")
        if self.bond_scale is not None and self.bond_scale.shape != (n,):
            raise SceneError("bond_scale must have shape (n_frames,)")
        for a, b, order in self.bonds:
            if not (0 <= a < m and 0 <= b < m and a != b and order in (1, 2, 3)):
                raise SceneError(f"Invalid bond {(a, b, order)}")
        for c in self.captions:
            if c.slot not in CAPTION_SLOTS:
                raise SceneError(f"Unknown caption slot {c.slot!r}")
            if c.end <= c.start:
                raise SceneError(f"Caption {c.text!r} has end <= start")
        for lab in self.labels:
            if lab.positions.shape != (n, 3):
                raise SceneError(f"Label {lab.text!r} positions must have shape ({n}, 3)")
        for pl in self.polylines:
            if pl.points.ndim != 3 or pl.points.shape[0] != n:
                raise SceneError(f"Polyline {pl.name!r} points must be (n_frames, n_points, 3)")
        if not np.all(np.isfinite(self.atom_positions)):
            raise SceneError("atom_positions contain non-finite values")
        try:
            get_preset(self.lighting)
        except KeyError as exc:
            raise SceneError(str(exc)) from exc

    @staticmethod
    def _r(arr: np.ndarray, nd: int = 4) -> list:
        return np.round(arr, nd).tolist()

    def to_dict(self) -> dict:
        self.validate()
        atoms = []
        for s in self.atom_symbols:
            mat = material_for(s)
            atoms.append({
                "symbol": s,
                "radius": round(visual_radius(s, self.atom_radius_scale), 4),
                "color": list(mat.color), "metallic": mat.metallic, "roughness": mat.roughness,
            })
        preset = get_preset(self.lighting)
        return {
            "format": "chemistry_studio.scene/1",
            "name": self.name, "fps": self.fps, "n_frames": self.n_frames,
            "note": self.kind_note,
            "atoms": atoms,
            "bond_style": {"radius": self.bond_radius, "color": list(BOND_MATERIAL.color),
                           "metallic": BOND_MATERIAL.metallic, "roughness": BOND_MATERIAL.roughness},
            "bonds": [list(b) for b in self.bonds],
            "bond_scale": self._r(self.bond_scale, 3) if self.bond_scale is not None else None,
            "atom_positions": self._r(self.atom_positions),
            "camera": {"positions": self._r(self.camera_positions),
                       "targets": self._r(self.camera_targets), "fstop": self.fstop},
            "lighting": preset.to_dict(), "scene_radius": self.scene_radius,
            "captions": [{"start": c.start, "end": c.end, "text": c.text, "slot": c.slot}
                         for c in self.captions],
            "labels": [{"text": l.text, "positions": self._r(l.positions), "start": l.start,
                        "end": self.n_frames if l.end is None else l.end,
                        "size": l.size, "color": list(l.color)} for l in self.labels],
            "polylines": [{"name": p.name, "points": self._r(p.points), "radius": p.radius,
                           "color": list(p.color), "start": p.start,
                           "end": self.n_frames if p.end is None else p.end}
                          for p in self.polylines],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")
        return p
