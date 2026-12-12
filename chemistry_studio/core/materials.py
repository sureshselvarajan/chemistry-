"""Visual (not physical) material presets per element. No Blender imports.

Colours follow common CPK-style conventions and are purely illustrative:
atoms do not have colours."""
from __future__ import annotations

from dataclasses import dataclass

from .atoms import get_element


@dataclass(frozen=True)
class MaterialSpec:
    color: tuple[float, float, float, float]  # linear-ish RGBA 0..1
    metallic: float = 0.0
    roughness: float = 0.35


ELEMENT_MATERIALS: dict[str, MaterialSpec] = {
    "H": MaterialSpec((0.93, 0.93, 0.96, 1.0), 0.0, 0.30),
    "C": MaterialSpec((0.10, 0.10, 0.12, 1.0), 0.0, 0.40),
    "N": MaterialSpec((0.15, 0.25, 0.85, 1.0), 0.0, 0.30),
    "O": MaterialSpec((0.85, 0.08, 0.06, 1.0), 0.0, 0.25),
    "Ga": MaterialSpec((0.72, 0.76, 0.82, 1.0), 0.95, 0.22),
}
DEFAULT_MATERIAL = MaterialSpec((0.6, 0.6, 0.6, 1.0), 0.0, 0.4)
BOND_MATERIAL = MaterialSpec((0.62, 0.64, 0.68, 1.0), 0.4, 0.30)


def material_for(symbol: str) -> MaterialSpec:
    get_element(symbol)  # validates
    return ELEMENT_MATERIALS.get(symbol, DEFAULT_MATERIAL)


def visual_radius(symbol: str, scale: float = 0.55) -> float:
    """Ball radius for ball-and-stick drawing = scale x covalent radius (A).
    This is a drawing choice, not an atomic size."""
    return get_element(symbol).covalent_radius * scale
