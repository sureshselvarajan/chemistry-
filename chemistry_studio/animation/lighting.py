"""Lighting presets as plain data. Positions are directions from the subject;
Blender-side code scales distance and power with the scene radius R:
  location = centre + normalize(direction) * 2R ;  watts = energy_per_r2 * R^2"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class LightSpec:
    name: str
    kind: str                       # "AREA" or "POINT"
    direction: tuple[float, float, float]
    energy_per_r2: float
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    size_factor: float = 0.8        # area-light size as a fraction of R


@dataclass(frozen=True)
class LightingPreset:
    name: str
    background: tuple[float, float, float]
    background_strength: float
    lights: tuple[LightSpec, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lights"] = [asdict(light) for light in self.lights]
        return d


PRESETS: dict[str, LightingPreset] = {
    "documentary": LightingPreset(
        "documentary", (0.008, 0.010, 0.018), 1.0,
        (
            LightSpec("key", "AREA", (1.0, -1.2, 1.0), 60.0, (1.0, 0.96, 0.9)),
            LightSpec("fill", "AREA", (-1.4, -0.6, 0.4), 22.0, (0.75, 0.85, 1.0), 1.2),
            LightSpec("rim", "AREA", (-0.3, 1.5, 0.8), 70.0, (0.6, 0.8, 1.0), 0.6),
        ),
    ),
    "clean_studio": LightingPreset(
        "clean_studio", (0.04, 0.04, 0.045), 1.0,
        (
            LightSpec("key", "AREA", (1.0, -1.0, 1.2), 50.0),
            LightSpec("fill", "AREA", (-1.0, -1.0, 0.5), 30.0),
        ),
    ),
}


def get_preset(name: str) -> LightingPreset:
    if name not in PRESETS:
        raise KeyError(f"Unknown lighting preset {name!r}. Available: {sorted(PRESETS)}")
    return PRESETS[name]
