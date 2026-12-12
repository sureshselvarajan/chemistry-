"""Render quality presets. No numpy/bpy: safe to import inside Blender's Python."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RenderConfig:
    name: str
    width: int
    height: int
    samples: int
    denoise: bool = True

    def __post_init__(self) -> None:
        if min(self.width, self.height, self.samples) < 1:
            raise ValueError("width, height and samples must be >= 1")


QUALITY_PRESETS: dict[str, RenderConfig] = {
    "draft": RenderConfig("draft", 640, 360, 16),
    "standard": RenderConfig("standard", 1280, 720, 64),   # 720p target
    "final": RenderConfig("final", 1920, 1080, 128),
}


def get_quality(name: str) -> RenderConfig:
    if name not in QUALITY_PRESETS:
        raise KeyError(f"Unknown quality {name!r}. Available: {sorted(QUALITY_PRESETS)}")
    return QUALITY_PRESETS[name]
