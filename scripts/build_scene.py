"""Build a scene JSON on any machine (no Blender needed).
    python scripts/build_scene.py water  --out build/water.json
    python scripts/build_scene.py gallium --out build/gallium.json --duration 20
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chemistry_studio.scenes.gallium import build_gallium_scene  # noqa: E402
from chemistry_studio.scenes.water_molecule import build_water_scene  # noqa: E402

BUILDERS = {"water": build_water_scene, "gallium": build_gallium_scene}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=sorted(BUILDERS))
    p.add_argument("--out", required=True)
    p.add_argument("--duration", type=float, default=None, help="seconds (default: scene's own)")
    p.add_argument("--fps", type=int, default=24)
    a = p.parse_args()
    kwargs = {"fps": a.fps}
    if a.duration is not None:
        kwargs["duration_s"] = a.duration
    spec = BUILDERS[a.scene](**kwargs)
    path = spec.save(a.out)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB): {spec.n_frames} frames, "
          f"{len(spec.atom_symbols)} atoms, {len(spec.bonds)} bonds")


if __name__ == "__main__":
    main()
