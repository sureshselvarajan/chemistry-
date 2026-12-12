# Chemistry Studio

Scientific 3D molecular animation engine: Python science core + Blender renderer.

```
science / core / animation / scenes   -> plain Python + numpy, tested without Blender
   |  writes scene JSON (all per-frame positions, camera, captions)
rendering/blender_renderer.py          -> runs inside Blender (Kaggle GPU), draws PNG frames
   |
rendering/video_export.py              -> FFmpeg: frames -> MP4
```

## Quick start (development VM)

```bash
bash setup.sh                                              # venv, tests, git commit
.venv/bin/python scripts/build_scene.py water --out build/water.json
.venv/bin/python scripts/build_scene.py gallium --out build/gallium.json
.venv/bin/pytest -q                                        # run the tests any time
```

## Rendering (on Kaggle, where Blender + GPU live)

Open `kaggle/chemistry_studio_render.ipynb` in Kaggle. See `docs/KAGGLE.md`.
Local test of one frame, if you have Blender somewhere:

```bash
blender -b -P scripts/render_scene.py -- --scene build/water.json --out renders/water --quality draft --still 100
```

## What is measured, calculated, illustrative

Every `Molecule` carries `geometry_kind`. See `docs/SCIENCE_NOTES.md`.
Animations (rotation, wobble, melting) are illustrative, never simulations.

## Layout

| Folder | Purpose |
|---|---|
| `chemistry_studio/core` | atoms, bonds, molecules, geometry, visual materials (no Blender) |
| `chemistry_studio/science` | reference data, reactions/balancing, validation, crystal data |
| `chemistry_studio/animation` | motion, camera paths, lighting presets, easing |
| `chemistry_studio/scenes` | water and gallium scene builders -> scene JSON |
| `chemistry_studio/rendering` | Blender renderer, quality presets, FFmpeg export |
| `scripts` | command-line tools |
| `kaggle` | render notebook |
| `data` | exported molecules/reactions, reference notes |
