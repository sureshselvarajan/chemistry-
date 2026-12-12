# Architecture notes

Changes from the original brief (and why):
- `data/references/` and `docs/` added: sources live next to the data they justify.
- `science/crystal_data.py` added: crystal lattices are not molecules.
- `kaggle/` added: the render notebook is versioned with the code.
- `scenes/base_scene.py` defines `SceneSpec`, the only interface between science code and Blender.
  The renderer is therefore frame-driven (positions computed in Python, drawn in Blender)
  rather than relying on Blender keyframes. This keeps all motion testable without Blender
  and makes frame-level resume trivial.
- `rendering/render_config.py` and `video_export.py` use no numpy/bpy so they import anywhere.

Data flow: molecule/crystal data -> animation functions -> `SceneSpec` -> `scene.json` ->
`blender_renderer` -> `frame_00000.png ...` -> FFmpeg -> MP4.
