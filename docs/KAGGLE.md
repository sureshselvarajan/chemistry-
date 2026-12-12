# Rendering on Kaggle

1. Put this repository on GitHub (private is fine). Kaggle clones it.
2. New Kaggle notebook -> upload `kaggle/chemistry_studio_render.ipynb` (File > Import).
3. Settings: **Internet On**, **Accelerator: GPU** (T4 or P100), Persistence: Files only.
4. Edit the first code cell (`REPO_URL`, `SCENE`, `QUALITY`) and run all cells.

## Resume behaviour
Frames are written as `frame_00000.png` ... into `/kaggle/working/renders/<scene>/frames`.
A frame that exists is never re-rendered; a half-written frame uses a `.part` name and is
ignored. If the session dies, re-run the same cells (or download/re-upload the frames
folder as a Kaggle dataset first) and rendering continues where it stopped.

## Limits to keep in mind (check Kaggle's current docs; these change)
- Sessions end after several hours, and idle sessions are shut down. Weekly GPU hours are limited.
- `/kaggle/working` is limited (about 20 GB at the time of writing). 720p PNG frames for a
  20 s clip are a few hundred MB; 1080p "final" quality is larger. Delete frames after the MP4 is made.
- Do not commit videos or frames to Git (`.gitignore` already excludes them).
- Several GPUs do not automatically cooperate in one Blender render. The renderer uses the
  first GPU by default (`--all-gpus` to try all). For two GPUs, run two processes with
  different `--start/--end` ranges and `CUDA_VISIBLE_DEVICES=0` / `=1` (cell provided).

## Blender version
The notebook downloads Blender 4.2.x (LTS) from download.blender.org. If the file name has
changed, adjust `BLENDER_URL` in the first cell. The renderer targets Blender 4.x Python API.

## Untested warning
`blender_renderer.py` was written without the ability to run Blender. Run a single draft frame first
(`--still 100 --quality draft`), and send the error text if anything fails; expect small fixes.
