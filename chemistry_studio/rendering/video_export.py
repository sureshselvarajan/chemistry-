"""FFmpeg helpers: frames -> MP4, clip concatenation, resume support."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

FRAME_PATTERN = "frame_{:05d}.png"


def frame_path(frames_dir, index: int) -> Path:
    return Path(frames_dir) / FRAME_PATTERN.format(index)


def missing_frames(frames_dir, n_frames: int, start: int = 0, end: int | None = None) -> list[int]:
    """Frame indices in [start, end) whose PNG is absent or empty (used to resume)."""
    end = n_frames if end is None else min(end, n_frames)
    out = []
    for i in range(start, end):
        p = frame_path(frames_dir, i)
        if not p.exists() or p.stat().st_size == 0:
            out.append(i)
    return out


def build_ffmpeg_command(frames_dir, out_path, fps: int = 24, crf: int = 18) -> list[str]:
    pattern = str(Path(frames_dir) / "frame_%05d.png")
    return [
        "ffmpeg", "-y", "-framerate", str(fps), "-i", pattern,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-movflags", "+faststart", str(out_path),
    ]


def export_video(frames_dir, out_path, n_frames: int, fps: int = 24, crf: int = 18) -> Path:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    gaps = missing_frames(frames_dir, n_frames)
    if gaps:
        raise RuntimeError(f"{len(gaps)} frames missing (first: {gaps[0]}); finish rendering first")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(build_ffmpeg_command(frames_dir, out_path, fps, crf), check=True)
    return Path(out_path)


def build_concat_command(list_file, out_path) -> list[str]:
    return ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-c", "copy", str(out_path)]


def concat_clips(clips: list, out_path) -> Path:
    """Join MP4 clips that share codec/resolution/fps (stream copy, no re-encode)."""
    if not clips:
        raise ValueError("No clips to concatenate")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(c).resolve()}'\n" for c in clips), encoding="utf-8")
    subprocess.run(build_concat_command(lst, out), check=True)
    return out
