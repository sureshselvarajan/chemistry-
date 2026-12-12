"""Join rendered PNG frames into an MP4.
    python scripts/make_video.py --frames renders/water/frames --n-frames 288 --out renders/water.mp4
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chemistry_studio.rendering.video_export import export_video, missing_frames  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True)
    p.add_argument("--n-frames", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=int, default=24)
    a = p.parse_args()
    gaps = missing_frames(a.frames, a.n_frames)
    if gaps:
        sys.exit(f"{len(gaps)} frames missing (first {gaps[0]}); re-run the renderer to resume.")
    print("wrote", export_video(a.frames, a.out, a.n_frames, a.fps))


if __name__ == "__main__":
    main()
