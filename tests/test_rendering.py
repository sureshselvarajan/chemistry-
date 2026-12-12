import pytest

from chemistry_studio.rendering import blender_renderer as br
from chemistry_studio.rendering import video_export as ve
from chemistry_studio.rendering.render_config import QUALITY_PRESETS, RenderConfig, get_quality


def test_quality_presets():
    q = get_quality("standard")
    assert (q.width, q.height) == (1280, 720)
    assert set(QUALITY_PRESETS) == {"draft", "standard", "final"}
    with pytest.raises(KeyError):
        get_quality("ultra")
    with pytest.raises(ValueError):
        RenderConfig("bad", 0, 10, 1)


def test_ffmpeg_command():
    cmd = ve.build_ffmpeg_command("frames", "out/x.mp4", fps=24, crf=20)
    assert cmd[0] == "ffmpeg" and "frames/frame_%05d.png" in cmd and cmd[-1] == "out/x.mp4"
    assert cmd[cmd.index("-framerate") + 1] == "24" and "yuv420p" in cmd


def test_missing_frames_resume_logic(tmp_path):
    for i in (0, 1, 3):
        ve.frame_path(tmp_path, i).write_bytes(b"png")
    ve.frame_path(tmp_path, 4).write_bytes(b"")          # empty file counts as missing
    assert ve.missing_frames(tmp_path, 6) == [2, 4, 5]
    assert ve.missing_frames(tmp_path, 6, start=3, end=5) == [4]


def test_export_refuses_incomplete(tmp_path):
    with pytest.raises((RuntimeError,)):
        ve.export_video(tmp_path, tmp_path / "x.mp4", n_frames=3)


def test_concat_command():
    assert ve.build_concat_command("l.txt", "o.mp4")[:4] == ["ffmpeg", "-y", "-f", "concat"]
    with pytest.raises(ValueError):
        ve.concat_clips([], "o.mp4")


def test_blender_module_imports_without_bpy_and_refuses_to_run():
    assert br.bpy is None
    with pytest.raises(RuntimeError, match="bpy not found"):
        br.main(["x", "--", "--scene", "a", "--out", "b"])


def test_script_args_and_parser():
    assert br.script_args(["blender", "-b", "--", "--scene", "s.json"]) == ["--scene", "s.json"]
    assert br.script_args(["blender"]) == []
    a = br.build_arg_parser().parse_args(["--scene", "s", "--out", "o", "--quality", "final", "--still", "3"])
    assert a.quality == "final" and a.still == 3 and a.device == "auto"


def test_fit_text_size():
    assert br.fit_text_size("hi", 1.0, 10.0) == 1.0
    assert br.fit_text_size("x" * 100, 1.0, 10.0) < 0.2
