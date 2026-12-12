import numpy as np
import pytest

from chemistry_studio.animation import camera, lighting, motion, transitions
from chemistry_studio.core import geometry as geo
from chemistry_studio.science import molecular_data as md


def test_easings_bounds():
    for name in ("linear", "smoothstep", "cubic"):
        f = transitions.get_easing(name)
        assert f(0) == 0 and f(1) == pytest.approx(1.0) and f(-1) == 0 and f(2) == pytest.approx(1.0)


def test_unknown_easing():
    with pytest.raises(KeyError):
        transitions.get_easing("bouncy")


def test_progress():
    assert transitions.progress(5, 10, 20) == 0
    assert transitions.progress(25, 10, 20) == 1
    assert transitions.progress(15, 10, 20, "linear") == pytest.approx(0.5)


def test_rotation_angles_full_turn():
    a = motion.rotation_angles(24, 1.0)
    assert a[0] == 0 and a[-1] == pytest.approx(345.0)


def test_rotate_over_time_rigid():
    pts = md.water().positions
    out = motion.rotate_over_time(pts, (0, 0, 1), motion.rotation_angles(10))
    assert out.shape == (10, 3, 3)
    d0 = geo.distance(out[0][0], out[0][1])
    assert all(geo.distance(f[0], f[1]) == pytest.approx(d0) for f in out)


def test_breathing_shape_and_amplitude():
    pts = md.water().positions
    out = motion.breathing_vibration(pts, 48, 24, 1.0, 0.05)
    assert out.shape == (48, 3, 3)
    assert np.abs(out - pts[None]).max() <= 0.05 + 1e-9


def test_thermal_motion_deterministic_and_scaled():
    base = np.zeros((4, 3))
    amp = np.array([0.0, 0.1, 0.5])
    a = motion.thermal_motion(base, amp, 24, seed=1)
    b = motion.thermal_motion(base, amp, 24, seed=1)
    assert np.array_equal(a, b)
    assert np.allclose(a[0], 0.0)
    assert np.abs(a[2]).max() > np.abs(a[1]).max()


def test_orbit_path_radius_and_elevation():
    p = camera.orbit_path((0, 0, 0), 10.0, 30.0, 0.0, 90.0, 12, "linear")
    assert np.allclose(np.linalg.norm(p, axis=1), 10.0)
    assert np.allclose(p[:, 2], 5.0)


def test_fit_radius_positive_and_scales():
    assert camera.fit_radius(2.0) < camera.fit_radius(4.0)


def test_lighting_presets():
    p = lighting.get_preset("documentary")
    assert len(p.to_dict()["lights"]) == 3
    with pytest.raises(KeyError):
        lighting.get_preset("disco")
