import numpy as np
import pytest

from chemistry_studio.core import geometry as geo


def test_distance():
    assert geo.distance((0, 0, 0), (3, 4, 0)) == pytest.approx(5.0)


def test_angle_right():
    assert geo.angle_degrees((1, 0, 0), (0, 0, 0), (0, 1, 0)) == pytest.approx(90.0)


def test_angle_zero_length_raises():
    with pytest.raises(ValueError):
        geo.angle_degrees((0, 0, 0), (0, 0, 0), (1, 0, 0))


def test_rotation_about_z():
    out = geo.rotate_points([[1, 0, 0]], (0, 0, 1), 90.0)
    assert np.allclose(out, [[0, 1, 0]], atol=1e-12)


def test_rotation_preserves_distances():
    pts = np.array([[1, 0, 0], [0, 2, 1], [0.5, 0.5, 0.5]])
    out = geo.rotate_points(pts, (1, 1, 0), 37.0, origin=(0.2, 0.1, 0))
    assert geo.distance(pts[0], pts[1]) == pytest.approx(geo.distance(out[0], out[1]))


def test_zero_axis_raises():
    with pytest.raises(ValueError):
        geo.rotation_matrix((0, 0, 0), 10)


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        geo.as_points([[1, 2]])


def test_arc_points_radius_and_ends():
    arc = geo.arc_points((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.5, 9)
    assert np.allclose(np.linalg.norm(arc, axis=1), 0.5)
    assert np.allclose(arc[0], [0.5, 0, 0]) and np.allclose(arc[-1], [0, 0.5, 0])
