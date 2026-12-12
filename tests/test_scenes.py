import json

import numpy as np
import pytest

from chemistry_studio.scenes.base_scene import Caption, SceneError, SceneSpec
from chemistry_studio.scenes.gallium import build_gallium_scene
from chemistry_studio.scenes.water_molecule import build_water_scene


def test_water_scene_valid_and_shaped():
    s = build_water_scene(duration_s=2, fps=24)
    s.validate()
    assert s.n_frames == 48 and s.atom_positions.shape == (48, 3, 3)
    assert len(s.bonds) == 2 and sorted(s.atom_symbols) == ["H", "H", "O"]


def test_water_geometry_preserved_every_frame():
    s = build_water_scene(duration_s=2, fps=24)
    sym = s.atom_symbols
    o = sym.index("O")
    h = [i for i, x in enumerate(sym) if x == "H"]
    for f in range(0, s.n_frames, 7):
        p = s.atom_positions[f]
        u, v = p[h[0]] - p[o], p[h[1]] - p[o]
        ang = np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
        assert ang == pytest.approx(104.5, abs=0.01)
        assert np.linalg.norm(u) == pytest.approx(0.958, abs=1e-6)


def test_water_scene_json_roundtrip():
    d = json.loads(build_water_scene(duration_s=1, fps=24).to_json())
    assert d["format"] == "chemistry_studio.scene/1" and len(d["atom_positions"]) == 24
    assert {c["slot"] for c in d["captions"]} >= {"title", "info", "note"}
    assert d["labels"] and d["polylines"][0]["name"] == "angle_arc"


def test_gallium_scene_phases():
    s = build_gallium_scene(duration_s=10, fps=12, repeats=(2, 1, 2))
    s.validate()
    assert s.bond_scale[0] == 1.0 and s.bond_scale[-1] == 0.0
    assert len(s.bonds) > 0
    disp = np.linalg.norm(s.atom_positions - s.atom_positions[0:1].mean(axis=0) * 0, axis=2)
    assert s.atom_positions.shape[1] == len(s.atom_symbols) == 32
    statuses = [c.text for c in s.captions if c.slot == "status"]
    assert "solid" in statuses[0] and "liquid" in statuses[-1]
    note = [c.text for c in s.captions if c.slot == "note"][0]
    assert "NOT a molecular dynamics" in note


def test_gallium_bonds_are_short_contacts():
    s = build_gallium_scene(duration_s=1, fps=12, repeats=(2, 1, 2))
    p0 = s.atom_positions[0]
    # at frame 0 amplitude is tiny, so bonded pairs stay near 2.44 A
    for a, b, _ in s.bonds:
        assert np.linalg.norm(p0[a] - p0[b]) == pytest.approx(2.44, abs=0.3)


def _tiny(**kw):
    n = 2
    base = dict(name="t", fps=24, n_frames=n, atom_symbols=["H", "H"],
                atom_positions=np.zeros((n, 2, 3)), bonds=[(0, 1, 1)],
                camera_positions=np.ones((n, 3)), camera_targets=np.zeros((n, 3)))
    base.update(kw)
    return SceneSpec(**base)


def test_scene_validation_errors():
    _tiny().validate()
    with pytest.raises(SceneError):
        _tiny(atom_positions=np.zeros((3, 2, 3))).validate()
    with pytest.raises(SceneError):
        _tiny(bonds=[(0, 5, 1)]).validate()
    with pytest.raises(SceneError):
        _tiny(captions=[Caption(0, 1, "x", "nowhere")]).validate()
    with pytest.raises(SceneError):
        _tiny(captions=[Caption(5, 5, "x", "title")]).validate()
    with pytest.raises(SceneError):
        _tiny(lighting="disco").validate()
