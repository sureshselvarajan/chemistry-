import numpy as np
import pytest

from chemistry_studio.core.atoms import Atom
from chemistry_studio.core.bonds import Bond
from chemistry_studio.core.molecules import InvalidMoleculeError, Molecule
from chemistry_studio.science import molecular_data as md


@pytest.mark.parametrize("name,formula", [
    ("water", "H2O"), ("carbon_dioxide", "CO2"), ("methane", "CH4"),
    ("oxygen", "O2"), ("hydrogen", "H2"),
])
def test_formulas(name, formula):
    assert md.get_molecule(name).formula == formula


def test_water_bond_angle_is_104_5():
    w = md.water()
    assert w.bond_angle(1, 0, 2) == pytest.approx(104.5, abs=0.01)


def test_water_bond_lengths():
    w = md.water()
    assert w.bond_length(0, 1) == pytest.approx(0.958, abs=1e-6)
    assert w.bond_length(0, 2) == pytest.approx(0.958, abs=1e-6)


def test_co2_linear():
    c = md.carbon_dioxide()
    assert c.bond_angle(0, 1, 2) == pytest.approx(180.0, abs=1e-6)


def test_methane_tetrahedral():
    m = md.methane()
    assert m.bond_angle(1, 0, 2) == pytest.approx(109.47, abs=0.01)


def test_mass_water():
    assert md.water().mass == pytest.approx(18.015, abs=1e-3)


def test_rotation_preserves_geometry():
    w = md.water()
    r = w.rotated((1, 2, 3), 77.0)
    assert r.bond_angle(1, 0, 2) == pytest.approx(104.5, abs=0.01)
    assert r.bond_length(0, 1) == pytest.approx(0.958, abs=1e-6)


def test_translation_moves_all_atoms():
    t = md.water().translated((1, 0, 0))
    assert np.allclose(t.positions[:, 0] - md.water().positions[:, 0], 1.0)


def test_centered_com_at_origin():
    c = md.water().translated((5, 5, 5)).centered()
    assert np.allclose(c.center_of_mass(), 0.0, atol=1e-12)


def test_json_roundtrip(tmp_path):
    w = md.water()
    again = Molecule.from_json(w.to_json())
    assert again.formula == "H2O" and again.geometry_kind == "measured"
    assert np.allclose(again.positions, w.positions)
    p = tmp_path / "w.json"
    w.save(p)
    assert Molecule.load(p).bonds == w.bonds


def test_invalid_json():
    with pytest.raises(InvalidMoleculeError):
        Molecule.from_json("{not json")


def test_missing_field():
    with pytest.raises(InvalidMoleculeError):
        Molecule.from_dict({"name": "x"})


def test_bond_to_missing_atom():
    with pytest.raises(InvalidMoleculeError):
        Molecule("bad", [Atom("H")], [Bond(0, 3)])


def test_measured_requires_source():
    with pytest.raises(InvalidMoleculeError):
        Molecule("x", [Atom("H")], [], "measured", "")


def test_unknown_geometry_kind():
    with pytest.raises(InvalidMoleculeError):
        Molecule("x", [Atom("H")], [], "magic")


def test_empty_molecule():
    with pytest.raises(InvalidMoleculeError):
        Molecule("x", [])


def test_hill_order_with_carbon():
    m = Molecule("x", [Atom("O"), Atom("C", (1, 0, 0)), Atom("H", (2, 0, 0)), Atom("N", (3, 0, 0))],
                 [Bond(0, 1), Bond(1, 2), Bond(2, 3)])
    assert m.formula == "CHNO"


def test_unknown_molecule_name():
    with pytest.raises(KeyError):
        md.get_molecule("unobtainium")
