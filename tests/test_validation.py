import pytest

from chemistry_studio.core.atoms import Atom
from chemistry_studio.core.bonds import Bond
from chemistry_studio.core.molecules import Molecule
from chemistry_studio.science import molecular_data as md
from chemistry_studio.science.chemistry_validation import validate_molecule, validate_reaction
from chemistry_studio.science.reactions import parse_reaction


@pytest.mark.parametrize("name", ["water", "carbon_dioxide", "methane", "oxygen", "hydrogen"])
def test_reference_molecules_validate(name):
    rep = validate_molecule(md.get_molecule(name))
    assert rep.ok, rep.errors


def test_wrong_expected_formula():
    assert not validate_molecule(md.water(), expected_formula="H2O2").ok


def test_bad_water_angle_detected():
    w = md.water()
    bent = Molecule("w", [w.atoms[0], w.atoms[1], Atom("H", (0.0, -0.958, 0.0))], w.bonds,
                    "measured", "test")
    rep = validate_molecule(bent)
    assert not rep.ok and any("Angle" in e for e in rep.errors)


def test_bond_length_off_reference_detected():
    m = Molecule("h2", [Atom("H", (0, 0, 0)), Atom("H", (0.9, 0, 0))], [Bond(0, 1)], "measured", "test")
    assert any("reference" in e for e in validate_molecule(m).errors)


def test_implausible_bond_length():
    m = Molecule("x", [Atom("C", (0, 0, 0)), Atom("H", (3.0, 0, 0))], [Bond(0, 1)])
    assert not validate_molecule(m).ok


def test_valence_exceeded():
    atoms = [Atom("H", (0, 0, 0)), Atom("O", (0.96, 0, 0)), Atom("H", (0, 0.96, 0)), Atom("H", (0.96, 0.96, 0))]
    m = Molecule("x", atoms, [Bond(0, 1), Bond(1, 2), Bond(1, 3)])
    assert any("bond-order sum" in e for e in validate_molecule(m).errors)


def test_h3o_plus_allowed_with_formal_charge():
    atoms = [Atom("O", (0, 0, 0)), Atom("H", (0.97, 0, 0)), Atom("H", (-0.5, 0.83, 0)), Atom("H", (-0.5, -0.83, 0))]
    m = Molecule("h3o", atoms, [Bond(0, 1), Bond(0, 2), Bond(0, 3)], charge=1, formal_charges={0: 1})
    assert validate_molecule(m, check_reference=False).ok


def test_formal_charge_sum_mismatch():
    m = Molecule("x", [Atom("H"), Atom("H", (0.74, 0, 0))], [Bond(0, 1)], charge=0, formal_charges={0: 1})
    assert any("Formal charges" in e for e in validate_molecule(m).errors)


def test_disconnected_molecule():
    m = Molecule("x", [Atom("H"), Atom("H", (5, 0, 0))], [])
    assert not validate_molecule(m).ok
    assert validate_molecule(m, allow_fragments=True).ok


def test_duplicate_bond_and_clash():
    m = Molecule("x", [Atom("H"), Atom("H", (0.1, 0, 0))], [Bond(0, 1), Bond(1, 0)])
    errs = validate_molecule(m).errors
    assert any("Duplicate" in e for e in errs) and any("closer" in e for e in errs)


def test_illustrative_warns():
    m = Molecule("x", [Atom("H"), Atom("H", (0.74, 0, 0))], [Bond(0, 1)])
    assert validate_molecule(m).warnings


def test_reaction_validation():
    assert validate_reaction(parse_reaction("2H2 + O2 -> 2H2O")).ok
    assert not validate_reaction(parse_reaction("H2 + O2 -> H2O")).ok
