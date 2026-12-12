import pytest

from chemistry_studio.core.atoms import Atom, InvalidAtomError, InvalidElementError, get_element


@pytest.mark.parametrize("sym", ["H", "C", "N", "O", "Ga"])
def test_valid_symbols(sym):
    assert get_element(sym).symbol == sym


@pytest.mark.parametrize("sym", ["Xx", "h", "GA", "", None, 8])
def test_invalid_symbols(sym):
    with pytest.raises(InvalidElementError):
        get_element(sym)


def test_atom_creation_defaults_to_origin():
    a = Atom("O")
    assert a.position == (0.0, 0.0, 0.0)
    assert a.element.atomic_number == 8


def test_atom_rejects_bad_symbol():
    with pytest.raises(InvalidElementError):
        Atom("Zz")


@pytest.mark.parametrize("pos", [(0, 0), (0, 0, 0, 0), (0, 0, float("nan")),
                                 (float("inf"), 0, 0), ("a", 0, 0)])
def test_atom_rejects_bad_position(pos):
    with pytest.raises(InvalidAtomError):
        Atom("H", pos)


def test_atom_translation_returns_new_atom():
    a = Atom("H", (1, 2, 3))
    b = a.translated(1, 1, 1)
    assert b.position == (2.0, 3.0, 4.0)
    assert a.position == (1.0, 2.0, 3.0)
