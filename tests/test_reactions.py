import pytest

from chemistry_studio.science.chemical_properties import molar_mass
from chemistry_studio.science.reactions import ReactionError, balance, parse_formula, parse_reaction


def test_parse_simple():
    assert parse_formula("H2O") == {"H": 2, "O": 1}


def test_parse_parentheses():
    assert parse_formula("Ca(OH)2") == {"Ca": 1, "O": 2, "H": 2}
    assert parse_formula("Al2(SO4)3") == {"Al": 2, "S": 3, "O": 12}


@pytest.mark.parametrize("bad", ["", "h2o", "H2(", "H)2", "2H", "H2O!"])
def test_parse_invalid(bad):
    with pytest.raises(ReactionError):
        parse_formula(bad)


def test_balanced_detection():
    assert parse_reaction("2H2 + O2 -> 2H2O").is_balanced()
    r = parse_reaction("H2 + O2 -> H2O")
    assert not r.is_balanced() and r.imbalance() == {"O": 1}


def test_balance_water():
    assert str(balance("H2 + O2 -> H2O")) == "2 H2 + O2 -> 2 H2O"


def test_balance_methane_combustion():
    r = balance("CH4 + O2 -> CO2 + H2O")
    assert str(r) == "CH4 + 2 O2 -> CO2 + 2 H2O" and r.is_balanced()


def test_balance_harder():
    r = balance("Fe + O2 -> Fe2O3")
    assert str(r) == "4 Fe + 3 O2 -> 2 Fe2O3" and r.is_balanced()
    r = balance("C3H8 + O2 -> CO2 + H2O")
    assert str(r) == "C3H8 + 5 O2 -> 3 CO2 + 4 H2O"


def test_unbalanceable():
    with pytest.raises(ReactionError):
        balance("H2 -> O2")


def test_two_arrows():
    with pytest.raises(ReactionError):
        parse_reaction("A -> B -> C")


def test_molar_mass():
    assert molar_mass("H2O") == pytest.approx(18.015, abs=1e-3)
    assert molar_mass("CO2") == pytest.approx(44.009, abs=1e-3)
