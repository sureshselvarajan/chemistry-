import pytest

from chemistry_studio.core.bonds import Bond, InvalidBondError


@pytest.mark.parametrize("order", [1, 2, 3])
def test_valid_orders(order):
    assert Bond(0, 1, order).order == order


@pytest.mark.parametrize("order", [0, 4, -1, 1.5, True])
def test_invalid_orders(order):
    with pytest.raises(InvalidBondError):
        Bond(0, 1, order)


def test_self_bond_rejected():
    with pytest.raises(InvalidBondError):
        Bond(2, 2)


def test_negative_index_rejected():
    with pytest.raises(InvalidBondError):
        Bond(-1, 2)


def test_indices_normalised():
    b = Bond(3, 1)
    assert (b.a, b.b) == (1, 3)


def test_roundtrip():
    b = Bond(0, 2, 2)
    assert Bond.from_dict(b.to_dict()) == b
