"""Elements and atoms. Units: positions in angstrom (A), masses in u."""
from __future__ import annotations

import math
from dataclasses import dataclass


class InvalidElementError(ValueError):
    """Raised for an unknown or badly formatted element symbol."""


class InvalidAtomError(ValueError):
    """Raised when an atom's data (e.g. position) is invalid."""


@dataclass(frozen=True)
class Element:
    symbol: str
    name: str
    atomic_number: int
    atomic_mass: float       # u, IUPAC conventional value
    covalent_radius: float   # A, Cordero et al. 2008 (single bond)


ELEMENTS: dict[str, Element] = {
    e.symbol: e
    for e in (
        Element("H", "Hydrogen", 1, 1.008, 0.31),
        Element("C", "Carbon", 6, 12.011, 0.76),
        Element("N", "Nitrogen", 7, 14.007, 0.71),
        Element("O", "Oxygen", 8, 15.999, 0.66),
        Element("Ga", "Gallium", 31, 69.723, 1.22),
    )
}


def known_symbols() -> list[str]:
    return sorted(ELEMENTS)


def get_element(symbol: str) -> Element:
    """Return the Element for an exact, case-sensitive symbol."""
    if not isinstance(symbol, str) or symbol not in ELEMENTS:
        raise InvalidElementError(
            f"Unknown element symbol {symbol!r}. Known: {known_symbols()}"
        )
    return ELEMENTS[symbol]


@dataclass(frozen=True)
class Atom:
    symbol: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        get_element(self.symbol)
        try:
            pos = tuple(float(x) for x in self.position)
        except (TypeError, ValueError) as exc:
            raise InvalidAtomError(f"Bad position {self.position!r}") from exc
        if len(pos) != 3 or not all(math.isfinite(x) for x in pos):
            raise InvalidAtomError(
                f"Position must be 3 finite numbers, got {self.position!r}"
            )
        object.__setattr__(self, "position", pos)

    @property
    def element(self) -> Element:
        return get_element(self.symbol)

    def translated(self, dx: float, dy: float, dz: float) -> "Atom":
        x, y, z = self.position
        return Atom(self.symbol, (x + dx, y + dy, z + dz))
