"""Simple derived properties. Masses from IUPAC conventional values (see atoms.py)."""
from __future__ import annotations

from chemistry_studio.core.atoms import get_element
from .reactions import parse_formula

# Typical valences used only for sanity checks (not a bonding theory).
MAX_VALENCE: dict[str, int] = {"H": 1, "C": 4, "N": 3, "O": 2}
# Valence allowed when the atom carries a positive formal charge (e.g. NH4+, H3O+).
MAX_VALENCE_POSITIVE: dict[str, int] = {"N": 4, "O": 3}


def molar_mass(formula: str) -> float:
    """Molar mass in g/mol for a formula such as 'H2O'."""
    return sum(get_element(el).atomic_mass * n for el, n in parse_formula(formula).items())
