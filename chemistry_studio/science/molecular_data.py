"""Reference molecular geometries.

IMPORTANT (provenance): the numbers below are the commonly tabulated
gas-phase experimental equilibrium geometries, as listed in the NIST
Computational Chemistry Comparison and Benchmark Database (CCCBDB,
https://cccbdb.nist.gov, experimental geometries). They were entered from
recall by the code author; check each against CCCBDB before publishing a
video that quotes them. See data/references/molecules.md.

Units: bond lengths in angstrom, angles in degrees.
"""
from __future__ import annotations

import numpy as np

from chemistry_studio.core.atoms import Atom
from chemistry_studio.core.bonds import Bond
from chemistry_studio.core.molecules import Molecule

SOURCE = "NIST CCCBDB experimental gas-phase geometry (verify at cccbdb.nist.gov)"

# Reference values keyed by sorted element pair / (end, centre, end) triple.
REFERENCE_BOND_LENGTHS: dict[tuple[str, str], float] = {
    ("H", "O"): 0.958,   # H2O
    ("C", "O"): 1.162,   # CO2
    ("C", "H"): 1.087,   # CH4
    ("O", "O"): 1.208,   # O2
    ("H", "H"): 0.741,   # H2
}
REFERENCE_ANGLES: dict[tuple[str, str, str], float] = {
    ("H", "O", "H"): 104.5,   # H2O
    ("O", "C", "O"): 180.0,   # CO2 (linear)
    ("H", "C", "H"): 109.47,  # CH4 (tetrahedral, from symmetry)
}


def water() -> Molecule:
    r, theta = REFERENCE_BOND_LENGTHS[("H", "O")], np.radians(REFERENCE_ANGLES[("H", "O", "H")])
    h = r * np.array([np.sin(theta / 2), np.cos(theta / 2), 0.0])
    atoms = [Atom("O", (0, 0, 0)), Atom("H", tuple(h)), Atom("H", (-h[0], h[1], 0.0))]
    return Molecule("water", atoms, [Bond(0, 1), Bond(0, 2)], "measured", SOURCE)


def carbon_dioxide() -> Molecule:
    r = REFERENCE_BOND_LENGTHS[("C", "O")]
    atoms = [Atom("O", (-r, 0, 0)), Atom("C", (0, 0, 0)), Atom("O", (r, 0, 0))]
    return Molecule("carbon_dioxide", atoms, [Bond(0, 1, 2), Bond(1, 2, 2)], "measured", SOURCE)


def methane() -> Molecule:
    r = REFERENCE_BOND_LENGTHS[("C", "H")]
    verts = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    verts = verts / np.linalg.norm(verts[0]) * r
    atoms = [Atom("C", (0, 0, 0))] + [Atom("H", tuple(v)) for v in verts]
    return Molecule("methane", atoms, [Bond(0, i) for i in range(1, 5)], "measured", SOURCE)


def oxygen() -> Molecule:
    r = REFERENCE_BOND_LENGTHS[("O", "O")]
    atoms = [Atom("O", (-r / 2, 0, 0)), Atom("O", (r / 2, 0, 0))]
    return Molecule("oxygen", atoms, [Bond(0, 1, 2)], "measured", SOURCE)


def hydrogen() -> Molecule:
    r = REFERENCE_BOND_LENGTHS[("H", "H")]
    atoms = [Atom("H", (-r / 2, 0, 0)), Atom("H", (r / 2, 0, 0))]
    return Molecule("hydrogen", atoms, [Bond(0, 1)], "measured", SOURCE)


_BUILDERS = {
    "water": water, "carbon_dioxide": carbon_dioxide, "methane": methane,
    "oxygen": oxygen, "hydrogen": hydrogen,
}


def available_molecules() -> list[str]:
    return sorted(_BUILDERS)


def get_molecule(name: str) -> Molecule:
    key = name.strip().lower().replace(" ", "_")
    if key not in _BUILDERS:
        raise KeyError(f"Unknown molecule {name!r}. Available: {available_molecules()}")
    return _BUILDERS[key]()
