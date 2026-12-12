"""Validation of molecules and reactions. Never raises for chemistry problems;
returns a ValidationReport so callers can show every issue at once."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from chemistry_studio.core.atoms import get_element
from chemistry_studio.core.molecules import Molecule
from .chemical_properties import MAX_VALENCE, MAX_VALENCE_POSITIVE
from .molecular_data import REFERENCE_ANGLES, REFERENCE_BOND_LENGTHS
from .reactions import Reaction

# Plausible bond length / (sum of single-bond covalent radii) range. Multiple
# bonds are shorter than the sum, so the lower limit is generous.
RATIO_MIN, RATIO_MAX = 0.75, 1.25
MIN_ATOM_SEPARATION = 0.4  # angstrom; closer than this is a clash


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_failed(self) -> None:
        if self.errors:
            raise ValueError("; ".join(self.errors))


def _components(mol: Molecule) -> int:
    parent = list(range(len(mol.atoms)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for b in mol.bonds:
        parent[find(b.a)] = find(b.b)
    return len({find(i) for i in range(len(mol.atoms))})


def validate_molecule(
    mol: Molecule,
    expected_formula: str | None = None,
    check_reference: bool = True,
    length_tol: float = 0.02,
    angle_tol: float = 1.0,
    allow_fragments: bool = False,
) -> ValidationReport:
    rep = ValidationReport()
    n = len(mol.atoms)

    for a in mol.atoms:  # identity
        try:
            get_element(a.symbol)
        except ValueError as exc:
            rep.errors.append(str(exc))

    if expected_formula is not None and mol.formula != expected_formula:
        rep.errors.append(f"Formula {mol.formula} does not match expected {expected_formula}")

    seen = set()  # connectivity
    for b in mol.bonds:
        if (b.a, b.b) in seen:
            rep.errors.append(f"Duplicate bond {b.a}-{b.b}")
        seen.add((b.a, b.b))
    if n > 1 and not allow_fragments and _components(mol) > 1:
        rep.errors.append("Molecule is not fully connected (isolated atom or fragment)")

    for idx in mol.formal_charges:  # formal charges
        if not 0 <= idx < n:
            rep.errors.append(f"Formal charge given for missing atom index {idx}")
    if mol.formal_charges and sum(mol.formal_charges.values()) != mol.charge:
        rep.errors.append(
            f"Formal charges sum to {sum(mol.formal_charges.values())} but molecule charge is {mol.charge}"
        )

    for i, a in enumerate(mol.atoms):  # valence
        limit = MAX_VALENCE.get(a.symbol)
        if limit is None:
            continue
        if mol.formal_charges.get(i, 0) > 0:
            limit = MAX_VALENCE_POSITIVE.get(a.symbol, limit)
        total = mol.bond_order_sum(i)
        if total > limit:
            rep.errors.append(f"Atom {i} ({a.symbol}) has bond-order sum {total} > allowed {limit}")

    for b in mol.bonds:  # bond lengths
        sa, sb = mol.atoms[b.a].symbol, mol.atoms[b.b].symbol
        length = mol.bond_length(b.a, b.b)
        ref = get_element(sa).covalent_radius + get_element(sb).covalent_radius
        if not RATIO_MIN * ref <= length <= RATIO_MAX * ref:
            rep.errors.append(
                f"Bond {sa}{b.a}-{sb}{b.b} length {length:.3f} A outside plausible "
                f"range {RATIO_MIN * ref:.2f}-{RATIO_MAX * ref:.2f} A"
            )
        if check_reference:
            key = tuple(sorted((sa, sb)))
            if key in REFERENCE_BOND_LENGTHS and mol.geometry_kind != "illustrative":
                target = REFERENCE_BOND_LENGTHS[key]
                if abs(length - target) > length_tol:
                    rep.errors.append(
                        f"Bond {sa}-{sb} is {length:.3f} A; reference {target:.3f} A (tol {length_tol})"
                    )

    for i, j in combinations(range(n), 2):  # clashes
        if mol.bond_length(i, j) < MIN_ATOM_SEPARATION:
            rep.errors.append(f"Atoms {i} and {j} are closer than {MIN_ATOM_SEPARATION} A")

    if check_reference and mol.geometry_kind != "illustrative":  # angles
        for c in range(n):
            nb = mol.neighbors(c)
            for i, k in combinations(nb, 2):
                ends = tuple(sorted((mol.atoms[i].symbol, mol.atoms[k].symbol)))
                key = (ends[0], mol.atoms[c].symbol, ends[1])
                if key in REFERENCE_ANGLES:
                    ang = mol.bond_angle(i, c, k)
                    if abs(ang - REFERENCE_ANGLES[key]) > angle_tol:
                        rep.errors.append(
                            f"Angle {'-'.join(key)} is {ang:.2f} deg; reference "
                            f"{REFERENCE_ANGLES[key]:.2f} deg (tol {angle_tol})"
                        )

    if mol.geometry_kind == "illustrative":
        rep.warnings.append("Illustrative geometry: do not present as accurate")
    return rep


def validate_reaction(rxn: Reaction) -> ValidationReport:
    rep = ValidationReport()
    if not rxn.is_balanced():
        rep.errors.append(f"Reaction not balanced; imbalance (left - right): {rxn.imbalance()}")
    return rep
