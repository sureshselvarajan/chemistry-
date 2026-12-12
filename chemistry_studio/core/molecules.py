"""Molecule model: atoms + bonds + provenance of the geometry."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as geo
from .atoms import Atom, get_element
from .bonds import Bond

GEOMETRY_KINDS = ("measured", "calculated", "illustrative")


class InvalidMoleculeError(ValueError):
    """Raised for structurally invalid molecules."""


@dataclass
class Molecule:
    """geometry_kind says where the coordinates come from:
    measured     - experimental structure (source required)
    calculated   - from a quantum-chemistry/other calculation (source required)
    illustrative - hand-made for drawing only; never present as accurate."""

    name: str
    atoms: list[Atom]
    bonds: list[Bond] = field(default_factory=list)
    geometry_kind: str = "illustrative"
    source: str = ""
    charge: int = 0
    formal_charges: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.atoms:
            raise InvalidMoleculeError("A molecule needs at least one atom")
        if not all(isinstance(a, Atom) for a in self.atoms):
            raise InvalidMoleculeError("atoms must be Atom instances")
        if self.geometry_kind not in GEOMETRY_KINDS:
            raise InvalidMoleculeError(
                f"geometry_kind must be one of {GEOMETRY_KINDS}, got {self.geometry_kind!r}"
            )
        if self.geometry_kind != "illustrative" and not self.source.strip():
            raise InvalidMoleculeError(
                f"A {self.geometry_kind} geometry must name its source"
            )
        n = len(self.atoms)
        for b in self.bonds:
            if not isinstance(b, Bond):
                raise InvalidMoleculeError("bonds must be Bond instances")
            if b.b >= n:
                raise InvalidMoleculeError(f"Bond {b} refers to a missing atom (only {n} atoms)")

    # ---- basic properties -------------------------------------------------
    @property
    def positions(self) -> np.ndarray:
        return np.array([a.position for a in self.atoms], dtype=float)

    @property
    def symbols(self) -> list[str]:
        return [a.symbol for a in self.atoms]

    @property
    def formula(self) -> str:
        """Hill-system formula, e.g. H2O, CO2, CH4, O2."""
        counts = Counter(self.symbols)
        order: list[str] = []
        if "C" in counts:
            order.append("C")
            if "H" in counts:
                order.append("H")
            order += sorted(s for s in counts if s not in ("C", "H"))
        else:
            order = sorted(counts)
        return "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order)

    @property
    def mass(self) -> float:
        """Molecular mass in u."""
        return sum(get_element(s).atomic_mass for s in self.symbols)

    def center_of_mass(self) -> np.ndarray:
        m = np.array([get_element(s).atomic_mass for s in self.symbols])
        return (self.positions * m[:, None]).sum(axis=0) / m.sum()

    def neighbors(self, i: int) -> list[int]:
        out = []
        for b in self.bonds:
            if b.a == i:
                out.append(b.b)
            elif b.b == i:
                out.append(b.a)
        return sorted(out)

    def bond_order_sum(self, i: int) -> int:
        return sum(b.order for b in self.bonds if i in (b.a, b.b))

    # ---- measurements -----------------------------------------------------
    def bond_length(self, i: int, j: int) -> float:
        p = self.positions
        return geo.distance(p[i], p[j])

    def bond_angle(self, i: int, center: int, k: int) -> float:
        p = self.positions
        return geo.angle_degrees(p[i], p[center], p[k])

    # ---- transformations (return new molecules) ---------------------------
    def _with_positions(self, pts: np.ndarray) -> "Molecule":
        atoms = [Atom(a.symbol, tuple(pt)) for a, pt in zip(self.atoms, pts)]
        return Molecule(self.name, atoms, list(self.bonds), self.geometry_kind,
                        self.source, self.charge, dict(self.formal_charges))

    def translated(self, vector) -> "Molecule":
        return self._with_positions(geo.translate_points(self.positions, vector))

    def rotated(self, axis, angle_deg: float, origin=None) -> "Molecule":
        o = self.center_of_mass() if origin is None else origin
        return self._with_positions(geo.rotate_points(self.positions, axis, angle_deg, o))

    def centered(self) -> "Molecule":
        """Translate so the centre of mass is at the origin."""
        return self.translated(-self.center_of_mass())

    # ---- serialisation ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "formula": self.formula,
            "geometry_kind": self.geometry_kind,
            "source": self.source,
            "units": {"length": "angstrom"},
            "charge": self.charge,
            "formal_charges": {str(k): v for k, v in self.formal_charges.items()},
            "atoms": [{"symbol": a.symbol, "position": list(a.position)} for a in self.atoms],
            "bonds": [b.to_dict() for b in self.bonds],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Molecule":
        try:
            atoms = [Atom(a["symbol"], tuple(a["position"])) for a in d["atoms"]]
            bonds = [Bond.from_dict(b) for b in d.get("bonds", [])]
            return cls(
                name=d["name"], atoms=atoms, bonds=bonds,
                geometry_kind=d.get("geometry_kind", "illustrative"),
                source=d.get("source", ""), charge=int(d.get("charge", 0)),
                formal_charges={int(k): int(v) for k, v in d.get("formal_charges", {}).items()},
            )
        except KeyError as exc:
            raise InvalidMoleculeError(f"Missing field in molecule data: {exc}") from exc

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "Molecule":
        try:
            return cls.from_dict(json.loads(text))
        except json.JSONDecodeError as exc:
            raise InvalidMoleculeError(f"Invalid JSON: {exc}") from exc

    def save(self, path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Molecule":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
