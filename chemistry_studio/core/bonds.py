"""Chemical bonds as connectivity between atom indices."""
from __future__ import annotations

from dataclasses import dataclass

VALID_ORDERS = (1, 2, 3)


class InvalidBondError(ValueError):
    """Raised for malformed bonds."""


@dataclass(frozen=True)
class Bond:
    """A bond between atom indices a and b (stored with a < b)."""

    a: int
    b: int
    order: int = 1

    def __post_init__(self) -> None:
        for name, v in (("a", self.a), ("b", self.b)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise InvalidBondError(f"Atom index {name} must be an int >= 0, got {v!r}")
        if self.a == self.b:
            raise InvalidBondError("A bond cannot connect an atom to itself")
        if isinstance(self.order, bool) or self.order not in VALID_ORDERS:
            raise InvalidBondError(f"Bond order must be one of {VALID_ORDERS}, got {self.order!r}")
        if self.a > self.b:
            a, b = self.b, self.a
            object.__setattr__(self, "a", a)
            object.__setattr__(self, "b", b)

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "order": self.order}

    @classmethod
    def from_dict(cls, d: dict) -> "Bond":
        return cls(int(d["a"]), int(d["b"]), int(d.get("order", 1)))
