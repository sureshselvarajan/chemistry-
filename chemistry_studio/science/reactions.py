"""Reaction parsing, stoichiometry checks and balancing (neutral species only;
charges and states of matter are not supported)."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import gcd


class ReactionError(ValueError):
    """Raised for malformed formulas or equations."""


_TOKEN = re.compile(r"([A-Z][a-z]?|\(|\)|\d+)")


def parse_formula(formula: str) -> Counter:
    """'Ca(OH)2' -> Counter(Ca=1, O=2, H=2). Element-agnostic (regex only)."""
    s = formula.strip()
    if not s or re.fullmatch(r"(?:[A-Z][a-z]?|\(|\)|\d+)+", s) is None:
        raise ReactionError(f"Cannot parse formula {formula!r}")
    tokens = _TOKEN.findall(s)
    stack: list[Counter] = [Counter()]
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "(":
            stack.append(Counter())
        elif t == ")":
            if len(stack) == 1:
                raise ReactionError(f"Unbalanced parentheses in {formula!r}")
            group = stack.pop()
            mult = 1
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                mult = int(tokens[i + 1]); i += 1
            for el, n in group.items():
                stack[-1][el] += n * mult
        elif t.isdigit():
            raise ReactionError(f"Unexpected number in {formula!r}")
        else:
            n = 1
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                n = int(tokens[i + 1]); i += 1
            stack[-1][t] += n
        i += 1
    if len(stack) != 1:
        raise ReactionError(f"Unbalanced parentheses in {formula!r}")
    return stack[0]


@dataclass(frozen=True)
class Reaction:
    reactants: tuple[tuple[int, str], ...]   # (coefficient, formula)
    products: tuple[tuple[int, str], ...]

    @staticmethod
    def _side(side: tuple[tuple[int, str], ...]) -> Counter:
        total: Counter = Counter()
        for coef, formula in side:
            for el, n in parse_formula(formula).items():
                total[el] += coef * n
        return total

    def atom_counts(self) -> tuple[Counter, Counter]:
        return self._side(self.reactants), self._side(self.products)

    def is_balanced(self) -> bool:
        left, right = self.atom_counts()
        return left == right

    def imbalance(self) -> dict[str, int]:
        left, right = self.atom_counts()
        return {el: left[el] - right[el] for el in set(left) | set(right)
                if left[el] != right[el]}

    def __str__(self) -> str:
        def side(s):
            return " + ".join((f"{c} " if c != 1 else "") + f for c, f in s)
        return f"{side(self.reactants)} -> {side(self.products)}"


def _parse_side(text: str) -> tuple[tuple[int, str], ...]:
    out = []
    for part in text.split("+"):
        part = part.strip()
        m = re.fullmatch(r"(\d+)?\s*(\S+)", part)
        if not m:
            raise ReactionError(f"Cannot parse species {part!r}")
        coef = int(m.group(1)) if m.group(1) else 1
        if coef < 1:
            raise ReactionError("Coefficients must be positive integers")
        parse_formula(m.group(2))
        out.append((coef, m.group(2)))
    return tuple(out)


def parse_reaction(equation: str) -> Reaction:
    eq = equation.replace("→", "->").replace("=", "->")
    if eq.count("->") != 1:
        raise ReactionError(f"Equation must contain exactly one arrow: {equation!r}")
    left, right = eq.split("->")
    return Reaction(_parse_side(left), _parse_side(right))


def balance(equation: str) -> Reaction:
    """Find the smallest positive-integer coefficients (ignores any given)."""
    rxn = parse_reaction(equation)
    species = [f for _, f in rxn.reactants] + [f for _, f in rxn.products]
    n_react = len(rxn.reactants)
    comps = [parse_formula(f) for f in species]
    elements = sorted({el for c in comps for el in c})
    # matrix rows = elements, cols = species; products negative
    m = [[Fraction(c[el] * (1 if j < n_react else -1)) for j, c in enumerate(comps)]
         for el in elements]
    rows, cols = len(m), len(species)
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        pr = next((i for i in range(r, rows) if m[i][c] != 0), None)
        if pr is None:
            continue
        m[r], m[pr] = m[pr], m[r]
        m[r] = [x / m[r][c] for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    free = [c for c in range(cols) if c not in pivots]
    if len(free) != 1:
        raise ReactionError("Equation has no unique balanced solution")
    sol = [Fraction(0)] * cols
    sol[free[0]] = Fraction(1)
    for row, pc in enumerate(pivots):
        sol[pc] = -m[row][free[0]]
    if any(x <= 0 for x in sol):
        raise ReactionError("No solution with all-positive coefficients")
    den = 1
    for x in sol:
        den = den * x.denominator // gcd(den, x.denominator)
    ints = [int(x * den) for x in sol]
    g = 0
    for x in ints:
        g = gcd(g, x)
    ints = [x // g for x in ints]
    react = tuple((ints[i], species[i]) for i in range(n_react))
    prod = tuple((ints[n_react + i], species[n_react + i]) for i in range(len(species) - n_react))
    return Reaction(react, prod)
