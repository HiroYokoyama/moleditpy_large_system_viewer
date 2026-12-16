"""Compile named atom selections once per topology."""

import re
import shlex
from dataclasses import dataclass

import numpy as np

from . import elements

_FIELDS = {"resname": "resnames", "name": "names", "chain": "chains", "resid": "resids"}
_RESID = re.compile(r"(-?\d+)(?:-(-?\d+))?\Z")
_COLOR = re.compile(r"#[0-9a-fA-F]{6}\Z")


@dataclass(eq=False)
class Selection:
    label: str
    expression: str
    mask: np.ndarray
    representation: str = "default"
    visible: bool = True
    opacity: int = 100
    color: str | None = None

    def saved(self):
        return {
            "label": self.label,
            "expression": self.expression,
            "representation": self.representation,
            "visible": self.visible,
            "opacity": self.opacity,
            "color": self.color,
        }


def command(system, text: str) -> Selection:
    tokens = shlex.split(text)
    if tokens and tokens[0].casefold() == "select":
        tokens = tokens[1:]
    end = next(
        (i for i, token in enumerate(tokens) if token.casefold() == "as"), len(tokens)
    )
    if end < len(tokens):
        label = " ".join(tokens[end + 1 :]).strip()
        if not label:
            raise ValueError("Enter a selection name after 'as'.")
    else:
        label = " ".join(tokens)
    expression = shlex.join(tokens[:end])
    return compile_selection(system, expression, label)


def normalized_color(value):
    return value.upper() if isinstance(value, str) and _COLOR.fullmatch(value) else None


def compile_selection(system, expression: str, label: str) -> Selection:
    tokens = shlex.split(expression)
    if not tokens or not label.strip():
        raise ValueError("Enter a selection such as resname POPC.")
    mask = np.ones(system.n_atoms, dtype=bool)
    start = 0
    for end in range(len(tokens) + 1):
        if end == len(tokens) or tokens[end].casefold() == "and":
            mask &= _clause(system, tokens[start:end])
            start = end + 1
    if not mask.any():
        raise ValueError("No atoms match this selection.")
    return Selection(label, expression, mask)


def _clause(system, tokens):
    if not tokens:
        raise ValueError("Enter a selector on each side of 'and'.")
    field, *args = tokens
    field = field.casefold()
    if field == "all" and not args:
        return np.ones(system.n_atoms, dtype=bool)
    if field == "water" and not args:
        if system.resnames is None:
            raise ValueError("This structure does not contain residue names.")
        return system.water_mask()
    if field not in _FIELDS and field != "element":
        raise ValueError(
            f"Unknown selector '{field}'. Use resname, resid, name, chain or element."
        )
    values = {value.strip().upper() for arg in args for value in arg.split(",")}
    if not values or "" in values:
        raise ValueError(f"Enter a value for '{field}'.")
    if field == "element":
        numbers = [elements.ATOMIC_NUMBER.get(symbol) for symbol in values]
        if None in numbers:
            raise ValueError("Use element symbols such as C, N or Na.")
        return np.isin(system.numbers, numbers)
    data = getattr(system, _FIELDS[field])
    if data is None:
        raise ValueError(f"This structure does not contain '{field}' information.")
    if field != "resid":
        return np.fromiter(
            (str(item).strip().upper() in values for item in data), bool, system.n_atoms
        )

    mask = np.zeros(system.n_atoms, dtype=bool)
    for value in values:
        interval = _RESID.fullmatch(value)
        if interval is None:
            raise ValueError("Use residue numbers or ranges such as 12 or 12-20.")
        low = int(interval[1])
        high = int(interval[2]) if interval[2] is not None else low
        if high < low:
            raise ValueError("Residue ranges must be in ascending order.")
        mask |= (data >= low) & (data <= high)
    return mask
