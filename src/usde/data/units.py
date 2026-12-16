"""Minimal dimensional analysis without requiring Pint.

Units are parsed into exponent vectors over the seven SI base dimensions. If
Pint is installed it is used for parsing instead (more unit names). Used for unit
validation on ingestion and dimensional-consistency checks of discovered equations.
"""

from __future__ import annotations

import re
from functools import lru_cache

from usde.core.contracts import InputValidationError

BASE = ("L", "M", "T", "I", "Theta", "N", "J")

# name -> (scale, {dim: exponent})
_UNITS: dict[str, tuple[float, dict[str, float]]] = {
    "1": (1.0, {}), "dimensionless": (1.0, {}), "": (1.0, {}), "count": (1.0, {}), "rad": (1.0, {}),
    "m": (1.0, {"L": 1}), "cm": (0.01, {"L": 1}), "mm": (1e-3, {"L": 1}), "km": (1e3, {"L": 1}), "um": (1e-6, {"L": 1}),
    "kg": (1.0, {"M": 1}), "g": (1e-3, {"M": 1}), "mg": (1e-6, {"M": 1}),
    "s": (1.0, {"T": 1}), "ms": (1e-3, {"T": 1}), "min": (60.0, {"T": 1}), "h": (3600.0, {"T": 1}), "day": (86400.0, {"T": 1}),
    "d": (86400.0, {"T": 1}), "year": (3.15576e7, {"T": 1}),
    "A": (1.0, {"I": 1}), "K": (1.0, {"Theta": 1}), "mol": (1.0, {"N": 1}), "mmol": (1e-3, {"N": 1}), "cd": (1.0, {"J": 1}),
    "N": (1.0, {"M": 1, "L": 1, "T": -2}), "J": (1.0, {"M": 1, "L": 2, "T": -2}), "W": (1.0, {"M": 1, "L": 2, "T": -3}),
    "Pa": (1.0, {"M": 1, "L": -1, "T": -2}), "Hz": (1.0, {"T": -1}), "C": (1.0, {"I": 1, "T": 1}),
    "V": (1.0, {"M": 1, "L": 2, "T": -3, "I": -1}), "L": (1e-3, {"L": 3}), "M": (1e3, {"N": 1, "L": -3}),
    "individuals": (1.0, {}), "cells": (1.0, {}), "persons": (1.0, {}),
}

_TOKEN = re.compile(r"([A-Za-z_]+)(?:\^?(-?\d+(?:\.\d+)?))?")


@lru_cache(maxsize=512)
def parse_unit(unit: str) -> tuple[float, tuple[float, ...]]:
    """Return (scale_to_SI, exponent vector). Accepts e.g. 'm/s^2', 'kg*m^2/s^2', 'mol/L', '1/day'."""
    u = unit.strip().replace("**", "^").replace("·", "*").replace(" ", "*")
    if u in ("", "1", "dimensionless"):
        return 1.0, tuple(0.0 for _ in BASE)
    num, _, den = u.partition("/")
    if "/" in den:
        raise InputValidationError(f"unit {unit!r}: use at most one '/'")
    scale = 1.0
    dims = dict.fromkeys(BASE, 0.0)
    for part, sign in ((num, 1.0), (den, -1.0)):
        part = part.strip("()")
        if not part:
            continue
        for factor in part.split("*"):
            if not factor or factor == "1":
                continue
            m = _TOKEN.fullmatch(factor)
            if not m or m.group(1) not in _UNITS:
                raise InputValidationError(f"unknown unit {factor!r} in {unit!r}")
            exp = float(m.group(2) or 1.0) * sign
            s, d = _UNITS[m.group(1)]
            scale *= s**exp
            for k, v in d.items():
                dims[k] += v * exp
    return scale, tuple(dims[k] for k in BASE)


def validate_unit(unit: str) -> None:
    parse_unit(unit)


def dims_str(vec: tuple[float, ...]) -> str:
    parts = [f"{b}^{v:g}" for b, v in zip(BASE, vec, strict=True) if abs(v) > 1e-12]
    return "*".join(parts) or "dimensionless"
