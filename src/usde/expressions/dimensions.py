"""Dimensional consistency of SymPy expressions given column units."""

from __future__ import annotations

import sympy as sp

from usde.data.units import BASE, dims_str, parse_unit

Dim = tuple[float, ...]
ZERO: Dim = tuple(0.0 for _ in BASE)


class DimensionError(ValueError):
    pass


def _dims(expr: sp.Expr, units: dict[str, Dim]) -> Dim | None:
    """Return dimension vector, or None for 'any' (free fitted constants adopt whatever is needed)."""
    if expr.is_Symbol:
        if str(expr) not in units:
            return None
        return units[str(expr)]
    if expr.is_Number:
        return None  # numeric constant: dimension is absorbed (a fitted coefficient)
    if isinstance(expr, sp.Add):
        ds = [d for d in (_dims(a, units) for a in expr.args) if d is not None]
        for d in ds[1:]:
            if any(abs(x - y) > 1e-9 for x, y in zip(d, ds[0], strict=True)):
                raise DimensionError(f"adding {dims_str(ds[0])} and {dims_str(d)}")
        return ds[0] if ds else None
    if isinstance(expr, sp.Mul):
        # coefficients (numbers) make the term's dimension free
        if any(a.is_Number for a in expr.args):
            for a in expr.args:
                if not a.is_Number:
                    _dims(a, units)
            return None
        tot = list(ZERO)
        for a in expr.args:
            d = _dims(a, units)
            if d is None:
                return None
            tot = [x + y for x, y in zip(tot, d, strict=True)]
        return tuple(tot)
    if isinstance(expr, sp.Pow):
        base, ex = expr.args
        d = _dims(base, units)
        if d is None:
            return None
        if not ex.is_Number:
            if any(abs(x) > 1e-9 for x in d):
                raise DimensionError("non-numeric exponent of a dimensional quantity")
            return ZERO
        return tuple(x * float(ex) for x in d)
    if isinstance(expr, sp.Function):
        for a in expr.args:
            d = _dims(a, units)
            if d is not None and any(abs(x) > 1e-9 for x in d):
                raise DimensionError(f"{type(expr).__name__} of a dimensional argument ({dims_str(d)})")
        return ZERO
    return None


def check_dimensions(expr: sp.Expr, column_units: dict[str, str], target_unit: str | None = None) -> dict[str, object]:
    """Return {'consistent': bool|None, 'reason': str}. None means 'cannot be decided' (missing units)."""
    if not column_units:
        return {"consistent": None, "reason": "no units declared"}
    units = {k: parse_unit(v)[1] for k, v in column_units.items() if v}
    try:
        d = _dims(expr, units)
    except DimensionError as exc:
        return {"consistent": False, "reason": str(exc)}
    if target_unit and d is not None:
        td = parse_unit(target_unit)[1]
        if any(abs(x - y) > 1e-9 for x, y in zip(d, td, strict=True)):
            return {"consistent": False, "reason": f"expression has {dims_str(d)}, target has {dims_str(td)}"}
    return {"consistent": True, "reason": "terms are dimensionally compatible (fitted constants carry units)"}
