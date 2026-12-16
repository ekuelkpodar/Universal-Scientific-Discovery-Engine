"""Safe symbolic expressions.

User-supplied or edited equations are parsed with Python's ``ast`` module and
rebuilt node by node into SymPy objects from an allowlist. ``eval``/``sympify``
on raw strings is never used, so attribute access, calls to arbitrary
functions, comprehensions, lambdas and dunder tricks are rejected.
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import sympy as sp

from usde.core.contracts import InputValidationError

ALLOWED_FUNCTIONS: dict[str, Any] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
    "abs": sp.Abs, "tanh": sp.tanh, "sinh": sp.sinh, "cosh": sp.cosh, "asin": sp.asin, "acos": sp.acos,
    "atan": sp.atan, "sign": sp.sign,
}
ALLOWED_CONSTANTS = {"pi": sp.pi, "E": sp.E}
MAX_LENGTH = 2000
MAX_NODES = 400
MAX_POWER = 12


def _build(node: ast.AST, symbols: dict[str, sp.Symbol], allow_new: bool, counter: list[int]) -> sp.Expr:
    counter[0] += 1
    if counter[0] > MAX_NODES:
        raise InputValidationError("expression too large")
    if isinstance(node, ast.Expression):
        return _build(node.body, symbols, allow_new, counter)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise InputValidationError(f"constant {node.value!r} not allowed")
        return sp.Float(node.value) if isinstance(node.value, float) else sp.Integer(node.value)
    if isinstance(node, ast.Name):
        if node.id in ALLOWED_CONSTANTS:
            return ALLOWED_CONSTANTS[node.id]
        if node.id.startswith("_"):
            raise InputValidationError(f"name {node.id!r} not allowed")
        if node.id not in symbols:
            if not allow_new:
                raise InputValidationError(f"unknown variable {node.id!r}; allowed: {sorted(symbols)}")
            symbols[node.id] = sp.Symbol(node.id, real=True)
        return symbols[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        v = _build(node.operand, symbols, allow_new, counter)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a = _build(node.left, symbols, allow_new, counter)
        b = _build(node.right, symbols, allow_new, counter)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Pow):
            if b.is_number and abs(float(b)) > MAX_POWER:
                raise InputValidationError(f"exponent larger than {MAX_POWER} refused")
            return a**b
        raise InputValidationError(f"operator {type(node.op).__name__} not allowed")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            raise InputValidationError("only the functions " + ", ".join(sorted(ALLOWED_FUNCTIONS)) + " are allowed")
        if node.keywords or len(node.args) != 1:
            raise InputValidationError(f"{node.func.id} takes exactly one positional argument")
        return ALLOWED_FUNCTIONS[node.func.id](_build(node.args[0], symbols, allow_new, counter))
    raise InputValidationError(f"syntax element {type(node).__name__} not allowed in expressions")


def parse_expression(text: str, variables: list[str] | None = None, *, allow_new_symbols: bool = True) -> sp.Expr:
    """Parse ``text`` (Python-like syntax, ``^`` accepted for power) into a SymPy expression safely."""
    if not isinstance(text, str) or not text.strip():
        raise InputValidationError("empty expression")
    if len(text) > MAX_LENGTH:
        raise InputValidationError("expression too long")
    src = text.replace("^", "**").strip()
    if "=" in src:
        lhs, _, rhs = src.partition("=")
        src = f"({rhs}) - ({lhs})" if "==" not in text else src
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise InputValidationError(f"cannot parse expression: {exc.msg}") from None
    symbols = {v: sp.Symbol(v, real=True) for v in (variables or [])}
    return _build(tree, symbols, allow_new_symbols, [0])


def complexity(expr: sp.Expr) -> int:
    """Number of nodes in the expression tree (a standard symbolic-regression complexity)."""
    return int(sum(1 for _ in sp.preorder_traversal(expr)))


def to_tree(expr: sp.Expr) -> dict[str, Any]:
    if expr.is_Symbol:
        return {"type": "variable", "name": str(expr)}
    if expr.is_Number:
        return {"type": "constant", "value": float(expr)}
    return {"type": "op", "op": type(expr).__name__, "args": [to_tree(a) for a in expr.args]}


def to_callable(expr: sp.Expr, variables: list[str]):
    """Vectorised numpy function of the given variables (expression is already allowlisted)."""
    syms = [sp.Symbol(v, real=True) for v in variables]
    expr = expr.subs({sp.Symbol(v): s for v, s in zip(variables, syms, strict=True)})
    f = sp.lambdify(syms, expr, modules="numpy")

    def call(*arrays: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            out = f(*arrays)
        return np.broadcast_to(np.asarray(out, dtype=float), np.broadcast(*arrays).shape if arrays else ()).copy()

    return call


def to_python_source(expr: sp.Expr, variables: list[str], name: str = "f") -> str:
    """Export as a standalone Python function using numpy."""
    code = sp.pycode(expr, fully_qualified_modules=True).replace("math.", "numpy.")
    args = ", ".join(variables)
    return f"import numpy\n\n\ndef {name}({args}):\n    return {code}\n"


def round_constants(expr: sp.Expr, digits: int = 4) -> sp.Expr:
    return expr.xreplace({n: sp.Float(float(f"{float(n):.{digits}g}")) for n in expr.atoms(sp.Float)})


def snap_constants(expr: sp.Expr, tol: float = 0.02) -> sp.Expr:
    """Replace floats that are within ``tol`` (relative) of small integers or simple fractions."""
    repl = {}
    for n in expr.atoms(sp.Float):
        v = float(n)
        for cand in (round(v), round(v * 2) / 2, round(v * 4) / 4, round(v * 10) / 10):
            if cand != 0 and abs(v - cand) <= tol * abs(cand):
                repl[n] = sp.nsimplify(cand)
                break
    return expr.xreplace(repl)


def structurally_equivalent(a: sp.Expr, b: sp.Expr, rtol: float = 0.05) -> bool:
    """True if a and b have the same functional form and constants agree within ``rtol``."""
    diff = sp.simplify(a - b)
    if diff == 0:
        return True
    syms = sorted(a.free_symbols | b.free_symbols, key=str)
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.3, 2.0, size=(64, len(syms)))
    fa = sp.lambdify(syms, a, "numpy")
    fb = sp.lambdify(syms, b, "numpy")
    with np.errstate(all="ignore"):
        va = np.asarray(fa(*pts.T), dtype=float) * np.ones(len(pts))
        vb = np.asarray(fb(*pts.T), dtype=float) * np.ones(len(pts))
    ok = np.isfinite(va) & np.isfinite(vb)
    if ok.sum() < 10:
        return False
    scale = np.maximum(np.abs(vb[ok]), 1e-9)
    return bool(np.median(np.abs(va[ok] - vb[ok]) / scale) < rtol)


def describe(expr: sp.Expr, variables: list[str] | None = None) -> dict[str, Any]:
    return {
        "expression": sp.sstr(expr),
        "latex": sp.latex(expr),
        "complexity": complexity(expr),
        "tree": to_tree(expr),
        "python": to_python_source(expr, variables or sorted(map(str, expr.free_symbols))),
    }
