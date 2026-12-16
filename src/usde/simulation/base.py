"""Base classes of the local simulation backend.

Every scientific model in :mod:`usde.simulation` is a :class:`SimulationModel`. A model
publishes complete, JSON-serialisable metadata (formulation, parameters with units and valid
ranges, state variables, assumptions, solver, observables, expected behaviours, numerical
limitations, references) and a ``simulate`` method that

* validates every parameter against its declared range (``InputValidationError`` otherwise),
* validates initial conditions and options (unknown keys are refused, never ignored),
* is deterministic given ``seed`` (all randomness flows from ``numpy.random.default_rng(seed)``),
* returns a :class:`pandas.DataFrame` whose layout is documented in ``metadata()["output_format"]``.

Deterministic ODE models integrate with :func:`scipy.integrate.solve_ivp`. Default tolerances
are ``rtol=1e-8`` and ``atol=1e-10`` (overridable through the ``rtol``/``atol`` options); the
solver method is listed per model. Optional additive Gaussian observation noise
(``observation_noise`` = standard deviation) can be added to the state columns of any model
that has continuous state columns; it is drawn from the same seeded generator.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from usde.core.contracts import InputValidationError, USDEError

FAMILIES = ("mathematical", "dynamical", "network", "propagation", "statistical", "complexity")
MAX_POINTS = 200_000


class SimulationError(USDEError):
    """A numerical failure inside a simulator (e.g. the ODE integrator did not converge)."""

    code = "simulation_failed"


@dataclass(frozen=True)
class Parameter:
    """A model parameter with its default, valid range, unit and meaning."""

    default: float
    min: float
    max: float
    unit: str = "1"
    description: str = ""
    integer: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "default": self.default,
            "min": self.min,
            "max": self.max,
            "unit": self.unit,
            "description": self.description,
            "integer": self.integer,
        }


class SimulationModel(ABC):
    """Abstract scientific simulation model.

    Subclasses set the class attributes below and implement :meth:`_run`.
    """

    id: ClassVar[str] = ""
    name: ClassVar[str] = ""
    family: ClassVar[str] = ""
    formulation: ClassVar[str] = ""  # LaTeX
    interpretation: ClassVar[str] = ""
    parameters: ClassVar[dict[str, Parameter]] = {}
    state_variables: ClassVar[list[str]] = []
    initial_conditions: ClassVar[dict[str, float]] = {}  # defaults; keys accepted in ``initial``
    initial_description: ClassVar[str] = ""
    boundary_conditions: ClassVar[str] = "not applicable"
    assumptions: ClassVar[list[str]] = []
    solver: ClassVar[str] = ""
    observables: ClassVar[list[str]] = []
    expected_behaviours: ClassVar[list[str]] = []
    numerical_limitations: ClassVar[list[str]] = []
    supported_modules: ClassVar[list[str]] = []
    references: ClassVar[list[str]] = []
    default_t_max: ClassVar[float] = 10.0
    max_t: ClassVar[float] = 1e6
    output_format: ClassVar[str] = "wide: one row per output time, column 't' plus one column per state variable"
    options_doc: ClassVar[dict[str, str]] = {}
    supports_noise: ClassVar[bool] = True
    noise_columns: ClassVar[list[str] | None] = None  # default: state_variables

    # ------------------------------------------------------------------ metadata
    def metadata(self) -> dict[str, Any]:
        opts = dict(self.options_doc)
        if self.supports_noise:
            opts.setdefault("observation_noise", "standard deviation of additive Gaussian noise on state columns (default 0)")
        return {
            "id": self.id,
            "name": self.name,
            "family": self.family,
            "formulation": self.formulation,
            "interpretation": self.interpretation,
            "parameters": {k: v.as_dict() for k, v in self.parameters.items()},
            "state_variables": list(self.state_variables),
            "assumptions": list(self.assumptions),
            "initial_conditions": {"defaults": dict(self.initial_conditions), "description": self.initial_description},
            "boundary_conditions": self.boundary_conditions,
            "solver": self.solver,
            "observables": list(self.observables),
            "expected_behaviours": list(self.expected_behaviours),
            "valid_ranges": {k: [v.min, v.max] for k, v in self.parameters.items()},
            "numerical_limitations": list(self.numerical_limitations),
            "supported_discovery_modules": list(self.supported_modules),
            "references": list(self.references),
            "default_t_max": self.default_t_max,
            "output_format": self.output_format,
            "options": opts,
        }

    # ------------------------------------------------------------------ validation
    def default_params(self) -> dict[str, float]:
        return {k: v.default for k, v in self.parameters.items()}

    def validate_params(self, params: dict[str, Any] | None) -> dict[str, float]:
        p = self.default_params()
        for k, v in (params or {}).items():
            if k not in self.parameters:
                raise InputValidationError(f"model {self.id!r} has no parameter {k!r}; parameters: {sorted(self.parameters)}")
            spec = self.parameters[k]
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise InputValidationError(f"parameter {k!r} of {self.id!r} must be a number, got {v!r}") from None
            if not math.isfinite(fv):
                raise InputValidationError(f"parameter {k!r} of {self.id!r} must be finite")
            if fv < spec.min or fv > spec.max:
                raise InputValidationError(
                    f"parameter {k!r} of {self.id!r} = {fv} outside its valid range [{spec.min}, {spec.max}] ({spec.unit})"
                )
            if spec.integer:
                if abs(fv - round(fv)) > 1e-9:
                    raise InputValidationError(f"parameter {k!r} of {self.id!r} must be an integer")
                fv = float(round(fv))
            p[k] = fv
        self.check_params(p)
        return p

    def check_params(self, p: dict[str, float]) -> None:
        """Cross-parameter constraints (override)."""

    def validate_initial(self, initial: dict[str, Any] | None) -> dict[str, float]:
        init = dict(self.initial_conditions)
        for k, v in (initial or {}).items():
            if k not in self.initial_conditions:
                raise InputValidationError(
                    f"model {self.id!r} has no initial condition {k!r}; accepted: {sorted(self.initial_conditions)}"
                )
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise InputValidationError(f"initial condition {k!r} must be a number") from None
            if not math.isfinite(fv):
                raise InputValidationError(f"initial condition {k!r} must be finite")
            init[k] = fv
        return init

    # ------------------------------------------------------------------ simulation
    def simulate(
        self,
        params: dict[str, Any] | None = None,
        initial: dict[str, Any] | None = None,
        *,
        t_max: float | None = None,
        n_points: int = 500,
        seed: int = 0,
        **options: Any,
    ) -> pd.DataFrame:
        p = self.validate_params(params)
        init = self.validate_initial(initial)
        allowed = set(self.options_doc) | ({"observation_noise"} if self.supports_noise else set())
        unknown = set(options) - allowed
        if unknown:
            raise InputValidationError(f"model {self.id!r} does not accept options {sorted(unknown)}; accepted: {sorted(allowed)}")
        t_max = float(self.default_t_max if t_max is None else t_max)
        if not math.isfinite(t_max) or t_max <= 0 or t_max > self.max_t:
            raise InputValidationError(f"t_max must be in (0, {self.max_t}]")
        try:
            n_points = int(n_points)
        except (TypeError, ValueError):
            raise InputValidationError("n_points must be an integer") from None
        if n_points < 2 or n_points > MAX_POINTS:
            raise InputValidationError(f"n_points must be in [2, {MAX_POINTS}]")
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            raise InputValidationError("seed must be an integer") from None
        rng = np.random.default_rng(seed)
        noise = float(options.pop("observation_noise", 0.0) or 0.0)
        if noise < 0 or not math.isfinite(noise):
            raise InputValidationError("observation_noise must be a finite non-negative number")
        df = self._run(p, init, t_max, n_points, rng, **options)
        if noise > 0:
            cols = [c for c in (self.noise_columns or self.state_variables) if c in df.columns]
            for c in cols:
                df[c] = df[c].to_numpy(float) + rng.normal(0.0, noise, len(df))
        df.attrs.update({"model_id": self.id, "params": p, "initial": init, "seed": seed, "t_max": t_max})
        return df

    @abstractmethod
    def _run(
        self, p: dict[str, float], init: dict[str, float], t_max: float, n_points: int, rng: np.random.Generator, **options: Any
    ) -> pd.DataFrame:
        """Run the model with validated inputs."""


def option_choice(options: dict[str, Any], key: str, default: str, choices: tuple[str, ...]) -> str:
    v = options.get(key, default)
    if v not in choices:
        raise InputValidationError(f"option {key!r} must be one of {list(choices)}, got {v!r}")
    return str(v)


def option_int(options: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    v = options.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int | float | np.integer | np.floating) or float(v) != int(v):
        raise InputValidationError(f"option {key!r} must be an integer")
    iv = int(v)
    if iv < lo or iv > hi:
        raise InputValidationError(f"option {key!r} must be in [{lo}, {hi}]")
    return iv


def option_float(options: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    v = options.get(key, default)
    try:
        fv = float(v)
    except (TypeError, ValueError):
        raise InputValidationError(f"option {key!r} must be a number") from None
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise InputValidationError(f"option {key!r} must be in [{lo}, {hi}]")
    return fv


def time_grid(t_max: float, n_points: int, options: dict[str, Any]) -> np.ndarray:
    """Output times: ``options['t_eval']`` (validated, increasing, within [0, t_max]) or a uniform grid."""
    te = options.get("t_eval")
    if te is None:
        return np.linspace(0.0, t_max, n_points)
    arr = np.asarray(te, dtype=float).ravel()
    if arr.size < 2 or arr.size > MAX_POINTS or not np.all(np.isfinite(arr)):
        raise InputValidationError("t_eval must hold between 2 and 200000 finite times")
    if np.any(np.diff(arr) <= 0) or arr[0] < 0:
        raise InputValidationError("t_eval must be strictly increasing and non-negative")
    return arr


class ODEModel(SimulationModel):
    """A system of ordinary differential equations integrated with ``solve_ivp``.

    Output: wide frame with column ``t`` and one column per state variable, plus derived
    columns from :meth:`derived`. Options ``rtol``/``atol`` (defaults 1e-8/1e-10), ``method``
    (default per model) and ``t_eval`` (explicit output times; overrides ``n_points`` and the
    integration end is ``max(t_max, t_eval[-1])``).
    """

    method: ClassVar[str] = "DOP853"
    options_doc: ClassVar[dict[str, str]] = {
        "rtol": "relative tolerance of solve_ivp (default 1e-8)",
        "atol": "absolute tolerance of solve_ivp (default 1e-10)",
        "method": "solve_ivp method (RK45, DOP853, LSODA, BDF, Radau)",
        "t_eval": "explicit increasing output times (overrides n_points)",
    }

    @property
    def solver_description(self) -> str:
        return f"scipy.integrate.solve_ivp ({self.method}), rtol=1e-8, atol=1e-10 by default"

    def metadata(self) -> dict[str, Any]:
        m = super().metadata()
        if not m["solver"]:
            m["solver"] = self.solver_description
        return m

    @abstractmethod
    def rhs(self, t: float, y: np.ndarray, p: dict[str, float]) -> np.ndarray:
        """Right-hand side dy/dt."""

    def initial_vector(self, init: dict[str, float], p: dict[str, float], rng: np.random.Generator) -> np.ndarray:
        return np.array([init[v] for v in self.state_variables], dtype=float)

    def derived(self, df: pd.DataFrame, p: dict[str, float]) -> pd.DataFrame:
        return df

    def column_names(self, n_state: int) -> list[str]:
        return list(self.state_variables)

    def _run(self, p, init, t_max, n_points, rng, **options):
        t_eval = time_grid(t_max, n_points, options)
        t_end = max(t_max, float(t_eval[-1])) if options.get("t_eval") is not None else t_max
        rtol = option_float(options, "rtol", 1e-8, 1e-14, 1e-1)
        atol = option_float(options, "atol", 1e-10, 1e-16, 1.0)
        method = option_choice(options, "method", self.method, ("RK45", "DOP853", "LSODA", "BDF", "Radau", "RK23"))
        ctx = self._prepare(p, rng)
        y0 = self.initial_vector(init, ctx, rng)

        def f(t, y):
            return self.rhs(t, y, ctx)

        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # LSODA convergence chatter; failure is checked below
            sol = solve_ivp(f, (0.0, t_end), y0, t_eval=t_eval, method=method, rtol=rtol, atol=atol)
        if not sol.success or sol.y.shape[1] != len(t_eval) or not np.all(np.isfinite(sol.y)):
            raise SimulationError(f"integration of {self.id!r} failed: {sol.message}")
        data = {"t": sol.t}
        for name, row in zip(self.column_names(len(y0)), sol.y, strict=True):
            data[name] = row
        return self.derived(pd.DataFrame(data), ctx)

    def _prepare(self, p: dict[str, float], rng: np.random.Generator) -> dict[str, Any]:
        """Hook to precompute arrays (e.g. natural frequencies) once per run."""
        return dict(p)
