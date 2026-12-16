"""One-dimensional partial differential equations solved by the method of lines.

The spatial domain [0, L] is discretised on ``n_x`` cells (option, default 64–200) with
second-order central differences; the resulting stiff ODE system is integrated with
``solve_ivp`` (BDF with a banded Jacobian sparsity pattern, rtol=1e-6, atol=1e-9 by default).

Output format (option ``format``):

* ``"long"`` (default): columns ``t, x, u`` with one row per (time, grid point);
* ``"wide"``: one row per time, columns ``t, u_0 .. u_{n_x-1}``; grid positions are stored in
  ``frame.attrs["x"]``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.sparse import diags, lil_matrix

from .base import (
    Parameter,
    SimulationError,
    SimulationModel,
    option_choice,
    option_float,
    option_int,
    time_grid,
)


class _PDE1D(SimulationModel):
    family = "dynamical"
    state_variables = ["u"]
    initial_conditions: ClassVar[dict[str, float]] = {}
    output_format = "long (default): t, x, u; wide: t, u_0..u_{n_x-1} with grid in attrs['x']"
    periodic: ClassVar[bool] = False
    default_nx: ClassVar[int] = 64
    options_doc: ClassVar[dict[str, str]] = {
        "n_x": "number of grid points (8..2000)",
        "format": "'long' (t, x, u) or 'wide' (t, u_0..)",
        "rtol": "relative tolerance (default 1e-6)",
        "atol": "absolute tolerance (default 1e-9)",
        "t_eval": "explicit output times",
    }

    def grid(self, p: dict[str, float], n: int) -> tuple[np.ndarray, float]:
        L = p["L"]
        if self.periodic:
            x = np.linspace(0, L, n, endpoint=False)
            return x, L / n
        x = np.linspace(0, L, n)
        return x, L / (n - 1)

    def u0(self, x: np.ndarray, p: dict[str, float], options: dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def rhs(self, t: float, u: np.ndarray, p: dict[str, float], dx: float) -> np.ndarray:
        raise NotImplementedError

    def _sparsity(self, n: int):
        s = lil_matrix(diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(n, n), dtype=float))
        if self.periodic:
            s[0, n - 1] = 1
            s[n - 1, 0] = 1
        return s.tocsr()

    def _run(self, p, init, t_max, n_points, rng, **options):
        n = option_int(options, "n_x", self.default_nx, 8, 2000)
        fmt = option_choice(options, "format", "long", ("long", "wide"))
        rtol = option_float(options, "rtol", 1e-6, 1e-12, 1e-1)
        atol = option_float(options, "atol", 1e-9, 1e-14, 1.0)
        t_eval = time_grid(t_max, n_points, options)
        if fmt == "long" and len(t_eval) * n > 2_000_000:
            raise SimulationError("long output would exceed 2e6 rows; reduce n_points or n_x")
        x, dx = self.grid(p, n)
        u0 = self.u0(x, p, options)
        with np.errstate(all="ignore"):
            sol = solve_ivp(lambda t, u: self.rhs(t, u, p, dx), (0.0, float(t_eval[-1])), u0, t_eval=t_eval,
                            method="BDF", jac_sparsity=self._sparsity(n), rtol=rtol, atol=atol)
        if not sol.success or not np.all(np.isfinite(sol.y)):
            raise SimulationError(f"method-of-lines integration of {self.id!r} failed: {sol.message}")
        U = sol.y.T
        if fmt == "wide":
            df = pd.DataFrame(U, columns=[f"u_{i}" for i in range(n)])
            df.insert(0, "t", sol.t)
            df.attrs["x"] = x.tolist()
            return df
        return pd.DataFrame({"t": np.repeat(sol.t, n), "x": np.tile(x, len(sol.t)), "u": U.ravel()})

    @staticmethod
    def _lap_dirichlet(u: np.ndarray, dx: float) -> np.ndarray:
        lap = np.empty_like(u)
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        lap[0] = lap[-1] = 0.0
        return lap

    @staticmethod
    def _lap_neumann(u: np.ndarray, dx: float) -> np.ndarray:
        up = np.concatenate([[u[1]], u, [u[-2]]])  # mirror ghost points => zero flux
        return (up[2:] - 2 * u + up[:-2]) / dx**2

    @staticmethod
    def _lap_periodic(u: np.ndarray, dx: float) -> np.ndarray:
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2


class HeatEquation(_PDE1D):
    id = "heat_equation"
    name = "Heat (diffusion) equation"
    formulation = r"\partial_t u = D\,\partial_{xx} u,\quad u(0,t)=u(L,t)=0"
    interpretation = "Linear diffusion of heat or concentration with fixed zero boundary values."
    parameters = {
        "D": Parameter(0.1, 1e-6, 100.0, "length²/time", "diffusivity"),
        "L": Parameter(1.0, 1e-3, 1e3, "length", "domain length"),
    }
    initial_description = "option 'profile': 'sine' u=sin(πx/L) (default; exact solution exp(-Dπ²t/L²) sin(πx/L)) or 'gaussian' bump at L/2"
    boundary_conditions = "homogeneous Dirichlet u(0)=u(L)=0"
    assumptions = ["constant diffusivity", "no sources"]
    solver = "method of lines, central differences, solve_ivp BDF with tridiagonal sparsity"
    observables = ["u(x, t)"]
    expected_behaviours = ["sine mode decays as exp(-D π² t / L²)", "maximum principle: max |u| non-increasing"]
    numerical_limitations = ["second-order spatial error O(dx²)"]
    supported_modules = ["equation_discovery", "multiscale_discovery", "simulation_based_inference"]
    references = ["Fourier J. (1822) Théorie analytique de la chaleur", "Schiesser W.E. (1991) The Numerical Method of Lines"]
    default_t_max = 1.0
    options_doc = {**_PDE1D.options_doc, "profile": "'sine' or 'gaussian'"}

    def u0(self, x, p, options):
        prof = option_choice(options, "profile", "sine", ("sine", "gaussian"))
        if prof == "sine":
            return np.sin(np.pi * x / p["L"])
        u = np.exp(-((x - p["L"] / 2) ** 2) / (2 * (0.05 * p["L"]) ** 2))
        u[0] = u[-1] = 0.0
        return u

    def rhs(self, t, u, p, dx):
        return p["D"] * self._lap_dirichlet(u, dx)


class BurgersEquation(_PDE1D):
    id = "burgers_equation"
    name = "Viscous Burgers' equation"
    formulation = r"\partial_t u + u\,\partial_x u = \nu\,\partial_{xx} u"
    interpretation = "Nonlinear advection with diffusion; gradients steepen into viscous shocks."
    parameters = {
        "nu": Parameter(0.05, 1e-3, 10.0, "length²/time", "viscosity"),
        "L": Parameter(1.0, 1e-3, 1e3, "length", "domain length (periodic)"),
        "A": Parameter(1.0, 0.0, 100.0, "length/time", "initial amplitude"),
    }
    initial_description = "u(x,0) = A sin(2πx/L)"
    boundary_conditions = "periodic"
    periodic = True
    default_nx = 128
    assumptions = ["constant viscosity", "periodic domain"]
    solver = "method of lines, conservative central flux for u²/2 and central diffusion, solve_ivp BDF"
    observables = ["u(x, t)"]
    expected_behaviours = ["mean of u conserved (periodic)", "energy ∫u²/2 decreases", "shock of width ~ nu/A forms near t ≈ L/(2πA)"]
    numerical_limitations = ["needs dx well below nu/A to resolve shocks (cell Reynolds number A·dx/nu < 2)"]
    supported_modules = ["equation_discovery", "multiscale_discovery"]
    references = ["Burgers J.M. (1948) Adv. Appl. Mech. 1:171"]
    default_t_max = 0.5

    def u0(self, x, p, options):
        return p["A"] * np.sin(2 * np.pi * x / p["L"])

    def rhs(self, t, u, p, dx):
        f = 0.5 * u * u
        adv = (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)
        return -adv + p["nu"] * self._lap_periodic(u, dx)


class FisherKPP(_PDE1D):
    id = "fisher_kpp"
    name = "Fisher–KPP reaction–diffusion"
    family = "propagation"
    formulation = r"\partial_t u = D\,\partial_{xx} u + r\,u(1-u)"
    interpretation = "Spread of an advantageous gene or invading population; travelling front."
    parameters = {
        "D": Parameter(0.1, 1e-6, 100.0, "length²/time", "diffusivity"),
        "r": Parameter(1.0, 0.0, 100.0, "1/time", "growth rate"),
        "L": Parameter(20.0, 1e-2, 1e4, "length", "domain length"),
    }
    initial_description = "u = 1 for x < 0.05 L, 0 elsewhere"
    boundary_conditions = "zero-flux (Neumann) at both ends"
    default_nx = 200
    assumptions = ["logistic local growth", "constant diffusivity"]
    solver = "method of lines, central differences with mirror ghost points, solve_ivp BDF"
    observables = ["u(x, t)", "front position"]
    expected_behaviours = ["travelling front with asymptotic speed c = 2 sqrt(r D)", "0 <= u <= 1 preserved"]
    numerical_limitations = ["front speed converges slowly (log corrections)", "needs dx << sqrt(D/r)"]
    supported_modules = ["propagation_discovery", "equation_discovery", "simulation_based_inference"]
    references = ["Fisher R.A. (1937) Ann. Eugenics 7:355", "Kolmogorov, Petrovsky & Piskunov (1937) Bull. Moscow Univ. 1:1"]
    default_t_max = 10.0

    def u0(self, x, p, options):
        return (x < 0.05 * p["L"]).astype(float)

    def rhs(self, t, u, p, dx):
        return p["D"] * self._lap_neumann(u, dx) + p["r"] * u * (1 - u)


PDE_MODELS: list[type[SimulationModel]] = [HeatEquation, BurgersEquation, FisherKPP]
