"""Adapter to the Universal Network Dynamics Engine (UNDE), contract ``usde-unde-adapter/1``.

Inspected source: github.com/ekuelkpodar/Network-Dynamics-Engine (v0.1.0). Findings that shape
this adapter (docs/INTEGRATION_CONTRACTS.md):

* UNDE's Python API: ``unde.models.implemented()``, ``unde.models.get(id_or_name)``,
  ``unde.graphs.from_spec({generator, args, seed})``, ``unde.simulate(model, graph, params, initial=, seed=, ...)``
  -> ``RunResult(t, series, scalars, provenance, config)``, ``unde.ensemble(...)`` -> ``EnsembleResult``.
* UNDE's wheel also ships a package named ``usde`` (its own embedded discovery prototype). Installing
  UNDE into the same environment as this project would shadow/overwrite our ``usde`` package. The
  recommended transport is therefore ``subprocess``: UNDE lives in its own virtualenv and USDE calls
  it through ``bridge.py`` with ``USDE_UNDE_PYTHON=/path/to/unde-venv/bin/python``.
* UNDE's HTTP API (``unde serve``) exposes ``/api/meta``, ``/api/models``, ``/api/models/{id}``,
  ``/api/generators``, ``POST /api/networks`` and ``POST /api/runs``; runs advance through a
  WebSocket stream, so over HTTP this adapter supports metadata and network creation only.

Transports, in order of preference: ``subprocess`` (USDE_UNDE_PYTHON), ``inprocess`` (``import unde``
works and is the real UNDE), ``http`` (USDE_UNDE_URL, metadata only). If none is configured the
adapter reports ``unavailable`` and callers fall back to the local simulation backend.
UNDE is never a required dependency.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from usde.core.contracts import DependencyUnavailableError, InputValidationError

CONTRACT_VERSION = "usde-unde-adapter/1"
BRIDGE = Path(__file__).with_name("bridge.py")

CAPABILITIES = {
    "model_enumeration": {"subprocess": True, "inprocess": True, "http": True},
    "model_configuration": {"subprocess": True, "inprocess": True, "http": True},
    "network_generation": {"subprocess": True, "inprocess": True, "http": True},
    "simulation_execution": {"subprocess": True, "inprocess": True, "http": False},
    "ensemble_execution": {"subprocess": True, "inprocess": True, "http": False},
    "parameter_sweeps": {"subprocess": True, "inprocess": True, "http": False},  # implemented here as repeated simulate calls
    "initial_condition_management": {"subprocess": True, "inprocess": True, "http": False},
    "intervention_experiments": {"subprocess": False, "inprocess": False, "http": False},  # no public UNDE API found
    "multilayer_simulation": {"subprocess": False, "inprocess": False, "http": False},  # exists in UNDE substrates; not wired
    "simulation_result_retrieval": {"subprocess": True, "inprocess": True, "http": False},
}


class UNDEAdapter:
    def __init__(self, python: str | None = None, url: str | None = None, timeout_s: float = 600.0) -> None:
        self.python = python if python is not None else os.environ.get("USDE_UNDE_PYTHON", "")
        self.url = (url if url is not None else os.environ.get("USDE_UNDE_URL", "")).rstrip("/")
        self.timeout_s = timeout_s
        self._transport: str | None = None
        self._error: str | None = None

    # ------------------------------------------------------------------ transport detection
    def transport(self) -> str | None:
        if self._transport is not None or self._error is not None:
            return self._transport
        if self.python:
            if not Path(self.python).is_file():
                self._error = f"USDE_UNDE_PYTHON={self.python!r} does not exist"
            else:
                try:
                    self._bridge({"op": "meta"})
                    self._transport = "subprocess"
                    return self._transport
                except DependencyUnavailableError as exc:
                    self._error = str(exc)
        try:
            import unde  # noqa: F401

            if hasattr(unde, "simulate") and hasattr(unde, "models"):
                self._transport = "inprocess"
                return self._transport
        except ImportError:
            pass
        if self.url:
            try:
                self._http("GET", "/api/meta")
                self._transport = "http"
                return self._transport
            except DependencyUnavailableError as exc:
                self._error = (self._error + "; " if self._error else "") + str(exc)
        if self._error is None:
            self._error = "UNDE not configured (set USDE_UNDE_PYTHON or USDE_UNDE_URL)"
        return None

    def status(self) -> dict[str, Any]:
        t = self.transport()
        out: dict[str, Any] = {"contract": CONTRACT_VERSION, "available": t is not None, "transport": t, "error": self._error}
        if t:
            try:
                out["meta"] = self.meta()
            except DependencyUnavailableError as exc:
                out.update(available=False, error=str(exc))
            out["capabilities"] = {k: v[t] for k, v in CAPABILITIES.items()}
        else:
            out["capabilities"] = dict.fromkeys(CAPABILITIES, False)
        return out

    # ------------------------------------------------------------------ low level
    def _bridge(self, req: dict[str, Any]) -> dict[str, Any]:
        try:
            proc = subprocess.run([self.python, "-I", str(BRIDGE)], input=json.dumps(req), capture_output=True, text=True,
                                  timeout=self.timeout_s, check=False, env={"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1"})
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DependencyUnavailableError(f"UNDE bridge failed: {exc}") from exc
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise DependencyUnavailableError(f"UNDE bridge returned no JSON: {proc.stderr[-500:]}") from exc
        if not out.get("ok"):
            raise InputValidationError(f"UNDE error: {out.get('error')}")
        return out["result"]

    def _inprocess(self, req: dict[str, Any]) -> dict[str, Any]:
        import importlib.util

        spec = importlib.util.spec_from_file_location("_usde_unde_bridge", BRIDGE)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        try:
            return mod.handle(req)
        except (KeyError, ValueError, TypeError) as exc:
            raise InputValidationError(f"UNDE error: {exc}") from exc

    def _http(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        import urllib.error
        import urllib.request

        from usde.security.net import check_url

        url = check_url(self.url + path, allow_private=True)  # explicitly configured by the operator
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - URL validated above
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise DependencyUnavailableError(f"UNDE HTTP API unreachable at {self.url}: {exc}") from exc

    def _call(self, req: dict[str, Any]) -> dict[str, Any]:
        t = self.transport()
        if t == "subprocess":
            return self._bridge(req)
        if t == "inprocess":
            return self._inprocess(req)
        if t == "http":
            op = req["op"]
            if op == "meta":
                m = self._http("GET", "/api/meta")
                return {"unde_version": m.get("version"), "n_implemented": m.get("state_counts", {})}
            if op == "models":
                return {"models": self._http("GET", "/api/models")}
            if op == "model":
                return {"model": self._http("GET", f"/api/models/{req['id']}")}
            if op == "network":
                return self._http("POST", "/api/networks", req["graph"])
            raise DependencyUnavailableError("simulation over UNDE's HTTP API needs its WebSocket stream; use the subprocess transport")
        raise DependencyUnavailableError(self._error or "UNDE unavailable")

    # ------------------------------------------------------------------ public API
    def meta(self) -> dict[str, Any]:
        return self._call({"op": "meta"})

    def list_models(self) -> list[dict[str, Any]]:
        return self._call({"op": "models"})["models"]

    def get_model(self, model_id: str) -> dict[str, Any]:
        return self._call({"op": "model", "id": model_id})["model"]

    def generate_network(self, generator: str, args: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
        return self._call({"op": "network", "graph": {"generator": generator, "args": args, "seed": seed}})

    def simulate(self, model: str, *, graph: dict[str, Any] | None = None, params: dict[str, Any] | None = None,
                 initial: Any = None, seed: int = 0, max_time: float | None = None, max_steps: int | None = None,
                 kind: str = "single", n: int = 20, n_grid: int = 201, variant: str | None = None) -> dict[str, Any]:
        if kind not in ("single", "ensemble"):
            raise InputValidationError("kind must be single or ensemble")
        return self._call({"op": "simulate", "model": model, "graph": graph, "params": params or {}, "initial": initial,
                           "seed": seed, "max_time": max_time, "max_steps": max_steps, "kind": kind, "n": n,
                           "n_grid": n_grid, "variant": variant})

    def parameter_sweep(self, model: str, param: str, values: list[float], **kw: Any) -> list[dict[str, Any]]:
        if len(values) > 200:
            raise InputValidationError("sweep limited to 200 values")
        out = []
        for v in values:
            params = {**kw.pop("params", {}), param: v} if "params" in kw else {param: v}
            res = self.simulate(model, params=params, **kw)
            out.append({"value": v, "summary": res.get("summary") or res.get("scalars")})
        return out


def get_adapter() -> UNDEAdapter:
    return UNDEAdapter()


if __name__ == "__main__":  # manual check: python -m usde.integrations.unde.adapter
    print(json.dumps(get_adapter().status(), indent=2, default=str), file=sys.stdout)
