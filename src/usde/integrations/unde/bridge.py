"""Standalone bridge executed by UNDE's *own* Python interpreter (never imported by USDE).

Reads one JSON request on stdin, writes one JSON response on stdout. Uses only the public,
documented UNDE Python API (``unde.models``, ``unde.graphs.from_spec``, ``unde.simulate``,
``unde.ensemble``) as inspected in Network-Dynamics-Engine v0.1.0. It must not import
``usde`` because UNDE's wheel ships its own, unrelated ``usde`` package.

Protocol (contract ``usde-unde-bridge/1``):
  {"op": "meta"}
  {"op": "models"}
  {"op": "model", "id": "PM-003"}
  {"op": "network", "graph": {"generator": "erdos_renyi", "args": {...}, "seed": 1}}
  {"op": "simulate", "model": "SIR", "graph": {...} | null, "params": {...}, "initial": 5, "seed": 0,
   "max_time": null, "max_steps": null, "kind": "single" | "ensemble", "n": 20, "n_grid": 201}
"""

import json
import math
import sys

CONTRACT = "usde-unde-bridge/1"
MAX_ENSEMBLE = 2000
MAX_NODES = 2_000_000


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if hasattr(x, "tolist"):
        return _clean(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, int | float | str | bool) or x is None:
        return x
    return str(x)


def _model_json(spec):
    return {
        "id": spec.id, "name": spec.name, "engine": spec.engine, "summary": spec.summary,
        "substrates": list(spec.substrates), "variants": sorted(spec.variants),
        "params": [{"name": p.name, "default": getattr(p, "default", None),
                    "description": getattr(p, "description", "") or getattr(p, "meaning", "")} for p in spec.params],
        "source": _clean(spec.source.model_dump()) if hasattr(spec.source, "model_dump") else str(spec.source),
        "verification": list(spec.verification),
    }


def handle(req):
    import unde

    op = req.get("op")
    if op == "meta":
        return {"unde_version": unde.__version__, "n_implemented": len(unde.models.implemented())}
    if op == "models":
        return {"models": [{"id": s.id, "name": s.name, "engine": s.engine, "summary": s.summary,
                            "substrates": list(s.substrates)} for s in unde.models.implemented()]}
    if op == "model":
        return {"model": _model_json(unde.models.get(str(req["id"])))}
    graph = None
    if req.get("graph"):
        g = req["graph"]
        n = int(g.get("args", {}).get("n", 0) or 0)
        if n > MAX_NODES:
            raise ValueError(f"network larger than {MAX_NODES} nodes refused")
        graph = unde.graphs.from_spec({"generator": str(g["generator"]), "args": dict(g.get("args", {})), "seed": g.get("seed")})
    if op == "network":
        return {"n_nodes": graph.n_nodes, "n_edges": getattr(graph, "n_edges", None), "spec": req["graph"]}
    if op == "simulate":
        common = dict(initial=req.get("initial"), seed=int(req.get("seed", 0)), max_time=req.get("max_time"),
                      max_steps=req.get("max_steps"), variant=req.get("variant"))
        params = dict(req.get("params") or {})
        if req.get("kind", "single") == "ensemble":
            n = int(req.get("n", 20))
            if not 1 <= n <= MAX_ENSEMBLE:
                raise ValueError(f"ensemble size must be in [1, {MAX_ENSEMBLE}]")
            res = unde.ensemble(req["model"], graph, params, n=n, **common)
            return {"kind": "ensemble", "config": _clean(res.config.model_dump()), "provenance": _clean(res.provenance),
                    "summary": _clean(res.summary()), "scalars": _clean({k: v for k, v in res.scalars.items()}),
                    "stop_reasons": _clean(res.stop_reasons)}
        res = unde.simulate(req["model"], graph, params, n_grid=int(req.get("n_grid", 201)), **common)
        return {"kind": "single", "config": _clean(res.config.model_dump()), "provenance": _clean(res.provenance),
                "stop_reason": res.stop_reason, "t": _clean(res.t), "series": _clean(res.series), "scalars": _clean(res.scalars)}
    raise ValueError(f"unknown op {op!r}")


def main():
    try:
        req = json.loads(sys.stdin.read() or "{}")
        out = {"ok": True, "contract": CONTRACT, "result": handle(req)}
    except Exception as exc:  # report every failure as data to the caller
        out = {"ok": False, "contract": CONTRACT, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    main()
