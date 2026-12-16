"""``usde`` command-line interface. Uses the same Platform as the API and SDK."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _print(obj: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, default=str))
    elif isinstance(obj, str):
        print(obj)
    else:
        print(json.dumps(obj, indent=2, default=str))


def _engine():
    from usde.sdk.engine import DiscoveryEngine

    return DiscoveryEngine()


def _dataset(engine, args):
    if getattr(args, "dataset", None):
        return engine.datasets.get(args.dataset)
    if getattr(args, "demo", None):
        return engine.datasets.demo(args.demo)
    if not getattr(args, "file", None):
        raise SystemExit("give a data file, --dataset ID or --demo NAME")
    units = json.loads(args.units) if getattr(args, "units", None) else None
    return engine.datasets.load(args.file, time_column=getattr(args, "time", None), units=units)


# ---------------------------------------------------------------------- commands
def cmd_doctor(args) -> int:
    import platform as pyplatform

    from usde import __version__
    from usde.core.module import has_package
    from usde.core.settings import get_settings
    from usde.integrations.llm.providers import llm_status
    from usde.integrations.unde.adapter import get_adapter
    from usde.registry.modules import get_registry

    s = get_settings()
    checks: list[tuple[str, bool, str]] = []
    checks.append(("python >= 3.11", sys.version_info >= (3, 11), pyplatform.python_version()))
    for pkg in ["numpy", "scipy", "pandas", "sklearn", "sympy", "networkx", "pydantic", "sqlalchemy", "yaml"]:
        checks.append((f"core package {pkg}", has_package(pkg), ""))
    for pkg, extra in [("fastapi", "api"), ("uvicorn", "api"), ("pyarrow", "io"), ("pysr", "symbolic"), ("pysindy", "dynamics"),
                       ("pymc", "bayes"), ("causallearn", "causal"), ("ripser", "topology"), ("anthropic", "llm")]:
        checks.append((f"optional {pkg} [{extra}]", has_package(pkg), "optional"))
    try:
        s.ensure_dirs()
        probe = s.data_dir / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
        checks.append(("data directory writable", True, str(s.data_dir)))
    except OSError as exc:
        checks.append(("data directory writable", False, str(exc)))
    try:
        from usde.persistence.db import Database

        Database(s.database_url)
        checks.append(("database reachable", True, s.database_url.split("://")[0]))
    except Exception as exc:  # noqa: BLE001
        checks.append(("database reachable", False, str(exc)))
    reg = get_registry()
    summ = reg.summary()
    broken = [m["id"] for m in reg.list() if m["status"] == "unavailable"]
    checks.append(("module registry loads", not broken, json.dumps(summ) + (f"; unavailable: {broken}" if broken else "")))
    unde = get_adapter().status()
    checks.append(("UNDE integration (optional)", True, "available via " + unde["transport"] if unde.get("available") else
                   f"not configured ({unde.get('error', '')}); local simulators used"))
    llm = llm_status()
    checks.append(("LLM provider (optional)", True, llm["provider"] if llm["available"] else llm["reason"]))
    required_failed = [c for c in checks if not c[1] and c[2] != "optional"]
    if args.json:
        _print({"version": __version__, "checks": [{"check": n, "ok": ok, "detail": d} for n, ok, d in checks],
                "healthy": not required_failed}, True)
    else:
        print(f"USDE {__version__}")
        for n, ok, d in checks:
            mark = "ok  " if ok else ("--  " if d == "optional" else "FAIL")
            print(f"  [{mark}] {n}" + (f"  ({d})" if d and d != "optional" else ""))
        print("healthy" if not required_failed else f"{len(required_failed)} required check(s) failed")
    return 0 if not required_failed else 1


def cmd_modules_list(args) -> int:
    from usde.registry.modules import get_registry

    reg = get_registry()
    items = [m for m in reg.list() if not args.status or m["status"] == args.status]
    if args.json:
        _print(items, True)
        return 0
    for m in items:
        print(f"{m['number']:>2}  {m['id']:<36} {m['status']:<13} {m['name']}")
    print(json.dumps(reg.summary()))
    return 0


def cmd_modules_describe(args) -> int:
    from usde.registry.modules import get_registry

    _print(get_registry().describe(args.module_id), True)
    return 0


def cmd_datasets_profile(args) -> int:
    e = _engine()
    ds = _dataset(e, args)
    prof = ds.profile(args.target)
    if args.json:
        _print(prof, True)
        return 0
    print(f"dataset {ds.id}: {prof['n_rows']} rows × {prof['n_columns']} columns")
    for c in prof["columns"]:
        extra = f"mean={c['mean']:.4g} sd={c['std']:.4g}" if c.get("kind") == "numeric" and c.get("mean") is not None else ""
        print(f"  {c['name']:<24} {c['kind']:<12} missing={c['missing_fraction']:.1%} {extra}")
    for w in prof["warnings"]:
        print(f"  ! {w}")
    return 0


def cmd_datasets_demos(args) -> int:
    from usde.data.demos import list_demos

    _print(list_demos(), True)
    return 0


def cmd_discover(args) -> int:
    e = _engine()
    ds = _dataset(e, args)
    cfg = json.loads(args.config) if args.config else {}
    targets = args.target.split(",") if args.target else None
    feats = args.features.split(",") if args.features else None
    res = e.discover(ds, args.module, algorithm=args.algorithm, target=targets, features=feats, time=args.time,
                     seed=args.seed, **cfg)
    _print(res.to_dict() if args.json else res.explain(), args.json)
    return 0 if res.status != "failed" else 2


def cmd_investigate(args) -> int:
    e = _engine()
    ds = _dataset(e, args)
    res = e.investigate(ds, target=args.target.split(",") if args.target else None, max_runs=args.max_runs)
    _print(res.to_dict() if args.json else res.explain() + "\n\nnext steps:\n- " + "\n- ".join(res.metrics.get("next_steps", [])),
           args.json)
    return 0 if res.status != "failed" else 2


def cmd_workflow_execute(args) -> int:
    from usde.platform import get_platform
    from usde.workflows.engine import WorkflowRunner, WorkflowSpec

    text = Path(args.spec).read_text()
    spec = WorkflowSpec.from_yaml(text) if args.spec.endswith((".yaml", ".yml")) else WorkflowSpec.model_validate_json(text)
    e = _engine()
    ds = _dataset(e, args)
    runner = WorkflowRunner(get_platform())
    runner.save(spec)
    state = runner.execute(spec, ds.id, seed=args.seed)
    if args.json:
        _print(state, True)
    else:
        print(f"workflow run {state['id']}: {state['status']}")
        for nid, n in state["nodes"].items():
            print(f"  {nid:<24} {n['status']:<18} {n.get('summary') or n.get('reason') or n.get('error') or ''}"[:160])
    return 0 if state["status"] in ("completed", "awaiting_approval") else 2


def cmd_benchmark_run(args) -> int:
    from usde.benchmarks.runner import run_suite

    rep = run_suite(args.ids.split(",") if args.ids else None, seeds=[int(s) for s in args.seeds.split(",")], quick=not args.full,
                    progress=None if args.json else lambda m: print(m, file=sys.stderr))
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2, default=str))
    if args.json:
        _print(rep, True)
    else:
        print(rep["markdown"])
    summ = rep["summary"]
    return 1 if (summ.get("failed") or summ.get("errors")) else 0


def cmd_benchmark_list(args) -> int:
    from usde.benchmarks.suite import list_benchmarks

    _print(list_benchmarks(), True)
    return 0


def cmd_integration_status(args) -> int:
    if args.name == "unde":
        from usde.integrations.unde.adapter import get_adapter

        _print(get_adapter().status(), True)
    elif args.name == "llm":
        from usde.integrations.llm.providers import llm_status

        _print(llm_status(), True)
    elif args.name == "literature":
        from usde.integrations.literature.connectors import status

        _print(status(), True)
    elif args.name == "foundation-models":
        from usde.integrations.foundation_models.registry import list_adapters

        _print(list_adapters(), True)
    return 0


def cmd_simulate(args) -> int:
    from usde.simulation.registry import get_model, list_models

    if args.list:
        for m in list_models():
            print(f"{m['id']:<26} {m['family']:<12} {m['name']}")
        return 0
    if not args.model:
        raise SystemExit("give a model id (or --list)")
    df = get_model(args.model).simulate(json.loads(args.params or "{}"), json.loads(args.initial or "{}"), t_max=args.t_max,
                                        n_points=args.n_points, seed=args.seed)
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"wrote {len(df)} rows to {args.out}")
    else:
        print(df.head(20).to_string())
    return 0


def cmd_serve(args) -> int:
    try:
        import uvicorn
    except ImportError:
        raise SystemExit("install the API extra: pip install 'usde[api]'") from None
    uvicorn.run("usde.api.app:get_app", factory=True, host=args.host, port=args.port, reload=args.reload)
    return 0


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="usde", description="Universal Scientific Discovery Engine")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_args(p):
        p.add_argument("file", nargs="?", help="CSV/TSV/JSON/Parquet/Excel/GraphML file")
        p.add_argument("--dataset", help="existing dataset id")
        p.add_argument("--demo", help="demo dataset name (usde datasets demos)")
        p.add_argument("--time", help="time column")
        p.add_argument("--units", help='JSON map column -> unit, e.g. \'{"t":"s","h":"m"}\'')

    p = sub.add_parser("doctor", help="check installation and integrations")
    p.set_defaults(fn=cmd_doctor)

    mods = sub.add_parser("modules", help="discovery modules").add_subparsers(dest="sub", required=True)
    p = mods.add_parser("list")
    p.add_argument("--status")
    p.set_defaults(fn=cmd_modules_list)
    p = mods.add_parser("describe")
    p.add_argument("module_id")
    p.set_defaults(fn=cmd_modules_describe)

    dsets = sub.add_parser("datasets", help="datasets").add_subparsers(dest="sub", required=True)
    p = dsets.add_parser("profile")
    data_args(p)
    p.add_argument("--target")
    p.set_defaults(fn=cmd_datasets_profile)
    p = dsets.add_parser("demos")
    p.set_defaults(fn=cmd_datasets_demos)

    p = sub.add_parser("discover", help="run one discovery module")
    data_args(p)
    p.add_argument("--module", "-m", required=True)
    p.add_argument("--algorithm", "-a")
    p.add_argument("--target", "-y", help="comma-separated target variables")
    p.add_argument("--features", "-x", help="comma-separated feature variables")
    p.add_argument("--config", help="JSON configuration object")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_discover)

    p = sub.add_parser("investigate", help="run the deterministic research director (module 40)")
    data_args(p)
    p.add_argument("--target", "-y")
    p.add_argument("--max-runs", type=int, default=8)
    p.set_defaults(fn=cmd_investigate)

    bench = sub.add_parser("benchmark", help="benchmark suite").add_subparsers(dest="sub", required=True)
    p = bench.add_parser("run")
    p.add_argument("--ids", help="comma-separated benchmark ids (default: all)")
    p.add_argument("--seeds", default="0")
    p.add_argument("--full", action="store_true", help="all noise levels (slower)")
    p.add_argument("--out", help="write the JSON report here")
    p.set_defaults(fn=cmd_benchmark_run)
    p = bench.add_parser("list")
    p.set_defaults(fn=cmd_benchmark_list)

    wf = sub.add_parser("workflow", help="workflows").add_subparsers(dest="sub", required=True)
    p = wf.add_parser("execute")
    p.add_argument("spec", help="workflow YAML/JSON")
    data_args(p)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_workflow_execute)

    integ = sub.add_parser("integration", help="external integrations").add_subparsers(dest="sub", required=True)
    p = integ.add_parser("status")
    p.add_argument("name", choices=["unde", "llm", "literature", "foundation-models"])
    p.set_defaults(fn=cmd_integration_status)

    p = sub.add_parser("simulate", help="run a local simulator")
    p.add_argument("model", nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument("--params")
    p.add_argument("--initial")
    p.add_argument("--t-max", type=float)
    p.add_argument("--n-points", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("serve", help="start the API server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(fn=cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> int:
    from usde.core.contracts import USDEError

    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except USDEError as exc:
        print(f"error ({exc.code}): {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
