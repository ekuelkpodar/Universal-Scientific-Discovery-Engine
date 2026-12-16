"""Python SDK.

Local mode (default) drives the in-process :class:`~usde.platform.Platform`, which is the same
code path the API and CLI use::

    from usde import DiscoveryEngine

    engine = DiscoveryEngine()
    ds = engine.datasets.demo("pendulum_periods")
    result = engine.discover(ds, "symbolic_regression", target="period", features=["length"])
    print(result.summary)
    for claim in result.claims:
        print(claim.epistemic_status, claim.statement)

    run = (engine.workflow("pendulum law")
           .on(ds)
           .add("symbolic_regression", target="period", features=["length"])
           .then("scientific_validation", algorithm="claim_audit", uses=["symbolic_regression"])
           .run())

Remote mode talks to a running API: ``DiscoveryEngine(url="http://host:8000", token="...")``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from usde.core.contracts import DiscoveryRequest, DiscoveryResult, ScientificClaim, USDEError


# ---------------------------------------------------------------------- result helpers
@dataclass
class Result:
    raw: DiscoveryResult

    @property
    def run_id(self) -> str:
        return self.raw.run_id

    @property
    def status(self) -> str:
        return self.raw.status.value

    @property
    def summary(self) -> str:
        return self.raw.summary

    @property
    def claims(self) -> list[ScientificClaim]:
        return self.raw.claims

    @property
    def metrics(self) -> dict[str, Any]:
        return self.raw.metrics

    @property
    def error(self) -> str | None:
        return self.raw.error

    def ok(self) -> bool:
        return self.status in ("succeeded", "inconclusive")

    def raise_for_status(self) -> Result:
        if self.status == "failed":
            raise USDEError(self.raw.error or "run failed")
        return self

    def equations(self) -> list[ScientificClaim]:
        return [c for c in self.claims if c.expression]

    def best_equation(self) -> ScientificClaim | None:
        eqs = self.equations()
        sel = [c for c in eqs if (c.data or {}).get("selected")]
        return (sel or eqs or [None])[0]

    def claims_by_status(self, *statuses: str) -> list[ScientificClaim]:
        return [c for c in self.claims if c.epistemic_status.value in statuses]

    def explain(self) -> str:
        lines = [f"Run {self.run_id} — {self.raw.module_id}:{self.raw.algorithm} — {self.status}", self.summary or ""]
        for c in self.claims:
            lines.append(f"- [{c.epistemic_status.value}] {c.statement}")
            for a in c.assumptions[:3]:
                lines.append(f"    assumes: {a}")
            for lim in c.limitations[:2]:
                lines.append(f"    limitation: {lim}")
        for w in self.raw.warnings:
            lines.append(f"! {w}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return self.raw.model_dump(mode="json")

    def __repr__(self) -> str:
        return f"<Result {self.run_id} {self.raw.module_id} {self.status}: {self.summary[:80]!r}>"


@dataclass
class Dataset:
    id: str
    name: str
    engine: DiscoveryEngine

    def profile(self, target: str | None = None) -> dict[str, Any]:
        return self.engine._backend.profile(self.id, target)

    def frame(self) -> pd.DataFrame:
        return self.engine._backend.load(self.id)

    def __repr__(self) -> str:
        return f"<Dataset {self.id} {self.name!r}>"


def _ds_id(ds: Dataset | str) -> str:
    return ds.id if isinstance(ds, Dataset) else ds


# ---------------------------------------------------------------------- backends
class _LocalBackend:
    def __init__(self, platform=None) -> None:
        from usde.platform import Platform, get_platform

        self.p: Platform = platform or get_platform()

    def add_file(self, path, **kw):
        return self.p.datasets.add_file(path, **kw)

    def add_frame(self, df, **kw):
        return self.p.datasets.add_frame(df, **kw)

    def demo(self, name, project_id):
        from usde.data.demos import make_demo

        return make_demo(self.p.datasets, name, project_id=project_id)

    def profile(self, ds, target):
        return self.p.datasets.profile(ds, target)

    def load(self, ds):
        return self.p.datasets.load(ds)

    def run(self, module_id, req: DiscoveryRequest) -> DiscoveryResult:
        return self.p.run_module(module_id, req)

    def modules(self):
        return self.p.registry.list()

    def describe(self, module_id):
        return self.p.registry.describe(module_id)

    def workflow(self, spec, dataset_id, seed):
        from usde.workflows.engine import WorkflowRunner

        runner = WorkflowRunner(self.p)
        runner.save(spec)
        return runner.execute(spec, dataset_id, seed=seed)

    def approve(self, wf_run_id, node_id, who):
        from usde.workflows.engine import WorkflowRunner

        return WorkflowRunner(self.p).approve(wf_run_id, node_id, who)

    def resume(self, wf_id, dataset_id, wf_run_id, seed):
        from usde.workflows.engine import WorkflowRunner

        runner = WorkflowRunner(self.p)
        return runner.execute(runner.get(wf_id), dataset_id, seed=seed, resume_run_id=wf_run_id)

    def hypotheses(self, project_id):
        from usde.knowledge.hypotheses import HypothesisStore

        return HypothesisStore(self.p.db).list(project_id)

    def report(self, run_ids, title):
        from usde.reports.report import build_report

        return build_report(self.p, run_ids, title=title)

    def export(self, run_ids, out_dir, title, include_raw_data, authorised_by):
        from usde.reports.report import export_package

        return str(export_package(self.p, run_ids, out_dir, title=title, include_raw_data=include_raw_data,
                                  authorised_by=authorised_by))

    def kg(self, project_id):
        return self.p.kg.subgraph(project_id)


class _RemoteBackend:
    def __init__(self, url: str, token: str | None, timeout: float = 600.0) -> None:
        import httpx

        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.c = httpx.Client(base_url=url.rstrip("/") + "/api/v1", headers=headers, timeout=timeout)

    def _j(self, resp):
        if resp.status_code >= 400:
            try:
                err = resp.json()["error"]
                raise USDEError(f"{err['code']}: {err['message']}")
            except (ValueError, KeyError):
                resp.raise_for_status()
        return resp.json()

    def _desc(self, d):
        from usde.data.descriptors import DatasetDescriptor

        return DatasetDescriptor.model_validate(d)

    def add_file(self, path, **kw):
        import json

        data = {k: (json.dumps(v) if isinstance(v, dict) else str(v)) for k, v in kw.items() if v is not None}
        with open(path, "rb") as fh:
            return self._desc(self._j(self.c.post("/datasets", files={"file": (Path(path).name, fh)}, data=data)))

    def add_frame(self, df, **kw):
        import io
        import json

        buf = io.BytesIO(df.to_csv(index=False).encode())
        data = {k: (json.dumps(v) if isinstance(v, dict) else str(v)) for k, v in kw.items() if v is not None}
        return self._desc(self._j(self.c.post("/datasets", files={"file": (f"{kw.get('name', 'frame')}.csv", buf)}, data=data)))

    def demo(self, name, project_id):
        return self._desc(self._j(self.c.post(f"/datasets/demos/{name}", params={"project_id": project_id})))

    def profile(self, ds, target):
        return self._j(self.c.get(f"/datasets/{ds}/profile", params={"target": target} if target else {}))

    def load(self, ds):
        d = self._j(self.c.get(f"/datasets/{ds}/preview", params={"rows": 1000}))
        return pd.DataFrame(d["rows"], columns=d["columns"])

    def run(self, module_id, req):
        r = self._j(self.c.post(f"/modules/{module_id}/run", json=req.model_dump(mode="json")))
        while r["status"] not in ("succeeded", "failed", "inconclusive", "cancelled"):
            time.sleep(0.5)
            r = self._j(self.c.get(f"/runs/{r['id']}"))
        return DiscoveryResult.model_validate(r["result"])

    def modules(self):
        return self._j(self.c.get("/modules"))["items"]

    def describe(self, module_id):
        return self._j(self.c.get(f"/modules/{module_id}"))

    def workflow(self, spec, dataset_id, seed):
        self._j(self.c.post("/workflows", content=spec.model_dump_json(), headers={"content-type": "application/json"}))
        return self._j(self.c.post(f"/workflows/{spec.id}/execute", json={"dataset_id": dataset_id, "seed": seed, "wait": True}))

    def approve(self, wf_run_id, node_id, who):
        return self._j(self.c.post(f"/workflow-runs/{wf_run_id}/approve", json={"node_id": node_id}))

    def resume(self, wf_id, dataset_id, wf_run_id, seed):
        return self._j(self.c.post(f"/workflows/{wf_id}/execute",
                                   json={"dataset_id": dataset_id, "seed": seed, "wait": True, "resume_run_id": wf_run_id}))

    def hypotheses(self, project_id):
        return self._j(self.c.get("/hypotheses", params={"project_id": project_id} if project_id else {}))["items"]

    def report(self, run_ids, title):
        return self._j(self.c.post("/reports", json={"run_ids": run_ids, "title": title}))

    def export(self, run_ids, out_dir, title, include_raw_data, authorised_by):
        r = self._j(self.c.post("/exports", json={"run_ids": run_ids, "title": title, "include_raw_data": include_raw_data,
                                                  "authorised_by": authorised_by}))
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        z = out / f"{r['id']}.zip"
        z.write_bytes(self.c.get(f"/exports/{r['id']}/download").content)
        return str(z)

    def kg(self, project_id):
        return self._j(self.c.get("/knowledge-graph", params={"project_id": project_id} if project_id else {}))


# ---------------------------------------------------------------------- facades
class _Datasets:
    def __init__(self, engine: DiscoveryEngine) -> None:
        self.e = engine

    def load(self, source: str | Path | pd.DataFrame | Any, *, name: str | None = None, time_column: str | None = None,
             units: dict[str, str] | None = None, domain: str = "general", **kw: Any) -> Dataset:
        """Load a file path, a DataFrame or a Python object (dict of lists, list of dicts, ndarray)."""
        b = self.e._backend
        common = {"project_id": self.e.project_id, "time_column": time_column, "units": units, "domain": domain, **kw}
        if isinstance(source, (str, Path)):
            d = b.add_file(source, name=name or Path(source).name, **common)
        else:
            from usde.data.ingestion import from_python

            df = source if isinstance(source, pd.DataFrame) else from_python(source)
            d = b.add_frame(df, name=name or "dataframe", **common)
        return Dataset(d.id, d.name, self.e)

    def demo(self, name: str) -> Dataset:
        d = self.e._backend.demo(name, self.e.project_id)
        return Dataset(d.id, d.name, self.e)

    def get(self, dataset_id: str) -> Dataset:
        return Dataset(dataset_id, dataset_id, self.e)


class _Modules:
    def __init__(self, engine: DiscoveryEngine) -> None:
        self.e = engine

    def list(self, status: str | None = None) -> list[dict[str, Any]]:
        return [m for m in self.e._backend.modules() if status is None or m["status"] == status]

    def describe(self, module_id: str) -> dict[str, Any]:
        return self.e._backend.describe(module_id)


@dataclass
class WorkflowBuilder:
    engine: DiscoveryEngine
    name: str
    dataset_id: str | None = None
    nodes: list[dict[str, Any]] = field(default_factory=list)
    seed: int = 42

    def on(self, ds: Dataset | str) -> WorkflowBuilder:
        self.dataset_id = _ds_id(ds)
        return self

    def add(self, module: str, *, id: str | None = None, algorithm: str | None = None, target: str | list[str] | None = None,
            features: list[str] | None = None, time: str | None = None, depends_on: list[str] | None = None,
            uses: list[str] | None = None, optional: bool = False, **configuration: Any) -> WorkflowBuilder:
        """Add a discovery node. ``uses`` passes the named nodes' run ids as ``source_run_ids`` (and implies depends_on)."""
        nid = id or module if not any(n["id"] == (id or module) for n in self.nodes) else f"{module}_{len(self.nodes)}"
        targets = [target] if isinstance(target, str) else (target or [])
        deps = list(dict.fromkeys([*(depends_on or []), *(uses or [])]))
        cfg = dict(configuration)
        if uses:
            cfg["source_nodes"] = list(uses)
        self.nodes.append({"id": nid, "type": "discovery", "module": module, "algorithm": algorithm, "target_variables": targets,
                           "feature_variables": features or [], "time_variable": time, "depends_on": deps,
                           "configuration": cfg, "optional": optional})
        return self

    def then(self, module: str, **kw: Any) -> WorkflowBuilder:
        if self.nodes and "depends_on" not in kw and "uses" not in kw:
            kw["depends_on"] = [self.nodes[-1]["id"]]
        return self.add(module, **kw)

    def approval(self, id: str = "approval", depends_on: list[str] | None = None) -> WorkflowBuilder:
        self.nodes.append({"id": id, "type": "human_approval", "depends_on": depends_on or ([self.nodes[-1]["id"]] if self.nodes else [])})
        return self

    def report(self, id: str = "report") -> WorkflowBuilder:
        self.nodes.append({"id": id, "type": "report_generation", "depends_on": [n["id"] for n in self.nodes]})
        return self

    def spec(self):
        from usde.workflows.engine import WorkflowSpec

        return WorkflowSpec.model_validate({"name": self.name, "project_id": self.engine.project_id, "nodes": self.nodes})

    def to_yaml(self) -> str:
        return self.spec().to_yaml()

    def run(self, seed: int | None = None) -> dict[str, Any]:
        if not self.dataset_id:
            raise USDEError("call .on(dataset) before .run()")
        return self.engine._backend.workflow(self.spec(), self.dataset_id, seed if seed is not None else self.seed)


class DiscoveryEngine:
    """Entry point of the SDK. ``DiscoveryEngine()`` for local use; ``DiscoveryEngine(url=..., token=...)`` for a server."""

    def __init__(self, *, url: str | None = None, token: str | None = None, project_id: str = "default", platform=None) -> None:
        self._backend = _RemoteBackend(url, token) if url else _LocalBackend(platform)
        self.project_id = project_id
        self.datasets = _Datasets(self)
        self.modules = _Modules(self)

    def discover(self, dataset: Dataset | str, module: str, *, algorithm: str | None = None, target: str | list[str] | None = None,
                 features: list[str] | None = None, time: str | None = None, seed: int = 42,
                 constraints: dict[str, Any] | None = None, **configuration: Any) -> Result:
        targets = [target] if isinstance(target, str) else (target or [])
        req = DiscoveryRequest(dataset_id=_ds_id(dataset), research_project_id=self.project_id, algorithm=algorithm,
                               target_variables=targets, feature_variables=features or [], time_variable=time,
                               configuration=configuration, constraints=constraints or {}, random_seed=seed)
        return Result(self._backend.run(module, req))

    def investigate(self, dataset: Dataset | str, *, target: str | list[str] | None = None, max_runs: int = 8) -> Result:
        """Run the deterministic research director (module 40) over a dataset."""
        return self.discover(dataset, "autonomous_reasoning", target=target, max_runs=max_runs)

    def workflow(self, name: str) -> WorkflowBuilder:
        return WorkflowBuilder(self, name)

    def approve(self, workflow_run_id: str, node_id: str, approver: str = "sdk-user") -> dict[str, Any]:
        return self._backend.approve(workflow_run_id, node_id, approver)

    def resume(self, workflow_id: str, dataset: Dataset | str, workflow_run_id: str, seed: int = 42) -> dict[str, Any]:
        return self._backend.resume(workflow_id, _ds_id(dataset), workflow_run_id, seed)

    def hypotheses(self) -> list[dict[str, Any]]:
        return self._backend.hypotheses(self.project_id)

    def knowledge_graph(self) -> dict[str, Any]:
        return self._backend.kg(self.project_id)

    def report(self, results: list[Result | str], title: str = "USDE research report") -> dict[str, Any]:
        return self._backend.report([r.run_id if isinstance(r, Result) else r for r in results], title)

    def export(self, results: list[Result | str], out_dir: str | Path, *, title: str = "USDE research package",
               include_raw_data: bool = False, authorised_by: str | None = None) -> str:
        return self._backend.export([r.run_id if isinstance(r, Result) else r for r in results], str(out_dir), title,
                                    include_raw_data, authorised_by)

    @staticmethod
    def simulate(model: str, params: dict[str, Any] | None = None, initial: dict[str, Any] | None = None, **kw: Any) -> pd.DataFrame:
        from usde.simulation.registry import get_model

        return get_model(model).simulate(params or {}, initial or {}, **kw)

    @staticmethod
    def simulation_models(family: str | None = None) -> list[dict[str, Any]]:
        from usde.simulation.registry import list_models

        return list_models(family)
