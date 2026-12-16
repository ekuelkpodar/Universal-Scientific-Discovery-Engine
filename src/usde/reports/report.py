"""Research reports and reproducible research packages (RO-Crate-compatible layout)."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from usde.core.contracts import InputValidationError, NotFoundError, new_id, utcnow
from usde.core.provenance import environment, source_version

if TYPE_CHECKING:
    from usde.platform import Platform


def _runs(platform: Platform, run_ids: list[str]) -> list[dict[str, Any]]:
    out = []
    for rid in run_ids:
        r = platform.jobs.get(rid)
        if r is None:
            raise NotFoundError(f"unknown run {rid!r}")
        out.append(r)
    return out


def render_markdown(title: str, runs: list[dict[str, Any]], hypotheses: list[dict[str, Any]] | None = None) -> str:
    lines = [f"# {title}", "", f"Generated {utcnow().isoformat()} by USDE (source {source_version()}).", "",
             "> Every statement below is a computational result with its stated assumptions. Equations and models are "
             "candidates, not established laws. Epistemic status is given per claim.", ""]
    for r in runs:
        res = r.get("result") or {}
        lines += [f"## {r['module_id']} / {res.get('algorithm', r['algorithm'])} — {r['status']}", "",
                  f"Run `{r['id']}` on dataset `{r['dataset_id']}`.", "", res.get("summary", ""), ""]
        if res.get("error"):
            lines += [f"**Error:** {res['error']}", ""]
        for c in res.get("claims", [])[:20]:
            lines += [f"### Claim ({c['claim_type']}, status: {c['epistemic_status']})", "", c["statement"], ""]
            if c.get("latex"):
                lines += ["$$", c["latex"], "$$", ""]
            if c.get("assumptions"):
                lines += ["*Assumptions:* " + "; ".join(c["assumptions"]), ""]
            if c.get("supporting_evidence"):
                lines += ["*Supporting evidence:*"] + [f"- {e['kind']}: {e['description']}" for e in c["supporting_evidence"]] + [""]
            if c.get("contradictory_evidence"):
                lines += ["*Contradictory evidence:*"] + [f"- {e['kind']}: {e['description']}" for e in c["contradictory_evidence"]] + [""]
            if c.get("limitations"):
                lines += ["*Limitations:* " + "; ".join(c["limitations"]), ""]
            if c.get("falsification_criteria"):
                lines += ["*Would be falsified by:* " + "; ".join(c["falsification_criteria"]), ""]
            for u in c.get("uncertainty", [])[:6]:
                rng = f"[{u.get('lower'):.4g}, {u.get('upper'):.4g}]" if u.get("lower") is not None and u.get("upper") is not None else ""
                lines += [f"- uncertainty of {u['quantity']}: {u.get('value')} {rng} ({u['method']}; {u['interpretation']})"]
        if res.get("warnings"):
            lines += ["", "**Warnings / safeguards:**"] + [f"- {w}" for w in res["warnings"]]
        lines.append("")
    if hypotheses:
        lines += ["## Hypotheses", ""]
        for h in hypotheses:
            lines += [f"- **{h['statement']}** (status {h['status']}); falsified if: {'; '.join(h.get('falsification_criteria', []))}"]
    lines += ["", "## Limitations of this report", "",
              "- Results depend on the datasets, assumptions and algorithms listed; nothing here was experimentally verified by USDE.",
              "- Statistical support is not causal support; model support is not mechanistic proof."]
    return "\n".join(lines)


def build_report(platform: Platform, run_ids: list[str], *, title: str = "USDE research report", project_id: str = "default",
                 hypothesis_ids: list[str] | None = None) -> dict[str, Any]:
    runs = _runs(platform, run_ids)
    from usde.knowledge.hypotheses import HypothesisStore

    hyps = [HypothesisStore(platform.db).get(h).model_dump(mode="json") for h in (hypothesis_ids or [])]
    md = render_markdown(title, runs, hyps)
    rid = new_id("rep")
    path = platform.settings.data_dir / "reports" / f"{rid}.md"
    path.write_text(md)
    doc = {"id": rid, "title": title, "run_ids": run_ids, "hypothesis_ids": hypothesis_ids or [], "path": f"reports/{rid}.md",  # relative to the data directory; never expose server paths
           "created_at": utcnow().isoformat(), "markdown": md}
    platform.db.put_document(rid, "report", doc, project_id=project_id, title=title)
    return doc


def _notebook(runs: list[dict[str, Any]]) -> dict[str, Any]:
    cells = [{"cell_type": "markdown", "metadata": {}, "source": ["# Reproduce this USDE investigation\n",
                                                                   "Re-executes every run with the recorded configuration and seed.\n"]},
             {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": ["from usde import DiscoveryEngine\n", "from usde.core.contracts import DiscoveryRequest\n",
                         "engine = DiscoveryEngine()\n", "# load the dataset(s) you are authorised to use, e.g.\n",
                         "# ds = engine.datasets.load('observations.csv')\n"]}]
    for r in runs:
        req = dict(r["request"])
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [
            f"# {r['module_id']} (original run {r['id']}, dataset sha256 {((r.get('result') or {}).get('provenance') or {}).get('dataset_content_sha256')})\n",
            f"req = DiscoveryRequest(**{json.dumps({**req, 'dataset_id': 'REPLACE_WITH_DATASET_ID'})})\n",
            f"res = engine.platform.run_module({r['module_id']!r}, req)\n", "print(res.status, res.summary)\n"]})
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}


def export_package(platform: Platform, run_ids: list[str], out_dir: str | Path, *, title: str = "USDE research package",
                   include_raw_data: bool = False, authorised_by: str | None = None) -> Path:
    """Write a research package directory and a .zip next to it. Raw data only with explicit authorisation."""
    runs = _runs(platform, run_ids)
    out = Path(out_dir)
    dsets = {r["dataset_id"] for r in runs}
    meta = {d: json.loads(platform.datasets.descriptor(d).model_dump_json()) for d in dsets}
    restricted = [d for d, m in meta.items() if m.get("access") == "restricted"]
    if include_raw_data:  # check before anything is written
        if restricted:
            raise InputValidationError(f"datasets {restricted} are restricted; raw data cannot be exported")
        if not authorised_by:
            raise InputValidationError("exporting raw data requires authorised_by")
    claims = [c for r in runs for c in (r.get("result") or {}).get("claims", [])]
    eqs = [c for c in claims if c["claim_type"] in ("equation", "differential_equation", "invariant", "conservation")]
    hyps = [c for c in claims if c["claim_type"] == "hypothesis"]
    manifest = {"title": title, "created_at": utcnow().isoformat(), "source_version": source_version(), "environment": environment(),
                "runs": [{"run_id": r["id"], "module_id": r["module_id"], "algorithm": r["algorithm"], "status": r["status"],
                          "request": r["request"], "provenance": (r.get("result") or {}).get("provenance")} for r in runs],
                "datasets": {d: {"sha256": m.get("content_sha256"), "version": m.get("version"), "rows": m.get("n_rows")} for d, m in meta.items()}}
    (out / "figures").mkdir(parents=True, exist_ok=True)
    files = {
        "experiment_manifest.json": json.dumps(manifest, indent=2, default=str),
        "dataset_metadata.json": json.dumps(meta, indent=2, default=str),
        "configuration.yaml": yaml.safe_dump({r["id"]: r["request"] for r in runs}, sort_keys=False),
        "discovered_equations.json": json.dumps(eqs, indent=2, default=str),
        "hypotheses.json": json.dumps(hyps, indent=2, default=str),
        "validation_results.json": json.dumps([c for c in claims if c["claim_type"] == "validation"], indent=2, default=str),
        "evidence.json": json.dumps([{"claim": c["id"], "supporting": c.get("supporting_evidence"), "contradicting": c.get("contradictory_evidence")}
                                     for c in claims], indent=2, default=str),
        "scientific_report.md": render_markdown(title, runs),
        "reproducible_notebook.ipynb": json.dumps(_notebook(runs), indent=1),
        "README.md": f"# {title}\n\nResearch package exported by USDE. See experiment_manifest.json for provenance. "
                     f"Raw data included: {bool(include_raw_data and not restricted)}.\n",
    }
    try:
        files["environment.lock"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                                                   timeout=60, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        files["environment.lock"] = "# pip freeze unavailable\n"
    files["ro-crate-metadata.json"] = json.dumps({
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": [{"@id": "ro-crate-metadata.json", "@type": "CreativeWork", "about": {"@id": "./"},
                    "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"}},
                   {"@id": "./", "@type": "Dataset", "name": title, "datePublished": utcnow().date().isoformat(),
                    "hasPart": [{"@id": f} for f in files if f != "ro-crate-metadata.json"]}]}, indent=2)
    for name, text in files.items():
        (out / name).write_text(text)
    for r in runs:
        for v_i, v in enumerate((r.get("result") or {}).get("visualizations", [])[:10]):
            (out / "figures" / f"{r['id']}_{v_i}.json").write_text(json.dumps(v))
    if include_raw_data:
        (out / "data").mkdir(exist_ok=True)
        for d in dsets:
            platform.datasets.load(d).to_csv(out / "data" / f"{d}.csv", index=False)
        platform.db.audit("export.raw_data", ",".join(dsets), actor=authorised_by)
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(out))
    return zpath
