"""Immutable dataset store.

Original observations are written once, content-addressed, and never modified.
A "changed" dataset is a new version with ``parent_id`` lineage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select

from usde.core.contracts import InputValidationError, NotFoundError, new_id
from usde.core.provenance import frame_hash
from usde.persistence.db import Database, DatasetRow

from .descriptors import DatasetDescriptor, FeatureDefinition, Modality
from .ingestion import from_python, guess_modality, guess_time_column, parse_bytes, safe_filename
from .profiling import profile_frame


class DatasetStore:
    def __init__(self, db: Database, root: Path, *, max_rows: int | None = None, max_columns: int | None = None) -> None:
        self.db = db
        self.max_rows = max_rows
        self.max_columns = max_columns
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ write
    def _write_frame(self, df: pd.DataFrame, sha: str) -> Path:
        try:
            import pyarrow  # noqa: F401

            path = self.root / f"{sha}.parquet"
            if not path.exists():
                df.to_parquet(path, index=False)
        except ImportError:
            path = self.root / f"{sha}.csv"
            if not path.exists():
                df.to_csv(path, index=False)
        return path

    def add_frame(
        self,
        df: pd.DataFrame,
        *,
        name: str,
        project_id: str = "default",
        modality: str | Modality | None = None,
        domain: str = "general",
        units: dict[str, str] | None = None,
        time_column: str | None = None,
        source_format: str = "python",
        source_filename: str | None = None,
        description: str = "",
        is_demo: bool = False,
        parent_id: str | None = None,
        license: str | None = None,
        provenance: dict[str, Any] | None = None,
        measurement_uncertainty: dict[str, float] | None = None,
        graph: dict[str, Any] | None = None,
        access: str = "private",
    ) -> DatasetDescriptor:
        if access not in ("private", "project", "public", "restricted"):
            raise InputValidationError("access must be private, project, public or restricted")
        if self.max_rows is not None and len(df) > self.max_rows:
            raise InputValidationError(f"dataset has {len(df)} rows; the limit is {self.max_rows} (USDE_MAX_ROWS)")
        if self.max_columns is not None and df.shape[1] > self.max_columns:
            raise InputValidationError(f"dataset has {df.shape[1]} columns; the limit is {self.max_columns} (USDE_MAX_COLUMNS)")
        df = df.copy()
        df.columns = [str(c) for c in df.columns]
        sha = frame_hash(df) or hashlib.sha256(b"").hexdigest()
        time_column = time_column or guess_time_column(df)
        if time_column and time_column not in df.columns:
            raise InputValidationError(f"time column {time_column!r} not in dataset")
        mod = Modality(modality) if modality else guess_modality(df, source_format, time_column)
        units = units or {}
        mu = measurement_uncertainty or {}
        for col in units:
            if col not in df.columns:
                raise InputValidationError(f"unit given for unknown column {col!r}")
        if units:
            from usde.data.units import validate_unit

            for u in units.values():
                validate_unit(u)
        features = [
            FeatureDefinition(
                name=c,
                dtype=str(df[c].dtype),
                unit=units.get(c),
                role="time" if c == time_column else "observed",
                measurement_uncertainty=mu.get(c),
            )
            for c in df.columns
        ]
        version = 1
        if parent_id:
            parent = self.descriptor(parent_id)
            version = parent.version + 1
        desc = DatasetDescriptor(
            id=new_id("ds"),
            name=name,
            version=version,
            parent_id=parent_id,
            domain=domain,
            modality=mod,
            features=features,
            time_column=time_column,
            source_format=source_format,
            source_filename=source_filename,
            content_sha256=sha,
            n_rows=len(df),
            n_columns=df.shape[1],
            project_id=project_id,
            description=description,
            is_demo=is_demo,
            license=license,
            provenance=provenance or {},
            graph=graph,
            access=access,
        )
        if desc.modality in (Modality.GRAPH, Modality.TEMPORAL_GRAPH) and desc.graph is None and {"source", "target"} <= set(df.columns):
            desc.graph = {"source": "source", "target": "target", "weight": "weight" if "weight" in df.columns else None,
                          "directed": bool(df.attrs.get("directed", False))}
        path = self._write_frame(df, sha)
        with self.db.session() as s, s.begin():
            s.add(DatasetRow(id=desc.id, project_id=project_id, name=name, version=version, content_sha256=sha,
                             storage_path=str(path), descriptor=json.loads(desc.model_dump_json())))
        self._cache[desc.id] = df
        self.db.audit("dataset.create", desc.id, name=name, sha256=sha, rows=len(df))
        return desc

    def add_bytes(self, raw: bytes, filename: str, **kwargs: Any) -> DatasetDescriptor:
        fname = safe_filename(filename)
        df, fmt = parse_bytes(raw, fname)
        kwargs.setdefault("name", fname)
        return self.add_frame(df, source_format=fmt, source_filename=fname,
                              provenance={"uploaded_filename": fname, "upload_sha256": hashlib.sha256(raw).hexdigest(),
                                          **kwargs.pop("provenance", {})}, **kwargs)

    def add_file(self, path: str | Path, **kwargs: Any) -> DatasetDescriptor:
        p = Path(path)
        if not p.is_file():
            raise InputValidationError(f"no such file: {p}")
        return self.add_bytes(p.read_bytes(), p.name, **kwargs)

    def add_python(self, obj: Any, *, name: str = "python-data", **kwargs: Any) -> DatasetDescriptor:
        return self.add_frame(from_python(obj), name=name, **kwargs)

    # ------------------------------------------------------------------ read
    def _row(self, dataset_id: str) -> DatasetRow:
        with self.db.session() as s:
            row = s.get(DatasetRow, dataset_id)
            if row is None:
                raise NotFoundError(f"unknown dataset {dataset_id!r}")
            return row

    def descriptor(self, dataset_id: str) -> DatasetDescriptor:
        return DatasetDescriptor.model_validate(self._row(dataset_id).descriptor)

    def load(self, dataset_id: str) -> pd.DataFrame:
        if dataset_id in self._cache:
            return self._cache[dataset_id].copy()
        row = self._row(dataset_id)
        path = Path(row.storage_path)
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        if frame_hash(df) != row.content_sha256:
            raise InputValidationError(f"dataset {dataset_id} failed its integrity check (content hash mismatch)")
        self._cache[dataset_id] = df
        return df.copy()

    def list(self, project_id: str | None = None, limit: int = 100, offset: int = 0) -> list[DatasetDescriptor]:
        with self.db.session() as s:
            q = select(DatasetRow)
            if project_id:
                q = q.where(DatasetRow.project_id == project_id)
            q = q.order_by(DatasetRow.created_at.desc()).limit(limit).offset(offset)
            return [DatasetDescriptor.model_validate(r.descriptor) for r in s.scalars(q)]

    def profile(self, dataset_id: str, target: str | None = None) -> dict[str, Any]:
        d = self.descriptor(dataset_id)
        prof = profile_frame(self.load(dataset_id), time_column=d.time_column, target=target)
        if d.is_demo:
            prof["warnings"].insert(0, "demonstration dataset (synthetic or curated example)")
        units = {f.name: f.unit for f in d.features if f.unit}
        prof["units"] = units
        prof["descriptor"] = json.loads(d.model_dump_json())
        return prof
