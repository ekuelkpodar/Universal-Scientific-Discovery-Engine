"""Relational persistence (SQLite by default, PostgreSQL via USDE_DATABASE_URL).

Scientific payloads (results, descriptors, hypotheses) are stored as JSON documents
next to indexed metadata columns. Rows are append-only where the specification
requires immutable history (runs, claim status history, audit log).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, Text, TypeDecorator, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from usde.core.contracts import InputValidationError, utcnow

EDGE_ENDPOINT_MAX = 255


class UTCDateTime(TypeDecorator):
    """Timezone-aware UTC timestamps on every backend (SQLite drops the offset when reading back)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):  # noqa: ANN001
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value

    def process_result_value(self, value, dialect):  # noqa: ANN001
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value

class Base(DeclarativeBase):
    pass


class ProjectRow(Base):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    description: Mapped[str] = mapped_column(Text, default="")
    domain: Mapped[str] = mapped_column(String(64), default="general")
    research_question: Mapped[str] = mapped_column(Text, default="")
    owner: Mapped[str] = mapped_column(String(128), default="local")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class DatasetRow(Base):
    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    name: Mapped[str] = mapped_column(String(256))
    version: Mapped[int] = mapped_column(Integer, default=1)
    content_sha256: Mapped[str] = mapped_column(String(64), index=True)
    storage_path: Mapped[str] = mapped_column(Text)
    descriptor: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class RunRow(Base):
    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True)
    dataset_id: Mapped[str] = mapped_column(String(64), index=True)
    module_id: Mapped[str] = mapped_column(String(64), index=True)
    algorithm: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), index=True)
    progress: Mapped[float] = mapped_column(default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    request: Mapped[dict[str, Any]] = mapped_column(JSON)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class DocumentRow(Base):
    """Generic versioned JSON documents: hypotheses, models, workflows, theories, reports, kg nodes."""

    __tablename__ = "documents"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True, default="default")
    title: Mapped[str] = mapped_column(Text, default="")
    body: Mapped[dict[str, Any]] = mapped_column(JSON)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class DocumentHistoryRow(Base):
    __tablename__ = "document_history"
    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int] = mapped_column(Integer)
    body: Mapped[dict[str, Any]] = mapped_column(JSON)
    changed_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    note: Mapped[str] = mapped_column(Text, default="")


class EdgeRow(Base):
    """Knowledge-graph relationships between documents/runs/datasets/claims."""

    __tablename__ = "kg_edges"
    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # Endpoints can be variable (column) names, not only generated ids, so they get room. SQLite ignores declared
    # lengths; PostgreSQL enforces them, so add_edge validates against these before inserting.
    source: Mapped[str] = mapped_column(String(EDGE_ENDPOINT_MAX), index=True)
    target: Mapped[str] = mapped_column(String(EDGE_ENDPOINT_MAX), index=True)
    relation: Mapped[str] = mapped_column(String(48), index=True)
    project_id: Mapped[str] = mapped_column(String(64), index=True, default="default")
    properties: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class AuditRow(Base):
    __tablename__ = "audit_log"
    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    actor: Mapped[str] = mapped_column(String(128), default="local")
    action: Mapped[str] = mapped_column(String(64), index=True)
    target: Mapped[str] = mapped_column(String(128), default="")
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


def make_engine(url: str) -> Engine:
    kwargs: dict[str, Any] = {"future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, json_serializer=lambda o: json.dumps(o, default=str), **kwargs)


class Database:
    def __init__(self, url: str) -> None:
        self.engine = make_engine(url)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self.Session()

    # small generic helpers ------------------------------------------------
    def put_document(self, doc_id: str, kind: str, body: dict[str, Any], *, project_id: str = "default", title: str = "", note: str = "") -> int:
        body = json.loads(json.dumps(body, default=str))
        with self.session() as s, s.begin():
            row = s.get(DocumentRow, doc_id)
            if row is None:
                row = DocumentRow(id=doc_id, kind=kind, project_id=project_id, title=title, body=body, version=1)
                s.add(row)
            else:
                row.version += 1
                row.body = body
                row.title = title or row.title
                row.updated_at = utcnow()
            s.add(DocumentHistoryRow(document_id=doc_id, version=row.version, body=body, note=note))
            return row.version

    def get_document(self, doc_id: str, kind: str | None = None) -> dict[str, Any] | None:
        with self.session() as s:
            row = s.get(DocumentRow, doc_id)
            if row is None or (kind and row.kind != kind):
                return None
            return {**row.body, "_version": row.version, "_kind": row.kind, "_project_id": row.project_id}

    def list_documents(self, kind: str | list[str], project_id: str | None = None, limit: int = 100,
                       offset: int = 0) -> list[dict[str, Any]]:
        with self.session() as s:
            q = select(DocumentRow).where(DocumentRow.kind.in_(kind) if isinstance(kind, list) else DocumentRow.kind == kind)
            if project_id:
                q = q.where(DocumentRow.project_id == project_id)
            q = q.order_by(DocumentRow.created_at.desc()).limit(limit).offset(offset)
            return [{**r.body, "_version": r.version} for r in s.scalars(q)]

    def document_history(self, doc_id: str) -> list[dict[str, Any]]:
        with self.session() as s:
            q = select(DocumentHistoryRow).where(DocumentHistoryRow.document_id == doc_id).order_by(DocumentHistoryRow.version)
            return [{"version": r.version, "changed_at": r.changed_at.isoformat(), "note": r.note, "body": r.body} for r in s.scalars(q)]

    def add_edge(self, source: str, target: str, relation: str, *, project_id: str = "default", properties: dict[str, Any] | None = None) -> None:
        for label, value in (("source", source), ("target", target)):
            if not value or len(value) > EDGE_ENDPOINT_MAX:
                raise InputValidationError(f"knowledge-graph edge {label} must be 1-{EDGE_ENDPOINT_MAX} characters "
                                           f"(got {len(value or '')})")
        with self.session() as s, s.begin():
            s.add(EdgeRow(source=source, target=target, relation=relation, project_id=project_id,
                          properties=json.loads(json.dumps(properties or {}, default=str))))

    def edges(self, project_id: str | None = None, node: str | None = None, limit: int = 5000) -> list[dict[str, Any]]:
        with self.session() as s:
            q = select(EdgeRow)
            if project_id:
                q = q.where(EdgeRow.project_id == project_id)
            if node:
                q = q.where((EdgeRow.source == node) | (EdgeRow.target == node))
            q = q.limit(limit)
            return [{"source": r.source, "target": r.target, "relation": r.relation, "properties": r.properties} for r in s.scalars(q)]

    def audit(self, action: str, target: str = "", actor: str = "local", **details: Any) -> None:
        with self.session() as s, s.begin():
            s.add(AuditRow(action=action, target=target, actor=actor, details=json.loads(json.dumps(details, default=str))))

    def audit_log(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.session() as s:
            q = select(AuditRow).order_by(AuditRow.pk.desc()).limit(limit)
            return [{"at": r.at.isoformat(), "actor": r.actor, "action": r.action, "target": r.target, "details": r.details} for r in s.scalars(q)]
