"""Safe ingestion of scientific datasets.

Uploaded files are untrusted. Rules enforced here:

* file size limit before parsing; row and column limits after parsing;
* format is decided from the extension AND sniffed content (magic bytes), mismatches are refused;
* pickle / joblib / npy-object / arbitrary Python are never loaded;
* compressed archives are refused (decompression-bomb protection) except gzip CSV with a ratio cap;
* GraphML/GEXF are parsed with XML entity expansion disabled (defusedxml if available, else a DTD refusal);
* file names are sanitised, paths never come from the user.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from usde.core.contracts import InputValidationError
from usde.core.settings import get_settings

from .descriptors import Modality

SUPPORTED = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".txt": "csv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".parquet": "parquet",
    ".xlsx": "excel",
    ".graphml": "graphml",
    ".gexf": "gexf",
    ".edgelist": "edgelist",
    ".edges": "edgelist",
    ".h5": "hdf5",
    ".hdf5": "hdf5",
    ".nc": "netcdf",
    ".zarr": "zarr",
    ".gz": "gzip",
}
REFUSED_EXT = {".pkl", ".pickle", ".joblib", ".npy", ".npz", ".py", ".ipynb", ".zip", ".tar", ".7z", ".rar", ".bz2", ".xz", ".exe", ".sh"}

MAGIC = {
    b"PAR1": "parquet",
    b"PK\x03\x04": "zip",  # xlsx is a zip container
    b"\x89HDF": "hdf5",
    b"CDF\x01": "netcdf",
    b"\x1f\x8b": "gzip",
    b"\x80\x04": "pickle",
    b"\x80\x05": "pickle",
}

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    base = _SAFE_NAME.sub("_", base).strip("._") or "upload"
    return base[:128]


def sniff(raw: bytes) -> str | None:
    for magic, kind in MAGIC.items():
        if raw.startswith(magic):
            return kind
    return None


def detect_format(filename: str, raw: bytes) -> str:
    ext = Path(filename.lower()).suffix
    if ext in REFUSED_EXT:
        raise InputValidationError(f"file type {ext!r} is refused: executable, serialized-object or archive formats are not loaded")
    if ext not in SUPPORTED:
        raise InputValidationError(f"unsupported file type {ext!r}; supported: {sorted(SUPPORTED)}")
    fmt = SUPPORTED[ext]
    magic = sniff(raw[:8])
    if magic == "pickle":
        raise InputValidationError("content looks like a Python pickle; refused")
    expected_binary = {"parquet": "parquet", "excel": "zip", "hdf5": "hdf5", "gzip": "gzip"}
    if fmt in expected_binary and magic != expected_binary[fmt]:
        if not (fmt == "hdf5" and magic is None and raw[:4] == b"CDF\x02"):
            raise InputValidationError(f"file extension says {fmt} but content does not match")
    if fmt in ("csv", "tsv", "json", "jsonl", "graphml", "gexf", "edgelist") and magic is not None:
        raise InputValidationError(f"file extension says {fmt} (text) but content is binary ({magic})")
    return fmt


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _gunzip_limited(raw: bytes, limit: int) -> bytes:
    out = bytearray()
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        while True:
            chunk = gz.read(1 << 20)
            if not chunk:
                break
            out.extend(chunk)
            if len(out) > limit or len(out) > 100 * max(len(raw), 1):
                raise InputValidationError("decompressed size exceeds limit (possible decompression bomb)")
    return bytes(out)


def _parse_xml_graph(text: str, fmt: str) -> pd.DataFrame:
    if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
        raise InputValidationError("XML with DTD/ENTITY declarations is refused (entity expansion protection)")
    import networkx as nx

    buf = io.BytesIO(text.encode())
    g = nx.read_graphml(buf) if fmt == "graphml" else nx.read_gexf(buf)
    rows = []
    for u, v, d in g.edges(data=True):
        rows.append({"source": str(u), "target": str(v), "weight": float(d.get("weight", 1.0))})
    df = pd.DataFrame(rows, columns=["source", "target", "weight"])
    df.attrs["directed"] = g.is_directed()
    return df


def parse_bytes(raw: bytes, filename: str) -> tuple[pd.DataFrame, str]:
    s = get_settings()
    if len(raw) > s.max_upload_mb * 1024 * 1024:
        raise InputValidationError(f"file larger than {s.max_upload_mb} MB")
    fmt = detect_format(filename, raw)
    if fmt == "gzip":
        inner = Path(filename.lower()).stem
        inner_fmt = SUPPORTED.get(Path(inner).suffix)
        if inner_fmt not in ("csv", "tsv", "jsonl", "json"):
            raise InputValidationError("only .csv.gz, .tsv.gz, .json.gz and .jsonl.gz are accepted")
        raw = _gunzip_limited(raw, s.max_upload_mb * 1024 * 1024 * 4)
        fmt = inner_fmt
    if fmt in ("csv", "tsv"):
        text = _decode(raw)
        sep = "\t" if fmt == "tsv" else None
        df = pd.read_csv(io.StringIO(text), sep=sep, engine="python")
    elif fmt == "json":
        obj = json.loads(_decode(raw))
        if isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], list):
            obj = obj["data"]
        df = pd.DataFrame(obj)
    elif fmt == "jsonl":
        df = pd.read_json(io.StringIO(_decode(raw)), lines=True)
    elif fmt == "parquet":
        try:
            df = pd.read_parquet(io.BytesIO(raw))
        except ImportError as exc:
            raise InputValidationError("parquet support needs pyarrow (pip install usde[io])") from exc
    elif fmt == "excel":
        try:
            df = pd.read_excel(io.BytesIO(raw))
        except ImportError as exc:
            raise InputValidationError("Excel support needs openpyxl (pip install usde[io])") from exc
    elif fmt in ("graphml", "gexf"):
        df = _parse_xml_graph(_decode(raw), fmt)
    elif fmt == "edgelist":
        rows = []
        for line in _decode(raw).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = re.split(r"[\s,]+", line)
            if len(parts) < 2:
                raise InputValidationError(f"edge list line has fewer than two fields: {line[:80]!r}")
            rows.append({"source": parts[0], "target": parts[1], "weight": float(parts[2]) if len(parts) > 2 else 1.0})
        df = pd.DataFrame(rows, columns=["source", "target", "weight"])
    else:
        raise InputValidationError(
            f"{fmt} ingestion needs an optional backend (h5py/netCDF4/zarr) and is not enabled in this installation"
        )
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise InputValidationError("duplicate column names")
    if len(df) > s.max_rows:
        raise InputValidationError(f"dataset has {len(df)} rows; limit is {s.max_rows}")
    if df.shape[1] > s.max_columns:
        raise InputValidationError(f"dataset has {df.shape[1]} columns; limit is {s.max_columns}")
    return df, fmt


def from_python(obj: Any) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj.copy()
    if isinstance(obj, dict):
        return pd.DataFrame({k: np.asarray(v) for k, v in obj.items()})
    if isinstance(obj, np.ndarray):
        if obj.ndim == 1:
            return pd.DataFrame({"x": obj})
        return pd.DataFrame(obj, columns=[f"x{i}" for i in range(obj.shape[1])])
    if isinstance(obj, list):
        return pd.DataFrame(obj)
    raise InputValidationError(f"cannot build a dataset from {type(obj).__name__}")


def guess_modality(df: pd.DataFrame, fmt: str, time_column: str | None = None) -> Modality:
    cols = {c.lower() for c in df.columns}
    if fmt in ("graphml", "gexf", "edgelist") or {"source", "target"} <= cols:
        return Modality.TEMPORAL_GRAPH if ({"time", "t", "timestamp"} & cols) else Modality.GRAPH
    has_time = time_column is not None or bool({"t", "time", "timestamp", "date"} & cols)
    has_space = bool({"x", "y", "lat", "lon", "latitude", "longitude"} & cols) and not {"x", "y"} == cols
    if has_time and has_space and ({"lat", "lon", "latitude", "longitude"} & cols):
        return Modality.SPATIOTEMPORAL
    if {"lat", "lon"} <= cols or {"latitude", "longitude"} <= cols:
        return Modality.SPATIAL
    if has_time:
        return Modality.TIME_SERIES
    return Modality.TABULAR


def guess_time_column(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if c.lower() in ("t", "time", "timestamp", "date"):
            return c
    return None
