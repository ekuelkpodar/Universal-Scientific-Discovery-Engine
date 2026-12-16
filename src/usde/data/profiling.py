"""Dataset profiling: schema, missingness, duplicates, distributions, leakage and quality warnings.

Profiling reports facts about the data; it never transforms it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _column_profile(s: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": str(s.name),
        "dtype": str(s.dtype),
        "n_missing": int(s.isna().sum()),
        "missing_fraction": float(s.isna().mean()) if len(s) else 0.0,
        "n_unique": int(s.nunique(dropna=True)),
    }
    num = pd.to_numeric(s, errors="coerce") if not pd.api.types.is_numeric_dtype(s) else s
    numeric_share = float(num.notna().sum() / max(s.notna().sum(), 1))
    if pd.api.types.is_numeric_dtype(s) or numeric_share > 0.95:
        x = num.dropna().to_numpy(dtype=float)
        out["kind"] = "numeric"
        if x.size:
            q = np.quantile(x, [0.0, 0.25, 0.5, 0.75, 1.0])
            out.update(
                mean=float(np.mean(x)),
                std=float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
                min=float(q[0]), q25=float(q[1]), median=float(q[2]), q75=float(q[3]), max=float(q[4]),
                skewness=float(stats.skew(x)) if x.size > 2 and np.std(x) > 0 else 0.0,
                n_zero=int(np.sum(x == 0)),
                n_negative=int(np.sum(x < 0)),
                is_constant=bool(np.ptp(x) == 0),
                is_integer=bool(np.all(np.mod(x, 1) == 0)),
            )
            iqr = q[3] - q[1]
            if iqr > 0:
                out["n_iqr_outliers"] = int(np.sum((x < q[1] - 3 * iqr) | (x > q[3] + 3 * iqr)))
            counts, edges = np.histogram(x, bins=min(30, max(5, int(np.sqrt(x.size)))))
            out["histogram"] = {"counts": counts.tolist(), "edges": [float(e) for e in edges]}
    else:
        out["kind"] = "categorical"
        vc = s.astype(str).value_counts().head(10)
        out["top_values"] = {str(k): int(v) for k, v in vc.items()}
    return out


def profile_frame(df: pd.DataFrame, *, time_column: str | None = None, target: str | None = None) -> dict[str, Any]:
    warnings: list[str] = []
    cols = [_column_profile(df[c]) for c in df.columns]
    n_dup = int(df.duplicated().sum())
    if n_dup:
        warnings.append(f"{n_dup} fully duplicated rows (kept; duplicates can inflate apparent evidence)")
    for c in cols:
        if c["missing_fraction"] > 0.2:
            warnings.append(f"column {c['name']!r} is {c['missing_fraction']:.0%} missing; complete-case analysis may be biased")
        if c.get("is_constant"):
            warnings.append(f"column {c['name']!r} is constant")
        if c["kind"] == "categorical" and c["n_unique"] == len(df) and len(df) > 20:
            warnings.append(f"column {c['name']!r} is unique per row (likely an identifier; exclude from analysis)")
    numeric = df.select_dtypes(include=[np.number])
    corr = None
    if 1 < numeric.shape[1] <= 60:
        corr_df = numeric.corr(method="pearson")
        corr = {"columns": [str(c) for c in corr_df.columns], "matrix": np.nan_to_num(corr_df.to_numpy()).round(4).tolist()}
        # perfectly collinear pairs (possible leakage or duplicated measurements)
        a = corr_df.to_numpy()
        for i in range(a.shape[0]):
            for j in range(i + 1, a.shape[1]):
                if np.isfinite(a[i, j]) and abs(a[i, j]) > 0.999:
                    warnings.append(
                        f"columns {corr_df.columns[i]!r} and {corr_df.columns[j]!r} are almost perfectly correlated (|r|>0.999): possible leakage or duplicate measurement"
                    )
    if target and target in numeric.columns:
        for c in numeric.columns:
            if c == target:
                continue
            x, y = numeric[c], numeric[target]
            ok = x.notna() & y.notna()
            if ok.sum() > 10 and np.allclose(x[ok], y[ok]):
                warnings.append(f"feature {c!r} equals the target {target!r}: data leakage")
    time_info = None
    if time_column and time_column in df.columns:
        t = pd.to_numeric(df[time_column], errors="coerce")
        if t.notna().all() and len(t) > 2:
            dt = np.diff(t.to_numpy())
            time_info = {
                "monotonic": bool(np.all(dt > 0)),
                "uniform_sampling": bool(np.allclose(dt, dt[0], rtol=1e-3)) if dt.size else True,
                "dt_median": float(np.median(dt)),
                "span": float(t.iloc[-1] - t.iloc[0]),
            }
            if not time_info["monotonic"]:
                warnings.append(f"time column {time_column!r} is not strictly increasing")
    if len(df) < 30:
        warnings.append(f"only {len(df)} rows: most statistical conclusions will be weak")
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_duplicate_rows": n_dup,
        "columns": cols,
        "correlation": corr,
        "time": time_info,
        "warnings": warnings,
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
    }
