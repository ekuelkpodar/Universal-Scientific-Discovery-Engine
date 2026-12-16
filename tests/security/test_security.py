"""Security constraints from the specification: no code execution from data, SSRF guard, gated egress."""

from __future__ import annotations

import pytest

from usde.core.contracts import DependencyUnavailableError, InputValidationError
from usde.data.ingestion import parse_bytes
from usde.expressions.safe import parse_expression
from usde.security.net import check_url


@pytest.mark.parametrize("text", [
    "__import__('os').system('echo hi')",
    "x.__class__",
    "eval('1')",
    "open('/etc/passwd')",
    "(lambda: 1)()",
    "[c for c in ().__class__.__bases__]",
    "x if y else z",
])
def test_expression_parser_refuses_code(text):
    with pytest.raises((InputValidationError, ValueError)):
        parse_expression(text, ["x", "y", "z"])


def test_expression_parser_accepts_math():
    e = parse_expression("2.5*x**2 - sin(y)/exp(z)", ["x", "y", "z"])
    assert {str(s) for s in e.free_symbols} == {"x", "y", "z"}


@pytest.mark.parametrize("name,raw", [
    ("model.pkl", b"\x80\x04K\x01."),
    ("model.pickle", b"\x80\x04K\x01."),
    ("weights.pt", b"PK\x03\x04"),
    ("script.py", b"print('x')"),
    ("data.npy", b"\x93NUMPY"),
    ("evil.csv", b"\x80\x04\x95\x00\x00"),  # pickle bytes disguised as CSV
])
def test_serialized_and_executable_uploads_refused(name, raw):
    with pytest.raises(InputValidationError):
        parse_bytes(raw, name)


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.org/x", "http://user:pw@example.org/", "http://169.254.169.254/latest/meta-data",
    "http://127.0.0.1:8000/", "http://10.0.0.5/", "http://[::1]/",
])
def test_ssrf_guard(url):
    with pytest.raises(InputValidationError):
        check_url(url)


def test_literature_search_is_opt_in(monkeypatch):
    from usde.integrations.literature import connectors

    monkeypatch.delenv("USDE_ALLOW_NETWORK", raising=False)
    with pytest.raises(DependencyUnavailableError):
        connectors.search("lotka volterra")


def test_external_llm_is_opt_in(monkeypatch):
    from usde.integrations.llm.providers import get_provider, llm_status

    monkeypatch.delenv("USDE_ALLOW_EXTERNAL_LLM", raising=False)
    assert get_provider() is None
    assert llm_status()["available"] is False


def test_restricted_dataset_export_requires_authorisation(platform, tmp_path):
    import pandas as pd

    from usde.reports.report import export_package

    ds = platform.datasets.add_frame(pd.DataFrame({"a": range(30), "b": range(30)}), name="secret", access="restricted")
    run = platform.run_module("statistical_discovery", {"dataset_id": ds.id, "feature_variables": ["a", "b"]})
    with pytest.raises(InputValidationError):
        export_package(platform, [run.run_id], tmp_path / "pkg", include_raw_data=True)


def test_row_and_column_limits(settings):
    import pandas as pd

    from usde.platform import Platform

    settings.max_rows, settings.max_columns = 10, 3
    p = Platform(settings)
    with pytest.raises(InputValidationError):
        p.datasets.add_frame(pd.DataFrame({"a": range(11)}), name="rows")
    with pytest.raises(InputValidationError):
        p.datasets.add_frame(pd.DataFrame({c: [1.0] for c in "abcd"}), name="cols")
