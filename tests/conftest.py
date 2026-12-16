"""Shared fixtures: every test gets an isolated data directory and database."""

from __future__ import annotations

import pytest

from usde.core.settings import Settings
from usde.platform import Platform, set_platform


@pytest.fixture()
def settings(tmp_path, monkeypatch) -> Settings:
    monkeypatch.setenv("USDE_DATA_DIR", str(tmp_path / "usde"))
    for var in ("USDE_API_TOKENS", "USDE_API_TOKEN", "USDE_AUTH_REQUIRED", "USDE_ALLOW_NETWORK", "USDE_ALLOW_EXTERNAL_LLM",
                "USDE_UNDE_URL", "USDE_UNDE_PYTHON"):
        monkeypatch.delenv(var, raising=False)
    return Settings(data_dir=tmp_path / "usde")


@pytest.fixture()
def platform(settings) -> Platform:
    p = Platform(settings)
    set_platform(p)
    yield p
    set_platform(None)
