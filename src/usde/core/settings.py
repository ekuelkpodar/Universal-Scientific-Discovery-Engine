"""Runtime settings from environment variables (prefix ``USDE_``)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("USDE_DATA_DIR", ".usde")).resolve())
    database_url: str = field(default_factory=lambda: os.environ.get("USDE_DATABASE_URL", ""))
    max_upload_mb: int = field(default_factory=lambda: _env_int("USDE_MAX_UPLOAD_MB", 100))
    max_rows: int = field(default_factory=lambda: _env_int("USDE_MAX_ROWS", 2_000_000))
    max_columns: int = field(default_factory=lambda: _env_int("USDE_MAX_COLUMNS", 2_000))
    worker_threads: int = field(default_factory=lambda: _env_int("USDE_WORKER_THREADS", 2))
    default_run_timeout_s: int = field(default_factory=lambda: _env_int("USDE_RUN_TIMEOUT_S", 600))
    max_concurrent_runs: int = field(default_factory=lambda: _env_int("USDE_MAX_CONCURRENT_RUNS", 4))
    api_token: str = field(default_factory=lambda: os.environ.get("USDE_API_TOKEN", ""))
    auth_required: bool = field(default_factory=lambda: os.environ.get("USDE_AUTH_REQUIRED", "0") == "1")
    rate_limit_per_minute: int = field(default_factory=lambda: _env_int("USDE_RATE_LIMIT_PER_MINUTE", 600))
    unde_url: str = field(default_factory=lambda: os.environ.get("USDE_UNDE_URL", ""))
    allow_external_llm: bool = field(default_factory=lambda: os.environ.get("USDE_ALLOW_EXTERNAL_LLM", "0") == "1")
    allow_network_connectors: bool = field(default_factory=lambda: os.environ.get("USDE_ALLOW_NETWORK", "0") == "1")

    def __post_init__(self) -> None:
        if not self.database_url:
            self.database_url = f"sqlite:///{self.data_dir / 'usde.sqlite3'}"

    def ensure_dirs(self) -> None:
        for sub in ("datasets", "artifacts", "reports", "uploads"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def set_settings(s: Settings) -> None:
    global _settings
    _settings = s
