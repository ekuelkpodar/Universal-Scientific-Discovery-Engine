"""Optional LLM providers.

The USDE core never requires an LLM. A provider is returned only when:

* ``USDE_ALLOW_EXTERNAL_LLM=1`` (explicit authorisation to send prompts to an
  external service), **and**
* the provider SDK is installed (``pip install 'usde[llm]'``), **and**
* credentials are resolvable (``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN``
  or an ``ant auth login`` profile).

Callers must never send private raw data through a provider; modules pass
only claim statements, variable names and summary statistics, and record in
provenance that an external LLM was used. LLM output is always treated as a
*proposal* (epistemic status ``hypothesis``), never as evidence.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from usde.core.settings import get_settings

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, prompt: str, max_tokens: int = 2000, system: str | None = None) -> str: ...


@dataclass
class AnthropicProvider:
    model: str = DEFAULT_ANTHROPIC_MODEL
    name: str = "anthropic"

    def __post_init__(self) -> None:
        import anthropic  # optional dependency

        self._anthropic = anthropic
        self._client = anthropic.Anthropic()

    def complete(self, prompt: str, max_tokens: int = 2000, system: str | None = None) -> str:
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": "low"},
        }
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            raise RuntimeError("LLM provider declined the request")
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


def llm_status() -> dict:
    settings = get_settings()
    st = {"allowed": bool(settings.allow_external_llm), "provider": None, "available": False, "reason": ""}
    if not settings.allow_external_llm:
        st["reason"] = "external LLM use not authorised (set USDE_ALLOW_EXTERNAL_LLM=1)"
        return st
    try:
        import anthropic  # noqa: F401
    except ImportError:
        st["reason"] = "anthropic SDK not installed (pip install 'usde[llm]')"
        return st
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or os.environ.get("ANTHROPIC_PROFILE")
            or os.path.isdir(os.path.expanduser("~/.config/anthropic"))):
        st["reason"] = "no Anthropic credentials found"
        return st
    st.update(provider="anthropic", available=True,
              model=os.environ.get("USDE_LLM_MODEL", DEFAULT_ANTHROPIC_MODEL))
    return st


def get_provider() -> LLMProvider | None:
    st = llm_status()
    if not st["available"]:
        return None
    try:
        return AnthropicProvider(model=st["model"])
    except Exception:  # noqa: BLE001 - provider is optional, never fatal
        return None
