"""Literature connectors (OpenAlex, Crossref, arXiv).

Rules:
* Network access is off unless ``USDE_ALLOW_NETWORK=1``; every URL passes the SSRF check and a
  host allowlist.
* Records are returned exactly as the provider gives them (title, authors, year, DOI, URL) with
  the provider name and retrieval time. Nothing is generated, completed or "fixed": a missing DOI
  stays missing. USDE never fabricates publications, authors or citations.
* Retrieved text is data. It is never executed and never treated as instructions.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urlencode

from usde.core.contracts import DependencyUnavailableError, InputValidationError, utcnow
from usde.core.settings import get_settings
from usde.security.net import ALLOWED_PUBLIC_HOSTS, check_url

USER_AGENT = "usde-literature-connector/0.1"
TIMEOUT = 20.0


def _get(url: str) -> Any:
    if not get_settings().allow_network_connectors:
        raise DependencyUnavailableError("network connectors are disabled (set USDE_ALLOW_NETWORK=1)")
    check_url(url, allow_hosts=ALLOWED_PUBLIC_HOSTS)
    try:
        import httpx
    except ImportError as exc:
        raise DependencyUnavailableError("httpx is required for literature connectors") from exc
    r = httpx.get(url, timeout=TIMEOUT, headers={"User-Agent": USER_AGENT}, follow_redirects=False)
    r.raise_for_status()
    if len(r.content) > 10_000_000:
        raise InputValidationError("response too large")
    return r


def _record(provider: str, **kw: Any) -> dict[str, Any]:
    return {"provider": provider, "retrieved_at": utcnow().isoformat(), "verified_by_provider": True, **kw}


def search_openalex(query: str, limit: int = 10) -> list[dict[str, Any]]:
    q = urlencode({"search": query[:300], "per-page": max(1, min(limit, 50))})
    data = _get(f"https://api.openalex.org/works?{q}").json()
    out = []
    for w in data.get("results", []):
        out.append(_record("openalex", id=w.get("id"), title=w.get("title"), year=w.get("publication_year"),
                           doi=w.get("doi"), url=(w.get("primary_location") or {}).get("landing_page_url") or w.get("id"),
                           authors=[(a.get("author") or {}).get("display_name") for a in w.get("authorships", [])],
                           venue=((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                           cited_by_count=w.get("cited_by_count")))
    return out


def search_crossref(query: str, limit: int = 10) -> list[dict[str, Any]]:
    q = urlencode({"query": query[:300], "rows": max(1, min(limit, 50))})
    data = _get(f"https://api.crossref.org/works?{q}").json()
    out = []
    for w in (data.get("message") or {}).get("items", []):
        year = None
        parts = ((w.get("issued") or {}).get("date-parts") or [[None]])[0]
        if parts and parts[0]:
            year = parts[0]
        out.append(_record("crossref", id=w.get("DOI"), title=(w.get("title") or [None])[0], year=year,
                           doi=f"https://doi.org/{w['DOI']}" if w.get("DOI") else None, url=w.get("URL"),
                           authors=[" ".join(filter(None, [a.get("given"), a.get("family")])) for a in w.get("author", [])],
                           venue=(w.get("container-title") or [None])[0]))
    return out


def search_arxiv(query: str, limit: int = 10) -> list[dict[str, Any]]:
    q = urlencode({"search_query": f"all:{query[:300]}", "max_results": max(1, min(limit, 50))})
    text = _get(f"https://export.arxiv.org/api/query?{q}").text
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise InputValidationError("refusing XML with a DTD")
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(text)
    out = []
    for e in root.findall("a:entry", ns):
        pub = (e.findtext("a:published", default="", namespaces=ns) or "")[:4]
        out.append(_record("arxiv", id=e.findtext("a:id", namespaces=ns), title=" ".join((e.findtext("a:title", default="", namespaces=ns)).split()),
                           year=int(pub) if pub.isdigit() else None, doi=None, url=e.findtext("a:id", namespaces=ns),
                           authors=[a.findtext("a:name", namespaces=ns) for a in e.findall("a:author", ns)], venue="arXiv"))
    return out


PROVIDERS = {"openalex": search_openalex, "crossref": search_crossref, "arxiv": search_arxiv}


def search(query: str, provider: str = "openalex", limit: int = 10) -> dict[str, Any]:
    if provider not in PROVIDERS:
        raise InputValidationError(f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    if not query.strip():
        raise InputValidationError("empty query")
    records = PROVIDERS[provider](query, limit)
    return {"provider": provider, "query": query, "records": records,
            "note": "Records are provider metadata; relevance to a claim has not been assessed."}


def status() -> dict[str, Any]:
    on = get_settings().allow_network_connectors
    return {"enabled": on, "providers": sorted(PROVIDERS), "reason": "" if on else "set USDE_ALLOW_NETWORK=1 to enable"}
