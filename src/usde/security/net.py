"""SSRF protection for outbound connectors (literature APIs, UNDE, REST data sources)."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

from usde.core.contracts import InputValidationError

# Public scientific APIs the literature connectors may call.
ALLOWED_PUBLIC_HOSTS = {
    "api.openalex.org", "api.crossref.org", "export.arxiv.org", "eutils.ncbi.nlm.nih.gov", "www.ebi.ac.uk",
    "api.semanticscholar.org",
}


def check_url(url: str, *, allow_hosts: set[str] | None = None, allow_private: bool = False) -> str:
    """Validate an outbound URL. Refuses non-http(s), credentials in URLs, and private/link-local/metadata IPs
    unless ``allow_private`` (used for an explicitly configured local UNDE server)."""
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        raise InputValidationError("only http(s) URLs are allowed")
    if p.username or p.password:
        raise InputValidationError("credentials in URLs are not allowed")
    host = p.hostname or ""
    if not host:
        raise InputValidationError("URL has no host")
    if allow_hosts is not None and host not in allow_hosts:
        raise InputValidationError(f"host {host!r} is not on the allowlist")
    if not allow_private:
        try:
            infos = socket.getaddrinfo(host, None)
        except socket.gaierror as exc:
            raise InputValidationError(f"cannot resolve {host!r}") from exc
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise InputValidationError(f"{host!r} resolves to a non-public address")
    return url
