"""Authentication, role-based authorisation and rate limiting for the API.

Local development (no token configured) runs as an ``admin`` user on localhost only. In
deployments set ``USDE_API_TOKENS="token1:researcher:alice,token2:viewer:bob"`` (or a single
``USDE_API_TOKEN`` with role admin) and ``USDE_AUTH_REQUIRED=1``. Tokens are compared in
constant time. Roles: viewer (read), researcher (read + run), admin (everything, audit log).
"""

from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

ROLE_RANK = {"viewer": 0, "researcher": 1, "admin": 2}


@dataclass
class Principal:
    name: str
    role: str

    def allows(self, role: str) -> bool:
        return ROLE_RANK.get(self.role, -1) >= ROLE_RANK[role]


def _token_table() -> list[tuple[str, Principal]]:
    out = []
    raw = os.environ.get("USDE_API_TOKENS", "")
    for item in filter(None, (x.strip() for x in raw.split(","))):
        parts = item.split(":")
        if len(parts) >= 2 and parts[1] in ROLE_RANK:
            out.append((parts[0], Principal(parts[2] if len(parts) > 2 else parts[1], parts[1])))
    single = os.environ.get("USDE_API_TOKEN")
    if single:
        out.append((single, Principal("admin", "admin")))
    return out


def authenticate(authorization: str | None, auth_required: bool) -> Principal | None:
    table = _token_table()
    if not table and not auth_required:
        return Principal("local", "admin")
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    for known, principal in table:
        if hmac.compare_digest(known.encode(), token.encode()):
            return principal
    return None


class RateLimiter:
    """Sliding-window limiter per client key (in-process; use a shared store behind a load balancer)."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True
