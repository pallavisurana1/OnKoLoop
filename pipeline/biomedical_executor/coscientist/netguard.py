"""Enforce the sovereignty line at the socket level.

`docs/Offline_Tools_And_Data_Storage.md` draws the line by DIRECTION OF FLOW: model
inference may stay local or go to a configured endpoint, but *public data access* is a
separate, explicit, auditable act. The RequirementsAgent is supposed to reason with no data
access. Supposed-to is not a guarantee, so this module makes it enforceable and, more
usefully, *observable*: every blocked attempt is recorded and lands in the run trace.

The guard is an allowlist over `socket.socket.connect`. The LLM endpoint stays reachable
(that is inference, not data access) while every data host is refused. Running the agent
under it turns "we designed it not to browse" into "it provably did not browse, and here is
the list of hosts it never contacted."

Deliberately narrow: this is an honesty instrument for a controlled pipeline run, not a
security sandbox. A determined process could bypass it. It is here to make the trace
truthful, and it fails loudly rather than silently permitting.
"""
from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from dataclasses import dataclass, field
from urllib.parse import urlparse


@dataclass
class GuardReport:
    """What the guard observed while it was active."""
    allowed_hosts: list[str] = field(default_factory=list)
    attempts: list[str] = field(default_factory=list)   # host:port actually dialled
    blocked: list[str] = field(default_factory=list)    # host:port refused

    @property
    def clean(self) -> bool:
        """True when nothing outside the allowlist was even attempted."""
        return not self.blocked

    def summary(self) -> str:
        if self.clean and not self.attempts:
            return "no network calls attempted"
        parts = []
        if self.attempts:
            parts.append(f"{len(self.attempts)} allowed call(s): "
                         + ", ".join(sorted(set(self.attempts))))
        if self.blocked:
            parts.append(f"{len(self.blocked)} BLOCKED: "
                         + ", ".join(sorted(set(self.blocked))))
        return "; ".join(parts)


class DataAccessBlocked(RuntimeError):
    """Raised when code under the guard tries to reach a non-allowlisted host."""


def llm_hosts() -> set[str]:
    """Hosts that count as *inference*, not data access — derived from the environment.

    Mirrors `http_cache._llm_hosts_from_env` so the two layers agree on where the line is.

    The LLM endpoint usually arrives via `.env`, which `loop.llm` loads on import. Relying on
    that import having already happened makes the allowlist depend on call order: run the
    guard first and a hosted model is blocked; import the backend first and it is allowed.
    Loading it here removes the ordering hazard — the same run must not behave differently
    based on which module got imported first.
    """
    hosts: set[str] = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
    try:
        from ..loop import llm as _llm  # loads .env as a side effect
        # The effective endpoint for most backends (openrouter, gemini, openai) is a hardcoded
        # DEFAULT (ModelSpec._implicit_base_url) unless an override env var is set — reading only
        # the override vars below misses that default entirely. `ModelSpec.host()` exists
        # specifically "for the sovereignty guard's inference allowlist" (its own docstring) and
        # resolves the real effective endpoint either way; use it. Observed for real: a run with
        # $EXECUTOR_LLM_BACKEND=openrouter and no $BIOMNI_CUSTOM_BASE_URL override computed an
        # allowlist of localhost only, and openrouter.ai — never named — was blocked outright.
        # The guard protects the requirements stage, so resolve that role rather than the
        # legacy no-role fallback. With registry-only configuration the latter defaults to
        # the stub and silently omits the real OpenRouter host.
        host = _llm.resolve_spec(role="requirements").host()
        if host:
            hosts.add(host.lower())
    except Exception:
        pass
    for var in ("BIOMNI_CUSTOM_BASE_URL", "ARGO_BASE_URL", "OLLAMA_HOST",
                "OPENAI_BASE_URL", "EXECUTOR_LLM_BASE_URL"):
        raw = os.environ.get(var, "")
        if not raw:
            continue
        host = urlparse(raw if "://" in raw else f"http://{raw}").hostname
        if host:
            hosts.add(host.lower())
    return hosts


def _resolve_allowed(hosts: set[str]) -> set[str]:
    """Expand a hostname allowlist to include the IPs those names resolve to.

    `socket.connect` is handed an ADDRESS, not a name — by then DNS has already happened.
    Allowlisting `openrouter.ai` therefore blocks the very call it was meant to permit,
    because what arrives is `104.18.2.115` (Cloudflare). Observed for real: the requirements
    agent's own LLM call was refused, the exception was swallowed, and the run silently fell
    back to deterministic triage while reporting success.

    Resolution failures are ignored rather than raised: a name we cannot resolve simply does
    not contribute IPs, and the run continues under the name-based rules.
    """
    out = set(hosts)
    for h in hosts:
        if not h or h.replace(".", "").isdigit() or ":" in h:
            continue
        try:
            for info in socket.getaddrinfo(h, None):
                addr = info[4][0]
                if addr:
                    out.add(str(addr).lower())
        except Exception:
            continue
    return out


@contextmanager
def no_data_network(extra_allow: set[str] | None = None, *, strict: bool = True):
    """Block data-host connections; allow the LLM endpoint through.

    `strict=True` raises `DataAccessBlocked` on violation (the pipeline default — a
    RequirementsAgent that tries to browse is a bug we want surfaced, not smoothed over).
    `strict=False` records the attempt and still refuses the connection, which is useful
    when probing third-party code you do not control.
    """
    named = llm_hosts() | (extra_allow or set())
    if extra_allow:
        # Behind an HTTP proxy every outbound socket goes to the proxy, so an allowlisted host
        # is unreachable unless the proxy is allowed too. Only done when a caller explicitly
        # allowlists extra hosts; the report names it because targets behind it are not checked.
        from urllib.parse import urlparse
        import os
        for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
            ph = urlparse(os.environ.get(var, "")).hostname
            if ph:
                named.add(ph)
    allow = _resolve_allowed(named)
    report = GuardReport(allowed_hosts=sorted(named))
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def guarded_getaddrinfo(host, *a, **kw):
        """Whitelist by the CLIENT'S OWN resolution, not a redundant separate lookup.

        A CDN-fronted LLM host (OpenRouter et al. sit behind Cloudflare) resolves to a POOL
        of edge IPs — a one-time snapshot taken at guard setup, or even a second independent
        re-resolution, can miss the specific IP the pool hands back to httpx's own DNS call a
        moment later (Cloudflare has far more edge IPs than one answer returns). The only IP
        guaranteed to match what `connect()` receives next is the one THIS SAME resolution
        just returned, so record it here, before the caller ever reaches `connect()`.
        """
        result = real_getaddrinfo(host, *a, **kw)
        if isinstance(host, str) and host.lower() in named:
            for info in result:
                addr = info[4][0] if len(info) > 4 and info[4] else None
                if addr:
                    allow.add(str(addr).lower())
        return result

    def guarded(self, address, *a, **kw):
        host = ""
        port = ""
        if isinstance(address, tuple) and address:
            host = str(address[0]).lower()
            port = str(address[1]) if len(address) > 1 else ""
        target = f"{host}:{port}" if port else host
        if host and host not in allow:
            # Defense in depth: if a caller reached connect() with an IP that was never seen
            # through our patched getaddrinfo (a resolver that bypasses socket.getaddrinfo
            # entirely), fall back to one fresh live resolution before rejecting.
            fresh = _resolve_allowed(named)
            if host in fresh:
                allow.update(fresh)
            else:
                report.blocked.append(target)
                if strict:
                    raise DataAccessBlocked(
                        f"data access blocked under sovereignty guard: {target} "
                        f"(allowed: {', '.join(sorted(allow))})")
                raise DataAccessBlocked(f"data access blocked: {target}")
        report.attempts.append(target)
        return real_connect(self, address, *a, **kw)

    socket.socket.connect = guarded              # type: ignore[method-assign]
    socket.getaddrinfo = guarded_getaddrinfo     # type: ignore[assignment]
    try:
        yield report
    finally:
        socket.socket.connect = real_connect     # type: ignore[method-assign]
        socket.getaddrinfo = real_getaddrinfo    # type: ignore[assignment]
