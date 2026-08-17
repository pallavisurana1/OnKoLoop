"""Preflight integration health check.

Every external integration (OptimusKG, Biomni lake, Biomni DB tools, and the LLM backend)
is a **soft dependency that no-ops silently** when absent — unset env → NullKnowledgeBase, missing
package → `available()=False`. That is good for robustness but it let a
whole run execute with EVERY integration OFF (biomni not installed, `BIOEXEC_KG`/`BIOEXEC_LAKE`
unset) and *nothing said so* — the pipeline just quietly degraded to a bare
LLM + blind-web-browse. This module makes the real state **loud**: one banner at run start listing
each integration ACTIVE / OFF with the reason, so a disabled integration is impossible to miss.

`check()` returns a list of `IntegrationStatus`; `banner()` renders it for the trace. The pipeline
calls `banner()` right after it prints the run configuration.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class IntegrationStatus:
    name: str
    active: bool
    detail: str
    critical: bool = False        # a headline capability whose silent absence is a real problem
    key: str = ""                 # stable id for mode-aware gating (see REQUIRED_BY_MODE)


#: Which integrations each mode actually consumes. This mirrors the per-mode table in
#: `check.sh` Stage 6, which was already correct while the CLI gate was not: the gate
#: demanded EVERY critical integration for EVERY mode, so a `--mode paper` run was refused for
#: a missing unrelated integration.
#:
#: The LLM backend is required by every real run — it is the thing doing the reasoning —
#: so it appears in all three. Nothing here is loosened for a mode that genuinely uses it.
REQUIRED_BY_MODE: dict[str, set[str]] = {
    "paper":       {"llm", "kg", "literature"},
    "paper+data":  {"llm", "kg", "literature", "lake", "db_tools"},
    # User-provided data is injected directly by modes._DataProvider.  The lake is only
    # needed when Requirements asks for an additional staged resource; making it a blanket
    # prerequisite prevented local-data analyses (for example TCGA matrix + GDC metadata)
    # from reaching the selected local executor at all.
    "data+prompt": {"llm", "db_tools"},
}


def required_for(mode: Optional[str]) -> Optional[set[str]]:
    """Return only integrations consumed by the current local-first execution architecture."""
    needed = REQUIRED_BY_MODE.get(mode) if mode else None
    return set(needed) if needed is not None else None


def _kb() -> IntegrationStatus:
    try:
        from .bioknowledge import load_kb
        kb = load_kb()
        cls = type(kb).__name__
        null = "Null" in cls
        # LIVE: count nodes so an empty/broken KG shows as a problem, not just "loaded".
        n = None
        for m in ("node_count", "n_nodes", "num_nodes"):
            if hasattr(kb, m):
                try:
                    n = getattr(kb, m)() if callable(getattr(kb, m)) else getattr(kb, m)
                    break
                except Exception:
                    pass
        if n is None:
            kgdir = os.environ.get("BIOEXEC_KG", "")
            try:
                import pyarrow.parquet as pq
                n = pq.ParquetFile(os.path.join(kgdir, "nodes.parquet")).metadata.num_rows
            except Exception:
                pass
        ok = (not null) and (n is None or n > 0)
        return IntegrationStatus("OptimusKG (knowledge graph)", ok,
                                 f"{cls}; nodes={n}; $BIOEXEC_KG={os.environ.get('BIOEXEC_KG','(unset)')}",
                                 critical=True)
    except Exception as e:
        return IntegrationStatus("OptimusKG (knowledge graph)", False,
                                 f"ERROR {type(e).__name__}: {e}", critical=True)


def _lake() -> IntegrationStatus:
    try:
        from .lake import LakeCache
        lc = LakeCache()
        av = bool(lc.available())
        # LIVE: count files so an empty dir (download not finished) is not reported as ready.
        nfiles = None
        d = os.environ.get("BIOEXEC_LAKE", "")
        if d and os.path.isdir(d):
            try:
                nfiles = sum(1 for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
            except Exception:
                pass
        ready = av and (nfiles is None or nfiles > 0)
        return IntegrationStatus("Biomni lake (pre-staged data)", ready,
                                 f"available={av}; files={nfiles}; $BIOEXEC_LAKE={d or '(unset)'}",
                                 critical=True)
    except Exception as e:
        return IntegrationStatus("Biomni lake (pre-staged data)", False,
                                 f"ERROR {type(e).__name__}: {e}", critical=True)


def _harmonizome() -> IntegrationStatus:
    """Optional local concept-prior index; absence never blocks a run."""
    try:
        from .harmonizome import HarmonizomeStore
        summary = HarmonizomeStore().summary()
        available = bool(summary.get("available"))
        detail = (f"datasets={summary.get('datasets', 0)}; "
                  f"associations={summary.get('associations', 0):,}; "
                  f"$BIOEXEC_HARMONIZOME={os.environ.get('BIOEXEC_HARMONIZOME', '(unset)')}")
        return IntegrationStatus("Harmonizome (local concept priors)", available, detail,
                                 critical=False)
    except Exception as e:
        return IntegrationStatus("Harmonizome (local concept priors)", False,
                                 f"ERROR {type(e).__name__}: {e}", critical=False)


def _db_tools() -> IntegrationStatus:
    try:
        from . import db_resolver as D
        av = bool(D.available())
        n = 0
        if av:
            try:
                import biomni.tool.database as DB
                n = len([x for x in dir(DB) if x.startswith("query_")])
            except Exception:
                pass
        detail = f"available={av}; query_* tools={n}" if av else \
            "biomni not importable (pip install biomni) — 37 query_* tools DISABLED"
        return IntegrationStatus("Biomni DB tools (query_*)", av, detail, critical=True)
    except Exception as e:
        return IntegrationStatus("Biomni DB tools (query_*)", False,
                                 f"ERROR {type(e).__name__}: {e}", critical=True)


def _llm() -> IntegrationStatus:
    try:
        from ..loop import llm as L
        b = L.backend()
        if b == "stub":
            return IntegrationStatus("LLM backend (executor codegen)", False,
                                     "backend=stub (rehearsal only — no real model)", critical=True)
        # LIVE: actually reach the model endpoint, so an unreachable Ollama/model is caught here.
        reachable, detail = True, ""
        try:
            model = os.environ.get("EXECUTOR_LLM") or L.default_model()
            L.check_reachable(model=model)
        except Exception as e:
            reachable, detail = False, f" UNREACHABLE: {type(e).__name__}: {str(e)[:80]}"
        return IntegrationStatus("LLM backend (executor codegen)", reachable,
                                 f"backend={b}; model={os.environ.get('EXECUTOR_LLM','(default)')}{detail}",
                                 critical=True)
    except Exception as e:
        return IntegrationStatus("LLM backend (executor codegen)", False,
                                 f"ERROR {type(e).__name__}: {e}", critical=True)


def _literature() -> IntegrationStatus:
    """Citations in paper modes come from real Europe PMC rows (never model memory).

    Offline, that only works if the pinned HTTP cache is warmed. `literature.search()`
    degrades to [] on any failure and never raises, so without this check a paper run
    would emit a report with ZERO citations and no error at all. Critical for paper
    modes; harmless (just informational) for data-only runs.
    """
    cache = (os.environ.get("BIOEXEC_CACHE") or "").strip()
    mode = (os.environ.get("BIOEXEC_HTTP_MODE") or "live").lower()
    offline = (os.environ.get("BIOEXEC_OFFLINE") or "").strip() == "1"

    # Online, the Provider can hit Europe PMC live, so a warm cache is a nice-to-have.
    # Offline, it is the ONLY citation source — and literature.search() returns [] rather
    # than raising, so without it a paper run emits an uncited report with no error.
    if not cache:
        if not offline:
            return IntegrationStatus("Literature cache (citations)", True,
                                     "no cache, but online — Provider can query Europe PMC live "
                                     "(NOTE: query terms leave the machine; see cli.py sovereignty "
                                     "model before using hypothesis-derived search strings)",
                                     critical=False)
        return IntegrationStatus("Literature cache (citations)", False,
                                 "$BIOEXEC_CACHE unset AND offline — paper modes would produce "
                                 "a report with NO citations, silently", critical=True)
    if not os.path.exists(cache):
        return IntegrationStatus("Literature cache (citations)", False,
                                 f"cache file not found: {cache}", critical=True)
    # Probe: a warmed cache must actually return records for a generic biomedical query.
    # The shim is installed FIRST, so the probe exercises the same transport the run will.
    # Without this the probe went out live: on a login node with network, a pinned+unwarmed
    # cache reported ACTIVE here and then produced an uncited report on the compute node.
    try:
        from .. import http_cache
        http_cache.install()
    except Exception:
        pass
    try:
        from . import literature as LIT
        recs = LIT.search("BRCA1 breast cancer", limit=3)
        ok = len(recs) > 0
        return IntegrationStatus("Literature cache (citations)", ok,
                                 f"cache={cache}; http_mode={mode}; probe returned {len(recs)} record(s)"
                                 + ("" if ok else " — cache present but EMPTY/unwarmed"),
                                 critical=True)
    except Exception as e:
        # A pinned miss lands here now that literature.py no longer swallows it — and it is
        # the single most useful thing this check can say, because it names the exact URL
        # that needs warming.
        return IntegrationStatus("Literature cache (citations)", False,
                                 f"cache={cache}; http_mode={mode}; probe "
                                 f"{type(e).__name__}: {str(e)[:160]}",
                                 critical=True)


#: Order matters — it is zipped onto `check()` to stamp each status with its stable key.
_KEYS = ("kg", "lake", "harmonizome", "db_tools", "llm", "literature")


def check() -> list[IntegrationStatus]:
    statuses = [_kb(), _lake(), _harmonizome(), _db_tools(), _llm(), _literature()]
    for st, key in zip(statuses, _KEYS):
        st.key = key
    return statuses


def banner(statuses: Optional[list[IntegrationStatus]] = None,
           mode: Optional[str] = None) -> str:
    """Render the integration table. A CRITICAL integration that is OFF gets a loud warning.

    With `mode`, integrations that mode does not use are still listed (the whole picture is
    the point of this banner) but are marked `n/a` so it is obvious which OFF rows are the
    ones actually blocking this run.
    """
    statuses = statuses or check()
    needed = required_for(mode)
    lines = ["INTEGRATION PREFLIGHT" + (f"  (mode: {mode})" if mode else "")]
    for s in statuses:
        mark = "ACTIVE " if s.active else "OFF    "
        if needed is not None and s.key not in needed:
            mark = "n/a    " if not s.active else "ACTIVE "
        lines.append(f"  [{mark}] {s.name:32s} {s.detail}")
    off_critical = critical_off(statuses, mode=mode)
    if off_critical:
        lines.append("")
        lines.append("  ⚠ CRITICAL integration(s) OFF — the run is DEGRADED, not the full system:")
        lines.append("    " + ", ".join(off_critical))
        lines.append("    (results reflect a stripped-down pipeline; see docs/Integrations.md)")
    return "\n".join(lines)


def emit(trace: Callable[[str], None],
         mode: Optional[str] = None) -> list[IntegrationStatus]:
    """Print the banner via a trace callable and return the statuses (for a caller to act on)."""
    statuses = check()
    for ln in banner(statuses, mode=mode).splitlines():
        trace(ln)
    return statuses


def critical_off(statuses: Optional[list[IntegrationStatus]] = None,
                 mode: Optional[str] = None) -> list[str]:
    """Critical integrations that are OFF. With `mode`, only those that mode actually uses.

    `mode=None` keeps the old behaviour (every critical integration), which is the right
    default for the standalone `python -m ...preflight` gate: run bare, it reports the
    whole picture. The CLI passes the resolved mode so a paper-only run is not refused
    for an integration it will never call.

    An unrecognised mode falls back to requiring everything — a typo must not silently
    widen what is allowed to run.
    """
    statuses = statuses or check()
    off = [s for s in statuses if s.critical and not s.active]
    if mode is None:
        return [s.name for s in off]
    needed = required_for(mode)
    if needed is None:
        return [s.name for s in off]
    return [s.name for s in off if s.key in needed]


if __name__ == "__main__":
    # Standalone preflight GATE — run this BEFORE the tool starts. Prints what is connected and
    # what is not (with live connectivity tests), and exits non-zero if any CRITICAL integration
    # is off, so an orchestrator can refuse to launch a degraded run.
    import sys
    _mode = None
    if len(sys.argv) > 2 and sys.argv[1] == "--mode":
        _mode = sys.argv[2]
    st = check()
    print(banner(st, mode=_mode))
    off = critical_off(st, mode=_mode)
    if off:
        print(f"\nPREFLIGHT FAILED — {len(off)} critical integration(s) OFF. Not safe to run.", file=sys.stderr)
        sys.exit(1)
    print("\nPREFLIGHT OK — all critical integrations connected.")
    sys.exit(0)
