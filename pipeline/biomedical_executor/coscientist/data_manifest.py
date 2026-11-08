"""What data can this run actually reach? Built at run time, never hand-listed.

The generator used to be told nothing about available data, so it proposed tests on the paper's
own cohort (often "available on request") and the validation stage found nothing to analyse.
Hard-coding a list of datasets in a prompt would only move the problem: the list goes stale as
resolvers, mirrors and local stores change.

So the manifest is DERIVED from the same registries the Provider uses:

  * `db_resolver.catalog()`      every `query_*` database tool (introspected, not listed here)
  * `db_resolver._XENA_DATASETS` the Xena matrices the resolver can fetch
  * `db_resolver._GDC_PROJECTS`  the TCGA projects the GDC resolver accepts
  * `resources.CATALOG`          pre-staged reference datasets and what each can decide
  * the local lake, Harmonizome index and knowledge graph, if their stores are present

No network is touched, so this is safe to call under `no_data_network`. It states CAPABILITY,
not reachability: the Provider may still fail on the day. Every source is optional and every
failure is swallowed, so a missing integration shrinks the manifest instead of breaking the run.
"""
from __future__ import annotations

from typing import Callable

_LINE_CHARS = 170
_MAX_LINES = 48


def _short(text: object, n: int = _LINE_CHARS) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _safe(fn: Callable[[], list[str]]) -> list[str]:
    try:
        return [x for x in fn() if x]
    except Exception:
        return []


def _databases() -> list[str]:
    from . import db_resolver as DBR
    rows = DBR.catalog() or {}
    return [_short(f"database: {name.removeprefix('query_')} — {desc}") for name, desc in sorted(rows.items())]


def _xena() -> list[str]:
    from . import db_resolver as DBR
    return [_short(f"UCSC Xena matrix: {d.get('desc', d.get('id', ''))}")
            for d in getattr(DBR, "_XENA_DATASETS", [])]


def _gdc() -> list[str]:
    from . import db_resolver as DBR
    projects = getattr(DBR, "_GDC_PROJECTS", ())
    if not projects:
        return []
    return [_short("GDC clinical and biospecimen metadata, TCGA projects: "
                   + ", ".join(p.upper() for p in projects), 260)]


def _staged_catalog() -> list[str]:
    from .resources import CATALOG
    out = []
    for s in CATALOG:
        if getattr(s, "kind", "") != "dataset":
            continue
        supports = ", ".join(getattr(s, "supports", ()) or ())
        out.append(_short(f"staged reference: {s.title}" + (f" — can decide: {supports}" if supports else "")))
    return out


def _lake() -> list[str]:
    from .lake import LakeCache
    from .lake_descriptions import LAKE_DESCRIPTIONS
    lake = LakeCache()
    if not lake.available():
        return []
    items = sorted(LAKE_DESCRIPTIONS.items())[:12]
    return [_short(f"local data lake file: {name} — {desc}", 140) for name, desc in items]


def _local_stores() -> list[str]:
    out = []
    try:
        from .harmonizome import HarmonizomeStore
        if HarmonizomeStore().available():
            out.append("local store: Harmonizome gene-set associations (context only, never statistics)")
    except Exception:
        pass
    try:
        from .bioknowledge import load_kb
        if load_kb().available():
            out.append("local store: OptimusKG knowledge-graph subset (context only, never statistics)")
    except Exception:
        pass
    return out


def build_manifest(user_data: list[str] | None = None) -> list[str]:
    """Capability lines for the generator prompt. `user_data` are schema summaries, if any."""
    lines: list[str] = []
    lines += [_short(f"user-provided data: {u}") for u in (user_data or [])]
    for source in (_staged_catalog, _gdc, _xena, _lake, _local_stores, _databases):
        lines += _safe(source)
    # De-duplicate, keep order, cap. Databases come last so a long tool list cannot crowd out
    # the datasets that can actually decide a claim.
    seen, out = set(), []
    for line in lines:
        if line not in seen:
            seen.add(line)
            out.append(line)
    if len(out) > _MAX_LINES:
        out = out[: _MAX_LINES - 1] + [f"(+{len(out) - _MAX_LINES + 1} more sources not shown)"]
    return out
