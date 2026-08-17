"""Shared substrate (Phase 4.2) — one memory over the four stores, with retrieval.

The storage model (Development_Path.md) has FOUR stores; until now they lived apart (the tool
registry in code, episodic/skills/cache as separate SQLite files, gold as VCFs). This unifies
their CATALOG under one SQLite substrate with a single retrieval surface, so "her domain router
= our tool retriever" becomes literal: one index answers "what is relevant to this query" across
tools, datasets, know-how, and gold.

  TOOL       — registered tool code + contracts (from the ToolRegistry / skill library)
  DATA_LAKE  — reference datasets the tools read (ClinVar dump, hg38, gnomAD)
  KNOW_HOW   — thresholds / recipes (ACMG criteria, the AlphaMissense cutoff)
  GOLD       — validation datasets (the blinded benchmark sets, ClinGen calls)

Retrieval is pluggable (as retriever.py always anticipated): a stdlib LEXICAL backend (IDF-
weighted token overlap) ships by default so the substrate is sovereign and works offline with
zero heavy deps; an EMBEDDING backend is a drop-in seam (`search(embed_fn=...)`) for when a local
encoder is available. We deliberately do NOT hard-require faiss/sentence-transformers — embedding
retrieval only earns its keep past ~20–30 tools (the Phase-2 §3c call), and a sovereign stack
must run without downloading model weights.

stdlib-only.
"""
from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

STORES = ("tool", "data_lake", "know_how", "gold")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    store       TEXT NOT NULL,
    name        TEXT NOT NULL,
    description TEXT NOT NULL,
    text        TEXT DEFAULT '',
    ref         TEXT DEFAULT '',
    PRIMARY KEY (store, name)
);
"""

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> list[str]:
    return _TOKEN.findall((s or "").lower())


@dataclass
class Entry:
    store: str
    name: str
    description: str
    text: str = ""
    ref: str = ""
    score: float = 0.0

    def haystack(self) -> str:
        return f"{self.name} {self.description} {self.text}"

    def to_dict(self) -> dict:
        return {"store": self.store, "name": self.name, "description": self.description,
                "text": self.text, "ref": self.ref, "score": round(self.score, 4)}


class Substrate:
    """One SQLite catalog over the four stores + a pluggable retriever."""

    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ── writes ──
    def add(self, store: str, name: str, description: str, *, text: str = "", ref: str = "") -> None:
        if store not in STORES:
            raise ValueError(f"unknown store {store!r} (use one of {STORES})")
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO entries(store, name, description, text, ref) "
                      "VALUES(?,?,?,?,?)", (store, name, description, text, ref))

    def ingest_registry(self, registry) -> int:
        """TOOL store from a live ToolRegistry (includes any promoted graduated skills)."""
        n = 0
        for t in registry.all():
            tags = " ".join(getattr(t, "tags", []) or [])
            self.add("tool", t.name, t.description, text=tags, ref="registry")
            n += 1
        return n

    def ingest_know_how(self, items: list[str], *, prefix: str = "kh") -> int:
        for i, k in enumerate(items):
            self.add("know_how", f"{prefix}_{i}", k, ref="know_how")
        return len(items)

    def ingest(self, store: str, rows: list[dict]) -> int:
        """Generic ingest for DATA_LAKE / GOLD: rows of {name, description, text?, ref?}."""
        for r in rows:
            self.add(store, r["name"], r.get("description", ""),
                     text=r.get("text", ""), ref=r.get("ref", ""))
        return len(rows)

    # ── reads ──
    def all_entries(self, store: Optional[str] = None) -> list[Entry]:
        q = "SELECT * FROM entries" + (" WHERE store=?" if store else "") + " ORDER BY store, name"
        with self._conn() as c:
            rows = c.execute(q, (store,) if store else ()).fetchall()
        return [Entry(r["store"], r["name"], r["description"], r["text"], r["ref"]) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT store, COUNT(*) n FROM entries GROUP BY store").fetchall()
        return {r["store"]: r["n"] for r in rows}

    # ── retrieval (pluggable) ──
    def search(self, query: str, *, k: int = 5, store: Optional[str] = None,
               embed_fn: Optional[Callable] = None) -> list[Entry]:
        """Rank entries by relevance to `query`. Embedding backend if `embed_fn` given, else the
        stdlib lexical (IDF-weighted overlap) backend. `store` filters to one store."""
        entries = self.all_entries(store)
        if not entries:
            return []
        if embed_fn is not None:
            scored = _embedding_rank(query, entries, embed_fn)
        else:
            scored = _lexical_rank(query, entries)
        scored.sort(key=lambda e: e.score, reverse=True)
        return [e for e in scored if e.score > 0][:k]


# ── lexical backend: IDF-weighted token overlap (deterministic, stdlib) ──────────
def _lexical_rank(query: str, entries: list[Entry]) -> list[Entry]:
    q_tokens = set(_tokens(query))
    if not q_tokens:
        return entries
    N = len(entries)
    df: dict[str, int] = {}
    ent_tokens: list[set[str]] = []
    for e in entries:
        toks = set(_tokens(e.haystack()))
        ent_tokens.append(toks)
        for t in toks & q_tokens:
            df[t] = df.get(t, 0) + 1
    for e, toks in zip(entries, ent_tokens):
        score = 0.0
        for t in q_tokens & toks:
            idf = math.log((N + 1) / (df.get(t, 0) + 0.5))   # rarer query terms weigh more
            score += max(idf, 0.0)
        e.score = round(score, 4)
    return entries


# ── embedding backend seam (optional; only used if a local encoder is passed) ────
def _embedding_rank(query: str, entries: list[Entry], embed_fn: Callable) -> list[Entry]:
    """`embed_fn(list[str]) -> list[vector]`. Cosine similarity, numpy if present, else stdlib."""
    vecs = embed_fn([query] + [e.haystack() for e in entries])
    qv, dvs = vecs[0], vecs[1:]
    for e, dv in zip(entries, dvs):
        e.score = round(_cosine(qv, dv), 4)
    return entries


def _cosine(a, b) -> float:
    try:
        import numpy as np
        a, b = np.asarray(a, float), np.asarray(b, float)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na and nb else 0.0
    except Exception:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0


# ── convenience: build the standard substrate from what the project already has ──
def build_default_substrate(db_path: str) -> Substrate:
    """Populate all four stores from the live registry + curated know-how + benchmark catalog."""
    from ..tools.variant import build_variant_registry
    from ..tools.skills import register_active_skills
    from .ask import _KNOW_HOW

    sub = Substrate(db_path)
    reg = build_variant_registry()
    register_active_skills(reg)
    sub.ingest_registry(reg)
    sub.ingest_know_how(list(_KNOW_HOW))
    sub.ingest("data_lake", [
        {"name": "clinvar_variant_summary", "description": "ClinVar variant_summary dump — "
         "germline clinical significance for millions of variants.", "ref": "benchmark/variant_summary.txt.gz"},
        {"name": "gnomad", "description": "gnomAD population allele frequencies + gene constraint (pLI/LOEUF).",
         "ref": "live:gnomad"},
        {"name": "hg38_reference", "description": "GRCh38 reference genome + GENCODE annotations.",
         "ref": "alphagenome/reference/hg38"},
    ])
    sub.ingest("gold", [
        {"name": "clinvar_10", "description": "10-variant labeled benchmark (CLNSIG ground truth) "
         "for leakage-free ACMG scoring.", "ref": "benchmark/vcfs/clinvar_10.vcf"},
        {"name": "clinvar_10_blinded", "description": "Same 10 variants with CLNSIG stripped — the "
         "blinded exam the classifier reasons over.", "ref": "benchmark/vcfs/clinvar_10_blinded_phylo.vcf"},
    ])
    return sub


__all__ = ["Substrate", "Entry", "STORES", "build_default_substrate"]


def main(argv=None) -> int:
    """Demo/inspect CLI:  python -m biomedical_executor.coscientist.substrate "<query>" [--store S]"""
    import argparse
    ap = argparse.ArgumentParser(description="Shared substrate (Phase 4.2) — unified retrieval")
    ap.add_argument("query", nargs="?", help="search across the four stores (omit to list store counts)")
    ap.add_argument("--store", choices=STORES, help="restrict to one store")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--db", default=str(_SBE_DEFAULT_DB))
    args = ap.parse_args(argv)

    sub = build_default_substrate(args.db)
    print(f"substrate: {args.db}   stores: {sub.counts()}\n")
    if not args.query:
        for e in sub.all_entries(args.store):
            print(f"  [{e.store:9s}] {e.name}: {e.description[:70]}")
        return 0
    hits = sub.search(args.query, k=args.k, store=args.store)
    print(f'query: "{args.query}"' + (f"  (store={args.store})" if args.store else ""))
    for e in hits:
        print(f"  {e.score:6.2f}  [{e.store:9s}] {e.name}: {e.description[:64]}")
    if not hits:
        print("  (no matches)")
    return 0


import sys as _sys
_SBE_DEFAULT_DB = Path(__file__).resolve().parents[2] / "outputs" / "substrate" / "substrate.sqlite"

if __name__ == "__main__":
    _sys.exit(main())
