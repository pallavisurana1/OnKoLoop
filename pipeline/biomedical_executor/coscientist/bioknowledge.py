"""BioKnowledge Base — offline biomedical grounding for the requirements agent.

The requirements agent reasons with no data access, which means it cannot tell a gene from a
cell line: it proposed `U87`, `GBM`, `MTT` and `GLASS` as gene symbols, and Ensembl later
rejected `ERK`. A local knowledge base lets it check candidates and see what a gene *is*
before deciding what data would test a claim about it — without opening a socket.

**Backed by OptimusKG** (Zitnik Lab, Harvard Dataverse DOI 10.7910/DVN/IYNGEV): 190,531 nodes
and 21.8M edges over 65 sources, distributed as Apache Parquet. We stage a *subset* — see
`tools/kg_subset.py` — because the full graph is far more than a requirements agent needs and
we would rather mirror 100 MB than 20 GB.

**Read with pyarrow, not the `optimuskg` client.** Parquet is the contract; the client is a
download convenience that would add a runtime dependency inside the sealed agent. `polars` is
used opportunistically when present.

**Firewall.** This module is imported by `requirements.py` and by nothing else. A KG-derived
expression prior reaching `analysis.judge` would let the pipeline grade its own prior — the
same shape as the `clinvar_echo` leak this project already fixed once. Every KB-derived line
in a trace is stamped `[PRIOR — excluded from verdict]`.

Absent KG is a supported state, not an error: `load_kb` returns a `NullKnowledgeBase` and the
requirements artifact records that it ran without grounding.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

PRIOR_STAMP = "[PRIOR — excluded from verdict]"

# Relation types surfaced as priors, in OptimusKG's native vocabulary, most-informative first.
# EXPRESSION_PRESENT/ABSENT are deliberately EXCLUDED: they are bulk (hundreds per gene) AND they
# are exactly what an expression executor measures — a KG expression prior reaching the reasoning
# would prime the very verdict the firewall protects. Disease association, interaction and drug
# edges are the relationships the requirements agent actually benefits from.
_EDGE_TYPES = ("ASSOCIATED_WITH", "INTERACTS_WITH", "TARGET", "INHIBITOR")
_EDGE_PRIORITY = {r: i for i, r in enumerate(_EDGE_TYPES)}


@dataclass
class Edge:
    subject: str
    predicate: str
    object: str

    def render(self) -> str:
        return f"{self.subject} –{self.predicate}→ {self.object}"


@runtime_checkable
class BioKnowledgeBase(Protocol):
    def available(self) -> bool: ...
    def describe(self, symbol: str) -> Optional[dict]: ...
    def symbol_for_ensembl(self, ensembl_id: str) -> Optional[str]: ...
    def neighbors(self, symbol: str, edge_types=None, limit: int = 25) -> list[Edge]: ...
    def context_block(self, genes: list[str]) -> str: ...
    def annotate(self, req) -> None: ...
    def provenance(self) -> dict: ...


class NullKnowledgeBase:
    """No KG staged. Every method degrades to a no-op, and the absence is recorded."""

    reason: str

    def __init__(self, reason: str = "no knowledge base staged"):
        self.reason = reason

    def available(self) -> bool:
        return False

    def describe(self, symbol: str) -> Optional[dict]:
        return None

    def symbol_for_ensembl(self, ensembl_id: str) -> Optional[str]:
        return None

    def neighbors(self, symbol: str, edge_types=None, limit: int = 25) -> list[Edge]:
        return []

    def context_block(self, genes: list[str]) -> str:
        return ""

    def annotate(self, req) -> None:
        # Say so in the artifact rather than leaving a silent gap. A reader comparing two runs
        # needs to know which one had grounding.
        note = (f"bioknowledge: ABSENT ({self.reason}) — requirements produced without KG "
                f"grounding. This is the fallback path, not an error.")
        if hasattr(req, "kb_notes") and note not in req.kb_notes:
            req.kb_notes.append(note)

    def provenance(self) -> dict:
        return {"available": False, "reason": self.reason}


class ParquetKnowledgeBase:
    """A staged Parquet subset of a biomedical knowledge graph, read locally.

    Expects a directory containing `nodes.parquet`, `edges.parquet` and a `.meta` sidecar
    written by `tools/kg_subset.py`. Touches only local files, so it stays clean under
    `netguard.no_data_network`.
    """

    def __init__(self, root: Path, meta: Optional[dict] = None):
        self.root = Path(root)
        self.meta = meta or {}
        self._nodes: Optional[dict[str, dict]] = None
        self._edges: Optional[dict[str, list[Edge]]] = None
        self._id2sym: dict[str, str] = {}       # ENSG…/MONDO…/UBERON… -> readable name
        self._sym2id: dict[str, str] = {}       # SYMBOL -> node id (to query the full graph)
        # The full 21.8M-edge graph, queried lazily by gene id. The staged subset is a truncated
        # slice that misses most genes' edges; pointing here gives ANY gene its real relationships.
        self._full_edges = os.environ.get("BIOEXEC_KG_EDGES") or (
            str(self.root.parent.parent / "optimuskg_data" / "doi_10_7910_DVN_IYNGEV" / "2.0"
                / "edges.parquet"))
        self._edge_dataset = None               # pyarrow dataset, opened on first neighbor query
        self._lazy_cache: dict[str, list[Edge]] = {}

    # ── loading ────────────────────────────────────────────────────────────────
    def _load(self) -> None:
        if self._nodes is not None:
            return
        self._nodes, self._edges = {}, {}
        try:
            import pyarrow.parquet as pq
        except ImportError:                                  # pragma: no cover
            return
        npath, epath = self.root / "nodes.parquet", self.root / "edges.parquet"
        if npath.exists():
            tbl = pq.read_table(npath).to_pydict()
            names = tbl.get("name") or tbl.get("symbol") or []
            ids = tbl.get("id") or []
            syms = tbl.get("symbol") or names
            for i, sym in enumerate(names):
                key = str(sym).upper()
                self._nodes[key] = {k: (v[i] if i < len(v) else None)
                                    for k, v in tbl.items()}
                nid = str(ids[i]) if i < len(ids) else ""
                if nid:
                    self._id2sym[nid] = str(syms[i] or sym) if i < len(syms) else str(sym)
                    s = str(syms[i] or sym) if i < len(syms) else str(sym)
                    if s:
                        self._sym2id[s.upper()] = nid
        # In-memory subset edges (fallback when the full graph is not staged).
        if epath.exists():
            tbl = pq.read_table(epath).to_pydict()
            subs = tbl.get("subject_name") or tbl.get("subject") or []
            preds = tbl.get("predicate") or []
            objs = tbl.get("object_name") or tbl.get("object") or []
            for i in range(len(subs)):
                s = str(subs[i]).upper()
                e = Edge(str(subs[i]), str(preds[i]) if i < len(preds) else "related_to",
                         str(objs[i]) if i < len(objs) else "")
                self._edges.setdefault(s, []).append(e)

    def _lazy_neighbors(self, symbol: str, limit: int) -> Optional[list[Edge]]:
        """Query the FULL edge graph for one gene's informative relationships. None if the full
        graph is unavailable (caller falls back to the in-memory subset)."""
        if not self._full_edges or not Path(self._full_edges).exists():
            return None
        gid = self._sym2id.get(symbol.upper())
        if not gid:
            return []
        if symbol.upper() in self._lazy_cache:
            return self._lazy_cache[symbol.upper()][:limit]
        try:
            import pyarrow.dataset as ds
            if self._edge_dataset is None:
                self._edge_dataset = ds.dataset(self._full_edges, format="parquet")
            tbl = self._edge_dataset.to_table(
                filter=(ds.field("from") == gid) | (ds.field("to") == gid),
                columns=["from", "to", "relation"])
        except Exception:
            return None
        d = tbl.to_pydict()
        rows = list(zip(d["from"], d["to"], d["relation"]))
        # informative relations only, most-useful first (disease > interaction > drug)
        rows = [r for r in rows if str(r[2]).upper() in _EDGE_PRIORITY]
        rows.sort(key=lambda r: _EDGE_PRIORITY.get(str(r[2]).upper(), 99))
        out, seen = [], set()
        for frm, to, rel in rows:
            other = to if str(frm) == gid else frm
            osym = self._id2sym.get(str(other), str(other))
            key = (str(rel), osym)
            if key in seen:
                continue
            seen.add(key)
            out.append(Edge(symbol, str(rel), osym))
        self._lazy_cache[symbol.upper()] = out
        return out[:limit]

    def available(self) -> bool:
        self._load()
        return bool(self._nodes)

    def describe(self, symbol: str) -> Optional[dict]:
        self._load()
        return (self._nodes or {}).get(symbol.upper())

    def symbol_for_ensembl(self, ensembl_id: str) -> Optional[str]:
        """Resolve a versionless Ensembl gene ID from the locally staged KG nodes."""
        self._load()
        return self._id2sym.get(str(ensembl_id).split(".", 1)[0])

    def neighbors(self, symbol: str, edge_types=None, limit: int = 25) -> list[Edge]:
        self._load()
        lazy = self._lazy_neighbors(symbol, limit)      # full graph first
        if lazy is not None:
            if edge_types:
                want = {t.upper() for t in edge_types}
                lazy = [e for e in lazy if e.predicate.upper() in want]
            return lazy[:limit]
        edges = (self._edges or {}).get(symbol.upper(), [])   # in-memory subset fallback
        if edge_types:
            want = {t.upper() for t in edge_types}
            edges = [e for e in edges if e.predicate.upper() in want]
        return edges[:limit]

    # ── use ────────────────────────────────────────────────────────────────────
    def context_block(self, genes: list[str]) -> str:
        """Rendered for the requirements prompt — the result of QUERYING OptimusKG for each
        entity's relationships. Prefixed so the model treats it as a prior, not evidence."""
        if not self.available() or not genes:
            return ""
        lines = [f"\nKNOWN BIOLOGY — queried from OptimusKG {PRIOR_STAMP}",
                 "Context only — it must not be treated as evidence for or against the claim."]
        for g in genes[:8]:
            node = self.describe(g)
            if node is None:
                lines.append(f"  {g}: not present in the knowledge graph")
                continue
            cat = node.get("category") or node.get("type") or "entity"
            rels = self.neighbors(g, _EDGE_TYPES, limit=6)
            lines.append(f"  {g} [{cat}]" + ("" if rels else "  (no informative relationships)"))
            for e in rels:
                lines.append(f"    {e.render()}")
        return "\n".join(lines)

    def annotate(self, req) -> None:
        """Partition candidate symbols and attach notes. Never edits the triage decision.

        Confirmation here is a HINT, not authority: Ensembl remains the adjudicator in the
        Provisioner. A KG miss must not drop a real gene — the subset is partial by design.
        """
        if not self.available():
            return
        genes = list(getattr(req, "genes", []) or [])
        confirmed = [g for g in genes if self.describe(g) is not None]
        if hasattr(req, "genes_kb_confirmed"):
            req.genes_kb_confirmed = confirmed
        unknown = [g for g in genes if g not in confirmed]
        if hasattr(req, "kb_notes"):
            req.kb_notes.append(
                f"bioknowledge: {len(confirmed)}/{len(genes)} candidate symbols present in "
                f"the KG {PRIOR_STAMP}")
            if confirmed:
                req.kb_notes.append(f"  confirmed: {', '.join(confirmed)}")
            if unknown:
                req.kb_notes.append(
                    f"  not in KG (still submitted to Ensembl — the subset is partial): "
                    f"{', '.join(unknown)}")
            for g in confirmed[:4]:
                for e in self.neighbors(g, _EDGE_TYPES, limit=2):
                    req.kb_notes.append(f"  {e.render()} {PRIOR_STAMP}")

    def provenance(self) -> dict:
        self._load()
        return {"available": bool(self._nodes), "root": str(self.root),
                "n_nodes": len(self._nodes or {}), "n_edges": sum(
                    len(v) for v in (self._edges or {}).values()), **self.meta}


def load_kb(path: Optional[str] = None) -> BioKnowledgeBase:
    """Load the staged KG subset. Returns NullKnowledgeBase on ANY failure — never raises.

    A requirements agent that crashes because a knowledge base is missing is worse than one
    that reasons without it, so every failure path degrades rather than propagates.
    """
    root = path or os.environ.get("BIOEXEC_KG")
    if not root:
        return NullKnowledgeBase("BIOEXEC_KG not set")
    p = Path(root)
    if not p.exists():
        return NullKnowledgeBase(f"no knowledge base at {p}")
    meta: dict[str, Any] = {}
    meta_file = p / "kg.meta"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text())
        except Exception:
            meta = {"meta_error": "sidecar unreadable"}
    try:
        kb = ParquetKnowledgeBase(p, meta)
        if not kb.available():
            return NullKnowledgeBase(f"knowledge base at {p} has no readable nodes")
        return kb
    except Exception as e:                                    # pragma: no cover
        return NullKnowledgeBase(f"{type(e).__name__}: {e}")
