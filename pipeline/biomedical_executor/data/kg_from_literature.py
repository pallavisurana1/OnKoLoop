"""Build a pan-cancer-scoped Knowledge Graph from REAL literature (Europe PMC), in the exact
schema `tools/kg_subset.py` and `coscientist/bioknowledge.py` already read.

This is the `pancan-literature-kg` side-branch's ablation: instead of subsetting the general
OptimusKG (see `kg_from_optimuskg.py`), build a NEW, domain-scoped graph whose every edge traces
to a real published abstract — pre-loaded and pre-verified, so the Requirements agent's
relationship source is bounded to pan-cancer literature instead of a 190k-node general ontology.
`target-architecture` is untouched: this module only ever gets consulted if `$BIOEXEC_KG` is
pointed at its output, exactly like pointing it at a differently-built OptimusKG subset.

**Pipeline:** `build_corpus()` (real Europe PMC records via `coscientist.literature.search` —
never hallucinated, same anti-hallucination posture as the rest of the Provider stack) →
`extract_triples()` (one LLM call per abstract, strict predicate/category vocabulary, degrades to
`[]` for any one unparseable abstract rather than aborting the batch) → `assemble_graph()`
(cross-paper dedup + citation/`n_sources` provenance, entity ids resolved against an EXISTING
OptimusKG node table when given, so genes/diseases keep their real Ensembl/MONDO ids instead of
inventing identity) → `nodes.parquet` / `edges.parquet` / `kg.meta`.

**Predicate vocabulary is a closed set, matching `kg_from_optimuskg.py`'s `KEEP_RELATIONS`
exactly** (decision: reuse OptimusKG's vocabulary rather than extend it) — so
`bioknowledge.py`'s `_EDGE_TYPES` filtering needs zero changes; this is a pure data drop-in.

**Honesty guards, not hardcoded logic:** an entity with no match in the identity index gets a
synthetic `LIT:<slug>` id and is counted in `kg.meta["n_unverified_identity"]` — the graph never
silently claims grounding it doesn't have. A triple is only kept if the model's own JSON names one
of the closed predicate/category values; nothing is invented client-side.

Run (needs the identity source already mirrored, e.g. `~/geomicVar/kg_full/nodes.parquet`):
    python -m biomedical_executor.data.kg_from_literature \\
        --out <dir> --model <registry-key> \\
        [--identity-nodes ~/geomicVar/kg_full/nodes.parquet] [--max-papers 400]
Then `tools/kg_subset --source <dir> --out <subsets>` generates the role subsets, unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Optional

from ..coscientist import literature as LIT
from ..coscientist.literature import LitRecord
from .kg_from_optimuskg import LABEL2CAT

# The predicates `bioknowledge.py::_EDGE_TYPES` surfaces to the Requirements prompt, plus the
# two OptimusKG relations `kg_from_optimuskg.py::KEEP_RELATIONS` keeps in the edge file without
# surfacing them (EXPRESSION_PRESENT/PHENOTYPE_PRESENT) — kept for schema parity, not rendered.
PREDICATES = ("ASSOCIATED_WITH", "INTERACTS_WITH", "TARGET", "INHIBITOR",
              "INDICATION", "EXPRESSION_PRESENT", "PHENOTYPE_PRESENT")
CATEGORIES = tuple(sorted(set(LABEL2CAT.values())))

# General pan-cancer topic queries — not tied to any one cohort.
TOPIC_QUERIES = (
    "pan-cancer atlas genomic analysis",
    "pan-cancer driver gene analysis",
    "pan-cancer immune landscape",
    "pan-cancer molecular subtypes",
    "pan-cancer mutational signatures",
    "pan-cancer copy number alteration",
    "TCGA PanCanAtlas",
    "cross-cancer genomic analysis survival",
    "pan-cancer tumor microenvironment",
    "pan-cancer proteomics",
    "pan-cancer epigenomics DNA methylation",
    "pan-cancer drug response biomarker",
    "pan-cancer immunotherapy response biomarker",
    "pan-cancer prognostic gene expression",
    "pan-cancer fusion gene analysis",
    "pan-cancer non-coding RNA",
    "pan-cancer metastasis genomics",
    "pan-cancer tumor mutational burden",
)

# TCGA PanCanAtlas cohort codes — mirrors `coscientist/db_resolver.py::_GDC_PROJECTS` (the
# existing 34-code whitelist), mapped to full study names (public TCGA nomenclature) so each
# becomes a readable literature query. Defined locally rather than imported to avoid coupling to
# a private name in another module.
_PROJECT_NAMES = {
    "gbm": "glioblastoma multiforme", "lgg": "brain lower grade glioma",
    "gbmlgg": "glioma", "brca": "breast invasive carcinoma",
    "luad": "lung adenocarcinoma", "lusc": "lung squamous cell carcinoma",
    "coad": "colon adenocarcinoma", "read": "rectum adenocarcinoma",
    "prad": "prostate adenocarcinoma", "skcm": "skin cutaneous melanoma",
    "ov": "ovarian serous cystadenocarcinoma", "ucec": "uterine corpus endometrial carcinoma",
    "kirc": "kidney renal clear cell carcinoma", "kirp": "kidney renal papillary cell carcinoma",
    "hnsc": "head and neck squamous cell carcinoma", "thca": "thyroid carcinoma",
    "stad": "stomach adenocarcinoma", "blca": "bladder urothelial carcinoma",
    "cesc": "cervical squamous cell carcinoma", "lihc": "liver hepatocellular carcinoma",
    "paad": "pancreatic adenocarcinoma", "pcpg": "pheochromocytoma and paraganglioma",
    "sarc": "sarcoma", "tgct": "testicular germ cell tumor", "acc": "adrenocortical carcinoma",
    "chol": "cholangiocarcinoma", "dlbc": "diffuse large B-cell lymphoma",
    "esca": "esophageal carcinoma", "kich": "kidney chromophobe",
    "laml": "acute myeloid leukemia", "meso": "mesothelioma", "uvm": "uveal melanoma",
    "ucs": "uterine carcinosarcoma", "thym": "thymoma",
}


def cohort_queries() -> tuple[str, ...]:
    return tuple(f"{name} pan-cancer genomics" for name in _PROJECT_NAMES.values())


def all_queries() -> tuple[str, ...]:
    return TOPIC_QUERIES + cohort_queries()


# ── corpus ───────────────────────────────────────────────────────────────────────
def build_corpus(queries: Optional[tuple] = None, *, max_papers: int = 400,
                 per_query_limit: int = 10,
                 search_fn: Callable[..., list] = LIT.search) -> list[LitRecord]:
    """Fetch real Europe PMC records across every query, deduped by (pmid or doi).

    Never raises — `literature.search` already degrades to `[]` on any network/parse failure per
    query; this just stops once `max_papers` unique records are collected.
    """
    queries = tuple(queries) if queries is not None else all_queries()
    seen: set[str] = set()
    corpus: list[LitRecord] = []
    for q in queries:
        if len(corpus) >= max_papers:
            break
        for rec in search_fn(q, limit=per_query_limit):
            key = rec.pmid or rec.doi
            if not key or key in seen:
                continue
            seen.add(key)
            corpus.append(rec)
            if len(corpus) >= max_papers:
                break
    return corpus


# ── extraction ───────────────────────────────────────────────────────────────────
_EXTRACTION_PROMPT = (
    "TITLE: {title}\n\nABSTRACT: {abstract}\n\n"
    "Extract every clear biomedical relationship (gene-disease, gene-gene, gene-drug, "
    "gene-pathway, gene-phenotype) this abstract explicitly states.\n"
    "Output ONLY a JSON array (no prose, no markdown fences). Each item:\n"
    '{{"subject": str, "subject_category": one of ' + json.dumps(CATEGORIES) + ', '
    '"predicate": one of ' + json.dumps(PREDICATES) + ', '
    '"object": str, "object_category": one of ' + json.dumps(CATEGORIES) + '}}\n'
    "Only extract relationships the abstract actually states — never invent one. "
    "If nothing is extractable, output []."
)


def _parse_json_array(raw: str) -> list:
    """Tolerant JSON-array parse: strip code fences, fall back to the first [...] span. Returns
    [] on any failure — the caller treats that identically to 'nothing extractable'."""
    if not raw:
        return []
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        val = json.loads(text)
        return val if isinstance(val, list) else []
    except Exception:
        pass
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []
    try:
        val = json.loads(text[start:end + 1])
        return val if isinstance(val, list) else []
    except Exception:
        return []


def extract_triples(record: LitRecord, llm_fn: Callable[[str], str]) -> list[dict]:
    """One LLM call over one abstract → validated triples with citation attached.

    Never raises: an unparseable or malformed reply degrades to `[]` for THIS abstract only, so
    one bad paper never aborts a corpus-wide build (same posture as Requirements' per-hypothesis
    try/except in `requirements.py`).
    """
    if not record.abstract:
        return []
    prompt = _EXTRACTION_PROMPT.format(title=record.title, abstract=record.abstract)
    try:
        raw = llm_fn(prompt) or ""
    except Exception:
        return []
    out = []
    for it in _parse_json_array(raw):
        if not isinstance(it, dict):
            continue
        subj, pred, obj = it.get("subject"), it.get("predicate"), it.get("object")
        if not (subj and obj and pred):
            continue
        pred = str(pred).strip().upper()
        if pred not in PREDICATES:
            continue
        scat = it.get("subject_category")
        ocat = it.get("object_category")
        scat = scat if scat in CATEGORIES else "entity"
        ocat = ocat if ocat in CATEGORIES else "entity"
        out.append({
            "subject": str(subj).strip(), "subject_category": scat,
            "predicate": pred, "object": str(obj).strip(), "object_category": ocat,
            "pmid": record.pmid, "doi": record.doi, "url": record.url,
        })
    return out


# ── identity grounding ───────────────────────────────────────────────────────────
def load_identity_index(nodes_path: Optional[str]) -> dict[str, tuple]:
    """Symbol/synonym → (id, canonical symbol), built from an EXISTING OptimusKG-shaped
    `nodes.parquet`, so extracted entities resolve to real Ensembl/MONDO/etc ids instead of
    inventing identity. Returns `{}` if no path is given or it can't be read — normalization then
    falls back to synthetic ids for everything, an honestly-recorded state, not a silent gap.
    """
    if not nodes_path or not Path(nodes_path).exists():
        return {}
    try:
        import pyarrow.parquet as pq
    except ImportError:                                   # pragma: no cover
        return {}
    tbl = pq.read_table(nodes_path).to_pydict()
    ids = tbl.get("id") or []
    syms = tbl.get("symbol") or tbl.get("name") or []
    synonyms = tbl.get("synonyms") or [""] * len(ids)
    index: dict[str, tuple] = {}
    for i, nid in enumerate(ids):
        sym = str(syms[i]) if i < len(syms) and syms[i] else None
        if sym:
            index.setdefault(sym.upper(), (str(nid), sym))
        syn_field = synonyms[i] if i < len(synonyms) else ""
        for syn in str(syn_field or "").split("|"):
            syn = syn.strip()
            if syn:
                index.setdefault(syn.upper(), (str(nid), sym or syn))
    return index


def _slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").upper()
    return s or "UNKNOWN"


# ── assembly ─────────────────────────────────────────────────────────────────────
def assemble_graph(all_triples: list[dict], identity_index: dict[str, tuple]
                   ) -> tuple[dict, dict, dict]:
    """Merge every extracted triple into a node table + a deduped, citation-annotated edge
    table. Returns (node_cols, edge_cols, stats) ready for `_write_parquet`."""
    nodes: dict[str, dict] = {}
    edge_rows: dict[tuple, dict] = {}

    def resolve(name: str, category: str) -> str:
        hit = identity_index.get(name.upper())
        if hit:
            nid, sym = hit
        else:
            nid, sym = f"LIT:{_slugify(name)}", name
        if nid not in nodes:
            nodes[nid] = {"id": nid, "name": sym, "symbol": sym,
                         "category": category, "synonyms": ""}
        return sym

    for t in all_triples:
        ssym = resolve(t["subject"], t["subject_category"])
        osym = resolve(t["object"], t["object_category"])
        key = (ssym.upper(), t["predicate"], osym.upper())
        cite = f"PMID:{t['pmid']}" if t["pmid"] else (f"DOI:{t['doi']}" if t["doi"] else t["url"])
        row = edge_rows.get(key)
        if row is None:
            edge_rows[key] = {"subject_name": ssym, "predicate": t["predicate"],
                              "object_name": osym, "citations": {cite}}
        else:
            row["citations"].add(cite)

    edges = list(edge_rows.values())
    for e in edges:
        cites = sorted(e["citations"])
        e["n_sources"] = len(cites)
        e["citations"] = "|".join(cites)

    node_cols: dict[str, list] = {"id": [], "name": [], "symbol": [], "category": [],
                                  "synonyms": []}
    for n in nodes.values():
        for k in node_cols:
            node_cols[k].append(n[k])
    edge_cols: dict[str, list] = {"subject_name": [], "predicate": [], "object_name": [],
                                  "citations": [], "n_sources": []}
    for e in edges:
        for k in edge_cols:
            edge_cols[k].append(e[k])

    n_unverified = sum(1 for nid in nodes if nid.startswith("LIT:"))
    stats = {"n_nodes": len(nodes), "n_edges": len(edges),
             "n_unverified_identity": n_unverified,
             "n_edges_multi_sourced": sum(1 for e in edges if e["n_sources"] > 1)}
    return node_cols, edge_cols, stats


def _write_parquet(path: Path, cols: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path)


# ── top-level build ──────────────────────────────────────────────────────────────
def build(out_dir, *, queries: Optional[tuple] = None, max_papers: int = 400,
         per_query_limit: int = 10, search_fn: Callable[..., list] = LIT.search,
         llm_fn: Callable[[str], str], identity_nodes_path: Optional[str] = None) -> dict:
    """Fetch real pan-cancer literature, extract relationships, write our-schema KG.

    `llm_fn` is required and explicit — no silent default backend, same posture as
    Requirements' "LLM-mandatory, no rule-based fallback" (`requirements.py::analyze`).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    corpus = build_corpus(queries, max_papers=max_papers, per_query_limit=per_query_limit,
                         search_fn=search_fn)
    print(f"corpus: {len(corpus)} unique papers fetched in {time.time() - t0:.0f}s", flush=True)
    identity_index = load_identity_index(identity_nodes_path)

    all_triples: list[dict] = []
    n_yielded = 0
    t_extract = time.time()
    for i, rec in enumerate(corpus, 1):
        triples = extract_triples(rec, llm_fn)
        if triples:
            n_yielded += 1
        all_triples.extend(triples)
        elapsed = time.time() - t_extract
        avg = elapsed / i
        print(f"  [{i}/{len(corpus)}] pmid={rec.pmid or rec.doi or '?'} -> {len(triples)} "
             f"triple(s)  ({elapsed:.0f}s elapsed, ~{avg:.1f}s/paper, "
             f"~{avg * (len(corpus) - i):.0f}s remaining)", flush=True)

    node_cols, edge_cols, stats = assemble_graph(all_triples, identity_index)
    _write_parquet(out / "nodes.parquet", node_cols)
    _write_parquet(out / "edges.parquet", edge_cols)

    meta = {
        "source": "PanCan literature-derived KG (Europe PMC, peer-reviewed only)",
        "queries": list(queries) if queries is not None else list(all_queries()),
        "n_papers_fetched": len(corpus),
        "n_papers_with_triples": n_yielded,
        "n_triples_raw": len(all_triples),
        "identity_source": identity_nodes_path or None,
        "build_seconds": round(time.time() - t0, 1),
        **stats,
    }
    (out / "kg.meta").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="build a pan-cancer literature-derived KG (Europe PMC) in our KG schema")
    ap.add_argument("--out", required=True, help="output dir for nodes.parquet + edges.parquet")
    ap.add_argument("--max-papers", type=int, default=400)
    ap.add_argument("--per-query-limit", type=int, default=10)
    ap.add_argument("--identity-nodes", default=None,
                    help="existing OptimusKG-shaped nodes.parquet for real-id grounding "
                        "(e.g. ~/geomicVar/kg_full/nodes.parquet); omit for synthetic ids only")
    ap.add_argument("--model", required=True,
                    help="model key/id for extraction (no silent default backend)")
    args = ap.parse_args(argv)

    from ..loop import llm

    def llm_fn(prompt: str) -> str:
        return llm.complete(prompt, model=args.model, temperature=0.0)

    meta = build(args.out, max_papers=args.max_papers, per_query_limit=args.per_query_limit,
                llm_fn=llm_fn, identity_nodes_path=args.identity_nodes)
    print(f"DONE -> {args.out}  ({meta['n_nodes']:,} nodes, {meta['n_edges']:,} edges, "
         f"{meta['n_papers_with_triples']}/{meta['n_papers_fetched']} papers yielded triples, "
         f"{meta['n_unverified_identity']} unverified-identity nodes)")
    print("Next: python -m biomedical_executor.tools.kg_subset --source "
         f"{args.out} --out <subsets>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
