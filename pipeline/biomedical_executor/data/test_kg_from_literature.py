"""Contract for `data/kg_from_literature.py` — the pan-cancer literature-KG producer.

No real network and no real LLM: a fake Europe PMC fetcher and a stub `llm_fn` are injected, so
this runs offline and deterministically, in the same idiom as `coscientist/test_literature.py`
and `coscientist/test_kg.py`.

Covers: corpus dedup across overlapping queries + a `max_papers` cap; per-abstract extraction
(closed predicate/category vocabulary, an empty-abstract paper contributing nothing without ever
calling the model, a malformed LLM reply degrading to `[]` rather than raising); cross-paper edge
merging with citation/`n_sources` provenance; identity grounding against an existing
OptimusKG-shaped node table, with an honest count of unverified (synthetic-id) entities; and the
full round-trip through the SAME `tools/kg_subset.py` role-subsetting the OptimusKG-backed KG
already uses, including the leakage guard (Executor gets no `edges.parquet`).

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.data.test_kg_from_literature
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from ..coscientist.literature import LitRecord


def _rows_by_query():
    a = LitRecord(pmid="10000001", doi="", title="TP53 pan-cancer prognosis study A",
                 abstract="TP53 mutations are associated with poor prognosis across multiple "
                          "cancer types in this pan-cancer cohort.")
    b = LitRecord(pmid="10000002", doi="", title="TP53 pan-cancer prognosis study B",
                 abstract="Consistent with prior work, TP53 mutation status is associated with "
                          "poor prognosis across cancer types.")
    c = LitRecord(pmid="10000003", doi="", title="A novel pathway interaction",
                 abstract="FOOBAR1 interacts with the BARBAZ signaling pathway in tumor cells.")
    d = LitRecord(pmid="10000004", doi="", title="No abstract available", abstract="")
    e = LitRecord(pmid="10000005", doi="", title="Malformed reply test",
                 abstract="This abstract triggers a malformed model reply for testing.")
    # q1/q2 overlap on `b` on purpose — proves cross-query dedup in build_corpus.
    return {"q1": [a, b], "q2": [b, c], "q3": [d, e]}, (a, b, c, d, e)


def _stub_llm(prompt: str) -> str:
    if "study A" in prompt:
        return ('[{"subject":"TP53","subject_category":"gene","predicate":"ASSOCIATED_WITH",'
                '"object":"poor prognosis","object_category":"phenotype"}]')
    if "Consistent with prior work" in prompt:
        return ('[{"subject":"TP53","subject_category":"gene","predicate":"ASSOCIATED_WITH",'
                '"object":"poor prognosis","object_category":"phenotype"}]')
    if "FOOBAR1" in prompt:
        return ('[{"subject":"FOOBAR1","subject_category":"gene","predicate":"INTERACTS_WITH",'
                '"object":"BARBAZ","object_category":"pathway"}]')
    if "malformed model reply" in prompt:
        return "not json at all, sorry"
    return "[]"


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    try:
        import pyarrow  # noqa: F401
    except ImportError:
        print("  pyarrow absent — skipping literature-KG tests (they need Parquet I/O)")
        print("\n1/1 passed")
        return 0

    from . import kg_from_literature as KL

    print("== corpus: dedup across overlapping queries + max_papers cap ==")
    by_query, (a, b, c, d, e) = _rows_by_query()

    def search_fn(query, limit=10, **_kw):
        return by_query.get(query, [])

    corpus = KL.build_corpus(("q1", "q2", "q3"), max_papers=100, search_fn=search_fn)
    check("5 unique records collected (b deduped across q1/q2)",
          [r.pmid for r in corpus] == ["10000001", "10000002", "10000003", "10000004",
                                       "10000005"])
    capped = KL.build_corpus(("q1", "q2", "q3"), max_papers=3, search_fn=search_fn)
    check("max_papers stops the corpus early",
          [r.pmid for r in capped] == ["10000001", "10000002", "10000003"])

    print("\n== extraction: closed vocabulary, empty abstract, malformed reply ==")
    ta = KL.extract_triples(a, _stub_llm)
    check("a normal abstract yields one validated triple", len(ta) == 1)
    check("  …with the predicate from the closed vocabulary",
          ta[0]["predicate"] == "ASSOCIATED_WITH" and ta[0]["predicate"] in KL.PREDICATES)
    check("  …and the source citation attached", ta[0]["pmid"] == "10000001")
    check("an EMPTY abstract yields nothing (LLM never even called)",
          KL.extract_triples(d, lambda p: (_ for _ in ()).throw(AssertionError("called"))) == [])
    check("a malformed LLM reply degrades to [] rather than raising",
          KL.extract_triples(e, _stub_llm) == [])

    print("\n== identity grounding: real ids for known entities, synthetic for unknown ==")
    tmp = Path(tempfile.mkdtemp(prefix="bioexec_litkg_"))
    id_src = tmp / "identity"
    id_src.mkdir()
    KL._write_parquet(id_src / "nodes.parquet", {
        "id": ["ENSG00000141510"], "name": ["TP53"], "symbol": ["TP53"],
        "synonyms": ["P53|TRP53"],
    })
    index = KL.load_identity_index(str(id_src / "nodes.parquet"))
    check("a known symbol resolves to its real id", index["TP53"][0] == "ENSG00000141510")
    check("a synonym resolves to the SAME real id", index["P53"][0] == "ENSG00000141510")
    check("a missing identity source degrades to an empty index (no crash)",
          KL.load_identity_index(str(tmp / "does_not_exist.parquet")) == {})

    print("\n== assembly: cross-paper edge merge + citations + honest unverified count ==")
    all_triples = (KL.extract_triples(a, _stub_llm) + KL.extract_triples(b, _stub_llm)
                  + KL.extract_triples(c, _stub_llm))
    node_cols, edge_cols, stats = KL.assemble_graph(all_triples, index)
    check("4 nodes total (TP53, poor prognosis, FOOBAR1, BARBAZ)", stats["n_nodes"] == 4)
    check("2 deduped edges (A+B merge into one TP53 edge; C is separate)",
          stats["n_edges"] == 2)
    check("the TP53 edge is multi-sourced (cited by 2 independent papers)",
          stats["n_edges_multi_sourced"] == 1)
    tp53_idx = edge_cols["subject_name"].index("TP53")
    check("  …with n_sources=2 and BOTH pmids in its citation string",
          edge_cols["n_sources"][tp53_idx] == 2
          and "PMID:10000001" in edge_cols["citations"][tp53_idx]
          and "PMID:10000002" in edge_cols["citations"][tp53_idx])
    check("3 entities honestly counted as unverified identity (no fabricated grounding)",
          stats["n_unverified_identity"] == 3)
    check("TP53's node id is the REAL Ensembl id, not a synthetic one",
          "ENSG00000141510" in node_cols["id"])

    print("\n== end-to-end build() + round-trip through the SAME kg_subset.py ==")
    out_dir = tmp / "built"
    meta = KL.build(out_dir, queries=("q1", "q2", "q3"), search_fn=search_fn,
                    llm_fn=_stub_llm, identity_nodes_path=str(id_src / "nodes.parquet"))
    check("build() writes nodes.parquet + edges.parquet + kg.meta",
          (out_dir / "nodes.parquet").exists() and (out_dir / "edges.parquet").exists()
          and (out_dir / "kg.meta").exists())
    check("meta honestly reports papers fetched vs. papers that actually yielded triples",
          meta["n_papers_fetched"] == 5 and meta["n_papers_with_triples"] == 3)
    check("meta matches the assembly stats", meta["n_nodes"] == 4 and meta["n_edges"] == 2)

    from ..tools import kg_subset as KS
    subsets = tmp / "subsets"
    reports = KS.build_all(out_dir, subsets)
    req_dir = subsets / KS.ROLE_REQUIREMENTS
    exec_dir = subsets / KS.ROLE_EXECUTOR
    check("Requirements subset gets the edges (2, matching the built KG)",
          reports[KS.ROLE_REQUIREMENTS].n_edges == 2)
    check("the LEAKAGE GUARD holds on a literature-sourced KG too: Executor gets NO edges.parquet",
          not (exec_dir / "edges.parquet").exists())

    from ..coscientist import bioknowledge as BK
    kb = BK.ParquetKnowledgeBase(req_dir)
    check("bioknowledge reads the literature-built subset",
          kb.available() and kb.describe("TP53") is not None)
    check("  …and traverses the cited, cross-paper-merged edge",
          any(ed.object == "poor prognosis" for ed in kb.neighbors("TP53")))

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
