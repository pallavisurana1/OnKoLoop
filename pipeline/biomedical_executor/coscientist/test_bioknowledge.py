"""Tests for the BioKnowledge Base — degradation, offline-ness, and the leakage firewall.

The firewall test is the important one. A KG-derived expression prior reaching the judge would
let the pipeline grade its own prior: it would "confirm" that ABCB9 is testis-restricted using
the same knowledge base that told it so. That is structurally identical to the `clinvar_echo`
leak this project already found and fixed, and it would be much harder to spot the second time
because the prior arrives as helpful context rather than as an answer lookup.

The graceful-degradation tests matter almost as much: the KG is a 21.8M-edge external
dependency, and a requirements agent that crashes without it is worse than one that reasons
without it.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from .bioknowledge import (Edge, NullKnowledgeBase, ParquetKnowledgeBase, PRIOR_STAMP,
                           load_kb)
from .resources import ResourceRequest

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


def _write_kg(root: Path) -> None:
    """A tiny two-gene KG in the shape kg_subset.py produces."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"name": ["ABCB9", "HMX1"],
                             "category": ["gene", "gene"],
                             "id": ["ENSG00000150967", "ENSG00000215612"]}),
                   root / "nodes.parquet")
    pq.write_table(pa.table({"subject_name": ["ABCB9", "ABCB9", "HMX1"],
                             "predicate": ["expressed_in", "associated_with", "expressed_in"],
                             "object_name": ["testis", "glioma", "testis"]}),
                   root / "edges.parquet")
    (root / "kg.meta").write_text(json.dumps({"version": "test-v1", "doi": "10.7910/TEST"}))


def _run() -> int:
    # ── graceful degradation: every absent-KG path returns Null, never raises ───
    check("no path and no env -> NullKnowledgeBase",
          isinstance(load_kb(None), NullKnowledgeBase))
    check("a nonexistent path -> NullKnowledgeBase",
          isinstance(load_kb("/nonexistent/kg/path"), NullKnowledgeBase))
    with tempfile.TemporaryDirectory() as td:
        check("an empty directory -> NullKnowledgeBase",
              isinstance(load_kb(td), NullKnowledgeBase))

    null = NullKnowledgeBase("test reason")
    check("null KB reports unavailable", null.available() is False)
    check("null KB describe returns None", null.describe("ABCB9") is None)
    check("null KB neighbors returns empty", null.neighbors("ABCB9") == [])
    check("null KB context_block is empty (nothing enters the prompt)",
          null.context_block(["ABCB9"]) == "")

    req = ResourceRequest(hypothesis_id="h", statement="s", genes=["ABCB9"])
    null.annotate(req)
    check("an ABSENT KB is RECORDED, not silent", any("ABSENT" in n for n in req.kb_notes),
          str(req.kb_notes))
    check("the absence note says it is a fallback, not an error",
          any("not an error" in n for n in req.kb_notes))
    check("an absent KB does not invent confirmations", req.genes_kb_confirmed == [])

    # ── a real staged KG ───────────────────────────────────────────────────────
    try:
        import pyarrow  # noqa: F401
        have_pa = True
    except ImportError:
        have_pa = False

    if not have_pa:
        print("  (skipped Parquet KG tests — pyarrow not installed)")
    else:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_kg(root)
            kb = load_kb(str(root))
            check("a staged KG loads", kb.available() is True)
            check("…and is a ParquetKnowledgeBase", isinstance(kb, ParquetKnowledgeBase))
            check("describe finds a staged gene", (kb.describe("ABCB9") or {}).get("category")
                  == "gene")
            check("describe is case-insensitive", kb.describe("abcb9") is not None)
            check("describe returns None for an absent gene", kb.describe("NOTAGENE") is None)

            edges = kb.neighbors("ABCB9")
            check("neighbors returns the staged edges", len(edges) == 2, str(edges))
            check("edge types filter", [e.object for e in
                                        kb.neighbors("ABCB9", ("expressed_in",))] == ["testis"])
            check("limit is honoured", len(kb.neighbors("ABCB9", limit=1)) == 1)

            block = kb.context_block(["ABCB9", "NOTAGENE"])
            check("context_block stamps everything as a PRIOR", PRIOR_STAMP in block)
            check("context_block warns it is not evidence", "not be treated as evidence" in block)
            check("context_block reports a miss honestly",
                  "NOTAGENE: not present" in block, block[:200])

            req2 = ResourceRequest(hypothesis_id="h", statement="s",
                                   genes=["ABCB9", "HMX1", "ERK"])
            kb.annotate(req2)
            check("KB confirms the genes it knows",
                  sorted(req2.genes_kb_confirmed) == ["ABCB9", "HMX1"],
                  str(req2.genes_kb_confirmed))
            check("a KG miss is NOT dropped — Ensembl still adjudicates",
                  any("still submitted to Ensembl" in n for n in req2.kb_notes),
                  str(req2.kb_notes))
            check("annotate does not mutate the candidate gene list",
                  req2.genes == ["ABCB9", "HMX1", "ERK"])
            check("every KB note carries the PRIOR stamp where it makes a claim",
                  any(PRIOR_STAMP in n for n in req2.kb_notes))

            prov = kb.provenance()
            check("provenance reports node/edge counts",
                  prov["n_nodes"] == 2 and prov["n_edges"] == 3, str(prov))
            check("provenance carries the sidecar version", prov.get("version") == "test-v1")

            # ── OFFLINE: the KB must produce zero sockets ──────────────────────
            from .netguard import no_data_network
            kb2 = load_kb(str(root))
            with no_data_network(strict=True) as report:
                kb2.available()
                kb2.describe("ABCB9")
                kb2.neighbors("ABCB9")
                kb2.context_block(["ABCB9"])
            check("the KB opens NO sockets — it stays clean under the guard",
                  report.clean and not report.attempts, report.summary())

    # ── the leakage firewall: the KG is a PRIOR for REQUIREMENTS, never for the VERDICT ──
    here = Path(__file__).parent
    # The verdict module must never see the KG — a "known biology" prior could bias the
    # supported/refuted call, defeating leakage-freeness.
    judge_src = (here / "analysis.py").read_text()
    check("analysis.py (the verdict) does NOT import bioknowledge (KG must not reach the judge)",
          "bioknowledge" not in judge_src,
          "analysis.py references bioknowledge — a KG prior could reach the verdict")
    # Requirements is the KG's home.
    reqs = (here / "requirements.py").read_text()
    check("requirements.py consumes the KG", "bioknowledge" in reqs or "load_kb" in reqs)
    # demo_pipeline may load the KG, but ONLY to hand it to Requirements (kb=), never the judge.
    dp = (here / "demo_pipeline.py").read_text()
    check("demo_pipeline loads the KG and passes it to Requirements (kb=)",
          "load_kb" in dp and "kb=kb" in dp)

    print(f"\n{_total - _failures}/{_total} passed"
          + ("" if not _failures else f"  — {_failures} FAILURE(S)"))
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(_run())
