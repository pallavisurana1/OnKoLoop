"""Contract for the OptimusKG role subsets and identity resolution (HYP-32, HYP-33).

The load-bearing assertion is the LEAKAGE GUARD, made structural: the Executor's subset carries
NO relationship edges, so a run cannot read the association it is trying to establish out of the
graph — the same discipline as `query_clinvar` being off during reasoning. It is enforced by
what is written to disk (no `edges.parquet`), not by asking the code to behave, so the test
checks the FILE is absent and that `kg_resolve_id`/`kg_gene_set` expose identity but never an edge.

The rest: Requirements gets the full graph (edges present); the reader `bioknowledge` consumes a
subset; id resolution beats a guessed identifier; a missing KG degrades to found=False.

Needs pyarrow (present in the anaconda env). Skips cleanly if it is absent.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_kg
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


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
        print("  pyarrow absent — skipping KG subset tests (they need Parquet I/O)")
        print("\n1/1 passed")
        return 0

    from ..tools import kg_subset as KS

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_kg_"))

    # A tiny source KG: 3 gene nodes (with a gene_set membership) + relationship edges, one of
    # which is the ASSERTED association a test must not be able to read.
    source = tmp / "full"
    source.mkdir()
    nodes = {
        "id": ["ENSG_LDHC", "ENSG_HMX1", "ENSG_KIF3A"],
        "name": ["LDHC", "HMX1", "KIF3A"],
        "symbol": ["LDHC", "HMX1", "KIF3A"],
        "category": ["gene", "gene", "gene"],
        "synonyms": ["LDH-C|LDH3", "", ""],
        "gene_set": ["cancer_testis_antigen", "cancer_testis_antigen", "ciliary"],
    }
    edges = {
        "subject_name": ["LDHC", "HMX1"],
        "predicate": ["associated_with", "expressed_in"],
        "object_name": ["poor_survival", "eye"],
    }
    KS._write_parquet_dict(source / "nodes.parquet", nodes)
    KS._write_parquet_dict(source / "edges.parquet", edges)

    # ══ HYP-32 · build the three role subsets ═════════════════════════════════════════
    print("== HYP-32 · role subsets ==")
    out = tmp / "subsets"
    reports = KS.build_all(source, out)
    check("all three role subsets are built", set(reports) == set(KS.ROLE_SCOPES))

    req_dir = out / KS.ROLE_REQUIREMENTS
    exec_dir = out / KS.ROLE_EXECUTOR
    summ_dir = out / KS.ROLE_SUMMARIZER

    print("\n== HYP-32 · Requirements gets the FULL graph ==")
    check("Requirements subset has an edges.parquet", (req_dir / "edges.parquet").exists())
    check("  …with the relationship edges", reports[KS.ROLE_REQUIREMENTS].n_edges == 2)
    check("  …and all node columns", "gene_set" in reports[KS.ROLE_REQUIREMENTS].node_cols
          and "synonyms" in reports[KS.ROLE_REQUIREMENTS].node_cols)

    print("\n== HYP-32 · THE LEAKAGE GUARD — Executor has NO edges (by absence) ==")
    check("the Executor subset has NO edges.parquet FILE (structural, not a flag)",
          not (exec_dir / "edges.parquet").exists())
    check("  …and its report says identity-only", not reports[KS.ROLE_EXECUTOR].has_edges
          and reports[KS.ROLE_EXECUTOR].n_edges == 0)
    check("the Executor subset DOES keep identity columns (id/name/symbol)",
          (exec_dir / "nodes.parquet").exists()
          and "id" in reports[KS.ROLE_EXECUTOR].node_cols
          and "symbol" in reports[KS.ROLE_EXECUTOR].node_cols)
    check("  …and gene-set membership (a noun, allowed)",
          "gene_set" in reports[KS.ROLE_EXECUTOR].node_cols)
    # The meta sidecar records the scope so a mount is self-describing.
    import json
    meta = json.loads((exec_dir / "kg.meta").read_text())
    check("the Executor meta declares has_edges=False", meta["has_edges"] is False)

    print("\n== HYP-32 · Summarizer gets name lookup only ==")
    check("the Summarizer subset has no edges", not (summ_dir / "edges.parquet").exists())
    check("  …and only id+name columns",
          set(reports[KS.ROLE_SUMMARIZER].node_cols) <= {"id", "name"})

    print("\n== HYP-32 · a stale edges file is removed on rebuild (belt and braces) ==")
    # Plant a stale edges.parquet in the executor dir, then rebuild — it must be removed.
    KS._write_parquet_dict(exec_dir / "edges.parquet", edges)
    KS.build_subset(KS.ROLE_EXECUTOR, nodes, edges, exec_dir)
    check("a rebuild removes a stale edges.parquet from the Executor mount",
          not (exec_dir / "edges.parquet").exists())

    print("\n== HYP-32 · the reader consumes a subset ==")
    from . import bioknowledge as BK
    kb = BK.ParquetKnowledgeBase(req_dir)
    check("bioknowledge reads the Requirements subset", kb.available())
    check("  …and can traverse an edge (Requirements is allowed to)",
          any(e.object == "poor_survival" for e in kb.neighbors("LDHC")))
    kb_exec = BK.ParquetKnowledgeBase(exec_dir)
    check("the Executor subset loads its nodes", kb_exec.available())
    check("  …but exposes NO neighbours (no edge file to read)",
          kb_exec.neighbors("LDHC") == [])

    # ══ HYP-33 · Executor identity functions ══════════════════════════════════════════
    print("\n== HYP-33 · kg_resolve_id / kg_gene_set (identity only) ==")
    from ..tools import biomedical_tools as BT
    saved = os.environ.get("BIOEXEC_KG_EXEC")
    os.environ["BIOEXEC_KG_EXEC"] = str(exec_dir)
    try:
        r = BT.kg_resolve_id("LDHC")
        check("kg_resolve_id resolves a symbol to its stable id",
              r["found"] and r["id"] == "ENSG_LDHC")
        check("  …and its name/category", r["name"] == "LDHC" and r["category"] == "gene")
        check("kg_resolve_id resolves a SYNONYM to the canonical node",
              BT.kg_resolve_id("LDH-C")["id"] == "ENSG_LDHC")
        check("an unknown symbol -> found=False, not a crash",
              BT.kg_resolve_id("NOTAGENE")["found"] is False)

        gs = BT.kg_gene_set("cancer_testis_antigen")
        check("kg_gene_set expands a named set to its members",
              gs["found"] and set(gs["members"]) == {"LDHC", "HMX1"})
        check("  …and a non-member is excluded", "KIF3A" not in gs["members"])
        check("an unknown gene set -> found=False", BT.kg_gene_set("nonsense")["found"] is False)

        print("\n== HYP-33 · the Executor functions expose NO relationship ==")
        # There is no kg_neighbors / kg_edge in the bundle — identity only. Assert the leakage
        # guard at the API surface: the only KG functions are identity, and neither returns an
        # asserted edge like 'associated_with poor_survival'.
        src = Path(BT.__file__).read_text()
        check("the bundle exposes kg_resolve_id + kg_gene_set only (no kg_neighbors/kg_edge)",
              "def kg_resolve_id" in src and "def kg_gene_set" in src
              and "def kg_neighbors" not in src and "def kg_edges" not in src)
        check("kg_resolve_id's return carries no edge/relationship field",
              set(BT.kg_resolve_id("LDHC")) == {"symbol", "id", "name", "category", "found"})
        check("no Executor KG function can surface the asserted association",
              "poor_survival" not in str(BT.kg_resolve_id("LDHC"))
              and "poor_survival" not in str(BT.kg_gene_set("cancer_testis_antigen")))

        print("\n== HYP-33 · absent KG degrades, never crashes ==")
        os.environ.pop("BIOEXEC_KG_EXEC", None)
        os.environ.pop("BIOEXEC_KG", None)
        check("no KG configured -> kg_resolve_id found=False",
              BT.kg_resolve_id("LDHC")["found"] is False)
        check("no KG configured -> kg_gene_set found=False",
              BT.kg_gene_set("cancer_testis_antigen")["found"] is False)
    finally:
        if saved is not None:
            os.environ["BIOEXEC_KG_EXEC"] = saved
        else:
            os.environ.pop("BIOEXEC_KG_EXEC", None)

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
