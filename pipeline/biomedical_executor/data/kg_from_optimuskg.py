"""Adapt OptimusKG → our `ParquetKnowledgeBase` schema (the KG producer for M6).

OptimusKG (`mims-harvard/optimuskg`, Harvard Dataverse DVN/IYNGEV, CC-BY-4.0) ships the graph
as `id / label / properties`-JSON Parquet: 190,531 nodes / 21.8M edges from 18 ontologies. Our
reader (`coscientist/bioknowledge.ParquetKnowledgeBase`) and subset generator (`tools/kg_subset`)
expect `nodes.parquet` (id/name/symbol/category/synonyms) + `edges.parquet`
(subject_name/predicate/object_name). This converts one to the other.

Two deliberate scope choices:
  * **Nodes: the full 190k.** This is what powers identity resolution — `kg_resolve_id("LDHC")`
    → `ENSG00000166796` (a real Ensembl id, the grounding that fixes the "…789 vs …796" class).
    Cheap to load, so it is complete.
  * **Edges: a bounded gene-centric slice** (default 120k). The naive in-memory reader cannot
    hold 21.8M `Edge` objects; a real slice of the highest-value relations
    (ASSOCIATED_WITH / EXPRESSION_PRESENT / INTERACTS_WITH / INDICATION / PHENOTYPE_PRESENT,
    gene as subject) is enough to demonstrate Requirements grounding. Lifting this cap is a
    reader change (DuckDB/lazy Parquet), not a data change — the full graph is on disk.

Run (needs `optimuskg` + `polars` + `pyarrow`):
    OPTIMUSKG_CACHE_DIR=<cache> python -m biomedical_executor.data.kg_from_optimuskg \
        --out <dir> [--edge-cap 120000]
Then `tools/kg_subset --source <dir> --out <subsets>` generates the role subsets.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# OptimusKG label → a human-readable category for our node schema.
LABEL2CAT = {"GEN": "gene", "DIS": "disease", "BPO": "biological_process", "PHE": "phenotype",
             "DRG": "drug", "ANA": "anatomy", "MFN": "molecular_function",
             "CCO": "cellular_component", "PWY": "pathway", "EXP": "experiment"}

# The relations worth keeping in the bounded edge slice — the ones Requirements grounds on.
KEEP_RELATIONS = {"ASSOCIATED_WITH", "EXPRESSION_PRESENT", "INTERACTS_WITH", "INDICATION",
                  "PHENOTYPE_PRESENT"}


def _field(props: str, key: str):
    try:
        return json.loads(props).get(key)
    except Exception:
        return None


def _synonyms(props: str) -> str:
    try:
        d = json.loads(props)
        s = (d.get("symbol_synonyms") or []) + (d.get("synonyms") or [])
        return "|".join(str(x) for x in s[:12])
    except Exception:
        return ""


def build(out_dir: str | Path, *, edge_cap: int = 120000) -> dict:
    """Download OptimusKG (cached) and write our-schema nodes + a bounded edge slice."""
    import polars as pl
    import optimuskg
    import requests
    import requests.sessions

    # Harvard Dataverse blocks the default python-requests User-Agent. Patch the name as
    # bound in requests.sessions, not requests.utils, since that's what Session() reads.
    requests.sessions.default_headers = lambda: requests.structures.CaseInsensitiveDict(
        {"User-Agent": "OnKoLoop-kg-fetch/1.0", "Accept": "*/*", "Connection": "keep-alive"})

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    nodes, edges = optimuskg.load_graph()
    print(f"loaded {nodes.height:,} nodes / {edges.height:,} edges in {time.time() - t:.0f}s",
          flush=True)

    sym = nodes["properties"].map_elements(
        lambda p: _field(p, "symbol") or _field(p, "name"), return_dtype=pl.Utf8)
    syn = nodes["properties"].map_elements(_synonyms, return_dtype=pl.Utf8)
    node_tbl = pl.DataFrame({
        "id": nodes["id"],
        "name": sym.fill_null(nodes["id"]),          # reader keys by name → the symbol
        "symbol": sym.fill_null(nodes["id"]),
        "category": nodes["label"].replace_strict(LABEL2CAT, default="entity"),
        "synonyms": syn.fill_null(""),
    })
    node_tbl.write_parquet(out / "nodes.parquet")
    print(f"wrote nodes.parquet: {node_tbl.height:,}", flush=True)

    id2sym = dict(zip(node_tbl["id"].to_list(), node_tbl["symbol"].to_list()))
    id2cat = dict(zip(nodes["id"].to_list(), nodes["label"].to_list()))
    e = edges.filter(pl.col("relation").is_in(list(KEEP_RELATIONS)))
    e = e.with_columns(pl.col("from").replace_strict(id2cat, default="").alias("_fcat"))
    e = e.filter(pl.col("_fcat") == "GEN").head(edge_cap)
    edge_tbl = pl.DataFrame({
        "subject_name": e["from"].replace_strict(id2sym, default=None),
        "predicate": e["relation"],
        "object_name": e["to"].replace_strict(id2sym, default=None),
    }).drop_nulls()
    edge_tbl.write_parquet(out / "edges.parquet")
    print(f"wrote edges.parquet: {edge_tbl.height:,} (gene-centric slice of {edges.height:,})",
          flush=True)

    meta = {"source": "OptimusKG v1 (Harvard Dataverse DVN/IYNGEV, CC-BY-4.0)",
            "n_nodes": node_tbl.height, "n_edges_full": edges.height,
            "n_edges_slice": edge_tbl.height, "edge_cap": edge_cap,
            "note": "nodes full; edges are a gene-centric slice (naive reader cannot hold 21.8M)"}
    (out / "kg.meta").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="adapt OptimusKG → our KG schema (M6)")
    ap.add_argument("--out", required=True, help="output dir for nodes.parquet + edges.parquet")
    ap.add_argument("--edge-cap", type=int, default=120000,
                    help="max gene-centric edges to keep (default 120000)")
    args = ap.parse_args(argv)
    try:
        import optimuskg  # noqa: F401
        import polars  # noqa: F401
    except ImportError as e:
        print(f"error: needs the optimuskg client + polars ({e}). "
              f"pip install optimuskg polars pyarrow", file=sys.stderr)
        return 2
    meta = build(args.out, edge_cap=args.edge_cap)
    print(f"DONE -> {args.out}  ({meta['n_nodes']:,} nodes, {meta['n_edges_slice']:,} edges)")
    print("Next: python -m biomedical_executor.tools.kg_subset --source "
          f"{args.out} --out <subsets>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
