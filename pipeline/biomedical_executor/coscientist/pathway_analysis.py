"""Local post-DE annotation and over-representation analysis.

No network service is called here.  Identifiers are resolved first through OptimusKG and then
through the checksum-verified Biomni ``gene_info.parquet`` mirror.  Pathways are read directly
from checksum-verified Biomni MSigDB Parquet resources (or a GMT when one is staged).  An
unavailable or unrecognised resource is a recorded limitation, never a fabricated enrichment.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from .lake import LakeCache


def _bh(pvalues: list[float]) -> list[float]:
    import numpy as np
    p = np.asarray(pvalues, dtype=float)
    if not len(p): return []
    order = np.argsort(p); adjusted = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    out = np.empty(len(p)); out[order] = adjusted
    return out.tolist()


def _find_verified_gmt() -> tuple[Path | None, dict[str, Any]]:
    lake = LakeCache()
    if not lake.available():
        return None, {"status": "unavailable", "reason": "BIOEXEC_LAKE is not available"}
    candidates = []
    for path in lake.lake_dir.rglob("*"):
        name = path.name.lower()
        if path.is_file() and (name.endswith(".gmt") or name.endswith(".gmt.gz")):
            score = sum(word in name for word in ("hallmark", "reactome", "go", "pathway", "msigdb"))
            candidates.append((-score, str(path), path))
    if not candidates:
        return None, {"status": "unavailable", "reason": "no compatible local pathway resource in Biomni lake"}
    path = sorted(candidates)[0][2]
    rel = str(path.relative_to(lake.lake_dir))
    expected = lake._manifest.get(rel)  # integrity manifest is the lake's public trust boundary
    if not expected:
        return None, {"status": "unavailable", "reason": f"pathway GMT is unmanifested: {path.name}"}
    from .lake import sha256_file
    if sha256_file(path) != expected[0]:
        return None, {"status": "unavailable", "reason": f"pathway GMT checksum mismatch: {path.name}"}
    return path, {"status": "available", "path": str(path), "sha256": expected[0], "bytes": path.stat().st_size}


def _verified_lake_files(prefix: str) -> list[tuple[Path, dict[str, Any]]]:
    """Return checksum-verified lake files whose names start with ``prefix``."""
    lake = LakeCache()
    if not lake.available():
        return []
    from .lake import sha256_file
    found = []
    for path in sorted(lake.lake_dir.glob(f"{prefix}*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(lake.lake_dir))
        expected = lake._manifest.get(rel)
        if expected and sha256_file(path) == expected[0]:
            found.append((path, {"path": str(path), "sha256": expected[0], "bytes": path.stat().st_size}))
    return found


def _as_symbols(value: Any) -> set[str]:
    """Normalise an individual gene-set cell without assuming the lake's exact schema."""
    import re
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        chunks = value
    else:
        chunks = re.split(r"[;,|\s]+", str(value))
    return {str(x).strip().upper() for x in chunks
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", str(x).strip() or "")}


def _lake_ensembl_symbols() -> tuple[dict[str, str], dict[str, Any]]:
    """Extract ENSG -> symbol mappings from the staged NCBI-style Biomni gene-info table.

    The table has changed column spelling between Biomni releases, so columns are detected from
    their names and Ensembl identifiers are also recovered from dbXrefs-like text fields.
    """
    files = _verified_lake_files("gene_info")
    if not files:
        return {}, {"status": "unavailable", "reason": "verified gene_info.parquet absent from Biomni lake"}
    import pandas as pd
    import re
    path, provenance = files[0]
    try:
        data = pd.read_parquet(path)
    except Exception as exc:
        return {}, {"status": "unavailable", "reason": f"could not read {path.name}: {type(exc).__name__}: {exc}"}
    lowered = {str(c).lower(): c for c in data.columns}
    symbol_col = next((c for key, c in lowered.items()
                       if key in {"symbol", "gene_symbol", "approved_symbol"}), None)
    if symbol_col is None:
        return {}, {"status": "unavailable", "reason": f"{path.name} has no recognized symbol column", "columns": list(map(str, data.columns))}
    ensembl_cols = [c for key, c in lowered.items() if "ensembl" in key or key in {"dbxrefs", "db_xrefs", "xref", "xrefs"}]
    mapping: dict[str, str] = {}
    for _, row in data.iterrows():
        symbol = str(row.get(symbol_col, "")).strip().upper()
        if not symbol or symbol == "-":
            continue
        for column in ensembl_cols:
            for ensg in re.findall(r"ENSG\d{11}", str(row.get(column, "")).upper()):
                mapping.setdefault(ensg, symbol)
    return mapping, {"status": "available", **provenance, "rows": int(len(data)),
                     "symbol_column": str(symbol_col), "mapped_ensembl_ids": len(mapping)}


def _read_lake_msigdb() -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Read Biomni MSigDB Parquet tables using structural column detection.

    Hallmark and curated collections are preferred because they provide interpretable cancer
    summaries without silently scanning an arbitrary unrelated lake file.
    """
    files = _verified_lake_files("msigdb_human_")
    preferred = [item for item in files if any(x in item[0].name.lower() for x in ("_h_hallmark", "_c2_curated", "_c5_ontology"))]
    files = preferred or files
    if not files:
        return {}, {"status": "unavailable", "reason": "no verified MSigDB Parquet resource in Biomni lake"}
    import pandas as pd
    terms: dict[str, set[str]] = {}
    used: list[dict[str, Any]] = []
    for path, provenance in files:
        try:
            data = pd.read_parquet(path)
        except Exception as exc:
            used.append({**provenance, "status": "unreadable", "reason": f"{type(exc).__name__}: {exc}"})
            continue
        cols = {str(c).lower(): c for c in data.columns}
        term_col = next((c for key, c in cols.items()
                         if key in {"gene_set", "gene_set_name", "pathway", "pathway_name", "term", "name"}
                         or "gene_set" in key or "pathway" in key), None)
        genes_col = next((c for key, c in cols.items()
                          if key in {"genes", "gene_symbols", "gene_symbol", "members", "member", "symbols"}
                          or "gene_symbol" in key or key.endswith("_genes")), None)
        if term_col is None or genes_col is None or term_col == genes_col:
            used.append({**provenance, "status": "unrecognized_schema", "columns": list(map(str, data.columns))})
            continue
        for term, genes in zip(data[term_col], data[genes_col]):
            name = str(term).strip()
            members = _as_symbols(genes)
            if name and members:
                terms.setdefault(name, set()).update(members)
        used.append({**provenance, "status": "available", "term_column": str(term_col),
                     "genes_column": str(genes_col), "rows": int(len(data))})
    if not terms:
        return {}, {"status": "unavailable", "reason": "MSigDB tables had no recognized term/gene-set schema", "files": used}
    return terms, {"status": "available", "files": used, "gene_sets": len(terms)}


def _read_gmt(path: Path) -> dict[str, set[str]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    terms: dict[str, set[str]] = {}
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3:
                genes = {x.upper() for x in fields[2:] if x.strip()}
                if genes: terms[fields[0]] = genes
    return terms


def _ora(query: set[str], background: set[str], terms: dict[str, set[str]]) -> list[dict[str, Any]]:
    from scipy.stats import hypergeom
    rows = []
    for term, members in terms.items():
        members &= background
        overlap = query & members
        if not overlap or len(members) < 3: continue
        pvalue = float(hypergeom.sf(len(overlap) - 1, len(background), len(members), len(query)))
        rows.append({"pathway": term, "overlap": len(overlap), "pathway_genes_in_background": len(members),
                     "query_genes": len(query), "background_genes": len(background), "pvalue": pvalue,
                     "overlap_genes": ";".join(sorted(overlap))})
    rows.sort(key=lambda x: x["pvalue"])
    for row, padj in zip(rows, _bh([r["pvalue"] for r in rows])): row["padj"] = padj
    return rows


def annotate_and_enrich(results_path: str | Path, *, kb, out_dir: str | Path) -> dict[str, Any]:
    """Annotate DE results and run local-only, direction-specific pathway enrichment."""
    import pandas as pd
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(results_path, sep="\t")
    if "gene" not in table or "log2FoldChange" not in table or "padj" not in table:
        return {"status": "unavailable", "reason": "DE table lacks gene/log2FoldChange/padj columns"}
    table["ensembl_id"] = table["gene"].astype(str).str.split(".").str[0]
    lake_map, mapping_resource = _lake_ensembl_symbols()
    # OptimusKG remains the first source because it supplies semantic graph context.  Biomni
    # gene_info fills identifiers absent from the deliberately compact KG node subset.
    table["gene_symbol"] = table["ensembl_id"].map(
        lambda x: (kb.symbol_for_ensembl(x) if kb else None) or lake_map.get(x))
    annotated = out / "deseq2_annotated_results.tsv"
    table.to_csv(annotated, sep="\t", index=False)
    mapped = table.dropna(subset=["gene_symbol"]).copy()
    mapped["gene_symbol"] = mapped["gene_symbol"].astype(str).str.upper()
    background = set(mapped["gene_symbol"])
    sig = mapped[mapped["padj"].fillna(1).astype(float) <= .05]
    up, down = set(sig.loc[sig["log2FoldChange"] > 0, "gene_symbol"]), set(sig.loc[sig["log2FoldChange"] < 0, "gene_symbol"])
    gmt, resource = _find_verified_gmt()
    terms: dict[str, set[str]] = {}
    if gmt is not None:
        terms = _read_gmt(gmt)
    else:
        terms, resource = _read_lake_msigdb()
    summary: dict[str, Any] = {"annotation": {"input_ensembl_ids": int(len(table)), "mapped_gene_symbols": int(len(background)),
                                               "unmapped_ensembl_ids": int(table["gene_symbol"].isna().sum()), "table": str(annotated),
                                               "mapping_resource": mapping_resource},
                               "pathway_resource": resource, "directions": {}}
    if not terms:
        (out / "pathway_enrichment.json").write_text(json.dumps(summary, indent=2))
        return summary
    for label, query in (("upregulated", up), ("downregulated", down)):
        rows = _ora(query, background, terms) if len(query) >= 3 else []
        path = out / f"pathway_{label}.tsv"
        pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
        summary["directions"][label] = {"query_genes": len(query), "tested_pathways": len(terms),
                                         "fdr_significant_pathways": sum(r["padj"] <= .05 for r in rows),
                                         "table": str(path)}
    (out / "pathway_enrichment.json").write_text(json.dumps(summary, indent=2))
    return summary
