"""Reduction of a validated local differential-expression result bundle."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .result_contract import AnalysisResult


def reduce_de(stage: dict[str, Any]) -> AnalysisResult:
    outputs, groups = stage.get("outputs") or {}, stage.get("group_counts") or {}
    path = next((Path(p) for name, p in outputs.items() if "result" in name.lower()), None)
    rows = list(csv.DictReader(path.open(errors="replace"), delimiter="\t")) if path and path.exists() else []
    def number(row, *names):
        for name in names:
            for key, value in row.items():
                if key.lower() == name.lower():
                    try: return float(value)
                    except (TypeError, ValueError): return None
        return None
    significant = [row for row in rows if (number(row, "padj", "FDR", "adj.P.Val") or 1) <= .05]
    gene_key = next((key for key in (rows[0].keys() if rows else []) if key.lower() in {"gene", "geneid", "gene_id", "id"}), "")
    ranked = sorted(significant, key=lambda row: number(row, "log2FoldChange", "log2FC", "logFC") or 0)
    def render(items): return [{"gene": row.get(gene_key, ""), "log2fc": number(row, "log2FoldChange", "log2FC", "logFC"), "padj": number(row, "padj", "FDR", "adj.P.Val")} for row in items]
    return AnalysisResult(analysis="differential_expression", status="completed" if stage.get("ok") else "failed",
                          groups={k: int(v) for k, v in groups.items() if isinstance(v, (int, float))},
                          statistics={"genes_tested": len(rows), "fdr_threshold": .05, "fdr_significant": len(significant),
                                      "top_upregulated": render(ranked[-20:][::-1]), "top_downregulated": render(ranked[:20])},
                          tables=list(outputs.values()), provenance=stage.get("manifest", {}),
                          errors=[] if stage.get("ok") else [str(stage.get("reason", "unknown local skill failure"))])
