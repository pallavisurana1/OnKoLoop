"""Regression tests for harness fixes found in the pair4 validation run.

  python -m biomedical_executor.coscientist.test_harness_fixes
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "generator"))

from . import onko_report as O
from .gene_resolve import is_non_gene, resolve_genes
from .summarizer import _unsupported_numbers

_fail = 0


def check(name: str, ok: bool) -> None:
    global _fail
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    _fail += 0 if ok else 1


print("== report text cleaner must not eat '<...>' statistics ==")
txt = "AUC <0.65\n### 2. next hypothesis\n- **Data validation:** PROVISION_FAILED\nr>0.6"
out = O._clean_report_text(txt, preserve_newlines=True)
check("header between < and > survives", "### 2. next hypothesis" in out)
check("executor line survives", "PROVISION_FAILED" in out)
check("real tags still stripped", O._clean_report_text("a <b>x</b> <br/> y") == "a x y")

print("== PROVISION_FAILED renders an executor block ==")
md = "\n".join(O._executor_md({"id": "ab", "status": "provision_failed", "unmet": ["Duke matrix"]}))
check("verdict word shown", "PROVISION_FAILED" in md and "Duke matrix" in md)

print("== gene stop-list ==")
check("non-genes flagged", all(is_non_gene(t) for t in ["TME", "NSCLC", "AUC", "CALGB", "CIBERSORT", "M2"]))
check("real genes pass", not any(is_non_gene(t) for t in ["CD3E", "FOXP3", "TP53", "GZMB", "ITGAX"]))
rep = resolve_genes(["TME", "AUC", "CD3E"], llm_fn=None)
check("stop-listed terms rejected even without a model", {"TME", "AUC"} <= set(rep.rejected))

print("== narrative number check ==")
roll = {"n_hypotheses": 2, "n_tested": 2, "gene_funnel": {"proposed": 12}}
check("'twelve hypotheses' rejected", _unsupported_numbers("All twelve hypotheses were flagged", roll) != [])
check("correct counts accepted", _unsupported_numbers("2 hypotheses tested; 12 genes proposed", roll) == [])

print("== public-data gate ==")
from onko_loop.public_data_gate import assess, penalty
bad = {"decisive_test": "Collect fresh tumor samples from a prospective cohort and perform RNA-seq and IHC",
       "experiment_plan": [], "statement": "x"}
ok = {"decisive_test": "Fit Cox models on TCGA-LUAD expression and clinical survival after ssGSEA immune scoring",
      "experiment_plan": ["Download TCGA-LUAD from GDC"], "statement": "x"}
own = {"decisive_test": "Re-analyse the original training cohort samples", "experiment_plan": [], "statement": "survival"}
check("new collection blocked", assess(bad)["route"] == "needs_new_collection")
check("TCGA test passes", assess(ok)["passed"] and "tcga" in assess(ok)["public_resources"])
check("paper's own cohort blocked", assess(own)["route"] == "needs_paper_cohort")
check("penalty only when failed", penalty(assess(bad)) > 0 and penalty(assess(ok)) == 0 and penalty(None) == 0)

print(f"\n{'ALL PASSED' if not _fail else str(_fail) + ' FAILED'}")
sys.exit(1 if _fail else 0)
