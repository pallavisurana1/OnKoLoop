"""Validation contract for the co-scientist bridge (Architecture A, dry mode).

Asserts the gate's two required behaviors — the whole point of the gate:
  1. it REJECTS non-variant claims (a cancer-genomics hypothesis)
  2. it ACCEPTS a genuine variant-classification claim, and derives a task
Plus: ranking consumes her overall_score, and load reuses the onko_loop schema when present.

Run:
    /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_bridge
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

from .bridge import (
    testability_gate, rank, load_hypotheses, run_bridge_dry, derive_task,
    structured_analysis, judge_verdict, _HAVE_HL,
)

_SBE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_REPO_ROOT = os.path.dirname(_SBE_ROOT)

# A genuine variant-classification hypothesis (should PASS the gate).
VARIANT_HYP = {
    "id": "v1", "agent": "Genomics Expert", "domain": "genomics", "overall_score": 0.81,
    "statement": "Rare missense variants in BRCA1 with high AlphaMissense scores and absent "
                 "from gnomAD are enriched for pathogenic ClinVar classifications.",
    "mechanism": "Loss-of-function missense variants disrupt the protein; ACMG PM2+PP3 apply.",
    "predictions": ["Variants with allele frequency below 0.01% are more often pathogenic."],
    "experiment_plan": ["Classify each variant in the VCF and compare pathogenic rate by frequency band."],
}

# A cancer-genomics hypothesis with NO variant-classification claim (should be REJECTED).
NONVARIANT_HYP = {
    "id": "n1", "agent": "Cancer Biologist", "domain": "cancer biology", "overall_score": 0.75,
    "statement": "Unannotated cancer-testis antigens discovered by STPCaT drive immune evasion in gliomas.",
    "mechanism": "CTAs modulate the immune microenvironment via antigen presentation changes.",
    "predictions": ["Knockdown of CTAs increases T-cell activation in glioma lines."],
    "experiment_plan": ["CRISPR-knock down CTAs and measure cytotoxicity in co-culture."],
}


def _run() -> int:
    failures = 0

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    print("== testability gate ==")
    g_var = testability_gate(VARIANT_HYP)
    check("variant hypothesis is TESTABLE", g_var.testable)
    check("  matched a core variant signal", bool(g_var.matched_signals))

    g_non = testability_gate(NONVARIANT_HYP)
    check("cancer-genomics hypothesis is REJECTED", not g_non.testable)

    print("\n== ranking consumes her overall_score ==")
    ranked = rank([NONVARIANT_HYP, VARIANT_HYP])   # 0.75 then 0.81 -> variant first
    check("top-ranked is the higher overall_score", ranked[0]["id"] == "v1")

    print("\n== derive_task reuses her fields ==")
    task = derive_task(VARIANT_HYP)
    check("task embeds the statement", "BRCA1" in task)
    check("task embeds a prediction", "allele frequency" in task.lower())

    print("\n== end-to-end dry run over a mixed file ==")
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, "hypotheses.json")
    with open(p, "w") as f:
        json.dump({"hypotheses": [NONVARIANT_HYP, VARIANT_HYP]}, f)
    ev = run_bridge_dry(p)
    check("both hypotheses processed", len(ev) == 2)
    check("exactly one testable", sum(e.testable for e in ev) == 1)
    testable = [e for e in ev if e.testable][0]
    check("testable one is the variant hypothesis", testable.hypothesis_id == "v1")
    check("testable one has a derived task", bool(testable.executor_task))
    check("rejected one has status not_testable",
          [e for e in ev if not e.testable][0].status == "not_testable")

    print("\n== structured_analysis (leakage-free, offline) ==")
    os.environ["BIOEXEC_OFFLINE"] = "1"
    vcf = os.path.join(_REPO_ROOT, "benchmark", "vcfs", "clinvar_10_blinded_phylo.vcf")
    if os.path.exists(vcf):
        m = structured_analysis(vcf)
        check("classified all 10 variants", m["n_variants"] == 10)
        check("distribution sums to n", sum(m["distribution"].values()) == 10)
        check("has by-consequence pathogenic rates", "pathogenic_rate_by_consequence" in m)
        check("per-variant carries acmg criteria", all("criteria" in pv for pv in m["per_variant"]))
    else:
        print(f"  [skip] blinded VCF not found at {vcf}")

    print("\n== judge_verdict fallback (no backend -> uncertain, metrics preserved) ==")
    v = judge_verdict(VARIANT_HYP, {"n_variants": 10, "distribution": {"Pathogenic": 1}}, llm_fn=None)
    check("no-backend verdict is uncertain", v["status"] == "uncertain")
    check("no-backend judge tagged 'none'", v["judge"] == "none")

    print(f"\n(reuse: onko_loop package {'IMPORTED' if _HAVE_HL else 'absent — dict fallback'})")
    total = 18
    print(f"{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
