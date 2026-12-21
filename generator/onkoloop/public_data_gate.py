"""Public-data feasibility gate.

OnKoLoop validates a paper's claims against INDEPENDENT, publicly available data, never by
re-running the paper's own cohort. A hypothesis whose decisive test needs new sample collection,
a wet-lab assay, a trial, or the paper's own (often controlled or unavailable) cohort cannot be
executed by the executor: it only ends as PROVISION_FAILED / NOT_ASSESSABLE and teaches nothing.

This gate is deterministic (no model call). It reads the decisive test, experiment plan and
analysis contract and reports:
  route   public_data | needs_new_collection | needs_paper_cohort
  passed  True only for public_data
  public_resources  catalogue entries the test could plausibly run on
It annotates and ranks; it never deletes a hypothesis.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List

# What the executor/resolver can actually stage or fetch. Keep in step with the data lake / resolvers.
PUBLIC_CATALOGUE: List[Dict[str, Any]] = [
    {"id": "tcga", "name": "TCGA via GDC (expression, mutation, CNV, methylation, clinical survival)",
     "any": [r"\btcga\b", r"\bgdc\b", r"\bsurvival\b", r"\brecurrence\b", r"\bprognos", r"\bcox\b",
             r"\bkaplan", r"\bhazard", r"\bdeconvol", r"\bimmune (cell )?infiltrat", r"\bcibersort",
             r"\bxcell\b", r"\bssgsea\b", r"\bgsea\b", r"\bsignature\b", r"\bmetagene\b"]},
    {"id": "geo", "name": "GEO/ArrayExpress public cohorts with outcome (independent of the paper)",
     "any": [r"\bgeo\b", r"\bmicroarray", r"\bindependent cohort", r"\bvalidation cohort", r"\bbatch",
             r"\bcross[- ]platform", r"\bcombat\b", r"\bmeta[- ]analysis"]},
    {"id": "cptac", "name": "CPTAC proteogenomics", "any": [r"\bcptac\b", r"\bproteom", r"\bphospho"]},
    {"id": "depmap", "name": "DepMap / CCLE / GDSC / CTRP cell-line dependency and drug response",
     "any": [r"\bdepmap\b", r"\bccle\b", r"\bgdsc\b", r"\bctrp\b", r"\bcrispr screen", r"\bdependenc",
             r"\bdrug (sensitivity|response)", r"\bic50\b.*\b(public|ccle|gdsc)\b"]},
    {"id": "gtex", "name": "GTEx normal-tissue expression", "any": [r"\bgtex\b", r"\bnormal tissue\b"]},
    {"id": "clinvar", "name": "ClinVar / gnomAD / dbSNP variants", "any": [r"\bclinvar\b", r"\bgnomad\b", r"\bvariant\b"]},
    {"id": "msigdb", "name": "MSigDB / Reactome / KEGG pathways", "any": [r"\bmsigdb\b", r"\bpathway\b", r"\bgene set\b"]},
]

# Needs something that does not exist yet: a prospective cohort, a bench assay, a trial.
_NEW_COLLECTION = re.compile(
    r"\b(prospective(ly)?|fresh[- ]frozen|newly (collected|recruited)|collect(ing)? (new|fresh|additional)|"
    r"recruit|enrol+ing|randomi[sz]ed|phase[- ]?(i{1,3}|[123])\b|clinical trial|in[- ]vitro|cell[- ]line[s]? derived|"
    r"primary (cell )?cultures?|xenograft|knock(out|down)|crispr (editing|knock)|sirna|"
    r"immunohistochemistry|\bihc\b|flow cytometry|multiplex (if|ihc|immuno)|ffpe blocks|"
    r"wet[- ]lab|bench|patient[- ]derived|organoid|western blot|qpcr|rt-pcr|biopsy|"
    r"single[- ]cell rna[- ]seq(uencing)? (of|on) (new|fresh|collected))", re.I)

# Needs the paper's own cohort / controlled data rather than an independent one.
_PAPER_COHORT = re.compile(
    r"\b(original|paper'?s?|authors'?|published|same|training) (training |validation |study )?(cohort|dataset|data set|samples|patients)\b|"
    r"\bsupplementary (data|tables?|material)s? (of|from) the (paper|study|publication)\b|"
    r"\b(duke|acosog|calgb)\b", re.I)

_NEGATED_PAPER = re.compile(r"\b(independent|public|external|tcga|geo)\b", re.I)


def _hyp_get(h: Any, name: str, default: Any = "") -> Any:
    return h.get(name, default) if isinstance(h, dict) else getattr(h, name, default)


def _flatten(*parts: Any) -> str:
    out: List[str] = []
    for p in parts:
        if p is None:
            continue
        if isinstance(p, dict):
            out.append(_flatten(*p.values()))
        elif isinstance(p, (list, tuple, set)):
            out.append(_flatten(*p))
        else:
            out.append(str(p))
    return " ".join(out)


def assess(h: Any, extra_cohort_names: Iterable[str] = ()) -> Dict[str, Any]:
    """Classify how a hypothesis's decisive test could be executed."""
    contract = _hyp_get(h, "analysis_contract", {}) or {}
    # The test itself: decisive test + experiment plan + contract. Future directions are NOT the test.
    test_text = _flatten(_hyp_get(h, "decisive_test"), _hyp_get(h, "experiment_plan", []),
                         contract.get("required_modalities"), contract.get("required_metadata"),
                         contract.get("minimum_requirements"), contract.get("question"))
    topic_text = " ".join([test_text, str(_hyp_get(h, "statement")), str(_hyp_get(h, "scope"))])
    issues: List[str] = []

    new_hits = sorted({m.group(0).lower() for m in _NEW_COLLECTION.finditer(test_text)})
    cohort_hits = [m.group(0).lower() for m in _PAPER_COHORT.finditer(test_text)]
    for name in extra_cohort_names:
        if name and re.search(r"\b" + re.escape(name) + r"\b", test_text, re.I):
            cohort_hits.append(name.lower())
    cohort_hits = sorted(set(cohort_hits))

    resources = [r for r in PUBLIC_CATALOGUE if any(re.search(p, topic_text, re.I) for p in r["any"])]

    if new_hits:
        route = "needs_new_collection"
        issues.append("Decisive test requires data that does not exist yet (" + ", ".join(new_hits[:5]) +
                      "). Rewrite it to run on public data (e.g. TCGA/GEO/CPTAC/DepMap).")
    elif cohort_hits and not _NEGATED_PAPER.search(test_text):
        route = "needs_paper_cohort"
        issues.append("Decisive test relies on the paper's own cohort (" + ", ".join(cohort_hits[:5]) +
                      "). Validation must use independent public data.")
    elif not resources:
        route = "needs_new_collection"
        issues.append("No public resource in the catalogue matches this test; it cannot be provisioned.")
    else:
        route = "public_data"
    return {"passed": route == "public_data", "route": route,
            "public_resources": [r["id"] for r in resources], "issues": issues}


def penalty(gate: Dict[str, Any] | None, amount: float = 0.30) -> float:
    """Ranking penalty for hypotheses the executor cannot run on public data (0 when passed/unknown)."""
    if not gate or gate.get("passed") is not False:
        return 0.0
    return amount


PROMPT_BLOCK = """\
- Public-data rule: OnKoLoop validates against INDEPENDENT public data, never the paper's own cohort and never new sample collection. The decisive_test and analysis_contract must be runnable on public resources such as TCGA/GDC (expression + clinical survival), GEO series, CPTAC, DepMap/CCLE/GDSC, GTEx or ClinVar, and must name which one. Put prospective cohorts, trials and bench assays only in future_directions.
"""
