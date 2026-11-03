"""Paper claim ledger and deterministic comparison-card checks.

The generator must not treat a manuscript as undifferentiated prose.  It first records
the claims that alternatives are allowed to challenge, extend, or qualify.  Passage IDs
and scope are retained so a later agent cannot silently turn an association in one cohort
into a causal, pan-cancer conclusion.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List

from .llm import BaseLLM, extract_json


_PLACEHOLDER_RE = re.compile(
    r"(?:\b(?:XYZ|TBD|TODO)\b|\b(?:unknown|unspecified)\s+(?:gene|protein|variant)\b|"
    r"\b(?:gene|protein|variant|transcription\s+factor|factor)\s+X\b|"
    r"\brsX{3,}\b|<[^>]{1,80}>)",
    re.IGNORECASE,
)


CLAIM_PROMPT = """Extract a conservative claim ledger from this oncology paper.
Cover central results AND substantive claims, mechanisms, caveats, and proposed concepts in
the Discussion.  A claim is something a reader could compare with independent literature or
test with data; do not extract background facts or generic future-work language.

For each item, return the exact or faithful short claim, claim_type
(association|mechanism|causal_effect|biomarker|therapeutic_response|methodological|limitation),
scope (cancer, population, model, assay, condition), entities, direction, caveat, and a short
verbatim supporting excerpt from the supplied paper. Include source_pages as a list of page
numbers and source_section when they are available in the context. Mark whether it is a paper finding,
paper interpretation, or discussion proposal.  Never infer certainty beyond its excerpt.

PAPER SECTIONS:
{paper_context}

Return JSON exactly:
{{"claims":[{{"claim":"...","claim_type":"...","scope":"...","entities":["..."],
"direction":"...","status":"finding|interpretation|proposal|limitation",
"excerpt":"...","caveat":"..."}}]}}"""


@dataclass
class SourceClaim:
    id: str
    claim: str
    claim_type: str = "association"
    scope: str = "not specified in source"
    entities: List[str] = field(default_factory=list)
    direction: str = "not specified"
    status: str = "interpretation"
    excerpt: str = ""
    caveat: str = ""
    source_pages: List[int] = field(default_factory=list)
    source_section: str = ""
    literature_records: List[Dict[str, str]] = field(default_factory=list)
    literature_query: str = ""
    literature_status: str = "not requested"
    literature_assessment: str = "not assessed"
    literature_caveat: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clean_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        value = [value] if value else []
    return [str(x).strip() for x in value if str(x).strip()][:12]


def _fallback_claims(paper_context: str, limit: int) -> List[SourceClaim]:
    """Conservative no-model fallback, deliberately labelled as such.

    It extracts candidate result/discussion sentences but does not manufacture mechanisms.
    """
    sentences = re.split(r"(?<=[.!?])\s+", paper_context.replace("\n", " "))
    cues = ("we show", "we found", "we find", "suggest", "associated", "correlat",
            "drives", "promotes", "inhibits", "predict", "limitation", "however")
    chosen = [s.strip() for s in sentences if len(s.split()) >= 8 and any(c in s.lower() for c in cues)]
    if not chosen:
        chosen = [s.strip() for s in sentences if len(s.split()) >= 12]
    return [SourceClaim(id=f"C{i + 1}", claim=s[:500], excerpt=s[:650],
                        status="fallback_excerpt", caveat="Extracted without an LLM; review before scientific use.")
            for i, s in enumerate(chosen[:limit])]


def extract_claims(paper_context: str, *, llm: BaseLLM, cfg: Dict[str, Any]) -> List[SourceClaim]:
    settings = cfg.get("claim_ledger", {})
    limit = max(1, int(settings.get("max_claims", 10)))
    try:
        raw = llm.generate(CLAIM_PROMPT.format(paper_context=paper_context[:18000]),
                           system="You are a precise oncology evidence extractor. Return JSON only.",
                           model_role="reasoning", json_mode=True)
        obj = extract_json(raw)
        rows = obj.get("claims", []) if isinstance(obj, dict) else []
        claims: List[SourceClaim] = []
        for row in rows[:limit]:
            if not isinstance(row, dict):
                continue
            text = str(row.get("claim", "")).strip()
            excerpt = str(row.get("excerpt", "")).strip()
            if len(text) < 20 or len(excerpt) < 12:
                continue
            claims.append(SourceClaim(
                id=f"C{len(claims) + 1}", claim=text[:600],
                claim_type=str(row.get("claim_type", "association"))[:80],
                scope=str(row.get("scope", "not specified in source"))[:350],
                entities=_clean_list(row.get("entities")), direction=str(row.get("direction", "not specified"))[:250],
                status=str(row.get("status", "interpretation"))[:80], excerpt=excerpt[:800],
                caveat=str(row.get("caveat", ""))[:500],
                source_pages=[int(page) for page in row.get("source_pages", [])
                              if str(page).isdigit()][:20],
                source_section=str(row.get("source_section", ""))[:120],
            ))
        if claims:
            return claims
    except Exception:
        pass
    return _fallback_claims(paper_context, limit)


def ledger_context(claims: Iterable[SourceClaim]) -> str:
    """Compact, explicit evidence context for proposal agents."""
    return json.dumps([c.to_dict() for c in claims], indent=2)[:12000]


def validate_comparison(hypothesis: Any, claims: Iterable[SourceClaim]) -> Dict[str, Any]:
    """Deterministic quality gate; flags are auditable rather than hidden score changes."""
    claims = list(claims)
    known = {c.id for c in claims}
    source_ids = [str(x) for x in getattr(hypothesis, "source_claim_ids", [])]
    issues: List[str] = []
    fatal_issues: List[str] = []
    if not source_ids or not any(x in known for x in source_ids):
        fatal_issues.append("[FATAL] No valid source_claim_id links this proposal to a paper claim.")
    if len(str(getattr(hypothesis, "shared_observation", "")).split()) < 5:
        issues.append("Missing shared observation that both explanations address.")
    if len(str(getattr(hypothesis, "null_confounder", "")).split()) < 5:
        issues.append("Missing plausible null/confounder explanation.")
    if len(str(getattr(hypothesis, "discriminating_prediction", "")).split()) < 8:
        fatal_issues.append("[FATAL] Missing discriminating prediction between paper and competing claims.")
    if len(str(getattr(hypothesis, "decisive_test", "")).split()) < 10:
        fatal_issues.append("[FATAL] Missing decisive test with comparator/control/readout/failure condition.")
    scope = str(getattr(hypothesis, "scope", ""))
    if len(scope.split()) < 2:
        fatal_issues.append("[FATAL] Scope (cohort/model/condition) is not specified.")
    test = str(getattr(hypothesis, "decisive_test", "")).lower()
    if test and not any(x in test for x in ("control", "compar", "versus", "vs", "rescue", "matched")):
        issues.append("Decisive test does not name a comparator or control.")
    source_text = " ".join(c.claim.lower() for c in claims if c.id in source_ids)
    candidate = str(getattr(hypothesis, "statement", "")).lower()
    source_tokens = set(re.findall(r"[a-z]{5,}", source_text))
    candidate_tokens = set(re.findall(r"[a-z]{5,}", candidate))
    if len(source_tokens) >= 4 and len(candidate_tokens) >= 4 and len(source_tokens & candidate_tokens) / len(candidate_tokens) > .88:
        issues.append("Competing claim largely restates the source claim.")
    audit_fields = (
        "statement", "alternative", "mechanism", "shared_observation", "null_confounder",
        "discriminating_prediction", "decisive_test", "predictions", "experiment_plan",
    )
    audit_text = " ".join(
        " ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value or "")
        for value in (getattr(hypothesis, name, "") for name in audit_fields)
    )
    placeholders = sorted(set(m.group(0) for m in _PLACEHOLDER_RE.finditer(audit_text)))
    if placeholders:
        fatal_issues.append(
            "[FATAL] Placeholder entity/value in scientific hypothesis: "
            + ", ".join(placeholders[:5]))

    # Fatal issues are appended exactly once so downstream selection can exclude proposals
    # which are merely topical but are not auditable comparisons with the source paper.

    # A model may propose a quantitative decision threshold, but it must not quietly present an
    # invented effect size as if the paper reported it.  Keep this as an auditable warning rather
    # than a fatal error: a clearly labelled prospective threshold can be scientifically useful.
    proposed_folds = set(re.findall(r"\b\d+(?:\.\d+)?\s*(?:-|×|x)?fold\b", audit_text, re.I))
    source_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", source_text))
    unsupported_folds = [fold for fold in proposed_folds
                         if not any(num in source_numbers for num in re.findall(r"\d+(?:\.\d+)?", fold))]
    if unsupported_folds:
        issues.append("Model-proposed quantitative fold threshold is not present in the linked "
                      "source claim; label it as a prospective decision rule, not a paper result: "
                      + ", ".join(sorted(unsupported_folds)))
    issues.extend(fatal_issues)
    return {
        "passed": not issues,
        "fatal": bool(fatal_issues),
        "issue_count": len(issues),
        "issues": issues,
        "valid_source_claim_ids": [x for x in source_ids if x in known],
    }


_LITERATURE_CHECK_PROMPT = """Assess whether these independent Europe PMC abstracts bear on
ONE source-paper claim. This is literature context, not a verdict that the claim is true.
Return supports, contradicts, mixed, or insufficient; state the most important limitation.
Do not use background plausibility. Base the answer only on the supplied abstracts.

SOURCE CLAIM: {claim}
RECORDS: {records}

Return JSON exactly: {{"assessment":"supports|contradicts|mixed|insufficient","caveat":"..."}}"""


def _record_is_relevant(claim: SourceClaim, record: Dict[str, str]) -> bool:
    """Conservative lexical guard before an abstract is shown to the classifier.

    Europe PMC may return a record for one generic word in a long mechanistic claim.  Require
    either an exact named entity/identifier or overlap on two non-generic scientific terms.
    This is deliberately a relevance filter, never an evidence-strength classifier.
    """
    record_text = " ".join(str(record.get(k, "")) for k in
                           ("source", "text", "title", "abstractText", "abstract")).lower()
    if not record_text.strip():
        return False
    entities = [e.strip().lower() for e in claim.entities if len(e.strip()) >= 3]
    identifiers = re.findall(r"\brs\d+\b", claim.claim.lower())
    if any(token in record_text for token in identifiers + entities):
        return True
    stop = {
        "about", "after", "against", "associated", "association", "between", "cancer",
        "could", "effect", "expression", "finding", "human", "increased", "paper",
        "patients", "result", "study", "through", "using", "which", "within",
    }
    claim_terms = {x for x in re.findall(r"[a-z][a-z0-9-]{4,}", claim.claim.lower())
                   if x not in stop}
    record_terms = set(re.findall(r"[a-z][a-z0-9-]{4,}", record_text))
    return len(claim_terms & record_terms) >= 2


def fact_check_claims(claims: List[SourceClaim], cfg: Dict[str, Any], *, llm: BaseLLM | None = None) -> List[SourceClaim]:
    """Attach bounded independent Europe PMC context to substantive paper claims.

    This is literature *context*, not a truth label.  It is explicitly opt-in because search
    terms leave the machine.  Limiting the number protects both rate limits and provenance.
    """
    if not (cfg.get("pubmed") or {}).get("enabled", False):
        return claims
    from . import pubmed
    max_claims = max(0, int((cfg.get("claim_ledger") or {}).get("literature_claim_limit", 6)))
    max_results = max(1, int((cfg.get("pubmed") or {}).get("max_results", 5)))
    for c in claims[:max_claims]:
        try:
            records, query = pubmed.search_best(c.claim, " ".join(c.entities), max_results=max_results)
            relevant_records = [record for record in records if _record_is_relevant(c, record)]
            c.literature_records = relevant_records
            c.literature_query = query
            if relevant_records:
                c.literature_status = "records_found_relevance_filtered"
            elif records:
                c.literature_status = "records_filtered_as_irrelevant"
                c.literature_assessment = "insufficient"
                c.literature_caveat = (
                    f"Europe PMC returned {len(records)} record(s), but none passed the deterministic "
                    "entity/term relevance guard.")
            else:
                c.literature_status = "no_records_found"
            if relevant_records and llm and bool((cfg.get("claim_ledger") or {}).get("classify_literature", True)):
                try:
                    raw = llm.generate(_LITERATURE_CHECK_PROMPT.format(
                        claim=c.claim, records=json.dumps(relevant_records, indent=2)[:9000]),
                        system="You are a conservative oncology literature reviewer. Return JSON only.",
                        model_role="fast", json_mode=True)
                    assessed = extract_json(raw)
                    if isinstance(assessed, dict):
                        c.literature_assessment = str(assessed.get("assessment", "insufficient"))[:80]
                        c.literature_caveat = str(assessed.get("caveat", ""))[:500]
                except Exception as e:
                    c.literature_assessment = "unavailable"
                    c.literature_caveat = f"Literature classification failed: {type(e).__name__}"
        except pubmed.PubMedError as e:
            c.literature_status = f"unavailable: {type(e).__name__}: {e}"
    return claims
