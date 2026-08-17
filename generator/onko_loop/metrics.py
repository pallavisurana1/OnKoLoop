from __future__ import annotations

import json
import re
from collections import Counter
from typing import Dict, Iterable, List

from .schemas import Hypothesis, normalize_text_list

BIO_TERMS = {
    "gene", "protein", "pathway", "cell", "cells", "receptor", "enzyme", "mutation", "variant",
    "expression", "transcription", "translation", "chromatin", "metabolism", "signaling", "phenotype",
    "binding", "domain", "structure", "regulation", "knockout", "assay", "cohort", "omics",
}

TESTABILITY_TERMS = {
    "assay", "measure", "quantify", "perturb", "knockout", "knockdown", "overexpress", "rescue",
    "control", "replicate", "dose", "time", "cohort", "validation", "western", "qpcr", "sequencing",
}

CONTROL_TERMS = {
    "negative control", "positive control", "rescue", "vehicle", "wild-type", "wild type",
    "scramble", "mock", "replicate", "orthogonal", "blinded", "randomized",
}


def lexical_diversity(texts: Iterable[str]) -> float:
    toks = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", " ".join(texts).lower())
    return round(len(set(toks)) / (len(toks) or 1), 4)


def biological_grounding_score(h: Hypothesis) -> float:
    text = " ".join([str(h.statement), str(h.mechanism)] + normalize_text_list(h.predictions) + normalize_text_list(h.experiment_plan)).lower()
    hits = sum(1 for t in BIO_TERMS if t in text)
    return min(1.0, round(hits / 8, 4))


def testability_score(h: Hypothesis) -> float:
    predictions = normalize_text_list(h.predictions)
    experiment_plan = normalize_text_list(h.experiment_plan)
    text = " ".join(predictions + experiment_plan).lower()
    hits = sum(1 for t in TESTABILITY_TERMS if t in text)
    has_prediction = len([p for p in predictions if len(p.split()) >= 5]) >= 2
    has_plan = len([p for p in experiment_plan if len(p.split()) >= 5]) >= 2
    base = min(1.0, hits / 8)
    return round((base + (0.25 if has_prediction else 0.0) + (0.25 if has_plan else 0.0)) / 1.5, 4)


def control_adequacy_score(h: Hypothesis) -> float:
    text = " ".join(normalize_text_list(h.experiment_plan)).lower()
    hits = sum(1 for t in CONTROL_TERMS if t in text)
    return min(1.0, round(hits / 3, 4))


def evidence_coverage_score(h: Hypothesis) -> float:
    if not h.evidence:
        return 0.0
    labels = [e.label.upper() for e in h.evidence]
    non_neutral = sum(1 for x in labels if x in {"SUPPORT", "CONTRADICT"})
    source_count = len({e.source for e in h.evidence if e.source})
    return round(min(1.0, 0.6 * (non_neutral / len(labels)) + 0.4 * min(1.0, source_count / 3)), 4)


def claim_specificity_score(h: Hypothesis) -> float:
    text = " ".join([str(h.statement), str(h.mechanism)] + normalize_text_list(h.predictions)).lower()
    numeric = 1 if re.search(r"\b\d+(\.\d+)?\b|fold|percent|%", text) else 0
    mechanistic = sum(1 for t in BIO_TERMS if t in text)
    vague = sum(1 for t in ["may", "might", "could", "possibly", "some", "various"] if t in text)
    raw = 0.15 * numeric + min(0.75, mechanistic / 10) - min(0.35, vague * 0.07)
    return round(max(0.0, min(1.0, raw)), 4)


def evidence_balance(h: Hypothesis) -> Dict[str, int]:
    c = Counter(e.label.upper() for e in h.evidence)
    return {"support": c.get("SUPPORT", 0), "contradict": c.get("CONTRADICT", 0), "neutral": c.get("NEUTRAL", 0)}


def validation_metrics(hypotheses: List[Hypothesis]) -> Dict[str, float | int | dict]:
    """LifeSciBench-inspired, rejection-resistant metrics for a hypothesis paper.

    These are not a substitute for expert labels. They are computable audit metrics:
    domain relevance, testability, evidence use, specificity, diversity, and risk.
    """
    if not hypotheses:
        return {"n_hypotheses": 0}
    comparison_passed = sum(bool((getattr(h, "comparison_validation", {}) or {}).get("passed")) for h in hypotheses)
    linked = sum(bool(getattr(h, "source_claim_ids", [])) for h in hypotheses)
    integrated = sum(str(getattr(h, "claim_type", "")).lower() == "integrated" for h in hypotheses)
    return {
        "n_hypotheses": len(hypotheses),
        "mean_overall_score": round(sum(h.overall_score for h in hypotheses) / len(hypotheses), 4),
        "mean_novelty": round(sum(h.novelty_score for h in hypotheses) / len(hypotheses), 4),
        "mean_feasibility": round(sum(h.feasibility_score for h in hypotheses) / len(hypotheses), 4),
        "mean_support": round(sum(h.support_score for h in hypotheses) / len(hypotheses), 4),
        "mean_falsifiability": round(sum(h.falsifiability_score for h in hypotheses) / len(hypotheses), 4),
        "mean_specificity": round(sum(h.specificity_score for h in hypotheses) / len(hypotheses), 4),
        "mean_bio_grounding": round(sum(biological_grounding_score(h) for h in hypotheses) / len(hypotheses), 4),
        "mean_computable_testability": round(sum(testability_score(h) for h in hypotheses) / len(hypotheses), 4),
        "mean_control_adequacy": round(sum(control_adequacy_score(h) for h in hypotheses) / len(hypotheses), 4),
        "mean_evidence_coverage": round(sum(evidence_coverage_score(h) for h in hypotheses) / len(hypotheses), 4),
        "mean_claim_specificity_audit": round(sum(claim_specificity_score(h) for h in hypotheses) / len(hypotheses), 4),
        "hypothesis_lexical_diversity": lexical_diversity(h.statement for h in hypotheses),
        "evidence_label_counts": dict(sum((Counter(e.label.upper() for e in h.evidence) for h in hypotheses), Counter())),
        "domain_agent_counts": dict(Counter(h.domain for h in hypotheses)),
        "source_claim_link_rate": round(linked / len(hypotheses), 4),
        "comparison_gate_pass_rate": round(comparison_passed / len(hypotheses), 4),
        "integrated_mechanistic_translational_rate": round(integrated / len(hypotheses), 4),
    }


def validation_protocol_text() -> str:
    return """
Recommended validation protocol:
1. Build a gold set: 30-100 biology papers with expert-written hypothesis/future-direction annotations.
2. Blind expert review: score generated hypotheses on novelty, correctness, testability, mechanistic depth, feasibility, and risk of overclaiming.
3. Pairwise ranking: compare local-only vs internet-enabled vs API-model outputs without revealing condition.
4. Ablations: paper_only, data_only, paper_data; remove individual domain experts; remove evidence retrieval; remove web retrieval.
5. Reproducibility: repeat each run with fixed config and log model versions, prompts, retrieved passages, and scores.
6. Literature novelty audit: for top hypotheses, search exact mechanistic claims and have experts label already-known, extension, or new.
7. Experimental plausibility: convert top hypotheses into assays and have wet-lab/computational experts estimate cost, control adequacy, and failure modes.
8. Automatic audit metrics: report computable testability, control adequacy, evidence coverage, claim specificity, diversity, and domain-agent balance.
9. Statistical reporting: report confidence intervals, inter-rater agreement, and effect sizes; do not claim biological truth from LLM scores alone.
""".strip()
