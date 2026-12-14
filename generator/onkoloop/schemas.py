from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid


@dataclass
class AgentRole:
    name: str
    domain: str
    perspective: str
    mode: str = "paper_data"  # paper_only | data_only | paper_data


@dataclass
class EvidenceItem:
    source: str
    text: str
    label: str = "NEUTRAL"  # SUPPORT | CONTRADICT | NEUTRAL
    score: float = 0.0
    url: str = ""
    axis: str = "paper_retrieval"  # paper_retrieval | independent_literature | related_literature
    claim_target: str = "competing_claim"
    chunk_id: str = ""
    retrieval_score: float = 0.0
    score_basis: str = "model_classifier"
    rationale: str = ""
    source_kind: str = "paper"  # paper | data | literature


@dataclass
class Hypothesis:
    agent: str
    domain: str
    statement: str
    alternative: str
    mechanism: str
    predictions: List[str]
    future_directions: List[str]
    experiment_plan: List[str]
    # Comparison-card fields.  They make the proposal an alternative to a *specific*
    # source claim, rather than a free-floating paragraph that merely mentions the paper.
    source_claim_ids: List[str] = field(default_factory=list)
    source_claim_summary: str = ""
    claim_type: str = "mechanistic"
    scope: str = ""
    shared_observation: str = ""
    null_confounder: str = ""
    discriminating_prediction: str = ""
    decisive_test: str = ""
    known_vs_speculative: str = ""
    comparison_validation: Dict[str, Any] = field(default_factory=dict)
    analysis_contract: Dict[str, Any] = field(default_factory=dict)
    # The generator's proposed test on OPEN data (route: open_data | restricted_only |
    # bench_only | unspecified, plus resource, cohort, variables, comparison, expected
    # directions). Requirements reads this so a card is validated on data that exists,
    # not on a paper cohort that is available only on request.
    public_data_test: Dict[str, Any] = field(default_factory=dict)
    dataset_suitability: Dict[str, Any] = field(default_factory=dict)
    replication_plan: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    evidence: List[EvidenceItem] = field(default_factory=list)
    novelty_score: float = 0.0
    feasibility_score: float = 0.0
    support_score: float = 0.0
    falsifiability_score: float = 0.0
    specificity_score: float = 0.0
    risk_score: float = 0.0
    overall_score: float = 0.0
    judge_metadata: Dict[str, Any] = field(default_factory=dict)
    critic_review: str = ""
    rejection_risks: List[str] = field(default_factory=list)
    # True when the hypothesis was reconstructed from unstructured prose after JSON
    # parsing failed twice. Such items are audit material, never ranked output.
    parse_fallback: bool = False
    # Refinement lineage (closed loop). iteration 0 = first generation; a revision produced
    # from executed evidence carries its parent's id and iteration+1. The executed verdict
    # itself is written to hypotheses_with_verdicts.json by the pipeline, never mutated here.
    parent_id: str = ""
    iteration: int = 0
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        self.statement = str(self.statement or "")
        self.alternative = str(self.alternative or "")
        self.mechanism = str(self.mechanism or "")
        self.predictions = normalize_text_list(self.predictions)
        self.future_directions = normalize_text_list(self.future_directions)
        self.experiment_plan = normalize_text_list(self.experiment_plan)
        self.source_claim_ids = normalize_text_list(self.source_claim_ids)
        self.assumptions = normalize_text_list(self.assumptions)
        self.rejection_risks = normalize_text_list(self.rejection_risks)

    def to_dict(self) -> Dict[str, Any]:
        d = self.__dict__.copy()
        d["evidence"] = [e.__dict__ for e in self.evidence]
        return d


def normalize_text_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict):
                out.append("; ".join(f"{k}: {v}" for k, v in item.items()))
            else:
                out.append(str(item))
        return [x.strip() for x in out if x and x.strip()]
    if isinstance(value, dict):
        return [f"{k}: {v}" for k, v in value.items()]
    text = str(value).strip()
    return [text] if text else []
