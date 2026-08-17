"""Co-scientist bridge (Architecture A) — generator -> testability gate -> executor.

Joins the `onko_loop_agentic` generator to this executor as a one-directional
pipeline (docs/Coscientist_Architecture.md). The onko_loop repo is NOT edited — we REUSE it as
a library:
  * parse her `hypotheses.json` back into her `Hypothesis` dataclass (onko_loop.schemas)
  * consume the generator's ranker (`overall_score`) — we never rebuild it
  * (dry mode) rank -> testability gate -> derive an executor task; NO executor spend
  * (execute mode, Phase 1b) hand the derived task to runner.run -> build an Evidence verdict

The JSON shape stays the durable contract: if the onko_loop package is ever unavailable we fall back to
plain-dict parsing, so the import is a convenience, not a hard coupling.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

# ── Reuse the schema (soft dependency — degrade to dicts if absent) ──────
try:
    from onko_loop.schemas import Hypothesis as _PSHypothesis  # noqa: F401
    _HAVE_HL = True
except Exception:                       # pragma: no cover - env without the onko_loop package
    _PSHypothesis = None
    _HAVE_HL = False


# ── Our side of the contract ────────────────────────────────────────────────────
@dataclass
class GateResult:
    """Did a hypothesis map onto the executor's tool registry?"""
    testable: bool
    matched_signals: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class Evidence:
    """Executor verdict for one hypothesis. Modeled on the onko_loop `EvidenceItem` style.

    In dry mode only the routing fields are filled; `status` stays "untested" until the
    executor actually runs (Phase 1b)."""
    hypothesis_id: str
    agent: str
    domain: str
    statement: str
    overall_score: float
    testable: bool
    matched_signals: list[str]
    gate_reason: str
    executor_task: str = ""
    status: str = "untested"            # untested | supported | refuted | uncertain | error
    metrics: dict = field(default_factory=dict)
    run_log_ref: str = ""
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Load + rank (REUSE her Hypothesis + the generator's ranker) ─────────────────────────────
def load_hypotheses(path: str) -> list[dict]:
    """Read her hypotheses.json -> list of hypothesis dicts (her Hypothesis shape).

    If the onko_loop package is importable we round-trip through her dataclass (typed, normalized);
    otherwise we use the raw dicts. Either way the fields are her contract.
    """
    data = json.loads(Path(path).read_text())
    items = data.get("hypotheses", data if isinstance(data, list) else [])
    if _HAVE_HL:
        out = []
        for h in items:
            # Reconstruct her dataclass to reuse her normalization, then back to dict.
            ev = h.get("evidence", [])
            hyp = _PSHypothesis(
                agent=h.get("agent", ""), domain=h.get("domain", ""),
                statement=h.get("statement", ""), alternative=h.get("alternative", ""),
                mechanism=h.get("mechanism", ""), predictions=h.get("predictions", []),
                future_directions=h.get("future_directions", []),
                experiment_plan=h.get("experiment_plan", []),
                assumptions=h.get("assumptions", []),
            )
            d = hyp.to_dict()
            # preserve id + scores from the file (her constructor mints a fresh id)
            for k in ("id", "overall_score", "novelty_score", "feasibility_score",
                      "support_score", "falsifiability_score", "specificity_score", "risk_score"):
                if k in h:
                    d[k] = h[k]
            d["evidence"] = ev
            out.append(d)
        return out
    return items


def rank(hyps: list[dict], k: Optional[int] = None) -> list[dict]:
    """Sort by the generator's `overall_score` (consume the generator's ranker) and take the top-k."""
    ordered = sorted(hyps, key=lambda h: float(h.get("overall_score", 0.0) or 0.0), reverse=True)
    return ordered[:k] if k else ordered


# ── Testability gate ────────────────────────────────────────────────────────────
# v1 = deterministic keyword gate over the executor's variant action space. A hypothesis
# is testable-by-us only if it makes a variant-classification claim our tools can evaluate
# (parse_vcf / query_gnomad / score_missense / acmg_* / query_clinvar). This correctly
# REJECTS non-variant claims (e.g. the PanCan CTA/glioma hypotheses) — that is the gate
# doing its job, not a failure. Seam: swap/augment with an LLM classifier over the registry
# catalog for fuzzy matches (spec §5) once coverage matters.

# "core" signals — at least one must be present (a genuine variant-classification claim)
_CORE_SIGNALS = [
    "variant", "vcf", "pathogenic", "benign", "allele frequency", "allele-frequency",
    "missense", "nonsense", "snv", "snp", "clinvar", "acmg", "gnomad", "germline",
    "loss-of-function", "loss of function", "splice variant", "frameshift",
    "single nucleotide", "genotype", "mutation classification",
]
# "support" signals — corroborating variant/genetics vocabulary (not sufficient alone)
_SUPPORT_SIGNALS = [
    "gene", "genomic", "coding", "protein-altering", "deleterious", "penetrance",
    "alphamissense", "vep", "consequence", "exome", "rare variant", "population frequency",
]


def testability_gate(hyp: dict) -> GateResult:
    """Decide whether a hypothesis maps onto the executor's variant tools."""
    hay = " ".join(str(hyp.get(f, "")) for f in ("statement", "mechanism", "alternative")).lower()
    hay += " " + " ".join(map(str, hyp.get("predictions", []) or []))
    hay += " " + " ".join(map(str, hyp.get("experiment_plan", []) or []))
    hay = hay.lower()

    core = [s for s in _CORE_SIGNALS if s in hay]
    support = [s for s in _SUPPORT_SIGNALS if s in hay]
    if core:
        return GateResult(True, core + support,
                          f"variant-classification signals present: {core}")
    if len(support) >= 3:
        return GateResult(True, support,
                          f"multiple genetics signals (no core term): {support}")
    return GateResult(False, support,
                      "no variant-classification claim our tools can evaluate "
                      f"(support-only={support or 'none'})")


# ── Derive an executor task from her hypothesis fields ───────────────────────────
def derive_task(hyp: dict) -> str:
    """Build an executor --task string from her statement + experiment_plan (REUSE fields).

    v1 keeps it explicit and variant-shaped: test the claim by classifying the supplied
    variants and checking the hypothesis's own predictions."""
    statement = str(hyp.get("statement", "")).strip()
    preds = [str(p).strip() for p in (hyp.get("predictions", []) or []) if str(p).strip()]
    plan = [str(s).strip() for s in (hyp.get("experiment_plan", []) or []) if str(s).strip()]
    parts = [
        "Test the following hypothesis against the supplied variant file.",
        f"HYPOTHESIS: {statement}",
    ]
    if preds:
        parts.append("EXPECTED (the hypothesis predicts): " + "; ".join(preds[:3]))
    if plan:
        parts.append("SUGGESTED STEPS: " + "; ".join(plan[:3]))
    parts.append("Classify each variant (leakage-free ACMG evidence) and report whether the "
                 "results support, refute, or are uncertain about the hypothesis.")
    return "\n".join(parts)


# ── Dry-run driver: rank -> gate -> derive (NO executor spend) ───────────────────
def _evidence_for(h: dict, gate: GateResult) -> Evidence:
    return Evidence(
        hypothesis_id=str(h.get("id", "")), agent=str(h.get("agent", "")),
        domain=str(h.get("domain", "")), statement=str(h.get("statement", "")),
        overall_score=float(h.get("overall_score", 0.0) or 0.0),
        testable=gate.testable, matched_signals=gate.matched_signals,
        gate_reason=gate.reason,
        executor_task=derive_task(h) if gate.testable else "",
        status="untested" if gate.testable else "not_testable",
    )


def run_bridge_dry(hypotheses_json: str, k: Optional[int] = None) -> list[Evidence]:
    """Load her hypotheses, rank, gate, and derive tasks — without running the executor."""
    hyps = rank(load_hypotheses(hypotheses_json), k)
    return [_evidence_for(h, testability_gate(h)) for h in hyps]


# ── Structured, LEAKAGE-FREE analysis of the VCF (the trustworthy evidence) ──────
# The verdict is built from acmg_pipeline over each variant (never query_clinvar), NOT
# from the executor's prose synthesis — applying the Phase-0 lesson that the Synthesizer
# can hallucinate its tally (score the structured output, not the prose).
def structured_analysis(vcf_path: str) -> dict:
    """Classify every variant in the VCF with the leakage-free acmg_pipeline and aggregate.

    Returns metrics the claim-judge can reason over: overall distribution, pathogenic rate,
    and breakdowns by consequence class (LOF vs missense vs other) and frequency band.
    """
    from ..tools import biomedical_tools as bt

    parsed = bt.parse_vcf(vcf_path)
    per_variant, dist = [], {"Pathogenic": 0, "Benign": 0, "Uncertain": 0}
    by_class = {"lof": {"path": 0, "n": 0}, "missense": {"path": 0, "n": 0}, "other": {"path": 0, "n": 0}}
    for v in parsed["variants"]:
        gene = (v.get("gene", "") or "").split(":")[0]
        hint = v.get("MC", "")
        r = bt.acmg_pipeline(v["variant_id"], v.get("chrom", ""), v.get("pos", 0),
                             v.get("ref", ""), v.get("alt", ""), gene=gene, consequence_hint=hint)
        binary = r["binary"]
        dist[binary] = dist.get(binary, 0) + 1
        cons = r["evidence"].get("consequence", "")
        cls = "lof" if cons in bt._ACMG_LOF_CONSEQUENCES else "missense" if "missense" in cons else "other"
        by_class[cls]["n"] += 1
        by_class[cls]["path"] += (binary == "Pathogenic")
        per_variant.append({"variant_id": v["variant_id"], "gene": gene, "consequence": cons,
                            "call": binary, "classification": r["classification"], "criteria": r["criteria"]})
    n = len(per_variant)
    n_def = dist["Pathogenic"] + dist["Benign"]
    return {
        "n_variants": n, "distribution": dist,
        "pathogenic_rate": round(dist["Pathogenic"] / n, 3) if n else 0.0,
        "coverage": round(n_def / n, 3) if n else 0.0,
        "pathogenic_rate_by_consequence": {
            k: (round(d["path"] / d["n"], 3) if d["n"] else None) for k, d in by_class.items()},
        "counts_by_consequence": by_class,
        "per_variant": per_variant,
    }


# ── Claim-level verdict (the Evaluator that re-emerges one level up) ─────────────
_JUDGE_PROMPT = """You are a careful scientific evaluator. Decide whether the structured evidence
supports, refutes, or is uncertain about the hypothesis. Judge ONLY from the structured metrics
below (not from prior knowledge). Be conservative: if the metrics do not clearly bear on the
prediction, answer "uncertain".

HYPOTHESIS: {statement}
PREDICTS: {predictions}

STRUCTURED EVIDENCE (leakage-free ACMG classification of the supplied variants):
{metrics}

Return JSON exactly as: {{"status":"supported|refuted|uncertain","rationale":"one sentence"}}"""


def judge_verdict(hyp: dict, metrics: dict, llm_fn=None) -> dict:
    """Compare structured metrics against the hypothesis prediction -> {status, rationale}.

    Uses a one-shot LLM judge over the STRUCTURED metrics (reusing onko_loop's extract_json to parse).
    Falls back to 'uncertain' when no real backend is available. NOTE (Validation_Protocol §3):
    this judge is itself unvalidated — it must be checked against known cases before being trusted.
    """
    import json as _j
    slim = {k: metrics[k] for k in ("n_variants", "distribution", "pathogenic_rate",
                                    "coverage", "pathogenic_rate_by_consequence") if k in metrics}
    if llm_fn is None:
        return {"status": "uncertain", "rationale": "no judge backend; structured metrics reported for review",
                "judge": "none"}
    prompt = _JUDGE_PROMPT.format(statement=hyp.get("statement", ""),
                                  predictions="; ".join(map(str, hyp.get("predictions", []) or [])),
                                  metrics=_j.dumps(slim, indent=2))
    try:
        raw = llm_fn(prompt)
        obj = _parse_json(raw)
        status = str(obj.get("status", "uncertain")).lower()
        if status not in ("supported", "refuted", "uncertain"):
            status = "uncertain"
        return {"status": status, "rationale": str(obj.get("rationale", ""))[:300], "judge": "llm"}
    except Exception as e:
        return {"status": "uncertain", "rationale": f"judge error: {type(e).__name__}", "judge": "error"}


def _parse_json(raw: str):
    """Reuse onko_loop's extract_json if available, else a minimal fallback."""
    try:
        from onko_loop.llm import extract_json
        return extract_json(raw)
    except Exception:
        import json as _j, re as _re
        m = _re.search(r"\{.*\}", raw or "", _re.DOTALL)
        return _j.loads(m.group(0)) if m else {}


# ── Execute driver: the closed loop generator -> executor -> Evidence ────────────
def run_bridge_execute(hypotheses_json: str, vcf: str, k: Optional[int] = None,
                       full_loop: bool = False, llm_fn=None, timeout: float = 180.0,
                       store=None) -> list[Evidence]:
    """Close the loop: for each TESTABLE hypothesis, run the leakage-free structured analysis
    over the VCF, judge the verdict, and (optionally) run the full agentic executor for the trace.

    If `store` (an EpisodicStore) is given, every verdict is persisted as a durable episode
    (Phase 2.1) — the substrate the Phase-3 feedback loop reads.
    """
    import asyncio

    hyps = rank(load_hypotheses(hypotheses_json), k)
    out: list[Evidence] = []
    for h in hyps:
        gate = testability_gate(h)
        ev = _evidence_for(h, gate)
        if not gate.testable:
            out.append(ev)
            if store is not None:
                store.record(ev, hypotheses_source=hypotheses_json)
            continue

        metrics = structured_analysis(vcf)
        verdict = judge_verdict(h, metrics, llm_fn=llm_fn)
        ev.metrics = metrics
        ev.status = verdict["status"]
        ev.summary = verdict["rationale"]

        if full_loop:
            try:
                from ..loop.runner import run as _run
                log_path = asyncio.run(_run(ev.executor_task, files=[__import__("pathlib").Path(vcf)],
                                            timeout=timeout, local=True))
                ev.run_log_ref = str(log_path)
            except Exception as e:
                ev.run_log_ref = f"full_loop_error: {type(e).__name__}: {e}"
        out.append(ev)
        if store is not None:
            store.record(ev, hypotheses_source=hypotheses_json)
    return out
