"""Agent 1 — hypothesis generation, provably offline.

Runs the generator (unedited, import-as-library) under the socket guard, ranks its
output by its own `overall_score`, and writes one traceable artifact per hypothesis carrying
the statement, the falsifiable predictions, and the "next step" content the requirements
agent keys on.

**"Next step" is two fields, not one.** The schema has no field by that name; the report
renders `experiment_plan` (concrete and actionable — *"Methylation-specific PCR of HMX1
promoter in TCGA glioma vs. GTEx brain"*) and `future_directions` (speculative follow-on).
Both are extracted, kept distinct, and handed downstream, because they answer different
questions: what to do next, versus where this leads.

**The guard is the point.** `internet: false` in her config is a configuration claim; running
under `netguard.no_data_network` makes it a checkable one, and the trace records what was
attempted rather than what was intended. See the caveat on `generate()` about which model
profiles can survive that.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

from . import artifacts as ART
from .netguard import DataAccessBlocked, no_data_network

# Her fields, split by role. Kept explicit so a schema change surfaces here rather than as a
# silently-empty section in an artifact.
_NEXT_STEP_FIELDS = ("experiment_plan", "future_directions")
_CLAIM_FIELDS = ("statement", "alternative", "mechanism")
_SCORE_FIELDS = ("novelty_score", "feasibility_score", "support_score",
                 "falsifiability_score", "specificity_score", "risk_score", "overall_score")

# ── Selection weighting (HYP-20) ─────────────────────────────────────────────────────
# The generator already emits six sub-scores and its OWN `overall_score` (weighted toward
# `support` at 0.22). For picking which hypotheses the executor should actually TEST, we
# re-weight toward what the executor needs — can this be decided at all (falsifiability),
# decided narrowly (specificity), and can we get the data (feasibility) — with novelty
# moderate and risk SUBTRACTING. This is "tune the existing scorer," not a new one.
#
# `support` stays but small, and it is EVIDENTIAL support (how well evidence backs the
# hypothesis), NOT stance toward the paper — the HYP-15 spike. `stance` is deliberately
# absent from these weights: ranking on agreement with the paper would build in confirmation
# bias, so a well-formed NON_SUPPORTING hypothesis must rank on its merits like any other.
# test_scoring.py asserts that changing a hypothesis's stance does not move its selection score.
SELECTION_WEIGHTS: dict[str, float] = {
    "falsifiability": 0.28,   # can it be decided at all?  ← the executor's first question
    "specificity":    0.22,   # decided narrowly?
    "feasibility":    0.22,   # can we get the data?
    "novelty":        0.12,   # moderate
    "support":        0.08,   # evidential support — small, and NOT stance
    "risk":          -0.16,   # subtracts: a riskier hypothesis ranks lower
}


def _subscore(hyp: dict, name: str) -> float:
    """One 0–1 sub-score off a hypothesis dict, defaulting to 0.5 (the critic's own fallback)."""
    v = hyp.get(f"{name}_score")
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.5


def selection_breakdown(hyp: dict, weights: dict[str, float] | None = None) -> dict[str, Any]:
    """Per-component contributions to a hypothesis's selection score, so ranking is auditable.

    Records each `weight × subscore` term and the total. Persisted onto the hypothesis so a
    reader can see WHY one hypothesis outranked another rather than trusting an opaque number.
    """
    w = weights or SELECTION_WEIGHTS
    components = {name: round(weight * _subscore(hyp, name), 4) for name, weight in w.items()}
    return {"weights": dict(w), "components": components,
            "score": round(sum(components.values()), 4)}


def is_untestable(hyp: dict) -> bool:
    """Reject only deterministic integrity failures before spending provisioning resources.

    Requirements remains the sole authority on scientific/computational testability.  This hook
    deliberately contains no assay or disease keywords; it only honors a fatal comparison-card
    integrity finding such as a literal placeholder entity.  Non-fatal quality warnings still
    flow to Requirements and remain visible in the artifacts.
    """
    validation = hyp.get("comparison_validation") or {}
    return bool(validation.get("fatal"))


@dataclass
class NextStep:
    """The actionable content extracted from one hypothesis."""
    predictions: list[str] = field(default_factory=list)
    experiment_plan: list[str] = field(default_factory=list)
    future_directions: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.predictions or self.experiment_plan or self.future_directions)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedHypothesis:
    """One hypothesis plus its next-step content, ready for the requirements agent."""
    rank: int
    hypothesis_id: str
    agent: str
    domain: str
    statement: str
    overall_score: Optional[float]
    next_step: NextStep
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"rank": self.rank, "hypothesis_id": self.hypothesis_id, "agent": self.agent,
                "domain": self.domain, "statement": self.statement,
                "overall_score": self.overall_score, "next_step": self.next_step.to_dict(),
                "hypothesis": self.raw}


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [str(v).strip() for v in value if str(v).strip()]


def extract_next_step(hyp: dict) -> NextStep:
    """Pull the actionable content out of one of her hypotheses."""
    return NextStep(predictions=_as_list(hyp.get("predictions")),
                    experiment_plan=_as_list(hyp.get("experiment_plan")),
                    future_directions=_as_list(hyp.get("future_directions")))


def _extract_one(h: dict, rank: int) -> ExtractedHypothesis:
    score = h.get("overall_score")
    return ExtractedHypothesis(
        rank=rank,
        hypothesis_id=str(h.get("id", "") or f"h{rank}"),
        agent=str(h.get("agent", "") or "?"),
        domain=str(h.get("domain", "") or "?"),
        statement=str(h.get("statement", "") or ""),
        overall_score=float(score) if isinstance(score, (int, float)) else None,
        next_step=extract_next_step(h),
        raw=h,
    )


def ground_and_select(hyps: list[dict], top_k: int = 5, *,
                      weights: dict[str, float] | None = None, gate: bool = False,
                      diversify_claims: bool = False,
                      ground: bool = True,
                      ctx: dict[str, Any] | None = None,
                      log=None) -> tuple[list[ExtractedHypothesis], list[dict]]:
    """Measure the evidence behind each hypothesis, THEN rank. The one place ranking begins.

    `select()` is deliberately pure — it ranks whatever sub-scores it is handed and is pinned by
    `test_scoring.py`. The problem is what it was being handed: three of the six sub-scores came
    from a critic model guessing at things it cannot know (whether the data is on this cluster,
    what the literature reports). `grounded_score` measures those three; this composes the two so
    every ranking path gets the measured values without `select()` learning about lakes or HTTP.

    Every mode routes through here rather than calling `select()` directly, so grounding cannot
    be silently skipped on one path — that is how the pipeline ended up with a ranking nobody
    could explain in the first place. `ground=False` restores the old behaviour for the
    deterministic dry-run path, where a stub model's scores are the point.
    """
    say = log or (lambda m: None)
    if ground and hyps:
        try:
            from . import grounded_score as GS
            GS.score_all(hyps, **(ctx if ctx is not None else GS.context(log=say)))
        except Exception as e:                    # noqa: BLE001 — ranking must still happen
            say(f"  [SCORE] grounding skipped entirely: {type(e).__name__}: {e}")
    return select(hyps, top_k, weights=weights, gate=gate,
                  diversify_claims=diversify_claims)


def rank_and_extract(hyps: list[dict], top_k: int = 5, *,
                     weights: dict[str, float] | None = None,
                     gate: bool = False) -> list[ExtractedHypothesis]:
    """Rank hypotheses and take the top k. The generator's own ranker is never duplicated.

    Default (`weights=None, gate=False`): rank by the generator's `overall_score`, exactly as
    before — this is what existing callers and `test_five_agent` rely on.

    HYP-20 selection (`weights=SELECTION_WEIGHTS, gate=True`): apply the hard gate first
    (drop the not-computationally-testable, so "top k" means "top k testable", not "top k of
    which some cannot run"), then rank survivors by the re-weighted six sub-scores, attaching
    the auditable breakdown to each. See `select` for the version that also returns the
    dropped set for the report.
    """
    kept, _dropped = select(hyps, top_k, weights=weights, gate=gate)
    return kept


def select(hyps: list[dict], top_k: int = 5, *,
           weights: dict[str, float] | None = None,
           gate: bool = False,
           diversify_claims: bool = False) -> tuple[list[ExtractedHypothesis], list[dict]]:
    """HYP-20 selection returning `(kept, dropped)`.

    `dropped` are the hypotheses the hard gate removed as not computationally testable — kept
    so a later report can list them under "what we could not test", never silently discarded.

    The gate only handles deterministic integrity failures, so it has no "restore everything"
    safety valve: executing a literal placeholder merely because every proposal is malformed
    would turn a generator failure into fabricated science. Scientific testability remains the
    Requirements agent's decision and is not pre-filtered here.
    """
    survivors, dropped = list(hyps), []
    if gate:
        survivors, dropped = [], []
        for h in hyps:
            (dropped if is_untestable(h) else survivors).append(h)

    def _key(h: dict) -> float:
        if weights is not None:
            b = selection_breakdown(h, weights)
            h["selection"] = b                  # persist the breakdown so ranking is auditable
            return b["score"]
        return float(h.get("overall_score") or 0.0)

    ranked = sorted(survivors, key=_key, reverse=True)
    if diversify_claims and top_k > 1:
        # A global score sort can spend the entire execution budget on several variants of
        # one attractive mechanism. The paper claim ledger is a portfolio: prefer a strong
        # hypothesis covering a claim not represented yet, then fill by score.
        remaining = list(ranked)
        diversified: list[dict] = []
        covered: set[str] = set()
        while remaining and len(diversified) < top_k:
            candidate = next((h for h in remaining
                              if set(_as_list(h.get("source_claim_ids"))) - covered),
                             remaining[0])
            remaining.remove(candidate)
            new_ids = sorted(set(_as_list(candidate.get("source_claim_ids"))) - covered)
            candidate["selection_policy"] = "claim_coverage_then_score"
            candidate["selection_new_claim_ids"] = new_ids
            diversified.append(candidate)
            covered.update(_as_list(candidate.get("source_claim_ids")))
        ranked = diversified + remaining
    kept = [_extract_one(h, i) for i, h in enumerate(ranked[:top_k], 1)]
    return kept, dropped


def load_hypotheses(path: str | Path) -> list[dict]:
    raw = json.loads(Path(path).read_text())
    hyps = raw if isinstance(raw, list) else raw.get("hypotheses", raw)
    return [h for h in hyps if isinstance(h, dict)]


def generate(paper: list[str], out_dir: str | Path, *, model_profile: Optional[str] = None,
             config: Optional[str] = None, guard: bool = True,
             extra_allow: Optional[set[str]] = None, log=None,
             context_note: Optional[str] = None,
             supplement: Optional[list[str]] = None) -> tuple[str, str]:
    """Run the hypothesis generator on a paper. Returns (hypotheses_json_path, guard_summary).

    Reuses `pipeline.generate_hypotheses` — the ONE correct call site. `demo_pipeline` used to
    carry its own copy with the wrong signature (`OnKoLoopRunner(paper_path=…)` then
    `runner.run()`), which raised TypeError into a bare except and silently returned no
    hypotheses; that copy is deleted.

    **Guard caveat.** `no_data_network` allows the LLM endpoint and refuses every data host.
    That is safe for `dry_run`/`mock` (zero calls) and for local Ollama (localhost, allowed).
    It will KILL a run that reaches a hosted provider or that sets `internet=True`, because
    her `openalex_search` dials out. Pass `extra_allow={"openrouter.ai"}` — or whatever host
    applies — when that is intended, so the allowlist is stated rather than discovered.
    """
    _log = log or (lambda m: None)
    # If the generator config turns on the PubMed evidence axis, the Europe PMC host must
    # be named in the allowlist or netguard blocks it and the run aborts. Stated here so
    # the disclosure is a decision recorded in the trace, not a surprise mid-run.
    if config:
        config_values = json.loads(Path(config).read_text())
        from onko_loop.evidence_api import configured_network_hosts
        literature_hosts = configured_network_hosts(config_values)
        if config_values.get("pubmed", {}).get("enabled"):
            from onko_loop import pubmed as _pm
            extra_allow = set(extra_allow or set()) | literature_hosts
            _log(f"  Europe PMC literature axis ON — allowlisting {_pm.HOST} "
                 "(claim-derived queries WILL leave this machine)")
        if config_values.get("evidence_api", {}).get("enabled"):
            hosts = sorted(literature_hosts)
            extra_allow = set(extra_allow or set()) | literature_hosts
            _log(f"  Paperclip Evidence API ON — allowlisting {', '.join(hosts)} "
                 "(paper-claim text and identifier lookups WILL leave this machine; "
                 "cohort data are not sent)")
    # Reasoning models emit keep-alive padding while they think, which litellm's buffered
    # JSON parser reads as a malformed response — the hypothesis generator died on Kimi K3 before making
    # a single hypothesis. Streaming handles that padding correctly. Applied here, at the one
    # place the hypothesis generator is invoked, so nothing else in the process is affected.
    from .litellm_shim import install as _install_litellm_shim
    _install_litellm_shim(log=_log)
    from .pipeline import generate_hypotheses

    def _run() -> str:
        # `context_note` carries the schema-only dataset inventory (and the step-1 anchor
        # outcome) into generation: in paper+data mode the generator used to be handed
        # data=None and proposed hypotheses about a cohort it had never seen described.
        return generate_hypotheses(paper, None, out_dir=str(out_dir),
                                   model_profile=model_profile, config=config,
                                   context_note=context_note, supplement=supplement)

    if not guard:
        return _run(), "guard disabled"

    try:
        with no_data_network(extra_allow=extra_allow, strict=True) as report:
            path = _run()
        return path, report.summary()
    except DataAccessBlocked as e:
        # Do not retry unguarded. A generator that reached for the network is a different
        # experiment than the one claimed, and silently re-running without the guard would
        # produce hypotheses whose provenance no longer matches the trace.
        _log(f"  generator attempted blocked data access: {e}")
        raise


def write_artifact(run: ART.RunDir, ex: ExtractedHypothesis, *, guard_summary: str,
                   generator_desc: str) -> Path:
    """Write hyp/hN.log + hyp/hN.json for one hypothesis."""
    t = run.trace("hyp", ex.rank)
    ART.header(t, f"HYPOTHESIS h{ex.rank}", {
        "id": ex.hypothesis_id,
        "agent / domain": f"{ex.agent} / {ex.domain}",
        "overall_score": ex.overall_score if ex.overall_score is not None else "n/a",
        "generator": generator_desc,
        "network guard": guard_summary,
    })

    t("")
    t("STATEMENT")
    t(f"  {ex.statement}")

    # Stance toward the paper's central claim (HYP-16) — the reasoning axis, recorded next to
    # but never merged with the executor's later validation axis. Absent in data+prompt mode.
    stance = ex.raw.get("stance") or {}
    if stance.get("label") and stance.get("label") != "UNKNOWN":
        t("")
        t("STANCE TOWARD THE PAPER'S CENTRAL CLAIM")
        t(f"  {stance['label']}   (decided_by={stance.get('decided_by', '?')})")
        if stance.get("rationale"):
            t(f"  {stance['rationale']}")

    for fname in ("alternative", "mechanism"):
        val = str(ex.raw.get(fname, "") or "").strip()
        if val:
            t("")
            t(fname.upper())
            t(f"  {val}")

    t("")
    t("PREDICTIONS (the falsifiable claims)")
    for i, p in enumerate(ex.next_step.predictions, 1):
        t(f"  {i}. {p}")
    if not ex.next_step.predictions:
        t("  (none stated)")

    t("")
    t("NEXT STEP — EXPERIMENT PLAN (concrete, actionable)")
    for i, s in enumerate(ex.next_step.experiment_plan, 1):
        t(f"  {i}. {s}")
    if not ex.next_step.experiment_plan:
        t("  (none stated)")

    t("")
    t("NEXT STEP — FUTURE DIRECTIONS (speculative follow-on)")
    for i, s in enumerate(ex.next_step.future_directions, 1):
        t(f"  {i}. {s}")
    if not ex.next_step.future_directions:
        t("  (none stated)")

    scores = {k: ex.raw.get(k) for k in _SCORE_FIELDS if ex.raw.get(k) is not None}
    if scores:
        t("")
        t("SCORE BREAKDOWN (from the generator — the ranker is never duplicated)")
        t("  " + "  ".join(f"{k.replace('_score', '')} {v}" for k, v in scores.items()))

    # HYP-20: the selection score that decided this hypothesis's rank, made auditable. Stance
    # is absent by construction — selection never rewards agreement with the paper.
    sel = ex.raw.get("selection") or {}
    if sel.get("components"):
        t("")
        t(f"SELECTION SCORE (executor-oriented re-weighting): {sel.get('score')}")
        t("  " + "  ".join(f"{k} {v:+.3f}" for k, v in sel["components"].items()))

    for fname in ("assumptions", "rejection_risks"):
        vals = _as_list(ex.raw.get(fname))
        if vals:
            t("")
            t(fname.replace("_", " ").upper())
            for v in vals:
                t(f"  - {v}")

    review = str(ex.raw.get("critic_review", "") or "").strip()
    if review:
        t("")
        t("CRITIC REVIEW")
        t(f"  {review}")

    t.flush()
    run.write_json("hyp", ex.rank, ex.to_dict())
    run.record(ex.rank, "hyp", t.path)
    return t.path
