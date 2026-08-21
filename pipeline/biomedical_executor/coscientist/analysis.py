"""Run the vetted expression analysis over provisioned data, then judge the claim.

Two deliberate choices carried over from earlier phases:

**The analysis is frozen, not generated.** `tools/expression_tools.py` does the parsing and
the statistics; the agent composes those calls. The prior live Analyze run failed because
free codegen did not thread its evidence fields correctly, and a number produced by
regenerated glue is not reproducible enough to put in front of anyone.

**The judge reads STRUCTURED METRICS, never prose.** In `run_260709_1910` the Synthesizer's
prose said "5P/4B/2U across 11 variants" when the structured result was 3P/5B/2U across 10.
Prose drifts from the data it summarises; the dict does not.

The deterministic judge is the default so a verdict never depends on a model being reachable.
It evaluates only the single sub-claim the RequirementsAgent isolated — it does not pretend
to adjudicate the full hypothesis, which usually includes bench work no dataset can settle.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

from ..tools import expression_tools as ET
from .resources import ProvisionManifest, ResourceRequest

_GTEX_HINT = "gtex"
_HPA_HINT = "hpa"


def run_analysis(req: ResourceRequest, man: ProvisionManifest) -> dict[str, Any]:
    """Profile the resolved genes across every staged normal-tissue source."""
    genes = sorted(man.genes_resolved) or req.genes
    metrics: dict[str, Any] = {
        "genes_requested": req.genes,
        "genes_resolved": man.genes_resolved,
        "genes_rejected": man.genes_rejected,
        "sources": {},
        "unmet_resources": [i.id for i in man.unmet_items()],
    }
    if not genes:
        metrics["error"] = "no gene symbols survived resolution; nothing to profile"
        return metrics

    gtex_prof: dict[str, ET.GeneProfile] = {}
    hpa_prof: dict[str, ET.GeneProfile] = {}
    for item in man.items:
        if item.kind != "dataset" or not item.path:
            continue
        low = item.id.lower()
        try:
            if _GTEX_HINT in low and "hpa" not in low:
                gtex_prof = ET.gtex_profiles(item.path, genes)
                metrics["sources"]["gtex"] = ET.summarize(gtex_prof)
            elif _HPA_HINT in low:
                hpa_prof = ET.hpa_profiles(item.path, genes)
                metrics["sources"]["hpa"] = ET.summarize(hpa_prof)
        except Exception as e:
            metrics["sources"][item.id] = {"error": f"{type(e).__name__}: {e}"}

    if gtex_prof and hpa_prof:
        metrics["concordance"] = ET.concordance(gtex_prof, hpa_prof)
    return metrics


# ── Verdict ─────────────────────────────────────────────────────────────────────
# Stems, not full words: the hypotheses say "restriction", "restricted" and "restricting"
# interchangeably. An earlier version matched "restricted" only and silently missed every
# claim phrased as "tissue-restriction", which made real restriction claims fall through to
# uncertain for the wrong reason.
_CLAIM_RESTRICTED = ("restrict", "tissue-specific", "tissue specific", "testis",
                     "cancer-testis", "tissue identity", "specific to", "absent in",
                     "selectively express", "exclusively express")

_JUDGE_PROMPT = """You are evaluating whether measured data supports a scientific claim.

CLAIM (the computationally decidable sub-claim of a larger hypothesis):
{claim}

FROM THE FULL HYPOTHESIS:
{statement}

MEASURED DATA (independent normal-tissue expression references; tau is a tissue-specificity \
index where 0 = expressed everywhere and 1 = expressed in a single tissue):
{metrics}

Judge ONLY the claim against this data. The data covers NORMAL tissue expression; it cannot \
speak to tumour-specific behaviour, causality, or any bench experiment.

Return ONLY JSON:
{{"status": "supported" | "refuted" | "uncertain",
  "rationale": "two sentences citing the specific numbers you used",
  "limits": "what this data cannot settle about the hypothesis"}}
"""

# General judge prompt — used when the executor produced metrics that are NOT the expression /
# tissue-restriction shape (a survival analysis, a correlation, an enrichment, …). Claim-agnostic:
# it reasons over whatever metrics the analysis emitted, never assuming an analysis type.
_GENERAL_JUDGE_PROMPT = """You are evaluating whether a computational analysis supports a scientific claim.

CLAIM (the computationally decidable sub-claim):
{claim}

FROM THE FULL HYPOTHESIS:
{statement}

STRUCTURED METRICS the analysis produced (these are the results — reason ONLY from them, not from \
prior knowledge of the genes/entities involved):
{metrics}

Judge ONLY the claim against these metrics. Be conservative: if the metrics do not clearly bear on \
the claim, or are missing/empty, answer "uncertain" rather than guessing. State what the metrics \
cannot settle.

Return ONLY JSON:
{{"status": "supported" | "refuted" | "uncertain",
  "rationale": "two sentences citing the specific numbers you used",
  "limits": "what these metrics cannot settle about the hypothesis"}}
"""


def _is_expression_shaped(metrics: dict) -> bool:
    """True when the metrics carry the expression/tissue-restriction sources the rule adjudicates."""
    src = metrics.get("sources") or {}
    return bool(src.get("gtex") or src.get("hpa"))


def _direction_check_verdict(check: dict) -> Optional[dict[str, Any]]:
    """Deterministic verdict from the predicted-vs-observed direction check, when present.

    `hypothesis_verdict.check_from_bundle` compares the hypothesis's own genes and predicted
    directions against the actual DE table. That is exactly the adjudication the deterministic
    rule used to abstain from on every DE run. supported/refuted map directly; mixed and
    inconclusive map to uncertain WITH the counts stated, so the reader sees a measured
    ambiguity rather than a shrug; untested means the check could not engage (no directional
    expectations, or none of the genes in the data) and the rule abstains.
    """
    if not isinstance(check, dict) or not check.get("verdict"):
        return None
    v = str(check["verdict"])
    counts = (f"{check.get('n_match', 0)} matched, {check.get('n_contradict', 0)} contradicted, "
              f"{check.get('n_significant', 0)} significant of {check.get('n_measured', 0)} "
              f"measured (of {check.get('n_expected', 0)} expected genes; "
              f"FDR≤{check.get('fdr_threshold')})")
    if v in ("supported", "refuted"):
        # A directional verdict is only asserted when the contrast orientation was confirmed
        # by the hypothesis's own text; a possibly-inverted reading must stay advisory —
        # especially in stub/dry runs where this baseline IS the final status.
        if check.get("orientation_confirmed", True):
            return {"status": v, "judge": "deterministic_direction", "applicable": True,
                    "decisive": bool(check.get("decisive")),
                    "rationale": f"predicted-vs-observed direction check: {counts}",
                    "limits": str(check.get("note", ""))}
        return {"status": "uncertain", "judge": "deterministic_direction", "applicable": True,
                "decisive": False,
                "rationale": (f"predicted-vs-observed direction check read {v} ({counts}) but "
                              "the contrast orientation is unconfirmed by the hypothesis text, "
                              "so the directional reading is advisory only"),
                "limits": str(check.get("note", ""))}
    if v in ("mixed", "inconclusive"):
        return {"status": "uncertain", "judge": "deterministic_direction", "applicable": True,
                "decisive": False,
                "rationale": f"predicted-vs-observed direction check was {v}: {counts}",
                "limits": str(check.get("note", ""))}
    return None  # untested -> the rule abstains, defer to shape-based rules / LLM


def _deterministic_verdict(req: ResourceRequest, metrics: dict) -> dict[str, Any]:
    """Rule-based verdict over the structured metrics. Always available, no backend."""
    # First preference: the explicit predicted-vs-observed direction check (DE analyses). It
    # tests the hypothesis's own falsification contract against the actual result table.
    from_check = _direction_check_verdict(metrics.get("direction_check") or {})
    if from_check is not None:
        return from_check
    # The shape-based rule ONLY adjudicates the expression/tissue-restriction shape. For a
    # general analysis (survival, correlation, …) it cannot reason, and must abstain HONESTLY —
    # not report a misleading "no gene found". The LLM judge handles the general case.
    if not _is_expression_shaped(metrics):
        return {"status": "uncertain", "judge": "deterministic", "applicable": False,
                "rationale": "the deterministic rule adjudicates only expression/tissue-restriction "
                             "metrics; this analysis produced general metrics, so the rule abstains "
                             "and defers to the LLM judge",
                "limits": "a deterministic rule cannot score an arbitrary analysis shape"}
    gtex = metrics.get("sources", {}).get("gtex") or {}
    hpa = metrics.get("sources", {}).get("hpa") or {}
    primary = gtex or hpa
    if not primary or primary.get("n_found", 0) == 0:
        return {"status": "uncertain", "judge": "deterministic",
                "rationale": "no requested gene was found in any staged expression source"}

    n_found = primary.get("n_found", 0)
    n_restricted = primary.get("n_tissue_restricted", 0)
    n_ubiquitous = primary.get("n_ubiquitous", 0)
    n_testis = primary.get("n_testis_restricted", 0)
    conc = metrics.get("concordance") or {}
    agreement = conc.get("agreement_rate")

    # Test the HYPOTHESIS's own words, not our template's. `testable_claim` is generated by
    # the RequirementsAgent and always mentions tissue restriction, so scoring against it
    # would let the pipeline grade its own paraphrase and "confirm" a claim the hypothesis
    # never made — an expensive way to measure nothing.
    claim = str(req.statement or "").lower()
    asserts_restriction = any(t in claim for t in _CLAIM_RESTRICTED)

    frac_restricted = n_restricted / n_found if n_found else 0.0
    frac_ubiquitous = n_ubiquitous / n_found if n_found else 0.0
    concordant = agreement is None or agreement >= 0.7

    if not asserts_restriction:
        status = "uncertain"
        why = (f"the hypothesis does not assert a tissue-restriction pattern, so normal-"
               f"tissue expression does not bear on it directly; profiled anyway for context "
               f"({n_restricted} restricted, {n_ubiquitous} ubiquitous of {n_found} found)")
    elif not concordant:
        status = "uncertain"
        why = (f"the two independent sources disagree (agreement {agreement}); "
               "a single-source call would not be trustworthy")
    elif frac_restricted >= 0.6:
        status = "supported"
        why = (f"{n_restricted}/{n_found} genes are tissue-restricted "
               f"(mean tau {primary.get('mean_tau')}), matching the asserted pattern")
    elif frac_ubiquitous >= 0.6:
        status = "refuted"
        why = (f"{n_ubiquitous}/{n_found} genes are ubiquitously expressed "
               f"(mean tau {primary.get('mean_tau')}), contradicting the asserted "
               "tissue-restriction")
    else:
        status = "uncertain"
        why = (f"genuinely mixed: {n_restricted} restricted, {n_ubiquitous} ubiquitous of "
               f"{n_found} found — no majority either way")

    if n_testis:
        why += f"; {n_testis} testis-restricted (cancer/testis-antigen pattern)"

    out = {"status": status, "judge": "deterministic", "rationale": why,
           "limits": "normal-tissue expression only; cannot address tumour-specific "
                     "expression, causality, or any proposed bench experiment"}

    # ── resolution mismatch ────────────────────────────────────────────────────
    # The source paper's claim is ISOFORM-level: a specific transcript is cancer-restricted
    # even though its parent gene is broadly expressed. Our staged references are GENE-level,
    # so they cannot see that. When a hypothesis makes an isoform-level claim, a gene-level
    # "refuted" is not a refutation of the paper — it refutes only the gene-level READING.
    #
    # This is worth flagging loudly in both directions. It bounds what we may conclude, and
    # it catches a real generator error: several models restated "isoform X of ABCB9 is a
    # CTA" as "the testis-specific antigen ABCB9", which is a different and false claim.
    if any(t in claim for t in ("isoform", "transcript", "splice", "promoter switch",
                                "alternative promoter")):
        out["resolution_mismatch"] = True
        out["limits"] = (
            "RESOLUTION MISMATCH: the hypothesis makes an ISOFORM-level claim, but the "
            "staged references (GTEx median TPM, HPA consensus) are GENE-level. A gene can "
            "be ubiquitously expressed while one of its isoforms is tissue-restricted, so "
            "this data cannot settle the isoform claim. " + out["limits"])
        if status == "refuted":
            out["rationale"] = (
                why + " — NOTE: this refutes the GENE-level reading only. The hypothesis "
                "asserts gene-level tissue-specificity for a gene the data shows is "
                "ubiquitous, which is itself a generator error worth recording, but the "
                "underlying isoform-level claim remains untested.")
    return out


_SLIM_SKIP = {"sources", "produced_by", "genes_requested", "per_variant"}


def _slim(metrics: dict) -> dict:
    """The subset handed to an LLM judge — small enough to reason over, still structured.

    Two shapes: the expression sources (per_gene/tau, trimmed to 12) when present, AND — for a
    GENERAL analysis — the top-level metric keys the codegen emitted (effect sizes, p-values,
    counts, per-item results), so the judge sees the real numbers whatever the analysis was.
    """
    out: dict[str, Any] = {}
    # The predicted-vs-observed check is the single most claim-relevant evidence block, and
    # the judge prompt is truncated at 6000 chars — so it must serialize FIRST, never last
    # (the manifest/pathway keys were already being cut; this must not join them).
    if isinstance(metrics.get("direction_check"), dict):
        out["direction_check"] = metrics["direction_check"]
    out.update({"genes_resolved": list(metrics.get("genes_resolved", {})),
                "genes_rejected": metrics.get("genes_rejected", []),
                "unmet_resources": metrics.get("unmet_resources", [])})
    for name, src in (metrics.get("sources") or {}).items():
        if not isinstance(src, dict) or "per_gene" not in src:
            continue
        out[name] = {k: src.get(k) for k in
                     ("n_found", "n_tissue_restricted", "n_ubiquitous",
                      "n_testis_restricted", "mean_tau")}
        out[name]["genes"] = {
            g: {"tau": p.get("tau"), "class": p.get("classification"),
                "max_tissue": p.get("max_tissue"), "max_tpm": p.get("max_tpm"),
                "testis_restricted": p.get("testis_restricted")}
            for g, p in list((src.get("per_gene") or {}).items())[:12]}
    if metrics.get("concordance"):
        out["concordance"] = {k: metrics["concordance"].get(k)
                              for k in ("n_comparable", "n_agree", "agreement_rate")}
    # General metrics: carry through the analysis-defined keys the judge needs. A long per-item
    # list is truncated so the prompt stays bounded; scalars/short dicts pass verbatim.
    for k, v in metrics.items():
        if k in _SLIM_SKIP or k in out:
            continue
        out[k] = v[:20] if isinstance(v, list) else v
    return out


# Mode I (Why_Verdicts_Fail.md): unmet data lets the executor run on empty inputs and honestly
# compute n=0 — but an LLM judge has been observed reading "0 overlaps, p=1.0" as evidence the
# claim is FALSE rather than as "no data was analysed", returning a fabricated `refuted`. The
# OUTPUT CONTRACT (`demo_pipeline.derive_executor_task`) already asks every analysis for an `n`
# (items analysed) key; this scans for that convention (`n` or `n_*`, whatever the analysis
# named it) rather than any single hardcoded field, so it works across analysis shapes.
_N_KEY_RE = re.compile(r"^n(_[a-z0-9_]+)?$", re.IGNORECASE)

# Task #18 (GPT5TSP3_Run_Findings.md): the flat top-level scan above missed a real fabricated
# refuted (gpt5tsp3 h4). A multi-criterion aggregation step marked one criterion
# `available: True` based on the FILE existing, not on its n_analyzed being > 0 -- and the real
# n_analyzed=0 signal never reached the top-level metrics the judge sees at all (it was consumed
# by the aggregation step and discarded), so no amount of scanning the final metrics harder can
# recover it. What WAS still visible: the "available" claim itself sat in a dict with NO n/n_*
# sibling justifying it -- an unbacked claim. This second, structural check catches that shape
# directly: when the analysis reports itself as explicit criteria/claims (an available/
# supported/support flag), trust ONLY a claim that shows its own supporting n; an unrelated
# top-level meta-count (e.g. "1 of 3 criteria had a file") must not stand in for that.
_AVAILABILITY_KEYS = ("available", "supported", "support")


def _claim_backing(obj: Any) -> Optional[bool]:
    """True if at least one available/supported/support=True 'claim' dict anywhere in `obj`
    carries its own positive n/n_*-shaped sibling key; False if one or more such claims exist
    and NONE are backed; None if no claim-shaped dict exists anywhere (doesn't apply — the
    metrics are a flatter shape, fall back to `_has_any_real_datapoint`'s plain scan)."""
    claims: list[bool] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            if any(o.get(k) is True for k in _AVAILABILITY_KEYS):
                backed = any(_N_KEY_RE.match(str(k)) and isinstance(v, (int, float))
                            and not isinstance(v, bool) and v > 0 for k, v in o.items())
                claims.append(backed)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for item in o:
                walk(item)

    walk(obj or {})
    return any(claims) if claims else None


def _has_any_real_datapoint(metrics: dict) -> Optional[bool]:
    """Whether there's real evidence anywhere in `metrics` to justify a directional verdict.

    Two tiers, tried in order:
    1. Claim-structured metrics (an `available`/`supported`/`support` flag somewhere): trust
       ONLY a claim backed by its own n/n_*-shaped sibling. Catches the h4 shape above, where a
       claim's own real n was known upstream but discarded before reaching this function.
    2. Otherwise, the original flat scan: any `n`/`n_*`-shaped key anywhere (now recursive, not
       just top-level) — False only when every such key found is zero (no real data reached the
       analysis anywhere); True when at least one is positive (a partial result is real evidence
       even if another half of the claim is empty — mode A': TSProm h2 had n_TCGA_GBM=1431
       alongside two zeroed GTEx counts, and correctly must NOT be blocked). None when no such
       key exists anywhere — can't tell, so don't block.
    """
    backing = _claim_backing(metrics)
    if backing is not None:
        return backing

    found = False
    any_positive = False

    def walk(o: Any) -> None:
        nonlocal found, any_positive
        if isinstance(o, dict):
            for k, v in o.items():
                # The predicted-vs-observed block counts the HYPOTHESIS's own genes
                # (n_expected, n_directional, ...) — bookkeeping about expectations, not
                # sample sizes. Letting them satisfy this scan would re-open the exact
                # fabricated-verdict mode (n=0-from-unmet-data read as refutation) this
                # guard exists for. Skip the subtree entirely.
                if str(k) == "direction_check":
                    continue
                if _N_KEY_RE.match(str(k)) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    found = True
                    if v > 0:
                        any_positive = True
                walk(v)
        elif isinstance(o, list):
            for item in o:
                walk(item)

    walk(metrics or {})
    return any_positive if found else None


def judge(req: ResourceRequest, metrics: dict,
          llm_fn: Optional[Callable[[str], str]] = None) -> dict[str, Any]:
    """Verdict on the isolated sub-claim. LLM when available, deterministic otherwise.

    The deterministic verdict is always computed. When an LLM is used and it disagrees, both
    are kept — a divergence between a rule and a model is information, and the trace should
    show it rather than silently prefer one.
    """
    baseline = _deterministic_verdict(req, metrics)
    if llm_fn is None:
        return baseline

    # Expression claims get the tau-aware prompt; everything else gets the claim-agnostic one,
    # so the judge is never told to reason about tissue-restriction on a survival/correlation claim.
    template = _JUDGE_PROMPT if _is_expression_shaped(metrics) else _GENERAL_JUDGE_PROMPT
    # The judge adjudicates the hypothesis's OWN falsification contract, not just the
    # requirements agent's paraphrase: the discriminating prediction and decisive test were
    # gated at generation time and previously dropped exactly here.
    claim = req.testable_claim or "(none isolated)"
    if getattr(req, "discriminating_prediction", ""):
        claim += f"\nDISCRIMINATING PREDICTION (from the hypothesis): {req.discriminating_prediction}"
    if getattr(req, "decisive_test", ""):
        claim += f"\nDECISIVE TEST (from the hypothesis): {req.decisive_test}"
    # `applicable=False` means the deterministic rule abstained because no rule EXISTS for
    # this shape — agreement with an abstention is not information, so it is not reported.
    rule_applies = baseline.get("applicable", True)
    prompt = template.format(
        claim=claim,
        statement=req.statement,
        metrics=json.dumps(_slim(metrics), indent=2)[:6000])
    try:
        obj = _parse_json(llm_fn(prompt))
        status = str(obj.get("status", "")).strip().lower()
        if status not in ("supported", "refuted", "uncertain"):
            return {**baseline, "note": f"LLM returned unusable status {status!r}; "
                                        "deterministic verdict kept"}
        result = {"status": status, "judge": "llm",
                  "rationale": str(obj.get("rationale", ""))[:600],
                  "limits": str(obj.get("limits", ""))[:400],
                  "deterministic_status": baseline["status"],
                  "agrees_with_rule": (status == baseline["status"]) if rule_applies else None}
        # Mode I guard: a directional verdict requires at least one real (>0) data point
        # somewhere in the metrics. n=0-from-unmet-data must never read as a refutation/support —
        # absence of evidence is not evidence of absence. This overrides the LLM regardless of
        # its stated confidence; a wrong verdict is worse than an honest failure.
        if status in ("supported", "refuted") and _has_any_real_datapoint(metrics) is False:
            result["llm_status"] = status          # keep what the LLM actually said, for the trace
            result["status"] = "uncertain"
            result["judge"] = "llm+n_guard"
            result["agrees_with_rule"] = ("uncertain" == baseline["status"]) if rule_applies else None
            result["rationale"] = (
                f"OVERRIDDEN by the n>0 guard: the LLM judge said {status!r}, but every "
                f"sample-size metric ('n'/'n_*') in the results is 0 — no real data points were "
                f"analysed, so a directional verdict is not warranted. LLM's original rationale: "
                f"{result['rationale']}")
        # A validated capability may know that its observations cover only one half of a claim
        # (for example, source-paper GWAS significance but no assessable independent replication).
        # In that case a directional LLM verdict is unsafe even when n>0 source rows exist.
        if status in ("supported", "refuted") and metrics.get("directional_verdict_allowed") is False:
            result["llm_status"] = status
            result["status"] = "uncertain"
            result["judge"] = "llm+scope_guard"
            result["agrees_with_rule"] = ("uncertain" == baseline["status"]) if rule_applies else None
            result["rationale"] = (
                f"OVERRIDDEN by the evidence-scope guard: the LLM judge said {status!r}, but "
                "the validated capability marked the available data insufficient for a "
                "directional verdict. " + result["rationale"])
        # Direction guard: when the DETERMINISTIC predicted-vs-observed check was DECISIVE
        # (every directional expectation measured, significant, unanimous) and the LLM's
        # directional verdict contradicts it, the numbers win. An LLM reading of a truncated
        # metrics blob must not outvote an explicit per-gene comparison of the hypothesis's
        # own prediction against the result table. A non-decisive check never overrides —
        # partial coverage is exactly where model judgment adds value.
        if (baseline.get("judge") == "deterministic_direction" and baseline.get("decisive")
                and result["status"] in ("supported", "refuted")
                and baseline["status"] in ("supported", "refuted")
                and result["status"] != baseline["status"]):
            result["llm_status"] = result["status"]
            result["status"] = baseline["status"]
            result["judge"] = "llm+direction_guard"
            # The EMITTED verdict is the rule's verdict, so it agrees with the rule by
            # construction; flagging it DISAGREED would mark the strongest-evidence case as
            # contested. The model's divergence is recorded separately (llm_status +
            # llm_disagreed), not laundered into the rule-agreement statistic.
            result["agrees_with_rule"] = True
            result["llm_disagreed"] = True
            result["rationale"] = (
                f"OVERRIDDEN by the direction guard: the LLM judge said {result['llm_status']!r}, "
                f"but the deterministic predicted-vs-observed check was decisive and says "
                f"{baseline['status']!r} — {baseline.get('rationale', '')} "
                f"LLM's original rationale: {result['rationale']}")
        return result
    except Exception as e:
        return {**baseline, "note": f"LLM judge failed ({type(e).__name__}); "
                                    "deterministic verdict kept"}


def _parse_json(raw: str):
    try:
        from onko_loop.llm import extract_json
        return extract_json(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        return json.loads(m.group(0)) if m else {}
