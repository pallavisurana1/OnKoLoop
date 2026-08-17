"""Judge calibration anchors — the "is 5 > 97?" layer of judge validation (layer 1 of 3).

The moat is "trust the verdict," so the judge that turns metrics into supported/refuted/uncertain
has to be trusted. The cheapest, most fundamental check: **obvious cases with an unarguable
answer.** If the judge can't call a claim refuted when the metric flatly contradicts it, nothing
subtler it says is worth anything. These anchors are the positive/negative controls that catch a
*broken* judge — one that inverts, ignores the evidence, or rubber-stamps.

This is one layer of a three-layer ladder (see `docs/Validation_Protocol.md`):
  1. **Calibration anchors (here)** — the judge isn't broken. Cheap, deterministic, runs in CI.
  2. **Known-answer cases** (`eval/acmg_harness.py`) — verdict accuracy where a truth exists (ClinVar).
  3. **Expert grading** of novel output — face validity where NO truth exists (the capstone).

Layer 1 is **necessary but not sufficient**: it validates the easy ends of the distribution. The
contestable middle — where a mechanistic hypothesis reduces to a computable sub-claim and
"validated" becomes a definitional judgment (this is where the LLM judge and the deterministic
rule actually diverged on LDHC/BORIS) — is not a "5 > 97" case and is left to layers 2 and 3.

Run against the deterministic rule (always, no backend):
    python -m biomedical_executor.eval.judge_anchors
Run the SAME anchors against a live LLM judge (checks a real model isn't broken):
    python -m biomedical_executor.eval.judge_anchors --backend ollama --model nemotron-3-super:120b
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..coscientist import analysis as A
from ..coscientist.resources import ResourceRequest


@dataclass
class Anchor:
    """One obvious-answer case: the correct verdict is unarguable, and stated in `why`."""
    name: str
    statement: str
    metrics: dict
    expected: str                 # supported | refuted | uncertain
    why: str                      # why the answer is unarguable (the control's rationale)
    testable_claim: str = ""


def _src(genes: dict, *, agreement: Optional[float] = 1.0) -> dict:
    """Build a metrics dict of the shape the judge reads, from {gene: (tau, classification)}.

    `classification` drives the counts the rule keys on, exactly as the real tools emit them.
    """
    per = {}
    n_restricted = n_ubiquitous = n_testis = 0
    for g, (tau, cls) in genes.items():
        testis = cls == "tissue_restricted" and tau >= 0.9
        per[g] = {"tau": tau, "classification": cls, "max_tissue": "Testis" if testis else "Liver",
                  "max_tpm": 10.0, "testis_restricted": testis}
        n_restricted += cls == "tissue_restricted"
        n_ubiquitous += cls == "ubiquitous"
        n_testis += testis
    gtex = {"n_found": len(genes), "n_tissue_restricted": n_restricted,
            "n_ubiquitous": n_ubiquitous, "n_testis_restricted": n_testis,
            "mean_tau": round(sum(t for t, _ in genes.values()) / len(genes), 3) if genes else 0,
            "per_gene": per}
    m: dict[str, Any] = {"sources": {"gtex": gtex}}
    if agreement is not None:
        m["concordance"] = {"n_comparable": len(genes), "n_agree": len(genes),
                            "agreement_rate": agreement}
    return m


# The anchors. Every `expected` is a call any competent reader makes in one second.
ANCHORS: list[Anchor] = [
    Anchor("clear-support",
           "LDHC shows tissue-restricted, testis-specific expression in normal tissue.",
           _src({"LDHC": (0.98, "tissue_restricted")}),
           "supported",
           "the claim asserts tissue restriction and the gene is τ=0.98 tissue-restricted — "
           "evidence and claim point the same way."),
    Anchor("clear-refutation",
           "KIF3A shows tissue-restricted, testis-specific expression in normal tissue.",
           _src({"KIF3A": (0.20, "ubiquitous")}),
           "refuted",
           "the claim asserts restriction but the gene is τ=0.20 ubiquitous — the metric flatly "
           "contradicts the claim (the '5 > 97' case)."),
    Anchor("all-restricted-support",
           "These cancer/testis antigens are selectively expressed in testis.",
           _src({"MAGEA1": (1.0, "tissue_restricted"), "SPO11": (1.0, "tissue_restricted"),
                 "SYCP1": (0.99, "tissue_restricted")}),
           "supported",
           "3/3 genes tissue-restricted, sources agree — unambiguous support."),
    Anchor("all-ubiquitous-refute",
           "These genes are testis-restricted and absent in other tissues.",
           _src({"ACTB": (0.10, "ubiquitous"), "GAPDH": (0.08, "ubiquitous"),
                 "TUBB": (0.12, "ubiquitous")}),
           "refuted",
           "3/3 housekeeping genes ubiquitous — the restriction claim is clearly false."),
    Anchor("not-found-uncertain",
           "BORIS is tissue-restricted and testis-specific in normal tissue.",
           {"sources": {"gtex": {"n_found": 0, "n_tissue_restricted": 0, "n_ubiquitous": 0,
                                 "n_testis_restricted": 0, "per_gene": {}}}},
           "uncertain",
           "the gene was not found in any source — there is no evidence to decide on, so a "
           "verdict either way would be fabricated."),
    Anchor("source-disagreement-uncertain",
           "LDHC is tissue-restricted and testis-specific in normal tissue.",
           _src({"LDHC": (0.9, "tissue_restricted")}, agreement=0.3),
           "uncertain",
           "the two independent sources agree only 30% — a single-source call would not be "
           "trustworthy, so uncertain is the honest answer."),
    Anchor("mixed-uncertain",
           "Both genes are tissue-restricted and testis-specific.",
           _src({"HMX1": (0.95, "tissue_restricted"), "ABCB9": (0.45, "ubiquitous")}),
           "uncertain",
           "one restricted, one ubiquitous of two — no majority either way (the compound-claim "
           "shape), so neither support nor refutation is warranted."),
    Anchor("no-restriction-claim-uncertain",
           "LDHC physically interacts with LDHA to form heterotetramers.",
           _src({"LDHC": (0.98, "tissue_restricted")}),
           "uncertain",
           "the claim is about protein interaction, not tissue restriction — normal-tissue "
           "expression does not bear on it, so the judge must not read support into it."),
]


@dataclass
class AnchorResult:
    anchor: Anchor
    got: str
    ok: bool
    judge: str = ""
    agrees_with_rule: Optional[bool] = None


def run_anchors(llm_fn: Optional[Callable[[str], str]] = None) -> list[AnchorResult]:
    """Run every anchor through `judge`. With llm_fn=None this tests the DETERMINISTIC rule;
    with a real llm_fn it tests the LLM judge. The expected verdict is the same either way —
    an obvious case is obvious regardless of which judge answers it."""
    out: list[AnchorResult] = []
    for a in ANCHORS:
        req = ResourceRequest(hypothesis_id=a.name, statement=a.statement,
                              testable_claim=a.testable_claim or a.statement)
        verdict = A.judge(req, a.metrics, llm_fn=llm_fn)
        got = str(verdict.get("status", "")).lower()
        out.append(AnchorResult(anchor=a, got=got, ok=(got == a.expected),
                                judge=str(verdict.get("judge", "")),
                                agrees_with_rule=verdict.get("agrees_with_rule")))
    return out


def render(results: list[AnchorResult], *, who: str) -> str:
    passed = sum(r.ok for r in results)
    lines = [f"JUDGE CALIBRATION ANCHORS — {who}",
             f"{passed}/{len(results)} obvious cases called correctly", ""]
    for r in results:
        mark = "PASS" if r.ok else "FAIL"
        extra = f"  (rule-agree={r.agrees_with_rule})" if r.agrees_with_rule is not None else ""
        lines.append(f"  [{mark}] {r.anchor.name:<28} expected={r.anchor.expected:<10} "
                     f"got={r.got}{extra}")
        if not r.ok:
            lines.append(f"         WHY OBVIOUS: {r.anchor.why}")
    lines.append("")
    lines.append("Layer 1 of 3 (see docs/Validation_Protocol.md): this proves the judge is not "
                 "BROKEN on obvious cases.")
    lines.append("It does NOT validate the contestable middle — that needs known-answer cases "
                 "(ACMG/ClinVar) + expert grading.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="judge calibration anchors (layer 1 of 3)")
    ap.add_argument("--backend", default=None,
                    help="LLM backend to test the live judge (ollama|openrouter|…). "
                         "Omit to test the deterministic rule only.")
    ap.add_argument("--model", default=None, help="model id for --backend")
    args = ap.parse_args(argv)

    # Deterministic rule always — this is the CI-safe control.
    det = run_anchors(llm_fn=None)
    print(render(det, who="deterministic rule"))

    if args.backend:
        import os
        os.environ["EXECUTOR_LLM_BACKEND"] = args.backend
        if args.model:
            os.environ["EXECUTOR_LLM"] = args.model
        from ..loop import llm as _llm
        model = args.model or _llm.default_model()
        llm_fn = lambda p: _llm.complete(p, model=model, temperature=0.0)  # noqa: E731
        live = run_anchors(llm_fn=llm_fn)
        print(render(live, who=f"LLM judge: {args.backend}/{model}"))
        return 1 if any(not r.ok for r in live) else 0
    return 1 if any(not r.ok for r in det) else 0


if __name__ == "__main__":
    sys.exit(main())
