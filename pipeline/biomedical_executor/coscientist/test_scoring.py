"""Contract for HYP-20 selection: gate, re-weighting, breakdown, and the stance firewall.

The assertion this file exists for is the last one: **a hypothesis's stance must not change
its selection score.** The build plan forbids ranking on agreement with the paper, because a
well-formed NON_SUPPORTING hypothesis is among the most valuable outputs and ranking on
agreement builds in confirmation bias. The HYP-15 spike confirmed `support_score` is
evidential support, not stance, so the ranking was already safe — this pins it so a future
edit cannot quietly wire stance into the score.

The rest: the hard gate drops the not-computationally-testable BEFORE ranking; survivors rank
by the re-weighting; the per-component breakdown is persisted; and the default path (no
weights, no gate) is byte-for-byte the old `overall_score` ordering existing callers depend on.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_scoring
"""
from __future__ import annotations

import sys

from . import generator as GEN


def _hyp(hid, **scores):
    """A hypothesis with a computable shape (gene + expression) unless overridden."""
    base = {"id": hid,
            "statement": f"{scores.pop('stmt', 'LDHC')} is tissue-restricted and testis-"
                         "specific in normal tissue by RNA expression.",
            "predictions": ["LDHC shows testis-restricted expression across GTEx tissues"]}
    base.update({f"{k}_score": v for k, v in scores.items()})
    return base


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    # ══ backward compatibility — default path is unchanged ════════════════════════════
    print("== default path still ranks by overall_score ==")
    hs = [_hyp("a", overall=0.5), _hyp("b", overall=0.9), _hyp("c", overall=0.7)]
    ranked = GEN.rank_and_extract(hs, top_k=2)
    check("default (no weights, no gate) ranks by overall_score, descending",
          [e.hypothesis_id for e in ranked] == ["b", "c"])
    check("top_k trims after ranking", len(ranked) == 2)
    check("no selection breakdown is attached on the default path",
          "selection" not in hs[0])

    # ══ HYP-20 · the re-weighting ═════════════════════════════════════════════════════
    print("\n== selection re-weights toward the executor's needs ==")
    # Two hypotheses with the SAME overall_score but different profiles: one highly
    # falsifiable+specific, one novel+risky. The re-weighting must prefer the first.
    testable = _hyp("testable", overall=0.6, falsifiability=0.95, specificity=0.9,
                    feasibility=0.9, novelty=0.3, support=0.4, risk=0.1)
    speculative = _hyp("speculative", overall=0.6, falsifiability=0.3, specificity=0.3,
                       feasibility=0.4, novelty=0.95, support=0.4, risk=0.8)
    kept, _ = GEN.select([speculative, testable], top_k=2,
                         weights=GEN.SELECTION_WEIGHTS)
    check("the falsifiable+specific hypothesis outranks the novel+risky one",
          kept[0].hypothesis_id == "testable")
    check("  …even though their overall_score is identical",
          testable["overall_score"] == speculative["overall_score"])

    print("\n== risk subtracts ==")
    lo = _hyp("lo_risk", falsifiability=0.7, specificity=0.7, feasibility=0.7, risk=0.1)
    hi = _hyp("hi_risk", falsifiability=0.7, specificity=0.7, feasibility=0.7, risk=0.9)
    check("higher risk yields a lower selection score",
          GEN.selection_breakdown(hi)["score"] < GEN.selection_breakdown(lo)["score"])
    check("the risk component is negative", GEN.selection_breakdown(hi)["components"]["risk"] < 0)

    # ══ HYP-20 · the breakdown is auditable ═══════════════════════════════════════════
    print("\n== the breakdown is recorded ==")
    b = GEN.selection_breakdown(testable)
    check("breakdown has a component per weight",
          set(b["components"]) == set(GEN.SELECTION_WEIGHTS))
    check("the total equals the sum of components",
          abs(b["score"] - sum(b["components"].values())) < 1e-9)
    check("the weights used are recorded alongside", b["weights"] == GEN.SELECTION_WEIGHTS)
    kept, _ = GEN.select([testable], top_k=1, weights=GEN.SELECTION_WEIGHTS)
    check("selection is persisted onto the hypothesis for the artifact",
          "selection" in testable and testable["selection"]["score"] == b["score"])
    check("a missing sub-score defaults to 0.5 (the critic's own fallback), not 0",
          GEN.selection_breakdown({"id": "bare"})["components"]["falsifiability"]
          == round(0.28 * 0.5, 4))

    # ══ HYP-20 · the hard gate ════════════════════════════════════════════════════════
    print("\n== no pre-selection gate: hypotheses flow to the LLM Requirements agent ==")
    wet = {"id": "wetlab", "overall_score": 0.99,
           "statement": "CRISPR knockout of LDHC followed by a sphere-formation assay reduces "
                        "melanoma colony formation in vivo.",
           "experiment_plan": ["Lentiviral shRNA knockdown", "xenograft mouse model"]}
    kept, dropped = GEN.select([wet, testable], top_k=5, weights=GEN.SELECTION_WEIGHTS,
                               gate=True)
    check("a bench-only hypothesis is NOT pre-dropped (LLM Requirements triages it downstream)",
          "wetlab" in [e.hypothesis_id for e in kept])
    check("nothing is pre-dropped at selection any more", dropped == [])
    check("a computable hypothesis is selected too",
          "testable" in [e.hypothesis_id for e in kept])

    print("\n== gate is a no-op hook (testability decided by Requirements, not keywords) ==")
    only_wet = GEN.select([wet], top_k=5, weights=GEN.SELECTION_WEIGHTS, gate=True)
    check("a single bench hypothesis is still selected (no pre-gate to zero the run)",
          len(only_wet[0]) == 1 and only_wet[1] == [])

    malformed = _hyp("placeholder")
    malformed["comparison_validation"] = {
        "fatal": True, "issues": ["[FATAL] Placeholder entity/value in scientific hypothesis: XYZ"]}
    clean = _hyp("clean")
    kept_integrity, dropped_integrity = GEN.select(
        [malformed, clean], top_k=2, weights=GEN.SELECTION_WEIGHTS, gate=True)
    check("deterministically malformed hypotheses are removed before provisioning",
          [h.hypothesis_id for h in kept_integrity] == ["clean"] and
          dropped_integrity == [malformed])

    print("\n== gate off by default ==")
    _, dropped2 = GEN.select([wet, testable], top_k=5)
    check("with gate=False nothing is dropped", dropped2 == [])

    # ══ THE firewall · stance never touches the score ═════════════════════════════════
    print("\n== ranking NEVER depends on stance (the confirmation-bias guard) ==")
    from . import stance as S
    base = _hyp("h", falsifiability=0.8, specificity=0.7, feasibility=0.6, novelty=0.4,
                support=0.5, risk=0.3)
    score_no_stance = GEN.selection_breakdown(base)["score"]
    for label in (S.SUPPORTS, S.NEUTRAL, S.NON_SUPPORTING):
        h = dict(base)
        h["stance"] = {"label": label, "rationale": "x", "decided_by": "llm"}
        check(f"selection score is identical with stance={label}",
              GEN.selection_breakdown(h)["score"] == score_no_stance)
    check("'stance' is not a key in SELECTION_WEIGHTS",
          "stance" not in GEN.SELECTION_WEIGHTS)
    check("'support' in the weights is small (evidential, not the dominant term)",
          GEN.SELECTION_WEIGHTS["support"] <= 0.10)

    # A NON_SUPPORTING hypothesis with strong executor-facing scores must be able to rank
    # FIRST — the whole point of not ranking on agreement.
    supporter = _hyp("supporter", falsifiability=0.4, specificity=0.4, feasibility=0.4)
    supporter["stance"] = {"label": S.SUPPORTS}
    contrarian = _hyp("contrarian", falsifiability=0.95, specificity=0.9, feasibility=0.9)
    contrarian["stance"] = {"label": S.NON_SUPPORTING}
    kept, _ = GEN.select([supporter, contrarian], top_k=2, weights=GEN.SELECTION_WEIGHTS)
    check("a strong NON_SUPPORTING hypothesis can rank ABOVE a weak SUPPORTING one",
          kept[0].hypothesis_id == "contrarian")

    print("\n== claim-portfolio selection avoids single-concept fixation ==")
    same_claim_high = _hyp("c1-high", overall=0.95)
    same_claim_high["source_claim_ids"] = ["C1"]
    same_claim_second = _hyp("c1-second", overall=0.90)
    same_claim_second["source_claim_ids"] = ["C1"]
    different_claim = _hyp("c2", overall=0.70)
    different_claim["source_claim_ids"] = ["C2"]
    kept, _ = GEN.select([same_claim_high, same_claim_second, different_claim], top_k=2,
                         diversify_claims=True)
    check("top two cover distinct source claims before taking a duplicate",
          [e.hypothesis_id for e in kept] == ["c1-high", "c2"])
    check("selection records the claim-coverage policy",
          all(e.raw.get("selection_policy") == "claim_coverage_then_score" for e in kept))

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
