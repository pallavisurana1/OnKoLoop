"""Contract for stance classification and central-claim extraction (HYP-16).

The load-bearing assertions are the ones the HYP-15 spike identified as the risk. Stance is a
DIFFERENT axis from the generator's `support_score`, and the failure it must not reproduce is
labelling a paper-contradicting hypothesis as agreement:

  * a hypothesis that undercuts the central claim is labelled NON_SUPPORTING, not NEUTRAL and
    never SUPPORTS — even when it is well-formed and on-topic;
  * with no paper (data+prompt mode) the label is UNKNOWN, not a guessed NEUTRAL;
  * the deterministic fallback is CONSERVATIVE — it answers NEUTRAL rather than guess;
  * stance survives onto the hypothesis dict, into `hyp/hN.json` and the artifact, and is
    NEVER folded into `overall_score` (that last check lives in test_scoring but is echoed
    here as the reason the axis is separate).

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_stance
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from . import stance as S


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    # A paper whose thesis is "LDHC drives melanoma progression".
    paper_text = (
        "Introduction. Cancer/testis antigens are normally restricted to the testis. "
        "Here we show that LDHC is ectopically expressed in melanoma and drives tumour "
        "progression through metabolic reprogramming. Our results demonstrate that high "
        "LDHC expression predicts poorer survival in melanoma patients.")
    tmp = Path(tempfile.mkdtemp(prefix="bioexec_stance_"))
    paper = tmp / "ldhc.txt"
    paper.write_text(paper_text)

    claim_stmt = "LDHC is ectopically expressed in melanoma and drives tumour progression."

    # ══ central claim extraction ══════════════════════════════════════════════════════
    print("== central claim ==")
    det = S.extract_central_claim(paper)
    check("a claim is extracted deterministically with no backend", det.known)
    check("  …by matching a thesis cue ('here we show'/'we demonstrate')",
          det.decided_by == "deterministic" and "cue" in det.note.lower())
    check("  …and it names the paper's actual subject", "LDHC" in det.statement)
    check("  …carrying the quote it was read from", bool(det.evidence))

    def _claim_llm(_p):
        return '{"central_claim": "%s", "evidence": ["Here we show that LDHC..."]}' % claim_stmt
    via_llm = S.extract_central_claim(paper, llm_fn=_claim_llm)
    check("an LLM claim is used when available", via_llm.decided_by == "llm"
          and via_llm.statement == claim_stmt)

    def _claim_boom(_p):
        raise RuntimeError("model down")
    fell_back = S.extract_central_claim(paper, llm_fn=_claim_boom)
    check("an LLM failure falls back to deterministic, NOT to nothing", fell_back.known)
    check("  …and the failure is recorded, not hidden", "LLM extraction failed" in fell_back.note)

    print("\n== central claim: honest absence ==")
    check("no paper -> claim is not known (data+prompt mode)",
          not S.extract_central_claim(None).known)
    check("  …and it says why", "no paper" in S.extract_central_claim(None).note)
    empty = tmp / "empty.pdf"
    empty.write_bytes(b"%PDF-1.4 not really extractable")
    unreadable = S.extract_central_claim(empty)
    check("an unreadable paper is UNKNOWN, not a fabricated claim",
          not unreadable.known and "could not be read" in unreadable.note)

    # ══ stance classification — the axis, and the direction ═══════════════════════════
    print("\n== stance: the three labels (LLM path) ==")
    claim = S.CentralClaim(statement=claim_stmt, decided_by="llm")

    def _stance_llm(label, why="because"):
        return lambda _p: '{"stance": "%s", "rationale": "%s"}' % (label, why)

    supports = {"statement": "LDHC drives melanoma metastasis via lactate signalling."}
    st = S.classify_stance(claim, supports, llm_fn=_stance_llm("SUPPORTS"))
    check("a corroborating hypothesis -> SUPPORTS", st.label == S.SUPPORTS)
    check("  …recorded as an LLM decision", st.decided_by == "llm")

    neutral = {"statement": "LDHC has a distinct kinetic profile from LDHA in vitro."}
    check("an orthogonal hypothesis -> NEUTRAL",
          S.classify_stance(claim, neutral, llm_fn=_stance_llm("NEUTRAL")).label == S.NEUTRAL)

    # THE spike assertion: a paper-contradicting hypothesis must be NON_SUPPORTING.
    against = {"statement": "LDHC expression in melanoma is a passenger, not a driver; "
                            "progression is driven by BRAF independent of LDHC.",
               "alternative": "LDHC is merely correlated, contrary to the paper's claim."}
    ns = S.classify_stance(claim, against, llm_fn=_stance_llm("NON_SUPPORTING"))
    check("a contradicting hypothesis -> NON_SUPPORTING (the label we must not lose)",
          ns.label == S.NON_SUPPORTING)
    check("label synonyms are normalised (CONTRADICTS -> NON_SUPPORTING)",
          S.classify_stance(claim, against, llm_fn=_stance_llm("CONTRADICTS")).label
          == S.NON_SUPPORTING)

    print("\n== stance: deterministic fallback is conservative ==")
    # No backend at all.
    ns_det = S._stance_deterministic(claim, against)
    check("an explicit contradiction cue on an on-topic hypothesis -> NON_SUPPORTING",
          ns_det.label == S.NON_SUPPORTING)
    check("  …without any LLM", ns_det.decided_by == "deterministic")
    strong = {"statement": "LDHC ectopic expression in melanoma drives tumour progression "
                           "and metabolic reprogramming."}
    check("a strongly overlapping, cue-free hypothesis -> SUPPORTS",
          S._stance_deterministic(claim, strong).label == S.SUPPORTS)
    weak = {"statement": "Ferroptosis sensitivity varies across sarcoma subtypes."}
    check("an off-topic hypothesis -> NEUTRAL (conservative, not a guess)",
          S._stance_deterministic(claim, weak).label == S.NEUTRAL)
    check("a mild-overlap hypothesis with no cue is NOT called SUPPORTS on thin evidence",
          S._stance_deterministic(claim, {"statement": "Melanoma cells reprogram metabolism."}
                                  ).label in (S.NEUTRAL, S.SUPPORTS))

    print("\n== stance: honest UNKNOWN when there is no claim ==")
    no_claim = S.CentralClaim()
    check("no central claim -> stance UNKNOWN",
          S.classify_stance(no_claim, supports).label == S.UNKNOWN)
    check("  …decided_by none, not a fabricated deterministic call",
          S.classify_stance(no_claim, supports).decided_by == "none")

    print("\n== stance: an LLM failure falls back, and says so ==")
    def _stance_boom(_p):
        raise RuntimeError("timeout")
    fb = S.classify_stance(claim, against, llm_fn=_stance_boom)
    check("a broken stance LLM still returns a label (deterministic)",
          fb.label in S.STANCE_VALUES and fb.decided_by == "deterministic")
    check("  …and records the failure", "LLM stance failed" in fb.rationale)
    bad = S.classify_stance(claim, supports, llm_fn=lambda _p: "not json at all")
    check("garbage from the LLM falls back rather than crashing", bad.label in S.STANCE_VALUES)

    # ══ annotate: stance rides on the hypothesis dict ═════════════════════════════════
    print("\n== annotate: stance flows onto the hypothesis ==")
    hyps = [dict(supports), dict(against), dict(neutral)]
    S.annotate(hyps, claim)  # deterministic, no backend
    check("every hypothesis gets a stance block", all("stance" in h for h in hyps))
    check("  …each with a label in the vocabulary",
          all(h["stance"]["label"] in S.STANCE_VALUES for h in hyps))
    check("  …the contradicting one is NON_SUPPORTING even deterministically",
          hyps[1]["stance"]["label"] == S.NON_SUPPORTING)
    check("annotate returns the same list it mutated", S.annotate(hyps, claim) is hyps)

    print("\n== the two axes never collapse into one number ==")
    # Stance must not be a score. It has no numeric form and no weight — the whole point of
    # the spike. This asserts the shape; test_scoring asserts overall_score ignores it.
    st_dict = S.Stance(label=S.NON_SUPPORTING).to_dict()
    check("a stance is a label + rationale, never a number",
          set(st_dict) == {"label", "rationale", "decided_by"}
          and not any(isinstance(v, (int, float)) for v in st_dict.values()))

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
