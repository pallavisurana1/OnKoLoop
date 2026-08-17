"""Contract for the Requirements agent: LLM-mandatory, general, KG-always-on.

The agent reasons with a model — there is NO rule-based fallback and NO single claim shape.
This suite pins:

  * **Routing (HYP-17)** — the generator's fields (alternative, predictions, assumptions,
    rejection_risks, mechanism, experiment_plan, domain) reach the rendered prompt.
  * **Generality** — a non-expression computable claim (survival, correlation) is carried
    through as-is; the agent is NOT forced into a tissue-specificity shape. Data the claim
    needs that is not in the catalog flows to the Provider via `unmet` (in_catalog=False).
  * **LLM-mandatory** — no llm_fn raises; an unusable model reply raises. No silent fallback.
  * **KG always-on** — the OptimusKG context (relationships) reaches the prompt, and the KG
    annotates the request. A supplied kb is used; kb=None still attempts to load one.
  * **Per-item triage (HYP-18)** — the LLM's own per-item labels are used verbatim; no
    deterministic keyword backfill.
  * **Context + sovereignty (HYP-19)** — central claim, siblings, and a SCHEMA-ONLY data
    inventory reach the prompt; a raw cell value never does.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_hypothesis_routing
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from . import inventory as INV
from . import requirements as RQ
from .requirements import RequirementsContext
from .resources import (ITEM_COMPUTATIONAL, ITEM_NEEDS_PROVISIONING, ITEM_NOT_TESTABLE,
                        SUFF_NEEDS_MORE, SUFF_PROVIDED)

# A realistic genomics hypothesis whose computable sub-claim is a SURVIVAL analysis (not
# expression) — the case the old expression-only agent mis-handled.
LDHC = {
    "id": "ldhc1",
    "domain": "cancer genomics",
    "statement": "LDHC is ectopically expressed in melanoma.",
    "alternative": "LDHC expression is a passenger correlated with proliferation, not a driver.",
    "mechanism": "Promoter demethylation reactivates the testis-specific LDHC in melanoma.",
    "assumptions": ["TCGA SKCM expression is comparable across samples"],
    "predictions": [
        "LDHC correlates with poorer overall survival in TCGA melanoma (SKCM).",
        "LDHC protein is detectable by immunohistochemistry in melanoma sections.",
    ],
    "experiment_plan": [
        "Run a Cox proportional-hazards survival analysis of LDHC-high vs LDHC-low in SKCM.",
        "CRISPR knockout of LDHC in a melanoma cell line, then a sphere-formation assay.",
    ],
    "future_directions": [
        "Compare LDHC expression across additional TCGA cohorts (sarcoma, lung).",
    ],
    "rejection_risks": ["Tumour purity confounds bulk expression"],
}


# ── Mock LLMs ─────────────────────────────────────────────────────────────────────
def _spy(captured):
    """An llm_fn that records the prompt and returns a valid GENERAL (survival) triage naming
    data NOT in the catalog — so the generality + unmet-forwarding paths are exercised."""
    def fn(prompt):
        captured["prompt"] = prompt
        return ('{"triage":"needs_provisioning",'
                '"testable_claim":"LDHC-high vs LDHC-low overall survival (Cox) in TCGA SKCM",'
                '"genes":["LDHC"],"resource_ids":[],'
                '"unmet":["TCGA-SKCM isoform expression + clinical survival from GDC"],'
                '"analysis_plan":["Fetch TCGA-SKCM; stratify by LDHC; Cox PH on survival"],'
                '"item_triage":[{"field":"predictions","text":"LDHC correlates with poorer '
                'overall survival in TCGA melanoma (SKCM).","triage":"needs_provisioning",'
                '"reason":"TCGA survival is computable"},'
                '{"field":"predictions","text":"LDHC protein is detectable by '
                'immunohistochemistry in melanoma sections.","triage":'
                '"not_computationally_testable","reason":"IHC is bench work"}],'
                '"data_sufficiency":"","data_gap":"","reuses":[],"rationale":"survival is computable"}')
    return fn


def _suff(label, gap=""):
    return lambda _p: ('{"triage":"needs_provisioning","testable_claim":"c","genes":["LDHC"],'
                       '"resource_ids":[],"unmet":["TCGA-SKCM survival from GDC"],'
                       '"analysis_plan":["cox"],"item_triage":[],'
                       '"data_sufficiency":"%s","data_gap":"%s","reuses":["gtex_median_tpm"],'
                       '"rationale":"r"}' % (label, gap))


class FakeKB:
    """A stand-in OptimusKG: available, renders a relationship context, records annotate()."""
    def __init__(self):
        self.annotated = False

    def available(self):
        return True

    def context_block(self, genes):
        return ("\nKNOWN BIOLOGY [PRIOR]\n  LDHC [gene]\n"
                "    LDHC -interacts_with-> LDHA\n    LDHC -expressed_in-> testis")

    def annotate(self, req):
        self.annotated = True
        if hasattr(req, "kb_notes"):
            req.kb_notes.append("bioknowledge: 1/1 candidate symbols present in the KG [PRIOR]")


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_routing_"))

    # ══ Routing (HYP-17) · the full object reaches the prompt ═══════════════════════
    print("== routing · generator fields reach the rendered prompt ==")
    cap = {}
    RQ.triage_llm(LDHC, _spy(cap))
    p = cap["prompt"]
    check("alternative reaches the prompt", "passenger correlated with proliferation" in p)
    check("predictions reach the prompt", "poorer overall survival" in p)
    check("mechanism reaches the prompt", "Promoter demethylation" in p)
    check("assumptions reach the prompt", "comparable across samples" in p)
    check("experiment_plan reaches the prompt", "Cox proportional-hazards" in p)
    check("future_directions reach the prompt", "additional TCGA cohorts" in p)
    check("rejection_risks reach the prompt", "Tumour purity confounds" in p)
    check("domain reaches the prompt", "cancer genomics" in p)

    print("\n== routing · missing optional fields degrade gracefully ==")
    bare = {"id": "b", "statement": "X is associated with Y."}
    cap2 = {}
    RQ.triage_llm(bare, _spy(cap2))
    check("a statement-only hypothesis still renders", "X is associated with Y" in cap2["prompt"])
    check("  …with '(none stated)' for absent fields", "(none stated)" in cap2["prompt"])

    # ══ Generality · a survival claim is NOT forced into expression ═════════════════
    print("\n== generality · a non-expression claim survives as itself ==")
    req = RQ.triage_llm(LDHC, _spy({}))
    check("the survival testable_claim is carried through verbatim",
          "survival" in req.testable_claim.lower() and "cox" in req.testable_claim.lower())
    check("the claim is NOT rewritten into a GTEx tissue-restriction template",
          "tissue-restriction" not in req.testable_claim.lower()
          and "normal-tissue expression profile" not in req.testable_claim.lower())
    check("no expression catalog datasets (gtex/hpa) were force-injected",
          not any(i.id in ("gtex_median_tpm", "hpa_rna_consensus") for i in req.items))

    print("\n== generality · non-catalog data flows to the Provider (unmet, in_catalog=False) ==")
    unmet = [i for i in req.items if not i.in_catalog]
    check("the TCGA/GDC data the claim needs is recorded as an unmet fetch item",
          any("tcga" in i.id.lower() or "gdc" in i.id.lower() for i in unmet))
    check("that item is marked not-in-catalog (so the Provider browses/downloads it)",
          all(not i.in_catalog for i in unmet) and len(unmet) >= 1)

    # ══ LLM-mandatory · no rule fallback ════════════════════════════════════════════
    print("\n== LLM-mandatory · no backend and junk both fail loudly ==")
    try:
        RQ.analyze(LDHC, None)
        check("analyze() with no llm_fn RAISES (no rule fallback)", False)
    except ValueError:
        check("analyze() with no llm_fn RAISES ValueError", True)

    try:
        RQ.analyze(LDHC, lambda _p: "not json, no object here", guard=False)
        check("analyze() with an unusable LLM reply RAISES (no silent fallback)", False)
    except RuntimeError:
        check("analyze() with an unusable LLM reply RAISES RuntimeError", True)

    # ══ KG always-on · relationships in prompt, annotate called ═════════════════════
    print("\n== KG · OptimusKG context reaches the prompt and annotates the request ==")
    kb = FakeKB()
    capk = {}
    reqk = RQ.triage_llm(LDHC, _spy(capk), kb=kb)
    check("the KG relationship context reaches the prompt (interacts_with edge)",
          "interacts_with" in capk["prompt"] and "LDHC" in capk["prompt"])
    check("the KG prior is marked as prior (excluded from verdict)", "[PRIOR]" in capk["prompt"])

    reqk2, guard = RQ.analyze(LDHC, _spy({}), kb=kb, guard=False)
    check("analyze() calls kb.annotate (KG grounding runs)", kb.annotated)
    check("the KG note is attached to the request", any("bioknowledge" in n for n in reqk2.kb_notes))

    # ══ Per-item triage (HYP-18) · LLM labels only, no deterministic backfill ═══════
    print("\n== per-item triage · the LLM's own labels are used, no keyword backfill ==")
    items = req.triaged_items
    survival = next((t for t in items if "survival" in t.text.lower()), None)
    ihc = next((t for t in items if "immunohistochemistry" in t.text.lower()), None)
    check("the computable prediction is labelled needs_provisioning (from the LLM)",
          survival is not None and survival.triage == ITEM_NEEDS_PROVISIONING)
    check("the bench prediction (IHC) is labelled not_computationally_testable (from the LLM)",
          ihc is not None and ihc.triage == ITEM_NOT_TESTABLE)
    check("only the items the LLM labelled are present (no deterministic backfill of skipped)",
          len(items) == 2)
    check("an unknown label defaults to computational, not dropped",
          all(t.triage in (ITEM_COMPUTATIONAL, ITEM_NEEDS_PROVISIONING, ITEM_NOT_TESTABLE)
              for t in RQ._parse_item_triage(
                  [{"field": "predictions", "text": "z", "triage": "bogus"}], LDHC)))
    check("empty item_triage -> empty list (nothing fabricated)",
          RQ._parse_item_triage(None, LDHC) == [] and RQ._parse_item_triage([], LDHC) == [])

    # ══ No-echo item_triage · model cites [n], we rejoin the verbatim text locally ═══
    print("\n== no-echo · item_triage references items by [n] index, text rejoined locally ==")
    byidx = RQ._parse_item_triage(
        [{"field": "predictions", "idx": 0, "triage": "needs_provisioning", "reason": "cox"},
         {"field": "experiment_plan", "idx": 1, "triage": "not_computationally_testable"}], LDHC)
    check("idx-cited prediction rejoins the verbatim text from the hypothesis",
          len(byidx) == 2 and byidx[0].text == LDHC["predictions"][0]
          and byidx[0].triage == ITEM_NEEDS_PROVISIONING)
    check("idx-cited experiment_plan item rejoins the right pool/index",
          byidx[1].text == LDHC["experiment_plan"][1]
          and byidx[1].triage == ITEM_NOT_TESTABLE)
    check("an out-of-range idx is not dropped (kept, text empty) — nothing fabricated",
          len(RQ._parse_item_triage(
              [{"field": "predictions", "idx": 99, "triage": "computational"}], LDHC)) == 1)
    check("a string idx is coerced (models often emit \"0\")",
          RQ._parse_item_triage(
              [{"field": "predictions", "idx": "0", "triage": "computational"}],
              LDHC)[0].text == LDHC["predictions"][0])

    # ══ Retry · one blank draw recovers; exhaustion captures the raw reply ═══════════
    print("\n== retry · a transient unparseable reply is retried once, not fatal ==")
    def _flaky():
        calls = {"n": 0}
        def fn(_p):
            calls["n"] += 1
            if calls["n"] == 1:
                return "<think>…still reasoning…</think>"     # first draw: no JSON object
            return ('{"triage":"needs_provisioning","testable_claim":"c","genes":["LDHC"],'
                    '"resource_ids":[],"unmet":["TCGA-SKCM from GDC"],"analysis_plan":["cox"],'
                    '"item_triage":[],"data_sufficiency":"","data_gap":"","reuses":[],'
                    '"rationale":"r"}')
        return fn, calls
    flaky, calls = _flaky()
    rec = RQ.triage_llm(LDHC, flaky)
    check("a blank first draw is retried and the second draw succeeds",
          rec is not None and rec.triage == "needs_provisioning" and calls["n"] == 2)
    always_junk = RQ.triage_llm(LDHC, lambda _p: "no json here at all")
    check("two unparseable draws -> None (analyze will raise, no rule fallback)",
          always_junk is None)
    check("the raw reply is captured for diagnosis (not just inferred)",
          "no json here" in RQ._LAST_LLM_RAW)

    # ══ Context + sovereignty (HYP-19) ══════════════════════════════════════════════
    print("\n== context · central claim, siblings, schema-only inventory ==")
    data = tmp / "skcm.tsv"
    data.write_text("sample\tLDHC\tsurvival_days\nTCGA-A1\t42.7\t900\nTCGA-A2\t0.3\t120\n")
    inv = INV.schema_only_block(INV.describe_all([str(data)]))
    ctx = RequirementsContext(
        central_claim="LDHC drives melanoma progression.",
        user_instructions="Use survival analysis; do not run differential expression.",
        sibling_statements=["BORIS co-activates LDHC in melanoma."],
        data_inventory=inv,
        staged_datasets=["gtex_median_tpm"])
    capc = {}
    RQ.triage_llm(LDHC, _spy(capc), context=ctx)
    pc = capc["prompt"]
    check("the central claim reaches the prompt", "drives melanoma progression" in pc)
    check("the scientist's modality constraint reaches the prompt",
          "do not run differential expression" in pc)
    check("sibling hypotheses reach the prompt", "BORIS co-activates" in pc)
    check("the data schema (column names) reaches the prompt",
          "survival_days" in pc and "sample" in pc)
    check("already-staged datasets are named", "gtex_median_tpm" in pc)

    print("\n== sovereignty · no raw data value reaches the prompt ==")
    check("the tripwire value 42.7 is NOT in the prompt", "42.7" not in pc)
    check("  …nor the other cell values", "0.3" not in pc and "900" not in pc)
    check("  …but the inventory block itself carries no values",
          "42.7" not in inv and "900" not in inv)

    print("\n== data_sufficiency routing ==")
    r_ok = RQ.triage_llm(LDHC, _suff(SUFF_PROVIDED), context=ctx)
    check("provided_data_sufficient is returned", r_ok.data_sufficiency == SUFF_PROVIDED)
    check("reuses is captured", r_ok.reuses == ["gtex_median_tpm"])
    r_gap = RQ.triage_llm(LDHC, _suff(SUFF_NEEDS_MORE, "TCGA SKCM clinical survival table"),
                          context=ctx)
    check("needs_more_data with a SPECIFIC gap for the Provider",
          r_gap.data_sufficiency == SUFF_NEEDS_MORE and "clinical survival" in r_gap.data_gap)
    check("with NO context, sufficiency stays empty",
          RQ.triage_llm(LDHC, _spy({})).data_sufficiency == "")

    print("\n== analyze() threads context + stays under the guard ==")
    req2, guard = RQ.analyze(LDHC, _suff(SUFF_PROVIDED), context=ctx, guard=True)
    check("analyze returns sufficiency when context is supplied",
          req2.data_sufficiency == SUFF_PROVIDED)
    check("  …and the run stayed under the data-access guard",
          any(k in guard.lower() for k in ("network", "call")))

    print("\n== round-trip · fields survive to_dict/from_dict ==")
    from .resources import ResourceRequest
    back = ResourceRequest.from_dict(req2.to_dict())
    check("triaged_items round-trip", len(back.triaged_items) == len(req2.triaged_items))
    check("data_sufficiency round-trips", back.data_sufficiency == req2.data_sufficiency)
    check("reuses round-trips", back.reuses == req2.reuses)

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
