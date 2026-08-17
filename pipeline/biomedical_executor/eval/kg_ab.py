"""Does OptimusKG help the Requirements agent? Run analyze() WITH vs WITHOUT the KG on the
same hypotheses + same model, and print the difference. A/B diagnostic, not a unit test.

    BIOEXEC_KG=~/geomicVar/kg_subsets/requirements OLLAMA_HOST=http://localhost:11434 \
    EXECUTOR_LLM_BACKEND=ollama BIOEXEC_MODELS=$PWD/models.yaml \
    python -m biomedical_executor.eval.kg_ab <hypotheses.json> [--model KEY] [--n N]
"""
from __future__ import annotations

import argparse
import json
import sys

from ..coscientist import requirements as RQ
from ..coscientist.bioknowledge import load_kb, NullKnowledgeBase
from ..loop import llm as _llm


def _load(path):
    d = json.load(open(path))
    return d.get("hypotheses", d if isinstance(d, list) else [])


def _fmt(req):
    unmet = [i.id for i in req.items if not i.in_catalog][:4]
    catalog = [i.id for i in req.items if i.in_catalog and i.kind == "dataset"]
    return (f"    triage : {req.triage}\n"
            f"    claim  : {req.testable_claim[:200]}\n"
            f"    genes  : {req.genes}\n"
            f"    catalog datasets : {catalog}\n"
            f"    unmet (to fetch) : {unmet}\n"
            f"    kb_notes         : {[n[:90] for n in req.kb_notes[:3]]}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hypotheses")
    ap.add_argument("--model", default="nemotron-super-120b-dgx")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args(argv)

    hyps = _load(args.hypotheses)[:args.n]
    llm_fn = lambda p: _llm.complete(p, model=args.model, temperature=0.0)  # noqa: E731

    kb_on = load_kb()
    kb_off = NullKnowledgeBase("A/B: KG disabled")
    print(f"model: {args.model}   KG available: {kb_on.available()}   n={len(hyps)}")
    print(f"KG genes present check: BRCA1 -> {bool(kb_on.describe('BRCA1'))}" if hasattr(kb_on, "describe") else "")

    helped = same = 0
    for i, h in enumerate(hyps, 1):
        print("=" * 84)
        print(f"[{i}] {h.get('statement','')[:170]}")
        out = {}
        for label, kb in (("NO-KG  ", kb_off), ("WITH-KG", kb_on)):
            print(f"  --- {label} " + "-" * 60)
            try:
                req, _ = RQ.analyze(h, llm_fn, kb=kb, guard=True)
                out[label] = req
                print(_fmt(req))
            except Exception as e:
                print(f"    ERROR {type(e).__name__}: {e}")
        a, b = out.get("NO-KG  "), out.get("WITH-KG")
        if a and b:
            diff = (a.testable_claim != b.testable_claim) or (a.triage != b.triage) or \
                   (sorted(a.genes) != sorted(b.genes))
            print(f"  >> KG CHANGED THE OUTPUT: {diff}"
                  + ("  (claim/triage/genes differ)" if diff else "  (identical)"))
            helped += diff
            same += not diff
    print("=" * 84)
    print(f"KG changed the requirements output on {helped}/{helped + same} hypotheses.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
