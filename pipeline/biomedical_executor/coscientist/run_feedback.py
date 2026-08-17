"""CLI for the Phase-3 feedback loop + gold audit (Architecture B) on the variant vertical.

Runs the BLIND self-improvement loop on a hypothesis against a variant file, then the offline
GOLD AUDIT (using CLNSIG) that certifies whether the loop's blind "better" tracked truth.

    # certify the loop on the labeled benchmark (the point of Phase 3):
    BIOEXEC_OFFLINE=1 python -m biomedical_executor.coscientist.run_feedback \
        --statement "Rare loss-of-function variants are enriched for pathogenicity" \
        --vcf ../benchmark/vcfs/clinvar_10.vcf --memory

    # or drive from a generator hypotheses.json (testable ones only):
    ... --hypotheses <file>.json --vcf ../benchmark/vcfs/clinvar_10.vcf

Writes a plain-text report (loop chain + trust certificate) to outputs/feedback/.
NOTE: at n=10 the numbers are illustrative — this proves the machinery; real certification
needs the 100+ set.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

from .bridge import load_hypotheses, rank, testability_gate
from .variant_verifier import VariantVerifier, extract_claim, load_labeled_variants
from .feedback import run_feedback_loop
from .audit import audit_feedback, format_certificate

_SBE_ROOT = Path(__file__).resolve().parents[2]
_OUT = _SBE_ROOT / "outputs" / "feedback"


def _make_llm(backend: str | None):
    """LLM for claim extraction — OPT-IN. Deterministic (None) unless --backend is given, so the
    default run is reproducible and network-free (sovereign). 'stub'/'argo'/'openrouter' honored."""
    import os
    if not backend:
        return None
    os.environ["EXECUTOR_LLM_BACKEND"] = backend
    from ..loop import llm
    if llm.backend() == "stub":
        return None
    return lambda p: llm.complete(p, temperature=0.0, system="Return JSON only.")


def _hypotheses_from_args(args) -> list[dict]:
    if args.statement:
        return [{"id": "cli-0", "statement": args.statement, "predictions": [], "agent": "cli"}]
    hyps = rank(load_hypotheses(args.hypotheses), args.top_k)
    return [h for h in hyps if testability_gate(h).testable]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase-3 feedback loop + gold audit (variant vertical)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hypotheses", help="generator hypotheses.json (testable ones are looped)")
    src.add_argument("--statement", help="a single free-text hypothesis to test")
    ap.add_argument("--vcf", required=True, help="LABELED variant file (must carry CLNSIG for the audit)")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--backend", choices=["stub", "openrouter", "argo"], help="LLM for claim extraction/refine")
    ap.add_argument("--max-iters", type=int, default=5)
    ap.add_argument("--held-out-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--memory", nargs="?", const=str(_OUT / "episodes.sqlite"), default=None,
                    help="persist the refinement chain to this episodic store")
    ap.add_argument("--out-dir", default=str(_OUT))
    args = ap.parse_args(argv)

    llm_fn = _make_llm(args.backend)
    verifier = VariantVerifier(extractor_llm=llm_fn)
    variants = load_labeled_variants(args.vcf)
    n_labeled = sum(1 for v in variants if v["truth"] is not None)

    store = None
    if args.memory:
        from .memory import EpisodicStore
        store = EpisodicStore(args.memory)

    hyps = _hypotheses_from_args(args)
    if not hyps:
        print("No testable hypotheses (the gate rejected them all).", file=sys.stderr)
        return 1

    ts = datetime.datetime.now().strftime("%y%m%d_%H%M")
    SEP = "=" * 68
    L = [SEP, "PHASE-3 FEEDBACK LOOP + GOLD AUDIT  (Architecture B — variant vertical)",
         f"vcf        : {args.vcf}   variants={len(variants)}  labeled(gold)={n_labeled}",
         f"llm        : {'on (' + (args.backend or '') + ')' if llm_fn else 'off (deterministic refiner)'}",
         f"split      : held_out_frac={args.held_out_frac} seed={args.seed} max_iters={args.max_iters}",
         SEP, ""]

    for h in hyps:
        claim0 = extract_claim(h, llm_fn)
        h = dict(h, claim=claim0.to_dict())
        result = run_feedback_loop(h, variants, verifier, max_iters=args.max_iters,
                                   held_out_frac=args.held_out_frac, seed=args.seed,
                                   llm_fn=llm_fn, store=store)
        audit = audit_feedback(result, variants, verifier)

        L.append(f"HYPOTHESIS [{h.get('id')}]: {h.get('statement')}")
        L.append(f"  initial claim: {claim0.describe()}")
        L.append("  LOOP (blind — held-out ACMG-enrichment effect size):")
        for it in result.chain:
            tag = "init " if it.i == 0 else ("KEEP " if it.kept else "stop ")
            L.append(f"    [{tag}] iter{it.i}  blind={it.blind_score:+.3f}  "
                     f"claim={it.hyp.get('claim')}")
        L.append(f"  stop: {result.stop_reason}")
        L.append("")
        L.append(format_certificate(result, audit, domain="variant"))
        L.append("")

    if store is not None:
        L.append(f"EPISODIC MEMORY: chain persisted to {args.memory}  "
                 f"(status counts: {store.counts_by_status()})")
        L.append("")

    text = "\n".join(L)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(args.out_dir) / f"feedback_{ts}.log"
    log_path.write_text(text + "\n")
    print(text)
    print(f"\n[feedback report] {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
