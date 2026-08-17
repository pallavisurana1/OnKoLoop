"""Intake CLI (Phase 4.1) — one front door that routes a request to the right mode.

    # just show the routing decision (no spend):
    python -m biomedical_executor.coscientist.intake --request "What is BRCA1?" --dry-route

    # ASK (biological Q&A, no code):
    python -m biomedical_executor.coscientist.intake --request "Why are nonsense variants often pathogenic?"

    # ANALYZE (one-shot data task; depth auto-routed shallow/full):
    python -m biomedical_executor.coscientist.intake \
        --request "Classify each variant in this file" --file ../benchmark/vcfs/clinvar_10.vcf

    # DISCOVER (hypothesis loop):
    python -m biomedical_executor.coscientist.intake \
        --request "Test these hypotheses" --hypotheses <file>.json --vcf ../benchmark/vcfs/clinvar_10.vcf

The router (router.py) picks Ask / Analyze / Discover (+ depth). Analyze dispatches to the
executor loop (runner.run, honoring depth via skip_planner); Discover to the bridge (Arch A)
or feedback loop (Arch B); Ask answers directly (ask.py). A simple question never pays for the
loop — the whole point of the router.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .router import route, Mode, Depth


def _make_llm(backend: str | None):
    if not backend:
        return None
    import os
    os.environ["EXECUTOR_LLM_BACKEND"] = backend
    from ..loop import llm
    if llm.backend() == "stub":
        return None
    return lambda prompt, system=None: llm.complete(prompt, temperature=0.2, system=system)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Intake router (Phase 4.1) — Ask / Analyze / Discover")
    ap.add_argument("--request", required=True, help="the user's natural-language request")
    ap.add_argument("--file", dest="files", action="append", metavar="PATH",
                    help="data file for ANALYZE (repeatable)")
    ap.add_argument("--hypotheses", help="a hypotheses.json -> forces DISCOVER")
    ap.add_argument("--vcf", help="variant file for DISCOVER execute/feedback")
    ap.add_argument("--backend", choices=["stub", "openrouter", "argo"],
                    help="LLM backend (Ask answer, router tie-break, loop)")
    ap.add_argument("--dry-route", action="store_true", help="print the routing decision and exit (no spend)")
    ap.add_argument("--force", choices=["ask", "analyze", "discover"], help="override the router")
    args = ap.parse_args(argv)

    has_file = bool(args.files)
    has_hyp = bool(args.hypotheses)
    llm_fn = _make_llm(args.backend)

    if args.force:
        from .router import RouteDecision, classify_depth
        mode = Mode(args.force)
        depth = classify_depth(args.request) if mode == Mode.ANALYZE else Depth.FULL
        decision = RouteDecision(mode, depth, reason="forced by --force", source="override")
    else:
        decision = route(args.request, has_data_file=has_file, has_hypotheses=has_hyp, llm_fn=llm_fn)

    print(f"[ROUTER] mode={decision.mode.value}  depth={decision.depth.value}  "
          f"source={decision.source}")
    print(f"[ROUTER] reason: {decision.reason}")
    if args.dry_route:
        return 0

    if decision.mode == Mode.ASK:
        from .ask import answer
        ans = answer(args.request, llm_fn=llm_fn)
        print(f"\n[ASK] ({ans.source})\n{ans.text}")
        return 0

    if decision.mode == Mode.ANALYZE:
        if not has_file:
            print("ANALYZE needs a --file to work on.", file=sys.stderr)
            return 2
        import asyncio
        from ..loop.runner import run as _run
        files = [Path(f) for f in args.files]
        log_path = asyncio.run(_run(args.request, files=files, local=True,
                                    skip_planner=(decision.depth == Depth.SHALLOW)))
        print(f"\n[ANALYZE] loop log: {log_path}")
        return 0

    # DISCOVER
    if has_hyp:
        from .run_bridge import main as bridge_main
        bargv = ["--hypotheses", args.hypotheses]
        if args.vcf:
            bargv += ["--execute", "--vcf", args.vcf]
        if args.backend:
            bargv += ["--backend", args.backend]
        return bridge_main(bargv)
    if args.vcf:
        from .run_feedback import main as fb_main
        fargv = ["--statement", args.request, "--vcf", args.vcf]
        if args.backend:
            fargv += ["--backend", args.backend]
        return fb_main(fargv)
    print("DISCOVER needs either --hypotheses <json> (Arch A) or --vcf for a single "
          "--request hypothesis (Arch B feedback loop).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
