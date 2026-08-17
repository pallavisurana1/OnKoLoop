"""CLI for the co-scientist bridge (Architecture A).

Dry mode (default) — rank + gate + derive tasks, NO executor spend:
    python -m biomedical_executor.coscientist.run_bridge \
        --hypotheses ../onko_loop_agentic/outputs/PanCanSurana/model_sweep_installed/phi4_latest/hypotheses.json

Writes a plain-text report + evidence_report.json to outputs/bridge/.
(--execute is Phase 1b: hand testable tasks to runner.run and fill the Evidence verdict.)
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

from .bridge import run_bridge_dry, run_bridge_execute, _HAVE_HL

_SBE_ROOT = Path(__file__).resolve().parents[2]
_OUT = _SBE_ROOT / "outputs" / "bridge"


def _make_judge(backend: str | None):
    """LLM judge fn reusing the executor's backend; None if stub/unset (deterministic fallback)."""
    import os
    if backend:
        os.environ["EXECUTOR_LLM_BACKEND"] = backend
    from ..loop import llm
    if llm.backend() == "stub":
        return None

    def _judge(prompt: str) -> str:
        return llm.complete(prompt, temperature=0.0,
                            system="You are a conservative scientific evaluator. Return JSON only.")
    return _judge


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Co-scientist bridge (Architecture A)")
    ap.add_argument("--hypotheses", required=True, help="Path to a generator hypotheses.json")
    ap.add_argument("--top-k", type=int, default=None, help="Only process the top-k ranked hypotheses")
    ap.add_argument("--execute", action="store_true", help="Close the loop: run structured analysis + judge on --vcf")
    ap.add_argument("--vcf", help="Variant file the testable hypotheses are evaluated against (required for --execute)")
    ap.add_argument("--full-loop", action="store_true", help="Also run the real agentic executor (runner.run) for the trace")
    ap.add_argument("--backend", choices=["stub", "openrouter", "argo"], help="LLM backend for the claim judge / full loop")
    ap.add_argument("--memory", nargs="?", const=str(_OUT / "episodes.sqlite"), default=None,
                    help="Persist verdicts to this episodic store (default: outputs/bridge/episodes.sqlite)")
    ap.add_argument("--out-dir", default=str(_OUT))
    args = ap.parse_args(argv)

    store = None
    if args.memory:
        from .memory import EpisodicStore
        store = EpisodicStore(args.memory)

    if args.execute:
        if not args.vcf:
            print("ERROR: --execute requires --vcf", file=sys.stderr)
            return 2
        judge = _make_judge(args.backend)
        evidence = run_bridge_execute(args.hypotheses, args.vcf, k=args.top_k,
                                      full_loop=args.full_loop, llm_fn=judge, store=store)
    else:
        evidence = run_bridge_dry(args.hypotheses, k=args.top_k)
    testable = [e for e in evidence if e.testable]

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%y%m%d_%H%M")
    SEP = "=" * 72
    L: list[str] = [SEP, "CO-SCIENTIST BRIDGE  (Architecture A — dry mode)",
                    f"hypotheses : {args.hypotheses}",
                    f"reuse      : onko_loop package {'IMPORTED (typed)' if _HAVE_HL else 'absent (dict fallback)'}",
                    f"ranked     : {len(evidence)}   testable: {len(testable)}   rejected: {len(evidence) - len(testable)}",
                    f"started    : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", SEP, ""]

    L.append("RANKED HYPOTHESES  (score = her overall_score; gate = our testability)")
    L.append(f"  {'score':>5s}  {'gate':>10s}  {'agent':22s}  statement")
    for e in evidence:
        L.append(f"  {e.overall_score:>5.2f}  {'TESTABLE' if e.testable else 'rejected':>10s}  "
                 f"{e.agent[:22]:22s}  {e.statement[:64]}")

    L.append("")
    L.append("GATE DECISIONS")
    for e in evidence:
        L.append(f"  [{'TESTABLE' if e.testable else 'REJECTED'}] {e.hypothesis_id[:8]} — {e.gate_reason}")

    if testable and args.execute:
        L.append("")
        L.append("VERDICTS  (closed loop: leakage-free structured analysis -> claim judge)")
        for e in testable:
            m = e.metrics or {}
            L.append(f"  · [{e.status.upper()}] {e.agent} [{e.hypothesis_id[:8]}]")
            L.append(f"      hypothesis: {e.statement[:90]}")
            L.append(f"      evidence  : n={m.get('n_variants')} dist={m.get('distribution')} "
                     f"path_rate={m.get('pathogenic_rate')} by_consequence={m.get('pathogenic_rate_by_consequence')}")
            L.append(f"      verdict   : {e.status} — {e.summary}")
            if e.run_log_ref:
                L.append(f"      run_log   : {e.run_log_ref}")
    elif testable:
        L.append("")
        L.append("DERIVED EXECUTOR TASKS  (testable only — ready for --execute)")
        for e in testable:
            L.append(f"  · {e.agent} [{e.hypothesis_id[:8]}]")
            for line in e.executor_task.splitlines():
                L.append(f"      {line}")
    else:
        L.append("")
        L.append("NO TESTABLE HYPOTHESES — the gate rejected all (expected for non-variant corpora, "
                 "e.g. cancer-genomics). This is the gate working, not a failure.")

    if store is not None:
        L.append("")
        L.append(f"EPISODIC MEMORY: {len(evidence)} episode(s) recorded to {args.memory}")
        L.append(f"  store now holds status counts: {store.counts_by_status()}")

    L.append("")
    L.append(SEP)
    text = "\n".join(L)

    log_path = Path(args.out_dir) / f"bridge_{ts}.log"
    json_path = Path(args.out_dir) / f"evidence_report_{ts}.json"
    log_path.write_text(text + "\n")
    json_path.write_text(json.dumps({
        "generated_at": datetime.datetime.now().isoformat(),
        "hypotheses_source": args.hypotheses,
        "reuse_onko_loop": _HAVE_HL,
        "n_ranked": len(evidence), "n_testable": len(testable),
        "evidence": [e.to_dict() for e in evidence],
    }, indent=2))

    print(text)
    print(f"\n[bridge report] {log_path}")
    print(f"[evidence json] {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
