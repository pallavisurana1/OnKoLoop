"""End-to-end co-scientist pipeline (the thin orchestrator) — ONE command, paper → evidence.

Until now the two tools were joined by a file you had to produce by hand: run Pallavi's
generator, then run our bridge on its hypotheses.json. This orchestrator runs both as a single
step — her abduction (paper → hypotheses) and our verification (hypotheses → evidence) — closing
the loop end to end.

It REUSES the hypothesis generator unedited (import-as-library): calls `OnKoLoopRunner`.run(...)`
to produce hypotheses.json, then feeds that file into our `run_bridge_execute` (Architecture A)
or, per testable hypothesis, our `run_feedback` (Architecture B). The OnKoLoop generator is reused as a library; the
JSON is the durable contract.

Offline/sovereign: her `dry_run` model profile produces mock hypotheses with no network, so the
whole pipeline is demoable end-to-end without an LLM.

    # one command, paper(+data) -> hypotheses -> evidence (mock generator, offline):
    python -m biomedical_executor.coscientist.pipeline \
        --paper ../inputs/papers/tiny_paper.txt \
        --vcf ../benchmark/vcfs/clinvar_10.vcf --model-profile dry_run

stdlib + the onko_loop package. Soft dependency: a clear error if the hypothesis generator isn't importable.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

_SBE_ROOT = Path(__file__).resolve().parents[2]
_OUT = _SBE_ROOT / "outputs" / "pipeline"


def _hyp_json_from_paths(paths: dict) -> str:
    """Pull the hypotheses.json path from her runner's return (workflow-agnostic)."""
    for key in ("json", "hypothesis_json"):
        if paths.get(key):
            return paths[key]
    raise KeyError(f"no hypotheses.json in generator output paths: {list(paths)}")


def _infer_mode(paper: list[str] | None, data: list[str] | None) -> str:
    """Match the hypothesis generator's mode to what was actually supplied (she defaults to paper_data)."""
    if paper and data:
        return "paper_data"
    if data:
        return "data_only"
    return "paper_only"


def generate_hypotheses(paper: list[str] | None, data: list[str] | None, *,
                        out_dir: str, model_profile: str | None = None,
                        config: str | None = None, workflow: str = "hypothesis",
                        context_note: str | None = None,
                        supplement: list[str] | None = None) -> str:
    """Run the hypothesis generator (unedited) → return the hypotheses.json path."""
    try:
        from onko_loop.orchestrator import OnKoLoopRunner
    except Exception as e:  # pragma: no cover - env without the onko_loop package
        # Two very different failures used to print the SAME message: the package being
        # absent, and the package being present but one of ITS dependencies missing from
        # the active environment. The second is an environment problem — reinstalling the
        # generator does nothing — so they are reported separately. The interpreter and the
        # repo-relative path are computed, not hardcoded: the old message named
        # an unrelated Python interpreter or an external generator checkout, neither of which is
        # right in this repo layout, and it sent readers after the wrong fix.
        import importlib.util
        import sys as _sys
        from pathlib import Path as _Path
        _gen = _Path(__file__).resolve().parents[3] / "generator"
        try:
            _present = importlib.util.find_spec("onko_loop") is not None
        except Exception:
            _present = False
        if _present:
            raise RuntimeError(
                f"onko_loop IS installed but failed to import: {type(e).__name__}: {e}\n"
                f"  interpreter: {_sys.executable}\n"
                f"  This is a missing dependency in the ACTIVE ENVIRONMENT, not a missing\n"
                f"  generator — reinstalling it will not help. Either install the dependency\n"
                f"  into this environment, or activate the one the generator was built for\n"
                f"  (activate by full prefix path; two envs can share a name)."
            ) from e
        raise RuntimeError(
            f"onko_loop is not importable — install it editable:\n"
            f"  {_sys.executable} -m pip install -e {_gen}\n"
            f"(import error: {type(e).__name__}: {e})"
        ) from e
    runner = OnKoLoopRunner(config, model_profile=model_profile)
    kwargs = {}
    if context_note:
        # Older onko_loop checkouts do not accept context_note; degrade loudly-but-safely
        # rather than crash a run whose generator predates the closed-loop change.
        import inspect
        if "context_note" in inspect.signature(runner.run).parameters:
            kwargs["context_note"] = context_note
        else:
            print("[GENERATOR] installed onko_loop predates context_note; generating "
                  "without dataset context", flush=True)
    paths = runner.run(paper=paper, supplement=supplement, data=data, out_dir=out_dir,
                       mode=_infer_mode(paper, data), workflow=workflow, **kwargs)
    return _hyp_json_from_paths(paths)


def run_pipeline(paper: list[str] | None, data: list[str] | None, vcf: str, *,
                 model_profile: str | None = None, config: str | None = None,
                 backend: str | None = None, top_k: int | None = None,
                 gen_out_dir: str | None = None, store=None) -> dict:
    """Full closed pipe: the hypothesis generator → hypotheses.json → the bridge → Evidence.

    Returns a summary dict (hypotheses source + per-hypothesis verdicts). Uses Architecture A
    (structured leakage-free analysis + claim judge). Reuses the existing bridge verbatim."""
    from .run_bridge import _make_judge
    from .bridge import run_bridge_execute

    gen_out = gen_out_dir or str(_OUT / "generator")
    hyp_json = generate_hypotheses(paper, data, out_dir=gen_out,
                                   model_profile=model_profile, config=config)

    judge = _make_judge(backend)
    evidence = run_bridge_execute(hyp_json, vcf, k=top_k, llm_fn=judge, store=store)
    return {
        "hypotheses_json": hyp_json,
        "n_hypotheses": len(evidence),
        "n_testable": sum(1 for e in evidence if e.testable),
        "evidence": [e.to_dict() for e in evidence],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="End-to-end co-scientist pipeline (paper → evidence)")
    ap.add_argument("--paper", action="append", help="paper file/dir (repeatable) — the hypothesis generator input")
    ap.add_argument("--data", action="append", help="data file/dir (repeatable) — the hypothesis generator input")
    ap.add_argument("--vcf", required=True, help="variant file OUR executor verifies testable hypotheses against")
    ap.add_argument("--model-profile", choices=["local_open_weight", "local_nvidia_nemotron",
                    "api_best_available", "dry_run"], help="the hypothesis generator model profile (dry_run = offline mock)")
    ap.add_argument("--config", help="the hypothesis generator config path")
    ap.add_argument("--backend", choices=["stub", "openrouter", "argo"], help="LLM backend for OUR claim judge")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--memory", nargs="?", const=str(_OUT / "episodes.sqlite"), default=None,
                    help="persist verdicts to an episodic store")
    ap.add_argument("--out-dir", default=str(_OUT))
    args = ap.parse_args(argv)

    if not args.paper and not args.data:
        print("ERROR: give at least one --paper or --data for the generator.", file=sys.stderr)
        return 2

    store = None
    if args.memory:
        from .memory import EpisodicStore
        store = EpisodicStore(args.memory)

    print(f"[PIPELINE] generator: {'mock (dry_run)' if args.model_profile == 'dry_run' else (args.model_profile or 'default')}")
    print(f"[PIPELINE] paper={args.paper} data={args.data}")
    result = run_pipeline(args.paper, args.data, args.vcf, model_profile=args.model_profile,
                          config=args.config, backend=args.backend, top_k=args.top_k,
                          gen_out_dir=str(Path(args.out_dir) / "generator"), store=store)

    SEP = "=" * 70
    L = [SEP, "END-TO-END CO-SCIENTIST PIPELINE  (paper → hypotheses → evidence)",
         f"generator hypotheses.json : {result['hypotheses_json']}",
         f"hypotheses generated      : {result['n_hypotheses']}   testable by us: {result['n_testable']}",
         f"vcf verified against      : {args.vcf}", SEP, ""]
    for e in result["evidence"]:
        tag = e["status"].upper()
        L.append(f"  [{tag}] {e['agent']} — {e['statement'][:80]}")
        if e["testable"] and e.get("metrics"):
            m = e["metrics"]
            L.append(f"        evidence: dist={m.get('distribution')} path_rate={m.get('pathogenic_rate')}")
        L.append(f"        gate: {e['gate_reason'][:100]}")
    if store is not None:
        L.append("")
        L.append(f"EPISODIC MEMORY: {store.counts_by_status()}")
    L += ["", SEP]
    text = "\n".join(L)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%y%m%d_%H%M")
    log_path = Path(args.out_dir) / f"pipeline_{ts}.log"
    log_path.write_text(text + "\n")
    print(text)
    print(f"\n[pipeline report] {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
