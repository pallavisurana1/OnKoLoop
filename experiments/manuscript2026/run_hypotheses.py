#!/usr/bin/env python3
"""Figure 3/4/5 runs: paper-only hypothesis generation for one model on each paper.

Each (paper, replicate) writes
  <results>/hypotheses/<paper>/<model>/rep<k>/{hypotheses.json, ..., run_record.json}
and is skipped on re-submission once its run_record.json says status=ok.

  python run_hypotheses.py --model qwen25-32b --paper manuscript/ido1.pdf --paper manuscript/neoantigen.pdf
  python run_hypotheses.py --model mock --paper manuscript/ido1.pdf --no-internet   # offline dry run
"""
from __future__ import annotations

import argparse
import os
import json
import time
import traceback
from pathlib import Path

import common


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="key from models.tsv (or 'mock')")
    ap.add_argument("--paper", action="append", required=True)
    ap.add_argument("--reps", type=int, default=3, help="independent replicate runs per paper (default 3)")
    ap.add_argument("--results", help="results root (default $MS_RESULTS or $ONKO_HPC_ROOT/manuscript2026/results)")
    ap.add_argument("--registry"); ap.add_argument("--judge")
    ap.add_argument("--no-judge-override", action="store_true",
                    help="use onkoloop's default judge selection instead of judge.json")
    ap.add_argument("--judge-inline", action="store_true",
                    help="score with judge.json inside this run (old behaviour). Default: defer judging to "
                         "judge_hypotheses.py (phase 2), so this job holds only the model under test")
    ap.add_argument("--internet", dest="internet", action="store_true", default=True)
    ap.add_argument("--no-internet", dest="internet", action="store_false")
    ap.add_argument("--temperature", type=float, default=0.25)
    args = ap.parse_args()

    from onkoloop.orchestrator import OnKoLoopRunner

    model = common.get_model(args.model, args.registry)
    if args.no_judge_override or model.backend == "mock":
        judge = None
    elif args.judge_inline or os.getenv("MS_JUDGE_INLINE") == "1":
        judge = common.load_judge(args.judge)
    else:  # phase 1: placeholder scores only; real scoring happens in judge_hypotheses.py
        judge = {"provider": "mock", "model": "deferred-to-phase-2"}
    common.instrument_llms()
    root = common.results_root(args.results) / "hypotheses"
    failures = 0
    for paper in args.paper:
        paper_path = Path(paper).resolve()
        for rep in range(1, args.reps + 1):
            out = root / paper_path.stem / model.key / f"rep{rep}"
            record_path = out / "run_record.json"
            if common.done(record_path):
                print(f"[skip] {out} already complete", flush=True)
                continue
            print(f"[run] model={model.key} paper={paper_path.name} rep={rep} -> {out}", flush=True)
            common.reset_call_stats()
            cfg = common.onkoloop_config(model, judge=judge, temperature=args.temperature,
                                         internet=args.internet)
            record = {"task": "hypotheses", "paper": paper_path.name, "paper_stem": paper_path.stem,
                      "rep": rep, "model": common.model_record(model), "job": common.job_context(),
                      "judge": judge, "internet": args.internet}
            started = time.perf_counter()
            with common.GpuSampler() as gpu:
                try:
                    runner = OnKoLoopRunner(config=cfg)
                    paths = runner.run(paper=str(paper_path), data=None, out_dir=str(out),
                                       mode="paper_only", internet=args.internet)
                    payload = json.loads(Path(paths["json"]).read_text())
                    execm = payload["run_meta"].get("execution_metrics", {})
                    gen_id = model.model if model.backend == "ollama" else model.litellm_id
                    record.update(status="ok", outputs=paths,
                                  n_hypotheses=len(payload.get("hypotheses", [])),
                                  n_rejected=len(payload.get("rejected_hypotheses", [])),
                                  n_source_claims=len(payload["run_meta"].get("source_claim_ledger", [])),
                                  judge_used=payload["run_meta"].get("judge"),
                                  usage=common.usage_summary(execm.get("llm_usage", []),
                                                             None if model.backend == "mock" else gen_id))
                except Exception as exc:  # keep going: other papers/reps still produce data
                    failures += 1
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                                  traceback=traceback.format_exc()[-4000:])
                    print(f"[fail] {record['error']}", flush=True)
            record["wall_seconds"] = round(time.perf_counter() - started, 2)
            record["gpu"] = gpu.summary(model.ngpus if model.backend == "ollama" else 0)
            record["calls"] = common.call_stats()
            common.write_json(record_path, record)
    print(f"DONE hypotheses model={model.key} failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
