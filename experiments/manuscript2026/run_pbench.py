#!/usr/bin/env python3
"""P-Bench (May2222/P-Bench, incl. the BioDSA-derived 'biodsa' tasks): statistical analysis.

The model receives only the task question and a preview of the table, writes a Python
script that computes the requested test, and the script runs locally on the full table
(timeout, up to two repair attempts with the error message). onkoloop.evaluate_pbench
loads the answer key only after the prediction exists and scores reject/fail-to-reject
agreement and absolute p-value error. It does not score method choice or biology.

  python run_pbench.py --download-only                   # cache tasks on a login node
  python run_pbench.py --model or-claude                 # all tasks
  python run_pbench.py --model qwen25-32b --source biodsa
  python run_pbench.py --model mock --limit 5            # offline dry run (expects cached tasks)

Executes model-written code. It runs in a temporary directory with a timeout but is not a
security sandbox; run it only inside your own Slurm allocation.
Cite P-Bench / Fisher-R1 (arXiv:2608.07437) when reporting.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import common

MS_STAGE = "Statistical analysis (code)"

PROMPT = """You are a biostatistician. Answer the research question by writing ONE Python script.

Research question:
{question}

The data is a CSV file at the path in the variable DATA_PATH (already defined for you).
Shape: {n_rows} rows x {n_cols} columns.
Columns and dtypes:
{dtypes}

First rows:
{head}

Requirements:
- Use pandas, numpy, scipy and/or statsmodels only. Read the data with pd.read_csv(DATA_PATH).
- Choose the statistical test the question asks for (respect one- vs two-sided wording, paired vs
  independent design, and any stated null value).
- The LAST line your script prints must be exactly one JSON object:
  {{"p_value": <float between 0 and 1>, "method": "<test name>"}}
Return only the Python code, no explanation."""

REPAIR = """Your previous script failed.

Script:
```python
{code}
```

Error / output:
{error}

Fix it and return only the corrected Python code. Remember: the last printed line must be
{{"p_value": <float>, "method": "<test name>"}}."""


def cache_dir(cli: str | None) -> Path:
    if cli:
        return Path(cli)
    base = os.getenv("ONKO_DATA_ROOT") or str(common.REPO / "outputs" / "manuscript2026" / "data")
    return Path(base) / "pbench"


def extract_code(text: str) -> str:
    match = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.DOTALL)
    return (max(match, key=len) if match else text or "").strip()


def run_code(code: str, data_csv: Path, timeout: int) -> Dict[str, Any]:
    # The script sees only a private copy of the table, never the cache directory
    # (which holds answer keys once a task has been scored).
    with tempfile.TemporaryDirectory(prefix="pbench_") as tmp:
        shutil.copyfile(data_csv, Path(tmp) / "dataset.csv")
        script = Path(tmp) / "analysis.py"
        script.write_text("DATA_PATH = 'dataset.csv'\n" + code + "\n")
        started = time.perf_counter()
        try:
            proc = subprocess.run([sys.executable, str(script)], cwd=tmp, capture_output=True,
                                  text=True, timeout=timeout, env=common.code_env())
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timed out after {timeout}s", "seconds": timeout}
        seconds = round(time.perf_counter() - started, 3)
        lines = [l for l in proc.stdout.strip().splitlines() if l.strip()]
        if proc.returncode != 0 or not lines:
            return {"ok": False, "error": (proc.stderr or proc.stdout)[-1500:] or "no output", "seconds": seconds}
        try:
            obj = json.loads(lines[-1])
            p = float(obj["p_value"])
            if not 0 <= p <= 1:
                raise ValueError(f"p_value {p} outside [0, 1]")
            return {"ok": True, "p_value": p, "method": str(obj.get("method", ""))[:120], "seconds": seconds}
        except Exception as exc:
            return {"ok": False, "error": f"last line is not the required JSON ({exc}): {lines[-1][:300]}",
                    "seconds": seconds}


def predict(llm, task, data_root: Path, timeout: int, repairs: int) -> Dict[str, Any]:
    data_csv = data_root / "inputs" / task.task_id.replace("/", "__") / "dataset.csv"
    data_csv.parent.mkdir(parents=True, exist_ok=True)
    if not data_csv.is_file():
        task.data.to_csv(data_csv, index=False)
    prompt = PROMPT.format(question=task.question.strip(), n_rows=len(task.data), n_cols=task.data.shape[1],
                           dtypes="\n".join(f"- {c}: {t}" for c, t in task.data.dtypes.astype(str).items()),
                           head=task.data.head(8).to_csv(index=False))
    started = time.perf_counter()
    attempts, exec_seconds, last = 0, 0.0, {"ok": False, "error": "not run"}
    code = ""
    try:
        code = extract_code(llm.generate(prompt, system="Return only Python code.", model_role="reasoning"))
        for attempts in range(1, repairs + 2):
            last = run_code(code, data_csv, timeout)
            exec_seconds += float(last.get("seconds") or 0)
            if last["ok"] or attempts > repairs:
                break
            code = extract_code(llm.generate(REPAIR.format(code=code[-6000:], error=last["error"]),
                                             system="Return only Python code.", model_role="reasoning"))
    except common.QuotaExhausted:
        raise
    except Exception as exc:
        last = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"task_id": task.task_id, "category": task.category, "source_domain": task.source_domain,
            "difficulty": task.difficulty, "p_value": last.get("p_value"), "method": last.get("method"),
            "ok": bool(last.get("ok")), "error": None if last.get("ok") else str(last.get("error"))[:1500],
            "attempts": attempts, "exec_seconds": round(exec_seconds, 3),
            "seconds": round(time.perf_counter() - started, 3), "code": code[-8000:]}


def save_index(cache: Path, refs) -> None:
    from dataclasses import asdict
    common.write_json(cache / "task_index.json", [asdict(r) for r in refs])


def task_refs(cache: Path, args):
    """Task list from the HF API, or from the index saved by --download-only when offline."""
    from onkoloop.pbench import PBenchTaskRef, list_pbench_tasks
    try:
        refs = list_pbench_tasks(categories=args.category, source_domains=args.source,
                                 difficulty=args.difficulty, cache_dir=cache)
    except Exception as exc:
        index = cache / "task_index.json"
        if not index.is_file():
            raise SystemExit(f"Cannot list P-Bench tasks ({exc}) and no {index}; run --download-only first.")
        refs = [PBenchTaskRef(**r) for r in json.loads(index.read_text())]
        refs = [r for r in refs if (not args.source or r.source_domain in args.source)
                and (not args.category or r.category in args.category)
                and (not args.difficulty or r.difficulty == args.difficulty)]
    return refs[: args.limit] if args.limit else refs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model"); ap.add_argument("--registry"); ap.add_argument("--results")
    ap.add_argument("--cache-dir")
    ap.add_argument("--source", action="append", help="P-Bench source prefix, e.g. biodsa (repeatable; default all)")
    ap.add_argument("--category", action="append")
    ap.add_argument("--difficulty", choices=["Easy", "Hard"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=int, default=120, help="seconds per script execution")
    ap.add_argument("--repairs", type=int, default=2)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--score-only", action="store_true",
                    help="score existing predictions.jsonl (use on a login node if jobs had no internet)")
    args = ap.parse_args()

    from onkoloop.pbench import evaluate_pbench, list_pbench_tasks, load_pbench_task
    cache = cache_dir(args.cache_dir)
    refs = task_refs(cache, args)
    if args.download_only:
        for i, ref in enumerate(refs, 1):
            load_pbench_task(ref.task_id, cache_dir=cache)
            if i % 50 == 0:
                print(f"  cached {i}/{len(refs)}", flush=True)
        sources = sorted({r.source_domain for r in refs})
        save_index(cache, list_pbench_tasks(cache_dir=cache))
        print(f"P-Bench ready at {cache}: {len(refs)} tasks; sources={sources}")
        print("Answer keys are fetched at scoring time; run this once more inside a job if compute nodes "
              "have no internet, or score on a login node with collect.py --rescore-pbench.")
        return 0
    if not args.model:
        ap.error("--model is required unless --download-only")
    model = common.get_model(args.model, args.registry)
    common.instrument_llms(); common.reset_call_stats()
    llm, cfg = common.make_model_llm(model, temperature=0.0, max_tokens=8192)
    out = common.results_root(args.results) / "pbench" / model.key
    preds_path = out / "predictions.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, Dict[str, Any]] = {}
    if preds_path.is_file():
        for line in preds_path.read_text().splitlines():
            row = json.loads(line)
            cached[row["task_id"]] = row
    todo = [] if args.score_only else [r for r in refs if r.task_id not in cached]
    print(f"[pbench] model={model.key} tasks={len(refs)} cached={len(cached)} todo={len(todo)}", flush=True)
    started = time.perf_counter()
    status, error = "ok", None
    write_lock = threading.Lock()
    with common.GpuSampler() as gpu, preds_path.open("a") as fh:
        def one(ref):
            row = predict(llm, load_pbench_task(ref.task_id, cache_dir=cache), cache, args.timeout, args.repairs)
            with write_lock:
                fh.write(json.dumps(row) + "\n"); fh.flush()
                cached[row["task_id"]] = row
            return row
        try:
            common.run_parallel(one, todo, args.workers or common.default_workers(model))
        except Exception as exc:
            status, error = ("quota_exhausted" if isinstance(exc, common.QuotaExhausted) else "failed"), f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"

    def predictor(task):
        row = cached.get(task.task_id)
        if not row or not row.get("ok"):
            raise RuntimeError((row or {}).get("error") or "no prediction")
        return {"p_value": row["p_value"]}

    try:
        summary = evaluate_pbench(predictor, task_ids=[r.task_id for r in refs], alpha=args.alpha, cache_dir=cache)
    except Exception as exc:  # usually: no internet on the compute node to fetch answer keys
        print(f"[pbench] scoring failed ({type(exc).__name__}: {exc}); predictions are saved. "
              f"Score later with: python run_pbench.py --model {model.key} --score-only", flush=True)
        if status == "ok":
            status, error = "needs_scoring", f"{type(exc).__name__}: {exc}"
        summary = {"results": [], "n_tasks": len(refs)}
    by_id = {r["task_id"]: r for r in summary["results"]}
    for tid, row in by_id.items():
        pred = cached.get(tid, {})
        row.update(method=pred.get("method"), attempts=pred.get("attempts"), exec_seconds=pred.get("exec_seconds"))
    common.write_json(out / "metrics.json", summary)
    rec_metrics = {k: summary.get(k) for k in ("n_tasks", "n_completed", "n_errors", "decision_accuracy",
                                               "mean_absolute_p_value_error")}
    record = {
        "task": "pbench", "status": status, "error": error, "model": common.model_record(model),
        "job": common.job_context(), "filters": {"source": args.source, "category": args.category,
                                                 "difficulty": args.difficulty, "limit": args.limit},
        "wall_seconds": round(time.perf_counter() - started, 2),
        "gpu": gpu.summary(model.ngpus if model.backend == "ollama" else 0), "calls": common.call_stats(),
        "usage": common.usage_summary(cfg.get("_llm_usage", []), common.generator_id(model)),
        "metrics": rec_metrics}
    previous = out / "run_record.json"
    if args.score_only and previous.is_file():  # keep the cost/runtime measured by the real run
        old = json.loads(previous.read_text())
        for key in ("wall_seconds", "gpu", "calls", "usage", "job"):
            record[key] = old.get(key, record[key])
    common.write_json(previous, record)
    print(f"DONE pbench model={model.key} status={status} accuracy={summary.get('decision_accuracy')}", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
