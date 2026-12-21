#!/usr/bin/env python3
"""BiomniBench-DA (Phylo; HF phylobio/BiomniBench-DA): rubric-graded data-analysis tasks.

Each task gives a research question plus data files from a published study. The model works
as a small code agent (write Python -> see output -> repeat, up to --max-steps), then gives a
final answer. The fixed judge in judge.json grades the answer and analysis trace against the
task's rubric. This is an approximation for model comparison: the official BiomniBench score
comes from Phylo's own trajectory evaluator, so report these numbers as "rubric-judged by
<judge>", not as official leaderboard scores.

The dataset schema is discovered, not assumed. Run --inspect once and, if the field names
differ from the defaults below, pass --field-map fields.json.

  python run_biomnibench.py --download-only            # login node; needs HF_TOKEN if gated
  python run_biomnibench.py --inspect                  # print files and record fields
  python run_biomnibench.py --model or-claude --limit 20
  python run_biomnibench.py --model mock --data-dir tests/fake_biomni --limit 2   # dry run

Executes model-written code (temporary working copy, timeout); not a security sandbox.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import common

MS_STAGE = "Data analysis agent"
MS_STAGE_BY_FUNC = {"grade": "Rubric grading"}
REPO_ID = os.getenv("MS_BIOMNI_REPO", "phylobio/BiomniBench-DA")
DEFAULT_FIELDS = {
    "id": ["task_id", "id", "uid", "name"],
    "question": ["question", "task", "prompt", "instruction", "query", "description"],
    "rubric": ["rubric", "rubrics", "grading_rubric", "criteria", "rubric_items", "evaluation_criteria"],
    "data": ["data_files", "files", "data", "data_path", "data_paths", "inputs", "dataset"],
    "context": ["context", "background", "paper", "paper_title", "study"],
}
TASK_FILE_SUFFIXES = (".jsonl", ".json", ".parquet")

AGENT_PROMPT = """You are a computational biologist solving a data-analysis task.

Task:
{question}
{context}
Data files in your working directory:
{files}

Work step by step. At each step reply with JSON only, one of:
  {{"action": "code", "code": "<python script>"}}    -> it runs in the working directory; you see stdout/stderr
  {{"action": "final", "answer": "<your final answer: result, numbers, method, caveats>"}}
Use pandas/numpy/scipy/statsmodels/sklearn. Print what you need to see; outputs are truncated to {max_out} characters.
You have at most {steps} steps; give the final answer before you run out."""

JUDGE_PROMPT = """You are grading a data-analysis answer against an expert rubric. Be strict and literal.

Task:
{question}

Rubric:
{rubric}

Analysis trace (code and outputs, truncated):
{trace}

Final answer:
{answer}

For each rubric item, give a score in [0, 1] (1 = fully satisfied). Return JSON only:
{{"items": [{{"criterion": "<short>", "score": <0-1>, "weight": <number, 1 if unspecified>}}], "overall": <0-100>}}"""


# --------------------------------------------------------------------------- dataset
def data_dir(cli: Optional[str]) -> Path:
    if cli:
        return Path(cli)
    base = Path(os.getenv("ONKO_DATA_ROOT") or str(common.REPO / "outputs" / "manuscript2026" / "data"))
    for name in ("biomnibench_da", "BiomniBench-DA", "biomnibench-da"):  # hf download --local-dir names vary
        if (base / name).is_dir():
            return base / name
    return base / "biomnibench_da"


def download(target: Path) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("pip install huggingface_hub  (needed to download BiomniBench-DA)")
    target.mkdir(parents=True, exist_ok=True)
    try:
        # Few parallel workers: login nodes often kill processes that open many threads/connections.
        snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=str(target),
                          token=os.getenv("HF_TOKEN") or None,
                          max_workers=int(os.getenv("MS_HF_WORKERS", "2")))
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}"
        hint = "unknown problem; see the message above"
        low = text.lower()
        if any(k in low for k in ("401", "403", "gated", "unauthorized", "access to")):
            hint = (f"the dataset is gated. Open https://huggingface.co/datasets/{REPO_ID}, accept its terms, "
                    "create a read token (huggingface.co/settings/tokens) and set HF_TOKEN in your secrets file")
        elif "404" in low or "not found" in low or "repositorynotfound" in low:
            hint = f"repository {REPO_ID} not found; check the name (override with MS_BIOMNI_REPO / MS_BIODSA_REPO)"
        elif any(k in low for k in ("connection", "timed out", "proxy", "ssl", "resolve")):
            hint = "no internet from this node; run on a login node, or ask RCC about the HTTPS proxy"
        elif "no space" in low or "quota" in low:
            hint = f"disk full or over quota at {target}; point ONKO_DATA_ROOT at /scratch"
        raise SystemExit(f"Download of {REPO_ID} failed.\n  {text[:600]}\n  Likely cause: {hint}")
    return target


def _read_records(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if path.suffix == ".json":
        obj = json.loads(path.read_text())
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for key in ("tasks", "data", "items", "examples"):
                if isinstance(obj.get(key), list):
                    return [x for x in obj[key] if isinstance(x, dict)]
            return [obj]
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    return []


def _pick(record: Dict[str, Any], names: List[str]) -> Any:
    lowered = {k.lower(): k for k in record}
    for name in names:
        if name.lower() in lowered:
            value = record[lowered[name.lower()]]
            if hasattr(value, "tolist"):  # numpy arrays/scalars from parquet
                value = value.tolist()
            if value is not None and not (isinstance(value, float) and value != value) and value not in ("", [], {}):
                return value
    return None


def inspect(root: Path) -> None:
    if not root.is_dir():
        raise SystemExit(f"{root} does not exist yet; run with --download-only first (or pass --data-dir).")
    files = sorted(p for p in root.rglob("*") if p.is_file() and ".cache" not in p.parts)
    print(f"{len(files)} files under {root}")
    for p in files[:60]:
        print(f"  {p.relative_to(root)}  ({p.stat().st_size:,} B)")
    for p in [f for f in files if f.suffix in TASK_FILE_SUFFIXES][:8]:
        if p.stat().st_size > 300_000_000:
            print(f"\n{p.relative_to(root)}: {p.stat().st_size / 1e9:.1f} GB, skipped in --inspect"); continue
        try:
            recs = _read_records(p)
        except Exception as exc:
            print(f"\n{p.relative_to(root)}: unreadable ({exc})"); continue
        if recs:
            print(f"\n{p.relative_to(root)}: {len(recs)} records; fields: {sorted(recs[0])}")
            print(json.dumps({k: str(v)[:160] for k, v in recs[0].items()}, indent=1))
    ft = load_folder_tasks(root)
    if ft:
        t = ft[0]
        print(f"\nFolder-per-task layout: {len(ft)} tasks with instruction.md + tests/rubric.txt")
        print(f"  example {t['task_id']}: {len(t['files'])} data entries; question starts: {t['question'][:200]!r}")
        print(f"  rubric starts: {t['rubric'][:200]!r}")
    print("\nDefault field names tried (override with --field-map):")
    print(json.dumps(DEFAULT_FIELDS, indent=1))


def load_folder_tasks(root: Path) -> List[Dict[str, Any]]:
    """Harbor/terminal-bench layout used by BiomniBench-DA: one folder per task with
    instruction.md (task), tests/rubric.txt (grading rubric), environment/data/ (inputs),
    task.toml (metadata). The Dockerfiles and tests/llm_judge.py are not executed here."""
    tasks = []
    for inst in sorted(root.glob("*/instruction.md")):
        tdir = inst.parent
        rubric_file = next((f for f in (tdir / "tests" / "rubric.txt", tdir / "tests" / "rubric.md", tdir / "rubric.txt")
                            if f.is_file()), None)
        if rubric_file is None:
            continue
        data_dir_ = tdir / "environment" / "data"
        files = sorted(data_dir_.iterdir()) if data_dir_.is_dir() else []
        meta = (tdir / "task.toml").read_text()[:600] if (tdir / "task.toml").is_file() else ""
        tasks.append({"task_id": tdir.name, "question": inst.read_text(), "rubric": rubric_file.read_text(),
                      "context": "", "files": [f for f in files if not f.name.startswith("._")],
                      "source_file": str(inst.relative_to(root)), "meta": meta})
    return tasks


def load_tasks(root: Path, fields: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    folder_tasks = load_folder_tasks(root)
    if folder_tasks:
        return folder_tasks
    tasks, seen = [], set()
    for path in sorted(p for p in root.rglob("*") if p.suffix in TASK_FILE_SUFFIXES and ".cache" not in p.parts):
        try:
            records = _read_records(path)
        except Exception:
            continue
        for i, rec in enumerate(records):
            question, rubric = _pick(rec, fields["question"]), _pick(rec, fields["rubric"])
            if not question or not rubric:
                continue
            tid = str(_pick(rec, fields["id"]) or f"{path.stem}_{i}")
            if tid in seen:
                continue
            seen.add(tid)
            data = _pick(rec, fields["data"]) or []
            data = [data] if isinstance(data, (str, dict)) else list(data)
            resolved = []
            for item in data:
                rel = item.get("path") or item.get("file") or item.get("name") if isinstance(item, dict) else item
                if not rel:
                    continue
                for cand in (path.parent / str(rel), root / str(rel)):
                    if cand.exists():
                        resolved.append(cand); break
            task_dir = path.parent / tid
            if not resolved and task_dir.is_dir():  # data stored next to the task as <task_id>/...
                resolved = [p for p in task_dir.rglob("*") if p.is_file()]
            tasks.append({"task_id": tid, "question": str(question), "rubric": rubric,
                          "context": str(_pick(rec, fields["context"]) or ""), "files": resolved,
                          "source_file": str(path.relative_to(root))})
    return sorted(tasks, key=lambda t: t["task_id"])


# --------------------------------------------------------------------------- agent
def run_step(code: str, workdir: Path, timeout: int, max_out: int) -> str:
    script = workdir / "_step.py"
    script.write_text(code)
    try:
        proc = subprocess.run([sys.executable, str(script)], cwd=workdir, capture_output=True, text=True,
                              timeout=timeout, env=common.code_env())
        out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
        out = out if proc.returncode == 0 else f"[exit {proc.returncode}]\n{out}"
    except subprocess.TimeoutExpired:
        out = f"[timed out after {timeout}s]"
    return out[-max_out:]


def solve(llm, task: Dict[str, Any], steps: int, timeout: int, max_out: int,
          template: str = AGENT_PROMPT, link: bool = False) -> Dict[str, Any]:
    """Small code agent. `template` needs {question} {context} {files} {steps} {max_out};
    link=True symlinks data (large cBioPortal studies) instead of copying."""
    from onkoloop.llm import extract_json
    trace: List[Dict[str, str]] = []
    answer, error = "", None
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="biomni_") as tmp:
        work = Path(tmp)
        names = []
        for f in task["files"]:
            dest = work / f.name
            if link:
                dest.symlink_to(f.resolve(), target_is_directory=f.is_dir())
            elif f.is_dir():
                shutil.copytree(f, dest)
            else:
                shutil.copy(f, dest)
            names.append(f"- {f.name} ({f.stat().st_size:,} B)" if f.is_file() else f"- {f.name}/")
        if link:  # list the files inside linked study folders so the model knows the layout
            names = [f"- {f.name}/ : " + ", ".join(sorted(x.name for x in f.iterdir())[:25]) if f.is_dir()
                     else f"- {f.name}" for f in task["files"]]
        history = template.format(question=task["question"],
                                      context=f"\nStudy context: {task['context']}\n" if task["context"] else "",
                                      files="\n".join(names) or "- (none provided)", steps=steps, max_out=max_out)
        try:
            for step in range(1, steps + 1):
                prompt = history + ("\n\nThis is your last step: give the final answer now." if step == steps else "")
                obj = extract_json(llm.generate(prompt, system="Return JSON only.", model_role="reasoning",
                                                json_mode=True))
                action = str(obj.get("action", "")).lower() if isinstance(obj, dict) else ""
                if action == "final" or (isinstance(obj, dict) and "answer" in obj and "code" not in obj):
                    answer = str(obj.get("answer", "")); break
                code = str(obj.get("code", "")) if isinstance(obj, dict) else ""
                if not code:
                    answer = str(obj.get("raw_response", obj))[:4000]; break
                output = run_step(code, work, timeout, max_out)
                trace.append({"code": code[-4000:], "output": output})
                history += f"\n\nStep {step} code:\n{code[-3000:]}\nOutput:\n{output}"
        except common.QuotaExhausted:
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    return {"answer": answer, "trace": trace, "steps_used": len(trace), "error": error,
            "seconds": round(time.perf_counter() - started, 3)}


def grade(judge_llm, task: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    from onkoloop.llm import extract_json
    rubric = task["rubric"] if isinstance(task["rubric"], str) else json.dumps(task["rubric"], indent=1, default=str)
    trace = "\n\n".join(f"CODE:\n{t['code'][-1500:]}\nOUTPUT:\n{t['output'][-1500:]}" for t in result["trace"])[-9000:]
    try:
        obj = extract_json(judge_llm.generate(
            JUDGE_PROMPT.format(question=task["question"], rubric=rubric[:12000], trace=trace or "(none)",
                                answer=result["answer"][:6000] or "(no answer)"),
            system="You are a strict scientific grader. Return JSON only.", model_role="general", json_mode=True))
        items = [i for i in obj.get("items", []) if isinstance(i, dict)] if isinstance(obj, dict) else []
        if items:
            w = [float(i.get("weight") or 1) for i in items]
            s = [min(1.0, max(0.0, float(i.get("score") or 0))) for i in items]
            score = 100 * sum(a * b for a, b in zip(w, s)) / (sum(w) or 1)
        else:
            score = float(obj.get("overall")) if isinstance(obj, dict) and obj.get("overall") is not None else None
        return {"score": None if score is None else round(score, 2), "items": items, "grade_error": None}
    except common.QuotaExhausted:
        raise
    except Exception as exc:
        return {"score": None, "items": [], "grade_error": f"{type(exc).__name__}: {exc}"}


def bootstrap_ci(values: List[float], n: int = 2000, seed: int = 7) -> List[Optional[float]]:
    if not values:
        return [None, None]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return [round(means[int(0.025 * n)], 2), round(means[int(0.975 * n) - 1], 2)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model"); ap.add_argument("--registry"); ap.add_argument("--judge")
    ap.add_argument("--data-dir"); ap.add_argument("--results")
    ap.add_argument("--field-map", help="JSON file overriding DEFAULT_FIELDS")
    ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=300, help="seconds per code step")
    ap.add_argument("--max-output", type=int, default=4000)
    ap.add_argument("--download-only", action="store_true"); ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    root = data_dir(args.data_dir)
    if args.download_only:
        download(root); inspect(root); return 0
    if args.inspect:
        inspect(root); return 0
    fields = {**DEFAULT_FIELDS, **(json.loads(Path(args.field_map).read_text()) if args.field_map else {})}
    tasks = load_tasks(root, fields)
    if not tasks:
        raise SystemExit(f"No tasks with a question and rubric found under {root}. Run --inspect and pass --field-map.")
    tasks = tasks[: args.limit] if args.limit else tasks
    if not args.model:
        ap.error("--model is required")

    model = common.get_model(args.model, args.registry)
    judge = {"provider": "mock", "model": "mock"} if model.backend == "mock" else common.load_judge(args.judge)
    if model.hosted and judge["model"].endswith(model.litellm_id):
        raise SystemExit("The judge must differ from the evaluated model.")
    common.instrument_llms(); common.reset_call_stats()
    llm, cfg = common.make_model_llm(model, temperature=0.0, max_tokens=8192)
    judge_llm = common.make_judge_llm(judge, usage_cfg=cfg)
    out = common.results_root(args.results) / "biomnibench" / model.key
    out.mkdir(parents=True, exist_ok=True)
    preds_path = out / "predictions.jsonl"
    finished = {}
    if preds_path.is_file():
        for line in preds_path.read_text().splitlines():
            row = json.loads(line)
            if row.get("score") is not None:
                finished[row["task_id"]] = row
    todo = [t for t in tasks if t["task_id"] not in finished]
    print(f"[biomni] model={model.key} tasks={len(tasks)} done={len(finished)} todo={len(todo)} "
          f"judge={judge['model']}", flush=True)
    started = time.perf_counter()
    status, error = "ok", None
    with common.GpuSampler() as gpu, preds_path.open("a") as fh:
        def one(task):
            res = solve(llm, task, args.max_steps, args.timeout, args.max_output, link=True)
            g = grade(judge_llm, task, res)
            row = {"task_id": task["task_id"], **g, "steps_used": res["steps_used"], "error": res["error"],
                   "seconds": res["seconds"], "answer": res["answer"][:4000]}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            finished[task["task_id"]] = row
            return row
        try:
            common.run_parallel(one, todo, args.workers or common.default_workers(model))
        except Exception as exc:
            status, error = ("quota_exhausted" if isinstance(exc, common.QuotaExhausted) else "failed"), f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"
    scores = [r["score"] for r in finished.values() if r.get("score") is not None]
    metrics = {"n_tasks": len(tasks), "n_scored": len(scores),
               "mean_score": round(sum(scores) / len(scores), 2) if scores else None,
               "ci95": bootstrap_ci(scores), "judge": judge["model"], "dataset": REPO_ID,
               "note": "Rubric-judged approximation by the fixed judge; not the official BiomniBench score."}
    common.write_json(out / "metrics.json", metrics)
    common.write_json(out / "run_record.json", {
        "task": "biomnibench", "status": status, "error": error, "model": common.model_record(model),
        "job": common.job_context(), "wall_seconds": round(time.perf_counter() - started, 2),
        "gpu": gpu.summary(model.ngpus if model.backend == "ollama" else 0), "calls": common.call_stats(),
        "usage": common.usage_summary(cfg.get("_llm_usage", []), common.generator_id(model)),
        "metrics": metrics})
    print(f"DONE biomnibench model={model.key} status={status} mean={metrics['mean_score']}", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
