#!/usr/bin/env python3
"""BioDSA-1K (zifeng-ai/BioDSA-1K): hypothesis validation on real cBioPortal cohorts.

Each task is a published hypothesis plus the cBioPortal study (or studies) it was tested on.
The model works as a code agent on the study files (clinical, mutation, CNA, expression
tables), then decides whether the data SUPPORT the hypothesis, do NOT support it, or the
hypothesis is NOT VERIFIABLE with these data. Decisions are scored against the benchmark
label: accuracy, macro-F1, and type I / type II error rates (false "supported" / missed
"supported"), as in the BioDSA-1K paper.

Data: tasks come from Hugging Face; cohorts are the cBioPortal DataHub studies already staged
by experiments/setup_stages/01_download_public_data.sh (cbioportal target) under
$PUBLIC_DATA_DIR/cbioportal/<study_id>/. --download-only fetches tasks and any missing studies.

The schema is discovered, not assumed: run --inspect once and pass --field-map if needed.

  python run_biodsa1k.py --download-only          # login node (internet)
  python run_biodsa1k.py --inspect
  python run_biodsa1k.py --model or-claude --limit 200
  python run_biodsa1k.py --model mock --data-dir <fixture> --cbio-dir <fixture>/cbio   # dry run

Executes model-written code against linked study folders; not a security sandbox.
Cite BioDSA-1K (Wang et al., 2025) and cBioPortal when reporting.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import tarfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import common
import run_biomnibench as agent

MS_STAGE = "Hypothesis validation agent"
REPO_ID = os.getenv("MS_BIODSA_REPO", "zifeng-ai/BioDSA-1K")
LABELS = ["supported", "not_supported", "not_verifiable"]
# Real BioDSA-1K schema (biodsa_1k_hypothesis.parquet, 2,054 rows): hypothesis, PMID, Title,
# publication_class, cBioPortal_ID, cBioPortal_data_url, supporting_evidences, hypothesis_label
# (true / false / non-verifiable), sample_id. sample_id is the unique key (PMID repeats).
DEFAULT_FIELDS = {
    "id": ["sample_id", "task_id", "uid", "hypothesis_id"],
    "hypothesis": ["hypothesis", "claim", "statement", "question"],
    "label": ["hypothesis_label", "label", "answer", "ground_truth", "decision", "is_true", "supported"],
    "datasets": ["cBioPortal_ID", "dataset_ids", "datasets", "study_ids", "dataset_id", "study_id"],
    "context": ["publication_class", "paper_title", "context", "background"],
}
# Never shown to the model: these hold the original paper's analysis and result (answer leakage).
HIDDEN_COLUMNS = {"supporting_evidences", "hypothesis_label", "Title", "PMID", "cBioPortal_data_url"}
TASK_TABLE = "biodsa_1k_hypothesis.parquet"
URL_TABLE = "cbioportal_dataset_url.parquet"

QA_PROMPT = """You are a cancer genomics expert. Judge a hypothesis taken from a published cancer study.

Hypothesis:
{question}

{context}

Decide, using your knowledge of cancer biology and of what such cohort data can show:
- "supported": the hypothesis is true / would be confirmed by analysing this study's patient data
- "not_supported": the hypothesis is false / would be refuted by that analysis
- "not_verifiable": this study's data cannot test the hypothesis (e.g. the needed variables are absent)

Return JSON only: {{"decision": "supported" | "not_supported" | "not_verifiable", "rationale": "<one or two sentences>"}}"""

PROMPT = """You are a cancer data scientist testing a published hypothesis on cBioPortal data.

Hypothesis:
{question}
{context}
Study folders in your working directory (cBioPortal DataHub format: data_clinical_patient.txt,
data_clinical_sample.txt, data_mutations.txt, data_cna.txt, mRNA files; tab-separated, comment
lines start with '#'):
{files}

Test the hypothesis with an appropriate statistical analysis. At each step reply with JSON only, one of:
  {{"action": "code", "code": "<python script>"}}
  {{"action": "final", "answer": "{{\\"decision\\": \\"supported\\" | \\"not_supported\\" | \\"not_verifiable\\", \\"test\\": \\"...\\", \\"p_value\\": <float or null>, \\"rationale\\": \\"...\\"}}"}}
Use 'not_verifiable' only if these data cannot test the hypothesis. Outputs are truncated to {max_out}
characters. You have at most {steps} steps."""


def data_dir(cli: Optional[str]) -> Path:
    if cli:
        return Path(cli)
    base = Path(os.getenv("ONKO_DATA_ROOT") or str(common.REPO / "outputs" / "manuscript2026" / "data"))
    for name in ("biodsa1k", "BioDSA-1K", "biodsa-1k"):  # hf download --local-dir names vary
        if (base / name).is_dir():
            return base / name
    return base / "biodsa1k"


def cbio_dir(cli: Optional[str]) -> Path:
    if cli:
        return Path(cli)
    pub = os.getenv("PUBLIC_DATA_DIR") or str(Path(os.getenv("ONKO_DATA_ROOT", common.REPO / "data")) / "public")
    return Path(pub) / "cbioportal"


def norm_label(value: Any) -> Optional[str]:
    if isinstance(value, bool):
        return "supported" if value else "not_supported"
    t = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if t in {"true", "1", "yes", "supported", "support", "supports", "accept", "accepted", "valid"}:
        return "supported"
    if t in {"false", "0", "no", "not_supported", "unsupported", "reject", "rejected", "refuted", "invalid"}:
        return "not_supported"
    if "verif" in t or "insufficient" in t or "unknown" in t or "cannot" in t:
        return "not_verifiable"
    if t.startswith("not") or t.startswith("un"):
        return "not_supported"
    if t.startswith("support"):
        return "supported"
    return None


FUZZY = {"hypothesis": ("hypothes", "claim", "statement"),
         "label": ("label", "support", "answer", "truth", "conclusion", "decision", "outcome", "result", "verdict"),
         "datasets": ("dataset", "study", "cbio"),
         "id": ("hypothesis_id", "task_id", "uid", "id"),
         "context": ("pmid", "publication", "paper", "title")}


def auto_fields(records: List[Dict[str, Any]], fields: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Add the dataset's real column names to the field lists by fuzzy matching (printed once)."""
    if not records:
        return fields
    cols = list(records[0].keys())
    if not any(w in c.lower() for c in cols for w in FUZZY["hypothesis"]):
        return fields  # not a task table (e.g. dataset_metadata/*.json, URL tables)
    out = {k: list(v) for k, v in fields.items()}
    chosen = {}
    for key, words in FUZZY.items():
        if any(c.lower() in [n.lower() for n in fields[key]] for c in cols):
            continue
        hit = next((c for w in words for c in cols if w in c.lower() and not (key == "hypothesis" and "id" in c.lower())), None)
        if key == "label" and hit is not None:
            vals = {str(r.get(hit)).strip().lower() for r in records[:200]}
            if len(vals) > 6:  # free text, not a label column
                hit = None
        if hit:
            out[key] = [hit] + out[key]; chosen[key] = hit
    if chosen:
        print(f"[biodsa] columns {cols}\n[biodsa] auto-selected: {chosen} (override with --field-map)")
    return out


def load_tasks(root: Path, cbio: Path, fields: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    tasks, seen = [], set()
    paths = [root / TASK_TABLE] if (root / TASK_TABLE).is_file() else \
        sorted(p for p in root.rglob("*") if p.suffix in agent.TASK_FILE_SUFFIXES and ".cache" not in p.parts)
    for path in paths:
        try:
            records = agent._read_records(path)
        except Exception:
            continue
        fields_here = auto_fields(records, fields)
        for i, rec in enumerate(records):
            fields = fields_here
            hyp = agent._pick(rec, fields["hypothesis"])
            label = norm_label(agent._pick(rec, fields["label"]) if agent._pick(rec, fields["label"]) is not None
                               else None)
            if not hyp or label is None:
                continue
            tid = str(agent._pick(rec, fields["id"]) or f"{path.stem}_{i}")
            if tid in seen:
                continue
            seen.add(tid)
            ds = agent._pick(rec, fields["datasets"]) or []
            if isinstance(ds, str):
                ds = [x.strip() for x in ds.replace(";", ",").split(",") if x.strip()]
            ds = [str(d.get("id") or d.get("study_id") or d) if isinstance(d, dict) else str(d) for d in ds]
            ctx_val = agent._pick({k: v for k, v in rec.items() if k not in HIDDEN_COLUMNS}, fields["context"])
            tasks.append({"task_id": tid, "question": str(hyp), "label": label, "studies": ds,
                          "files": [cbio / d for d in ds if (cbio / d).is_dir()],
                          "context": (f"Study type: {ctx_val}\n" if ctx_val else "") + schema_text(root, ds)})
    return sorted(tasks, key=lambda t: t["task_id"])


def schema_text(root: Path, studies: List[str], max_chars: int = 2500) -> str:
    """Compact summary of BioDSA-1K dataset_metadata/<study>.json (tables, sizes, key columns).
    Per-sample columns (e.g. TCGA-xx-xxxx in expression matrices) are counted, not listed."""
    out = []
    sample_like = re.compile(r"^(TCGA|P-|[A-Z]{2,5}[-_]\d)|\d{3,}")
    for st in studies:
        f = root / "dataset_metadata" / f"{st}.json"
        if not f.is_file():
            continue
        try:
            meta = json.loads(f.read_text())
        except Exception:
            continue
        lines = [f"Study {st}: {str(meta.get('description', ''))[:200]}"]
        for t in meta.get("tables", []):
            cols = t.get("columns", [])
            named = [c for c in cols if not sample_like.search(str(c.get("name", "")))]
            n_sample = len(cols) - len(named)
            shown = ", ".join(f"{c.get('name')} ({c.get('data_type', '?')[:4]})" for c in named[:25])
            extra = f"; +{len(named) - 25} more" if len(named) > 25 else ""
            samples = f"; {n_sample} per-sample columns" if n_sample else ""
            lines.append(f"- {t.get('name')}: {len(cols)} columns: {shown}{extra}{samples}")
        out.append("\n".join(lines))
    text = "\n".join(out)
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


def subset(tasks: List[Dict[str, Any]], limit: Optional[int]) -> List[Dict[str, Any]]:
    """Deterministic label-stratified subset of ALL tasks (independent of which cohorts are staged)."""
    if not limit or limit >= len(tasks):
        return tasks
    rng = random.Random(17); by: Dict[str, List[Dict[str, Any]]] = {}
    for t in tasks:
        by.setdefault(t["label"], []).append(t)
    picked = [x for lab, ts in sorted(by.items()) for x in rng.sample(ts, max(1, round(limit * len(ts) / len(tasks))))]
    return sorted(picked, key=lambda t: t["task_id"])[:limit]


def download(root: Path, cbio: Path, fields, limit: Optional[int] = None) -> None:
    agent.REPO_ID = REPO_ID  # reuse the snapshot helper for this dataset
    if not (root / TASK_TABLE).is_file():
        agent.download(root)
    tasks = subset(load_tasks(root, cbio, fields), limit)
    needed = sorted({s for t in tasks for s in t["studies"] if not (cbio / s).is_dir()})
    print(f"{len(tasks)} BioDSA-1K tasks; {len(needed)} cBioPortal studies missing under {cbio}")
    cbio.mkdir(parents=True, exist_ok=True)
    urls = {}
    if (root / URL_TABLE).is_file():
        import pandas as pd
        urls = dict(pd.read_parquet(root / URL_TABLE)[["dataset_id", "dataset_url"]].values)
    for s in needed:
        tgz = cbio / f"{s}.tar.gz"
        try:
            urllib.request.urlretrieve(urls.get(s) or f"https://datahub.assets.cbioportal.org/{s}.tar.gz", tgz)
            with tarfile.open(tgz) as tar:
                tar.extractall(cbio, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(cbio)
            tgz.unlink(missing_ok=True)
            print(f"  staged {s}")
        except Exception as exc:
            print(f"  could not fetch {s}: {exc}")


def inspect_biodsa(root: Path, cbio: Path, fields) -> int:
    print(f"data dir:  {root}  (exists: {root.is_dir()})")
    print(f"cohorts:   {cbio}  (exists: {cbio.is_dir()})")
    if (root / TASK_TABLE).is_file():
        import pandas as pd
        df = pd.read_parquet(root / TASK_TABLE)
        print(f"{TASK_TABLE}: {len(df)} rows; columns {list(df.columns)}")
    tasks = load_tasks(root, cbio, fields)
    if not tasks:
        print("No tasks parsed; pass --field-map."); return 1
    from collections import Counter
    studies = sorted({s for t in tasks for s in t["studies"]})
    staged = [s for s in studies if (cbio / s).is_dir()]
    print(f"parsed {len(tasks)} tasks; labels {dict(Counter(t['label'] for t in tasks))}")
    print(f"cBioPortal studies needed {len(studies)}; staged {len(staged)}; missing {len(studies) - len(staged)}")
    t = tasks[0]
    print(f"example {t['task_id']}: {t['question'][:160]!r} -> label {t['label']}, studies {t['studies']}, context {t['context']!r}")
    if len(staged) < len(studies):
        print("Stage missing cohorts with: python run_biodsa1k.py --download-only")
    return 0


def parse_decision(answer: str) -> Dict[str, Any]:
    from onkoloop.llm import extract_json
    obj = extract_json(answer) if answer else {}
    if isinstance(obj, dict) and "decision" in obj:
        return {"decision": norm_label(obj.get("decision")), "p_value": obj.get("p_value"), "test": obj.get("test")}
    low = (answer or "").lower()
    for lab in ("not_verifiable", "not verifiable", "not_supported", "not supported", "supported"):
        if lab in low:
            return {"decision": norm_label(lab), "p_value": None, "test": None}
    return {"decision": None, "p_value": None, "test": None}


def score(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from sklearn.metrics import f1_score
    gold = [r["label"] for r in rows]
    pred = [r["decision"] or "not_verifiable" for r in rows]  # no decision = abstain
    labs = [l for l in LABELS if l in set(gold) | set(pred)]
    pos = [r for r in rows if r["label"] == "supported"]
    neg = [r for r in rows if r["label"] == "not_supported"]
    return {"n_tasks": len(rows), "n_no_decision": sum(r["decision"] is None for r in rows),
            "accuracy": round(sum(a == b for a, b in zip(gold, pred)) / len(rows), 4) if rows else None,
            "macro_f1": round(float(f1_score(gold, pred, labels=labs, average="macro", zero_division=0)), 4) if rows else None,
            "type_i_error": round(sum((r["decision"] or "") == "supported" for r in neg) / len(neg), 4) if neg else None,
            "type_ii_error": round(sum((r["decision"] or "") != "supported" for r in pos) / len(pos), 4) if pos else None,
            "label_counts": {l: gold.count(l) for l in LABELS}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model"); ap.add_argument("--registry"); ap.add_argument("--results")
    ap.add_argument("--data-dir"); ap.add_argument("--cbio-dir"); ap.add_argument("--field-map")
    ap.add_argument("--limit", type=int, help="stratified subset size"); ap.add_argument("--workers", type=int)
    ap.add_argument("--mode", choices=["qa", "agent"], default=os.getenv("MS_BIODSA_MODE", "qa"),
                    help="qa (default): one call per hypothesis, no data needed, like SciFact; "
                         "agent: the model analyses the cBioPortal cohort with code (needs --download-only)")
    ap.add_argument("--max-steps", type=int, default=8); ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-output", type=int, default=4000)
    ap.add_argument("--download-only", action="store_true"); ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    root, cbio = data_dir(args.data_dir), cbio_dir(args.cbio_dir)
    fields = {**DEFAULT_FIELDS, **(json.loads(Path(args.field_map).read_text()) if args.field_map else {})}
    if args.download_only:
        download(root, cbio, fields, args.limit); return inspect_biodsa(root, cbio, fields)
    if args.inspect:
        return inspect_biodsa(root, cbio, fields)
    tasks = load_tasks(root, cbio, fields)
    if not tasks:
        raise SystemExit(f"No tasks with a hypothesis and label under {root}; run --inspect and pass --field-map.")
    tasks = subset(tasks, args.limit)          # fixed subset first, so every model sees the same tasks
    missing = [t for t in tasks if not t["files"]] if args.mode == "agent" else []
    tasks = [t for t in tasks if t["files"] or args.mode == "qa"]
    if missing:
        print(f"[biodsa] skipping {len(missing)} tasks whose cBioPortal studies are not staged under {cbio}; "
              f"run: python run_biodsa1k.py --download-only{f' --limit {args.limit}' if args.limit else ''}")
    if not args.model:
        ap.error("--model is required")
    model = common.get_model(args.model, args.registry)
    common.instrument_llms(); common.reset_call_stats()
    llm, cfg = common.make_model_llm(model, temperature=0.0, max_tokens=8192)
    out = common.results_root(args.results) / "biodsa1k" / model.key
    out.mkdir(parents=True, exist_ok=True)
    preds = out / "predictions.jsonl"
    done: Dict[str, Dict[str, Any]] = {}
    if preds.is_file():
        for line in preds.read_text().splitlines():
            r = json.loads(line)
            if r.get("decision") and not r.get("error"):
                done[r["task_id"]] = r
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"[biodsa] model={model.key} tasks={len(tasks)} done={len(done)} todo={len(todo)}", flush=True)
    started, status, error = time.perf_counter(), "ok", None
    with common.GpuSampler() as gpu, preds.open("a") as fh:
        def one(task):
            if args.mode == "qa":
                started_t = time.perf_counter()
                try:
                    answer, err = llm.generate(QA_PROMPT.format(question=task["question"], context=task["context"]),
                                               system="You are a careful cancer biologist. Return JSON only.",
                                               model_role="general", json_mode=True), None
                except common.QuotaExhausted:
                    raise
                except Exception as exc:
                    answer, err = "", f"{type(exc).__name__}: {exc}"
                res = {"answer": answer, "steps_used": 0, "error": err,
                       "seconds": round(time.perf_counter() - started_t, 3)}
            else:
                res = agent.solve(llm, task, args.max_steps, args.timeout, args.max_output, template=PROMPT, link=True)
            row = {"task_id": task["task_id"], "label": task["label"], **parse_decision(res["answer"]),
                   "steps_used": res["steps_used"], "error": res["error"], "seconds": res["seconds"],
                   "studies": task["studies"], "answer": res["answer"][:3000]}
            fh.write(json.dumps(row) + "\n"); fh.flush(); done[task["task_id"]] = row
            return row
        try:
            common.run_parallel(one, todo, args.workers or common.default_workers(model))
        except Exception as exc:
            status, error = ("quota_exhausted" if isinstance(exc, common.QuotaExhausted) else "failed"), f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"
    rows = [done[t["task_id"]] for t in tasks if t["task_id"] in done]
    metrics = {**score(rows), "dataset": REPO_ID, "mode": args.mode, "n_skipped_unstaged": len(missing)}
    common.write_json(out / "metrics.json", metrics)
    common.write_json(out / "run_record.json", {
        "task": "biodsa1k", "status": status, "error": error, "model": common.model_record(model),
        "job": common.job_context(), "wall_seconds": round(time.perf_counter() - started, 2),
        "gpu": gpu.summary(model.ngpus if model.backend == "ollama" else 0), "calls": common.call_stats(),
        "usage": common.usage_summary(cfg.get("_llm_usage", []), common.generator_id(model)), "metrics": metrics})
    print(f"DONE biodsa1k model={model.key} status={status} accuracy={metrics['accuracy']}", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
