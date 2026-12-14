#!/usr/bin/env python3
"""Figure 2: SciFact claim verification (oracle-abstract label prediction).

For every SciFact dev claim and each abstract it cites, the model sees the claim and
the numbered abstract sentences and returns SUPPORT, CONTRADICT, or NOT_ENOUGH_INFO
plus the sentence indices it relied on. Gold labels come from the SciFact evidence
annotations; cited abstracts without annotated evidence are NOT_ENOUGH_INFO. Only the
label stage is evaluated by default; rationale-sentence F1 is computed too, and the
figure shows it only when asked (--with-rationale), matching the study design.

  python run_scifact.py --download-only                 # on a login node with internet
  python run_scifact.py --model qwen25-32b              # in the GPU/CPU job
  python run_scifact.py --model mock --limit 20         # offline dry run

SciFact: Wadden et al., EMNLP 2020 (CC BY-NC 2.0). Cite it when reporting.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import tarfile
import tempfile
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import common

MS_STAGE = "Claim verification"
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
LABELS = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]

PROMPT = """You are verifying a scientific claim against one abstract.

Claim: {claim}

Abstract: {title}
{sentences}

Decide whether the abstract SUPPORTS the claim, CONTRADICTS the claim, or gives NOT_ENOUGH_INFO
to decide. Use only the abstract. List the indices of the sentences that justify a SUPPORT or
CONTRADICT decision (empty list for NOT_ENOUGH_INFO).

Return JSON only: {{"label": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO", "rationale_sentences": [int, ...]}}"""


def data_dir(cli: str | None) -> Path:
    if cli:
        return Path(cli)
    base = os.getenv("ONKO_DATA_ROOT") or str(common.REPO / "outputs" / "manuscript2026" / "data")
    return Path(base) / "scifact"


def download(target: Path) -> Path:
    if (target / "claims_dev.jsonl").is_file() and (target / "corpus.jsonl").is_file():
        return target
    target.mkdir(parents=True, exist_ok=True)
    with common.file_lock(target / ".download.lock"):
        if (target / "claims_dev.jsonl").is_file() and (target / "corpus.jsonl").is_file():
            return target
        with tempfile.NamedTemporaryFile(dir=target, prefix=".data.", suffix=".tar.gz", delete=False) as tmp:
            tgz = Path(tmp.name)
        try:
            print(f"Downloading SciFact from {SCIFACT_URL}", flush=True)
            urllib.request.urlretrieve(SCIFACT_URL, tgz)
            with tarfile.open(tgz) as tar:
                for member in tar.getmembers():
                    name = Path(member.name).name
                    if name in {"claims_dev.jsonl", "corpus.jsonl", "claims_train.jsonl"} and member.isfile():
                        with tar.extractfile(member) as src:  # type: ignore[union-attr]
                            part = target / f".{name}.{os.getpid()}.tmp"
                            part.write_bytes(src.read())
                            part.replace(target / name)
        finally:
            tgz.unlink(missing_ok=True)
    if not (target / "claims_dev.jsonl").is_file():
        raise SystemExit(f"SciFact archive layout changed; expected claims_dev.jsonl in {target}")
    return target


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_pairs(root: Path) -> List[Dict[str, Any]]:
    corpus = {int(d["doc_id"]): d for d in read_jsonl(root / "corpus.jsonl")}
    pairs = []
    for claim in read_jsonl(root / "claims_dev.jsonl"):
        evidence = claim.get("evidence") or {}
        for doc_id in claim.get("cited_doc_ids", []):
            doc = corpus.get(int(doc_id))
            if doc is None:
                continue
            ev = evidence.get(str(doc_id)) or evidence.get(doc_id) or []
            label = ev[0]["label"] if ev else "NOT_ENOUGH_INFO"
            label = {"SUPPORTS": "SUPPORT", "REFUTES": "CONTRADICT"}.get(label, label)
            gold_sents = sorted({int(s) for e in ev for s in e.get("sentences", [])})
            pairs.append({"pair_id": f"{claim['id']}_{doc_id}", "claim_id": claim["id"], "doc_id": int(doc_id),
                          "claim": claim["claim"], "title": doc.get("title", ""),
                          "abstract": doc.get("abstract", []), "gold_label": label,
                          "gold_rationale": gold_sents})
    return pairs


def stratified_limit(pairs: List[Dict[str, Any]], limit: int | None, seed: int = 13) -> List[Dict[str, Any]]:
    if not limit or limit >= len(pairs):
        return pairs
    rng = random.Random(seed)
    by_label: Dict[str, List[Dict[str, Any]]] = {}
    for p in pairs:
        by_label.setdefault(p["gold_label"], []).append(p)
    out: List[Dict[str, Any]] = []
    for label, rows in sorted(by_label.items()):
        rng.shuffle(rows)
        out += rows[: max(1, round(limit * len(rows) / len(pairs)))]
    return sorted(out[:limit], key=lambda p: p["pair_id"])


def normalize_label(value: Any) -> str | None:
    text = re.sub(r"[^A-Z]", "", str(value or "").upper())
    if text.startswith("SUPPORT"):
        return "SUPPORT"
    if text.startswith("CONTRADICT") or text.startswith("REFUTE"):
        return "CONTRADICT"
    if text.startswith("NOTENOUGH") or text in {"NEI", "NOINFO", "INSUFFICIENT", "INSUFFICIENTEVIDENCE"}:
        return "NOT_ENOUGH_INFO"
    return None


def predict(llm, pair: Dict[str, Any]) -> Dict[str, Any]:
    from onkoloop.llm import extract_json
    sentences = "\n".join(f"[{i}] {s}" for i, s in enumerate(pair["abstract"]))
    prompt = PROMPT.format(claim=pair["claim"], title=pair["title"], sentences=sentences)
    started = time.perf_counter()
    try:
        raw = llm.generate(prompt, system="You are a careful biomedical fact checker. Return JSON only.",
                           model_role="general", json_mode=True)
        obj = extract_json(raw)
        label = normalize_label(obj.get("label")) if isinstance(obj, dict) else None
        rationale = obj.get("rationale_sentences", []) if isinstance(obj, dict) else []
        rationale = sorted({int(x) for x in rationale if str(x).lstrip("-").isdigit()}) if isinstance(rationale, list) else []
        error = None if label else f"unparseable label: {str(raw)[:200]}"
    except common.QuotaExhausted:
        raise
    except Exception as exc:  # recorded per item; the run continues
        label, rationale, error = None, [], f"{type(exc).__name__}: {exc}"
    return {"pair_id": pair["pair_id"], "gold_label": pair["gold_label"], "pred_label": label,
            "gold_rationale": pair["gold_rationale"], "pred_rationale": rationale,
            "seconds": round(time.perf_counter() - started, 3), "error": error}


def score(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
    gold = [r["gold_label"] for r in rows]
    # An unparseable/failed prediction counts as NOT_ENOUGH_INFO (abstention), and is also reported.
    pred = [r["pred_label"] or "NOT_ENOUGH_INFO" for r in rows]
    p, r, f, n = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    # Rationale F1 over SUPPORT/CONTRADICT pairs with gold sentences.
    tp = fp = fn = 0
    for row in rows:
        if row["gold_label"] == "NOT_ENOUGH_INFO":
            continue
        g, q = set(row["gold_rationale"]), set(row["pred_rationale"]) if row["pred_label"] == row["gold_label"] else set()
        tp += len(g & q); fp += len(q - g); fn += len(g - q)
    rp = tp / (tp + fp) if tp + fp else 0.0
    rr = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n_pairs": len(rows), "n_errors": sum(bool(x["error"]) for x in rows),
        "macro_f1": round(float(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)), 4),
        "accuracy": round(sum(a == b for a, b in zip(gold, pred)) / len(rows), 4) if rows else None,
        "per_class": {lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                            "f1": round(float(f[i]), 4), "support": int(n[i])} for i, lab in enumerate(LABELS)},
        "confusion_matrix": {"labels": LABELS, "matrix": confusion_matrix(gold, pred, labels=LABELS).tolist()},
        "rationale": {"precision": round(rp, 4), "recall": round(rr, 4),
                      "f1": round(2 * rp * rr / (rp + rr), 4) if rp + rr else 0.0,
                      "note": "sentence-level, counted only when the predicted label is correct"},
        "note": "Oracle abstracts (cited documents given); retrieval is not evaluated.",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model"); ap.add_argument("--registry")
    ap.add_argument("--data-dir"); ap.add_argument("--results")
    ap.add_argument("--limit", type=int, help="stratified subset size (default: all dev pairs)")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()

    root = download(data_dir(args.data_dir))
    pairs = stratified_limit(build_pairs(root), args.limit)
    if args.download_only:
        counts = {lab: sum(p["gold_label"] == lab for p in pairs) for lab in LABELS}
        print(f"SciFact ready at {root}: {len(pairs)} dev claim-abstract pairs {counts}")
        return 0
    if not args.model:
        ap.error("--model is required unless --download-only")
    model = common.get_model(args.model, args.registry)
    common.instrument_llms(); common.reset_call_stats()
    llm, cfg = common.make_model_llm(model, temperature=0.0, max_tokens=4096)
    out = common.results_root(args.results) / "scifact" / model.key
    preds_path = out / "predictions.jsonl"
    finished: Dict[str, Dict[str, Any]] = {}
    if preds_path.is_file():
        for line in preds_path.read_text().splitlines():
            row = json.loads(line)
            if not row.get("error"):
                finished[row["pair_id"]] = row
    todo = [p for p in pairs if p["pair_id"] not in finished]
    print(f"[scifact] model={model.key} pairs={len(pairs)} done={len(finished)} todo={len(todo)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    workers = args.workers or common.default_workers(model)
    write_lock = threading.Lock()
    with common.GpuSampler() as gpu, preds_path.open("a") as fh:
        def one(pair):
            row = predict(llm, pair)
            with write_lock:
                fh.write(json.dumps(row) + "\n"); fh.flush()
            return row
        try:
            new_rows = common.run_parallel(one, todo, workers)
            status, error = "ok", None
        except Exception as exc:
            new_rows, status, error = [], ("quota_exhausted" if isinstance(exc, common.QuotaExhausted) else "failed"), f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"
    # Re-read everything written so far (also covers a run stopped early by a daily quota).
    by_id = {}
    for line in preds_path.read_text().splitlines():
        r = json.loads(line)
        if r["pair_id"] not in by_id or not r.get("error"):
            by_id[r["pair_id"]] = r
    rows = [by_id[p["pair_id"]] for p in pairs if p["pair_id"] in by_id]
    metrics = score(rows) if rows else {}
    if status == "ok" and len(rows) < len(pairs):
        status = "incomplete"; error = f"{len(pairs) - len(rows)} pairs not attempted"
    if status == "ok" and metrics and metrics["n_errors"] > 0.2 * metrics["n_pairs"]:
        status = "failed"; error = error or f"{metrics['n_errors']} of {metrics['n_pairs']} predictions failed"
    common.write_json(out / "metrics.json", metrics)
    common.write_json(out / "run_record.json", {
        "task": "scifact", "status": status, "error": error, "model": common.model_record(model),
        "job": common.job_context(), "n_pairs": len(pairs), "wall_seconds": round(time.perf_counter() - started, 2),
        "gpu": gpu.summary(model.ngpus if model.backend == "ollama" else 0), "calls": common.call_stats(),
        "usage": common.usage_summary(cfg.get("_llm_usage", []), common.generator_id(model)),
        "metrics": {k: metrics.get(k) for k in ("macro_f1", "accuracy", "n_errors")}})
    print(f"DONE scifact model={model.key} status={status} macro_f1={metrics.get('macro_f1')}", flush=True)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
