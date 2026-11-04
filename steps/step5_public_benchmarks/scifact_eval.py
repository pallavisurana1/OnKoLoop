#!/usr/bin/env python3
"""STEP 5a — public benchmark for OnKoLoop's evidence-labelling component, using SciFact
(Wadden et al., EMNLP 2020: expert-written biomedical claims paired with abstracts that SUPPORT / CONTRADICT them).

What is tested: OnKoLoop's EvidenceAgent (the same prompt and code the pipeline uses to mark retrieved
passages SUPPORT / CONTRADICT / NEUTRAL). For each (claim, cited abstract) pair the claim is treated as
the hypothesis, the abstract is the only retrievable passage, and the predicted label is compared with
SciFact's gold label (gold = SUPPORT/CONTRADICT if the abstract is listed as evidence, else NEUTRAL).
This validates one pipeline component against external ground truth; it does NOT validate hypothesis
quality. SciFact's licence is CC BY-NC; the gold test labels are hidden, so the DEV split is used.

  python scifact_eval.py --data-dir DIR(claims_dev.jsonl, corpus.jsonl) --config cfg.json --out-dir OUT [--max-pairs 300]
  python scifact_eval.py --self-test
"""
from __future__ import annotations
import argparse, json, random, sys, tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "generator"))
LABELS = ["SUPPORT", "CONTRADICT", "NEUTRAL"]

def load_pairs(data_dir: Path, max_pairs: int, seed: int = 13):
    corpus = {}
    for line in (data_dir / "corpus.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line); corpus[int(d["doc_id"])] = (d.get("title", ""), " ".join(d.get("abstract", [])))
    pairs = []
    for line in (data_dir / "claims_dev.jsonl").read_text().splitlines():
        if not line.strip(): continue
        c = json.loads(line); ev = {int(k): v for k, v in (c.get("evidence") or {}).items()}
        for doc in (int(x) for x in c.get("cited_doc_ids", [])):
            if doc not in corpus: continue
            gold = ev[doc][0]["label"] if doc in ev and ev[doc] else "NEUTRAL"
            pairs.append(dict(claim_id=c["id"], doc_id=doc, claim=c["claim"], title=corpus[doc][0], abstract=corpus[doc][1],
                              gold=gold if gold in LABELS else "NEUTRAL"))
    random.Random(seed).shuffle(pairs)
    return pairs[:max_pairs]

def predict(pairs, config):
    from onko_loop.agents import EvidenceAgent
    from onko_loop.config import load_config
    from onko_loop.llm import make_llm
    from onko_loop.loaders import chunk_text
    from onko_loop.retrieval import HybridRetriever
    from onko_loop.schemas import Hypothesis
    cfg = load_config(config); cfg.setdefault("pubmed", {})["enabled"] = False; cfg["_raw_llm_events"] = []; cfg["_llm_usage"] = []
    llm = make_llm(cfg); agent = EvidenceAgent(llm, cfg); out = []
    for i, p in enumerate(pairs):
        h = Hypothesis(agent="scifact", domain="benchmark", statement=p["claim"], alternative="", mechanism="",
                       predictions=[], future_directions=[], experiment_plan=[])
        text = f"{p['title']}. {p['abstract']}"
        retr = HybridRetriever(chunk_text(text, 400, 0, source=f"doc{p['doc_id']}"), llm)
        agent.attach(h, retr, top_k=1)
        lab = h.evidence[0].label if h.evidence else "NEUTRAL"
        out.append({**{k: p[k] for k in ("claim_id", "doc_id", "gold")}, "pred": lab if lab in LABELS else "NEUTRAL"})
        if (i + 1) % 25 == 0: print(f"  {i+1}/{len(pairs)}", flush=True)
    return out

def metrics(rows):
    n = len(rows); acc = sum(r["gold"] == r["pred"] for r in rows) / n if n else float("nan")
    per, f1s = {}, []
    for L in LABELS:
        tp = sum(r["gold"] == L and r["pred"] == L for r in rows); fp = sum(r["gold"] != L and r["pred"] == L for r in rows)
        fn = sum(r["gold"] == L and r["pred"] != L for r in rows)
        p = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0; f = 2 * p * rc / (p + rc) if p + rc else 0.0
        per[L] = dict(precision=p, recall=rc, f1=f, support=tp + fn); f1s.append(f)
    maj = Counter(r["gold"] for r in rows).most_common(1)[0][1] / n if n else float("nan")
    conf = {g: {p: sum(r["gold"] == g and r["pred"] == p for r in rows) for p in LABELS} for g in LABELS}
    return dict(n_pairs=n, accuracy=acc, macro_f1=sum(f1s) / 3, majority_class_accuracy=maj, per_class=per, confusion=conf)

def self_test() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="scifact_")); (tmp / "corpus.jsonl").write_text(
        "\n".join(json.dumps({"doc_id": i, "title": f"T{i}", "abstract": ["Gene A raises risk of disease B in a cohort study."] * 3}) for i in range(1, 7)))
    (tmp / "claims_dev.jsonl").write_text("\n".join(json.dumps({"id": i, "claim": "Gene A raises risk of disease B.",
        "evidence": {str(i): [{"sentences": [0], "label": "SUPPORT" if i % 2 else "CONTRADICT"}]}, "cited_doc_ids": [i, (i % 6) + 1]}) for i in range(1, 7)))
    cfg = tmp / "c.json"; cfg.write_text(json.dumps({"provider": "mock", "model_profile": "dry_run", "pubmed": {"enabled": False}}))
    pairs = load_pairs(tmp, 50); rows = predict(pairs, str(cfg)); m = metrics(rows)
    ok = m["n_pairs"] == len(pairs) > 0 and 0 <= m["accuracy"] <= 1
    print("SELF-TEST", "PASS" if ok else "FAIL", json.dumps({k: m[k] for k in ("n_pairs", "accuracy", "macro_f1")})); return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", type=Path); ap.add_argument("--config"); ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--max-pairs", type=int, default=300); ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test: return self_test()
    if not (a.data_dir and a.out_dir): ap.error("--data-dir and --out-dir required")
    import csv
    pairs = load_pairs(a.data_dir, a.max_pairs); rows = predict(pairs, a.config); m = metrics(rows)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    with (a.out_dir / "predictions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["claim_id", "doc_id", "gold", "pred"]); w.writeheader(); w.writerows(rows)
    print(json.dumps({k: m[k] for k in ("n_pairs", "accuracy", "macro_f1", "majority_class_accuracy")}, indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
