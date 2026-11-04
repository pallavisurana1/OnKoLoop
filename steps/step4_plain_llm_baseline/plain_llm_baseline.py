#!/usr/bin/env python3
"""STEP 4 baseline — "just ask the model": ONE prompt, the paper text, N hypotheses. No claim ledger,
no agent roles, no retrieval-grounded proposal, no knowledge graph, no comparison gate.

To keep the comparison fair, the baseline's hypotheses are then scored by EXACTLY the same evidence
attachment and critic that OnKoLoop uses (same models, same weights), and written in the same
`generator/hypotheses.json` format, so every downstream table/figure treats both alike.
Metrics that need the claim ledger (claim linkage, comparison gate) are 0/undefined for the
baseline BY CONSTRUCTION; compare on novelty, feasibility, support, falsifiability, specificity,
evidence coverage and overall score.

  python plain_llm_baseline.py --paper X.pdf --config cfg.json --out-dir RUN_DIR [--n 5]
  python plain_llm_baseline.py --self-test      # offline, uses the mock provider
"""
from __future__ import annotations
import argparse, json, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "generator"))
from onko_loop.agents import CriticAgent, EvidenceAgent, as_text_list, normalize_hypothesis_items
from onko_loop.config import load_config
from onko_loop.llm import extract_json, make_llm
from onko_loop.loaders import chunk_text
from onko_loop.paper_extractor import extract_paper
from onko_loop.report import write_outputs
from onko_loop.retrieval import HybridRetriever
from onko_loop.schemas import Hypothesis

PROMPT = """Here is a scientific paper.

{paper}

Propose {n} testable hypotheses that follow from, extend, or challenge this paper.
Return JSON: a list of objects with keys statement, mechanism, alternative, discriminating_prediction,
decisive_test, predictions (list), experiment_plan (list)."""

def build(h: dict, i: int) -> Hypothesis | None:
    statement, mechanism = str(h.get("statement", "") or "").strip(), str(h.get("mechanism", "") or "").strip()
    if len(statement) < 20 or len(mechanism) < 20:
        return None
    return Hypothesis(agent="plain_llm", domain="general", statement=statement, mechanism=mechanism,
                      alternative=str(h.get("alternative", "") or ""),
                      null_confounder=str(h.get("null_confounder", h.get("alternative", "")) or ""),
                      predictions=as_text_list(h.get("predictions")), experiment_plan=as_text_list(h.get("experiment_plan")),
                      future_directions=as_text_list(h.get("future_directions")),
                      discriminating_prediction=str(h.get("discriminating_prediction", "") or ""),
                      decisive_test=str(h.get("decisive_test", "") or ""))

def run(paper: str, config: str | None, out_dir: Path, n: int) -> dict:
    started = time.perf_counter()
    cfg = load_config(config); cfg["_raw_llm_events"] = []; cfg["_llm_usage"] = []
    llm = make_llm(cfg)
    doc = extract_paper(paper)
    context = doc.model_context(max_chars=int(cfg.get("runtime", {}).get("paper_context_chars", 16000)))
    raw = llm.generate(PROMPT.format(paper=context, n=n), system="You are a helpful assistant.",
                       model_role="bio", json_mode=True)
    items = normalize_hypothesis_items(extract_json(raw))
    hyps = [h for h in (build(x, i) for i, x in enumerate(items[:n])) if h]
    retriever = HybridRetriever(chunk_text(doc.text, cfg["retrieval"]["chunk_words"], cfg["retrieval"]["overlap_words"],
                                           source=Path(paper).name), llm)
    evidence, critic = EvidenceAgent(llm, cfg), CriticAgent(llm, cfg)
    for h in hyps:
        evidence.attach(h, retriever, top_k=cfg["retrieval"]["top_k"]); critic.score(h)
    usage = cfg.get("_llm_usage", [])
    pt = sum(int(x.get("prompt_tokens") or 0) for x in usage); ct = sum(int(x.get("completion_tokens") or 0) for x in usage)
    meta = {"created_at": datetime.now(timezone.utc).isoformat(), "provider": cfg.get("provider"), "mode": "paper_only",
            "method": "plain_llm_baseline", "papers": [paper], "models": cfg.get("models", {}),
            "source_claim_ledger": [], "claim_portfolio": {}, "evidence_graph": {},
            "n_generated": len(items), "n_valid": len(hyps),
            "n_missing_decisive_test": sum(not h.decisive_test.strip() for h in hyps),
            "execution_metrics": {"wall_seconds": round(time.perf_counter() - started, 3), "llm_calls": len(usage),
                                  "prompt_tokens": pt, "completion_tokens": ct,
                                  "total_reported_tokens": pt + ct if any(x.get("prompt_tokens") is not None for x in usage) else None,
                                  "usage_scope": "baseline generation + evidence + critic"},
            "raw_llm_events": cfg.get("_raw_llm_events", [])}
    if not hyps:
        raise RuntimeError("baseline produced no valid hypotheses")
    gen = out_dir / "generator"; gen.mkdir(parents=True, exist_ok=True)
    return write_outputs(str(gen), hyps, meta)

def self_test() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="baseline_")); paper = tmp / "p.txt"
    paper.write_text("Abstract\nWe found pathway A is associated with growth in a lung cancer model.\nDiscussion\nBatch effects remain possible; rescue experiments are needed.\n" * 5)
    cfg = tmp / "c.json"
    cfg.write_text(json.dumps({"provider": "mock", "model_profile": "dry_run", "mode": "paper_only", "pubmed": {"enabled": False}}))
    paths = run(str(paper), str(cfg), tmp / "run", 3)
    d = json.loads(Path(paths["json"]).read_text())
    ok = bool(d["hypotheses"]) and "metrics" in d and d["run_meta"]["method"] == "plain_llm_baseline"
    print("SELF-TEST", "PASS" if ok else "FAIL", f"({len(d['hypotheses'])} hypotheses, overall {[round(h['overall_score'],2) for h in d['hypotheses']]})")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--paper"); ap.add_argument("--config"); ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test: return self_test()
    if not a.paper or not a.out_dir: ap.error("--paper and --out-dir required")
    print(json.dumps(run(a.paper, a.config, a.out_dir, a.n), indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
