"""Rescore saved hypotheses with one fixed judge, without regenerating evidence."""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path

from .agents import CriticAgent
from .config import load_config
from .judge import generation_models, make_judge
from .schemas import EvidenceItem, Hypothesis


def rescore(inputs, out_dir, cfg):
    payloads = [(source, json.loads(Path(source).read_text())) for source in inputs]
    excluded = set()
    for _, payload in payloads:
        meta = payload.get("run_meta") or {}
        if meta.get("models"):
            excluded |= generation_models(meta)
    cfg["_judge_excluded_models"] = sorted(excluded)
    llm, metadata = make_judge(cfg)
    cfg["_judge_metadata"] = metadata
    critic = CriticAgent(llm, cfg)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    names = {f.name for f in fields(Hypothesis)}
    evidence_names = {f.name for f in fields(EvidenceItem)}
    outputs = []
    for i, (source, payload) in enumerate(payloads):
        cards = payload["hypotheses"]
        scored = []
        for row in cards:
            h = Hypothesis(**{k: v for k, v in row.items() if k in names and k != "evidence"})
            h.evidence = [EvidenceItem(**{k: v for k, v in e.items() if k in evidence_names})
                          for e in row.get("evidence", [])]
            if h.parse_fallback:
                raise ValueError(f"Cannot rank prose fallback card {h.id}")
            critic.score(h)
            scored.append({**row, **h.to_dict()})
        # Keep saved order and original metrics for audit; rescore metrics have an explicit namespace.
        payload.setdefault("run_meta", {})["rescore"] = {**metadata, "source": str(Path(source).resolve())}
        payload["hypotheses"] = scored
        keys = [f"{k}_score" for k in critic._SCORE_KEYS] + ["overall_score"]
        payload["rescore_metrics"] = {"n_hypotheses": len(scored), **{
            f"mean_{k}": sum(h[k] for h in scored) / len(scored) if scored else None for k in keys}}
        target = root / f"{i:03d}_{Path(source).stem}_rescored.json"
        if target.resolve() == Path(source).resolve():
            raise ValueError("Rescoring must not overwrite the input")
        target.write_text(json.dumps(payload, indent=2) + "\n")
        outputs.append(str(target))
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    print(json.dumps(rescore(args.inputs, args.out_dir, load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()
