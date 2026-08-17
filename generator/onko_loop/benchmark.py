"""Small offline structural benchmark and ablation harness.

It measures system-contract behavior, not biological correctness.  Real evaluation still needs
expert-labelled oncology papers and registered, reproducible analysis tasks.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict

from .orchestrator import OnKoLoopRunner


CASES = {
    "mechanism": """Abstract\nWe found that pathway A is associated with growth in a lung cancer model.\n
Discussion\nA may regulate stress signaling, but cell-state composition and batch effects remain possible explanations. Targeted perturbation and rescue are needed.\n""",
    "translation": """Abstract\nWe found that marker B associates with response in an oncology cohort.\n
Discussion\nThe association may reflect immune composition rather than a tumor-intrinsic response mechanism. An independent cohort with matched endpoint definitions is required.\n""",
}


def _config(agents: list[dict]) -> Dict[str, Any]:
    return {
        "provider": "mock", "model_profile": "dry_run", "mode": "paper_only",
        "agent_selection": {"mode": "fixed"}, "agents": agents,
        "limits": {"max_hypotheses_per_agent": 1}, "pubmed": {"enabled": False},
    }


def _run_case(root: Path, name: str, text: str, agents: list[dict]) -> Dict[str, Any]:
    paper = root / f"{name}.txt"; paper.write_text(text)
    cfg = root / f"{name}.json"; cfg.write_text(json.dumps(_config(agents)))
    paths = OnKoLoopRunner(str(cfg)).run(str(paper), None, str(root / name), mode="paper_only")
    payload = json.loads(Path(paths["json"]).read_text())
    return {"case": name, "n_claims": len(payload["run_meta"].get("source_claim_ledger", [])),
            "n_hypotheses": len(payload.get("hypotheses", [])), "metrics": payload.get("metrics", {}),
            "artifacts": {k: Path(v).name for k, v in paths.items()}}


def run(out_dir: str | None = None) -> Dict[str, Any]:
    own_tmp = out_dir is None
    root = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="onkoloop_benchmark_"))
    root.mkdir(parents=True, exist_ok=True)
    full = [
        {"name": "Cancer Biologist", "domain": "cancer biology", "perspective": "mechanism"},
        {"name": "Clinical Translational Expert", "domain": "translational biology", "perspective": "cohort"},
        {"name": "Computational Biologist", "domain": "computational biology", "perspective": "confounding"},
        {"name": "Critical Reviewer", "domain": "peer review", "perspective": "controls"},
    ]
    ablation = [full[0]]
    rows = []
    for case, text in CASES.items():
        rows.append({"condition": "integrated_panel", **_run_case(root, f"{case}_integrated", text, full)})
        rows.append({"condition": "single_agent_ablation", **_run_case(root, f"{case}_ablation", text, ablation)})
    summary = {"purpose": "offline structural benchmark; not biological validation", "rows": rows,
               "expected": ["source claim ledger present", "comparison cards linked to C1", "analysis contract emitted", "replication remains proposed_not_executed"]}
    path = root / "benchmark_summary.json"; path.write_text(json.dumps(summary, indent=2))
    summary["summary_path"] = str(path)
    if own_tmp:
        summary["note"] = "Temporary benchmark directory retained for inspection."
    return summary


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    result = run(args.out_dir)
    print("ONKOLOOP_BENCHMARK:" + json.dumps({"rows": len(result["rows"]), "summary_path": result["summary_path"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
