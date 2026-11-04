"""Shared loader: status records -> one row per run with metrics, cost fields and hypotheses."""
from __future__ import annotations
import json
from pathlib import Path

QUALITY = {
    "mean_overall_score": "Overall score", "mean_novelty": "Novelty", "mean_feasibility": "Feasibility",
    "mean_support": "Support", "mean_falsifiability": "Falsifiability", "mean_specificity": "Specificity",
    "mean_computable_testability": "Testability", "mean_control_adequacy": "Control adequacy",
    "mean_evidence_coverage": "Evidence coverage", "source_claim_link_rate": "Claim linkage",
    "comparison_gate_pass_rate": "Comparison gate",
}
OUTCOMES = ("supported", "refuted", "uncertain", "not_assessable", "not_testable", "requirements_failed",
            "provision_failed", "analysis_failed", "execution_failed")

def read(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}

def resolve_run(rec: dict, root: Path) -> Path:
    """status run_dir is a cluster path; if the tree was copied elsewhere, relocate by suffix."""
    run = Path(rec.get("run_dir", ""))
    if run.exists() or not rec.get("run_stamp"):
        return run
    hits = sorted(root.glob(f"**/run_{rec['run_stamp']}"))
    return hits[0] if hits else run

def load_runs(status_dir: Path, root: Path, source: str = "local") -> list[dict]:
    rows = []
    for sp in sorted(Path(status_dir).glob("*.json")):
        s = read(sp)
        if not isinstance(s, dict) or not s.get("run_dir"):
            raise SystemExit(f"Invalid status record (missing run_dir): {sp}")
        run = resolve_run(s, root)
        h = read(run / "generator/hypotheses.json") if (run / "generator/hypotheses.json").is_file() else {}
        metrics = h.get("metrics") or {}
        ex = (h.get("run_meta") or {}).get("execution_metrics") or {}
        res = read(run / "results.json") if (run / "results.json").is_file() else []
        res = res if isinstance(res, list) else []
        if str(s.get("model_key", "")).startswith("argo-"): source = "frontier"
        row = dict(s); row.update(source=source, run_path=str(run), hypotheses=h.get("hypotheses") or [],
                                  results=res, wall_seconds=ex.get("wall_seconds"),
                                  reported_tokens=ex.get("total_reported_tokens"), llm_calls=ex.get("llm_calls"),
                                  n_hypotheses=metrics.get("n_hypotheses"))
        row.update({k: metrics.get(k) for k in QUALITY})
        row.update({f"n_{o}": sum(r.get("status") == o for r in res) for o in OUTCOMES})
        row["n_directional_verdicts"] = row["n_supported"] + row["n_refuted"]
        rows.append(row)
    return rows
