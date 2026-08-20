#!/usr/bin/env python3
"""Post-batch audit for a corpus run submitted by experiments/09_run_manuscript_corpus.sh.

For every manuscript in the manifest, checks the run actually produced usable output and
surfaces exactly the failure modes phase-1/phase-2 targeted: silent Harmonizome skips,
prompt truncation, unusable critic output, and hypotheses that should have been gated out
of the ranked list. Exits non-zero if anything needs attention.

Usage:
    python3 generator/scripts/audit_manuscript_runs.py --manifest outputs/manuscript_corpus_manifest_*.tsv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path


def _find_run_dir(output_root: Path, job_id: str) -> Path | None:
    matches = sorted(output_root.glob(f"paper+data/run_*_{job_id}"))
    return matches[-1] if matches else None


def _find_slurm_log(job_id: str, logs_dir: Path) -> Path | None:
    matches = sorted(logs_dir.glob(f"onkoloop_gwasmeta_public_{job_id}.out"))
    return matches[-1] if matches else None


def _grep_counts(text: str, patterns: dict[str, str]) -> dict[str, int]:
    return {label: len(re.findall(pat, text)) for label, pat in patterns.items()}


def audit_one(run_tag: str, paper: str, supp: str, job_id: str,
              output_root: Path, logs_dir: Path) -> dict:
    row: dict = {"run_tag": run_tag, "paper": paper, "supp": supp or "-", "job_id": job_id,
                "issues": []}

    run_dir = _find_run_dir(output_root, job_id)
    if run_dir is None:
        row["issues"].append("no run directory found under paper+data/ for this job id "
                             "(job may still be running, or failed before writing output)")
        row["status"] = "MISSING_RUN_DIR"
        return row
    row["run_dir"] = str(run_dir)

    if (run_dir / "generator" / "run_failure.json").is_file():
        failure = json.loads((run_dir / "generator" / "run_failure.json").read_text())
        row["issues"].append(f"run_failure.json: {failure.get('error', 'unknown error')}")
        row["status"] = "GENERATOR_FAILED"
        return row

    for required in ("report.md", "report.pdf"):
        if not (run_dir / required).is_file():
            row["issues"].append(f"missing {required}")

    hyp_path = run_dir / "generator" / "hypotheses.json"
    if not hyp_path.is_file():
        row["issues"].append("missing generator/hypotheses.json")
        row["status"] = "MISSING_HYPOTHESES"
        return row

    payload = json.loads(hyp_path.read_text())
    ranked = payload.get("hypotheses", [])
    rejected = payload.get("rejected_hypotheses", [])
    row["n_ranked"] = len(ranked)
    row["n_rejected"] = len(rejected)
    if "rejection_policy" not in payload:
        row["issues"].append("hypotheses.json has no rejection_policy key — "
                             "phase-1 report.py fix did not run (stale code on this node?)")
    if not ranked:
        row["issues"].append("zero ranked hypotheses (everything rejected or generation failed)")

    scores = [h.get("overall_score") for h in ranked]
    if len(scores) > 1 and len(set(scores)) == 1:
        row["issues"].append(f"all {len(scores)} ranked hypotheses share overall_score="
                             f"{scores[0]} — check for heuristic critic fallback")
    fallback_in_ranked = sum(1 for h in ranked if h.get("parse_fallback"))
    if fallback_in_ranked:
        row["issues"].append(f"{fallback_in_ranked} parse_fallback hypothesis(es) leaked "
                             "into the ranked list (should be impossible after phase-1 gate)")

    for name in ("gwasmeta_public_data_provenance.json", "paper_data_resolution.json"):
        if not (run_dir / name).is_file():
            row["issues"].append(f"missing {name} (public-data resolver artifact)")

    log_path = _find_slurm_log(job_id, logs_dir)
    if log_path is not None:
        text = log_path.read_text(errors="replace")
        counts = _grep_counts(text, {
            "harmonizome_error": r"\[HARMONIZOME\].*context lookup failed",
            "harmonizome_no_context": r"\[HARMONIZOME\] no context for requirements triage",
            "llm_ctx_grown": r"\[LLM\] prompt .* exceeds num_ctx=.* raising to",
            "llm_ctx_still_truncated": r"\[LLM\] WARNING: prompt .* still exceeds num_ctx",
            "critic_rescaled": r"rescaled/clamped to \[0,1\]",
        })
        row["log_counts"] = counts
        if counts["llm_ctx_still_truncated"]:
            row["issues"].append(f"{counts['llm_ctx_still_truncated']} prompt(s) still "
                                 "exceeded max_num_ctx — raise ollama.max_num_ctx for this model")
        if counts["harmonizome_error"]:
            row["issues"].append(f"{counts['harmonizome_error']} Harmonizome lookup error(s) "
                                 "logged — check BIOEXEC_HARMONIZOME index health")
    else:
        row["issues"].append(f"no SLURM log found for job {job_id} in {logs_dir} "
                             "(skip log-based checks)")

    row["status"] = "OK" if not row["issues"] else "NEEDS_REVIEW"
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="glob or path to the corpus manifest tsv")
    parser.add_argument("--output-root", default=None,
                        help="defaults to $ONKOLOOP/outputs/runs")
    parser.add_argument("--logs-dir", default=None,
                        help="defaults to /scratch/suranap/logs")
    parser.add_argument("--out", default=None, help="write the JSON summary here too")
    args = parser.parse_args(argv)

    import os
    onkoloop = Path(os.environ.get("ONKOLOOP", Path(__file__).resolve().parents[2]))
    output_root = Path(args.output_root) if args.output_root else onkoloop / "outputs" / "runs"
    logs_dir = Path(args.logs_dir) if args.logs_dir else Path("/scratch/suranap/logs")

    manifest_paths = sorted(glob.glob(args.manifest))
    if not manifest_paths:
        print(f"No manifest matched: {args.manifest}", file=sys.stderr)
        return 2

    rows = []
    for manifest_path in manifest_paths:
        with open(manifest_path, newline="") as fh:
            for record in csv.DictReader(fh, delimiter="\t"):
                status = record.get("status", "")
                m = re.match(r"submitted_job_(\d+)", status)
                if not m:
                    continue
                rows.append(audit_one(record["run_tag"], record["paper"], record["supp"],
                                      m.group(1), output_root, logs_dir))

    if not rows:
        print("No submitted-job rows found in the manifest (was it a --dry-run?).",
              file=sys.stderr)
        return 2

    n_ok = sum(r["status"] == "OK" for r in rows)
    print(f"\n{'RUN':<28} {'STATUS':<18} ISSUES")
    print("-" * 100)
    for r in rows:
        print(f"{r['run_tag']:<28} {r['status']:<18} " +
              ("; ".join(r["issues"]) if r["issues"] else "-"))
    print("-" * 100)
    print(f"{n_ok}/{len(rows)} manuscripts OK with no issues; "
          f"{len(rows) - n_ok} need review.\n")

    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print(f"Full JSON summary: {args.out}")

    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
