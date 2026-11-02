#!/usr/bin/env python3
"""Score blinded paper pairs against independent evidence.

This is deliberately separate from hypothesis generation and data provisioning. A paper pair
benchmark asks whether the system separates a flawed paper from a sound comparator; missing
datasets are therefore inconclusive, not scientific refutations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


EVIDENCE_STATUSES = {"supported", "refuted"}
NON_EVIDENCE_STATUSES = {
    "not_testable",
    "not_assessable",
    "provision_failed",
    "requirements_failed",
    "analysis_failed",
    "execution_failed",
    "not_tested",
    "uncertain",
}


def _positive_sample_count(result: dict[str, Any]) -> int:
    """Return the number of real observations behind a result, never a claimed statistic."""
    metrics = result.get("metrics") or {}
    candidates = (
        metrics.get("n"),
        metrics.get("n_analyzed"),
        metrics.get("n_samples"),
        metrics.get("n_subjects"),
    )
    for value in candidates:
        if isinstance(value, bool):
            continue
        try:
            if int(value) > 0:
                return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def usable_result(result: dict[str, Any]) -> bool:
    """Whether a result contains evidence rather than only planning/provisioning metadata."""
    status = str(result.get("status", "")).lower()
    trace = result.get("execution_trace") or {}
    if status not in EVIDENCE_STATUSES:
        return False
    if trace.get("verdict_completed") is not True:
        return False
    if trace.get("metrics_emitted") is not True:
        return False
    if _positive_sample_count(result) <= 0:
        return False
    return True


def _independent_evidence(packet: dict[str, Any]) -> list[dict[str, Any]]:
    rows = packet.get("independent_evidence") or []
    return [row for row in rows if isinstance(row, dict)
            and row.get("independent") is True
            and str(row.get("status", "")).lower() in EVIDENCE_STATUSES]


def score_side(side: dict[str, Any]) -> dict[str, Any]:
    """Score one side of a pair using results plus independent evidence."""
    results = side.get("results") or []
    usable = [r for r in results if isinstance(r, dict) and usable_result(r)]
    independent = _independent_evidence(side)
    observed = {
        "supported": sum(str(r.get("status", "")).lower() == "supported" for r in usable),
        "refuted": sum(str(r.get("status", "")).lower() == "refuted" for r in usable),
    }
    evidence = {
        "supported": sum(str(r.get("status", "")).lower() == "supported" for r in independent),
        "refuted": sum(str(r.get("status", "")).lower() == "refuted" for r in independent),
    }
    expected = str(side.get("expected", "")).lower()
    if expected == "reject":
        passed = evidence["refuted"] > 0 and evidence["supported"] == 0
    elif expected == "support":
        passed = evidence["supported"] > 0 and evidence["refuted"] == 0
    else:
        passed = False
    if not independent:
        state = "inconclusive"
    elif passed:
        state = "passed"
    else:
        state = "failed"
    return {
        "label": side.get("label", ""),
        "expected": expected or "unspecified",
        "state": state,
        "passed": passed,
        "usable_result_count": len(usable),
        "usable_result_statuses": observed,
        "independent_evidence_count": len(independent),
        "independent_evidence_statuses": evidence,
        "excluded_result_count": len(results) - len(usable),
        "excluded_results": [
            {
                "id": r.get("id"),
                "status": r.get("status"),
                "n": _positive_sample_count(r),
                "reason": "not an evidence verdict or no positive sample count",
            }
            for r in results if isinstance(r, dict) and not usable_result(r)
        ],
    }


def score_pair(pair: dict[str, Any]) -> dict[str, Any]:
    """Return an auditable separation result for a pair manifest."""
    flawed = score_side(pair.get("flawed") or {})
    comparator = score_side(pair.get("comparator") or {})
    separation = flawed["state"] == "passed" and comparator["state"] == "passed"
    if flawed["state"] == "inconclusive" or comparator["state"] == "inconclusive":
        state = "inconclusive"
    elif separation:
        state = "separated"
    else:
        state = "not_separated"
    return {
        "pair_id": pair.get("id", ""),
        "state": state,
        "separated": separation,
        "criterion": {
            "flawed": "independent evidence must refute the paper-derived claim",
            "comparator": "independent evidence must support the paper-derived claim",
            "missing_data": "inconclusive; never counted as support or refutation",
        },
        "flawed": flawed,
        "comparator": comparator,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON pair packet with results and evidence")
    parser.add_argument("-o", "--output", type=Path, help="write the scored JSON report")
    args = parser.parse_args()
    report = score_pair(json.loads(args.input.read_text()))
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
