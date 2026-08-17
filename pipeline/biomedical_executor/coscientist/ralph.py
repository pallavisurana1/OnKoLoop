"""Bounded, evidence-checked Ralph-style orchestration for generated analyses.

Ralph is a useful execution pattern: give an agent a small task, run its work, keep
the failure evidence, and start the next round with that evidence.  For a biomedical
pipeline, a model's completion phrase is never the stop condition.  A round completes
only when the generated program emits a parseable metrics object with a real ``n``.

This module intentionally does *not* depend on a particular coding-agent CLI.  It
keeps the loop sovereign and lets OnKoLoop use its configured Ollama model.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def journal_path_for_log(log_path: Path | None) -> Path:
    """Return the journal beside one run-local executor log; never a shared fallback."""
    if log_path is None:
        raise ValueError(
            "Ralph requires a run-local log_path; refusing a shared journal fallback"
        )
    return log_path.parent / (log_path.stem + ".ralph.json")


def rounds_from_environment(default: int = 2) -> int:
    """Return a small hard-capped number of fresh agent rounds.

    ``BIOEXEC_RALPH_ROUNDS=1`` disables the fresh-context recovery round while
    retaining the normal in-run coder retries.  The cap prevents an expensive model
    or a bad dataset from creating an unbounded background loop.
    """
    raw = os.environ.get("BIOEXEC_RALPH_ROUNDS", str(default)).strip()
    try:
        return max(1, min(int(raw), 4))
    except ValueError:
        return default


def validate_metrics(metrics: Any) -> str:
    """Return an empty string only for an evidence-ready output payload."""
    if not isinstance(metrics, dict) or not metrics:
        return "METRICS_JSON did not contain a non-empty JSON object"
    n = metrics.get("n")
    if isinstance(n, bool) or not isinstance(n, (int, float)):
        return "METRICS_JSON is missing numeric required field 'n'"
    if n < 0:
        return "METRICS_JSON field 'n' must be non-negative"
    return ""


class Journal:
    """Small restart-readable record of a bounded analysis-coding loop."""

    def __init__(self, path: Path, *, task: str, model: str | None, max_rounds: int):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.payload: dict[str, Any] = {
            "schema_version": 1,
            "kind": "onko_loop_ralph_execution",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "task_sha256": hashlib.sha256(task.encode("utf-8")).hexdigest(),
            "model": model or "default",
            "max_rounds": max_rounds,
            "complete": False,
            "stop_reason": None,
            "rounds": [],
        }
        self._write()

    def record(self, *, number: int, log_path: Path, error: str, metrics: dict[str, Any]) -> None:
        self.payload["rounds"].append({
            "number": number,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "log": str(log_path),
            "metrics_valid": not bool(error),
            "validation_error": error or None,
            "metric_keys": sorted(metrics) if isinstance(metrics, dict) else [],
        })
        self._write()

    def finish(self, *, complete: bool, reason: str) -> None:
        self.payload["complete"] = complete
        self.payload["stop_reason"] = reason
        self.payload["finished_at"] = datetime.now(timezone.utc).isoformat()
        self._write()

    def _write(self) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.payload, indent=2, sort_keys=True) + "\n")
        temporary.replace(self.path)
