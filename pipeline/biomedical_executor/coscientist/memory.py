"""Episodic trajectory store (Phase 2.1) — persist hypotheses + their evidence across runs.

CoALA's episodic memory made queryable: every bridge verdict is a durable episode, keyed by
hypothesis, so we can ask "what evidence do we have for hypothesis X?" and follow a hypothesis
across refinement iterations. This is the load-bearing prerequisite for the Phase-3 feedback
loop (a refined hypothesis links to its parent via `parent_hypothesis_id`).

One of the four stores in the storage model (Development_Path.md): SQLite here indexes the
episodes; FAISS retrieval over them is a later add. stdlib-only (sqlite3), so it runs anywhere.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    episode_id            TEXT PRIMARY KEY,
    hypothesis_id         TEXT,
    parent_hypothesis_id  TEXT,
    iteration             INTEGER,
    agent                 TEXT,
    domain                TEXT,
    statement             TEXT,
    testable              INTEGER,
    overall_score         REAL,
    status                TEXT,
    metrics_json          TEXT,
    executor_task         TEXT,
    run_log_ref           TEXT,
    summary               TEXT,
    hypotheses_source     TEXT,
    created_at            TEXT
);
CREATE INDEX IF NOT EXISTS idx_episodes_hyp ON episodes(hypothesis_id);
"""


class EpisodicStore:
    """SQLite-backed store of hypothesis→evidence episodes."""

    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def record(self, evidence: Any, *, hypotheses_source: str = "", iteration: int = 0,
               parent_hypothesis_id: str = "") -> str:
        """Persist one Evidence object as an episode. Returns the episode_id."""
        e = evidence.to_dict() if hasattr(evidence, "to_dict") else dict(evidence)
        episode_id = str(uuid.uuid4())
        with self._conn() as c:
            c.execute(
                "INSERT INTO episodes(episode_id, hypothesis_id, parent_hypothesis_id, iteration, "
                "agent, domain, statement, testable, overall_score, status, metrics_json, "
                "executor_task, run_log_ref, summary, hypotheses_source, created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (episode_id, e.get("hypothesis_id", ""), parent_hypothesis_id, iteration,
                 e.get("agent", ""), e.get("domain", ""), e.get("statement", ""),
                 int(bool(e.get("testable"))), float(e.get("overall_score", 0.0) or 0.0),
                 e.get("status", ""), json.dumps(e.get("metrics", {})),
                 e.get("executor_task", ""), e.get("run_log_ref", ""), e.get("summary", ""),
                 hypotheses_source, datetime.now(timezone.utc).isoformat()),
            )
        return episode_id

    def record_all(self, evidence_list: list, **kw) -> list[str]:
        return [self.record(e, **kw) for e in evidence_list]

    def episodes_for(self, hypothesis_id: str) -> list[dict]:
        """All episodes for a hypothesis, oldest first (its evidence history)."""
        with self._conn() as c:
            rows = c.execute("SELECT * FROM episodes WHERE hypothesis_id=? ORDER BY created_at",
                             (hypothesis_id,)).fetchall()
        return [self._row(r) for r in rows]

    def latest_status(self, hypothesis_id: str) -> Optional[str]:
        eps = self.episodes_for(hypothesis_id)
        return eps[-1]["status"] if eps else None

    def all_episodes(self, limit: int = 100) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?",
                             (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def counts_by_status(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT status, COUNT(*) n FROM episodes GROUP BY status").fetchall()
        return {r["status"]: r["n"] for r in rows}

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        try:
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
        except Exception:
            d["metrics"] = {}
        d["testable"] = bool(d.get("testable"))
        return d
