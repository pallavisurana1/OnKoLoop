"""Voyager graduation gate (Phase 2.2) — the tier-2 -> tier-1 conveyor of P3.

Turns "the agent invents tools on the fly" into safe tool growth: a candidate skill
(generated glue that proved useful) may enter the trusted registry ONLY after it passes
its validation contract on HELD-OUT cases — never the cases it was written on. Every
graduated skill carries provenance and is demotable; demotion is meant to re-open the
verdicts that leaned on it (Validation_Protocol §7.4 trust chain).

The single discipline that keeps learning honest: a testing skill without a verification
signal cannot graduate. So graduation REQUIRES gold cases — no gold, no promotion.

The human gate (D3 / Voyager §3b, §7): passing the gate lands a skill **staged**, never
trusted. A human `promote()`s staged -> active; only active skills are register_into the
live ToolRegistry so retrieval offers them. We do NOT auto-commit — that is exactly the
part of Voyager we decline, because an unreviewed script must never become a "trusted tool."

stdlib-only at the core (sqlite3). The default make_tool adapter imports the (also
stdlib-only) Tool contract so graduated skills become well-formed, retrievable Tools.
"""
from __future__ import annotations

import json
import sqlite3
import random
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .contract import Tool, IOField, ToolMetadata, ExecMode

# A gold case is (kwargs, expected_output). The candidate is fn(**kwargs) -> output.
GoldCase = tuple[dict, Any]


@dataclass
class GraduationResult:
    promoted: bool                # passed the gate (i.e. eligible to be STAGED) — not yet trusted
    fit_pass_rate: float          # on the visible (fit) split — sanity only
    held_out_pass_rate: float     # on the hidden split — the decision
    n_fit: int
    n_held_out: int
    threshold: float
    reason: str
    failures: list[str] = field(default_factory=list)


@dataclass
class SkillProvenance:
    name: str
    origin: str                   # "graduated" (vs the registry's "frozen")
    source: str                   # where the candidate came from (run id, agent, description)
    validated_on: int             # n held-out cases it passed against
    held_out_pass_rate: float
    validated_at: str
    status: str = "staged"        # staged | active | demoted
    demoted_reason: str = ""
    demoted_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class GraduationGate:
    """Decides whether a candidate skill is trustworthy enough to promote.

    Splits gold cases into a fit split (visible) and a HELD-OUT split (hidden), runs the
    candidate on the held-out split, and passes only if held-out pass rate >= threshold.
    Held-out evaluation is the whole point: passing the cases you were written on proves
    nothing (Voyager / Validation_Protocol §7.2).

    LIMITATION (real, not a bug): a NARROW error (wrong on one rare input class) can slip
    through if that discriminating case doesn't land in the held-out split. The defense is a
    larger, more diverse gold set — the "skill and gold-standard libraries grow together" law.
    So the gate's discrimination is only as strong as the gold cases behind it."""

    def __init__(self, held_out_frac: float = 0.5, threshold: float = 1.0, seed: int = 0):
        if not 0.0 < held_out_frac < 1.0:
            raise ValueError("held_out_frac must be in (0,1)")
        self.held_out_frac = held_out_frac
        self.threshold = threshold
        self.seed = seed

    def evaluate(self, candidate: Callable[..., Any], gold_cases: list[GoldCase]) -> GraduationResult:
        if not gold_cases:
            return GraduationResult(False, 0.0, 0.0, 0, 0, self.threshold,
                                    "no gold cases — a skill without a verification signal cannot graduate")
        cases = list(gold_cases)
        random.Random(self.seed).shuffle(cases)
        n_held = max(1, int(round(len(cases) * self.held_out_frac)))
        held_out, fit = cases[:n_held], cases[n_held:]

        def _score(split):
            passed, fails = 0, []
            for kwargs, expected in split:
                try:
                    got = candidate(**kwargs)
                    ok = got == expected
                except Exception as e:
                    ok, got = False, f"{type(e).__name__}: {e}"
                passed += ok
                if not ok:
                    fails.append(f"{kwargs} -> {got!r} (expected {expected!r})")
            return (passed / len(split) if split else 1.0), fails

        fit_rate, _ = _score(fit)
        held_rate, held_fails = _score(held_out)
        promoted = held_rate >= self.threshold
        reason = (f"held-out pass rate {held_rate:.2f} "
                  f"{'>=' if promoted else '<'} threshold {self.threshold:.2f}")
        return GraduationResult(promoted, round(fit_rate, 3), round(held_rate, 3),
                                len(fit), len(held_out), self.threshold, reason, held_fails)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS skills (
    name TEXT PRIMARY KEY, origin TEXT, source TEXT, validated_on INTEGER,
    held_out_pass_rate REAL, validated_at TEXT, status TEXT,
    demoted_reason TEXT, demoted_at TEXT, code TEXT,
    description TEXT, schema_json TEXT
);
"""


class SkillLibrary:
    """Registry of graduated skills + their provenance, persisted to SQLite.

    Promotion is two-step (the human gate): the gate STAGES a passing candidate; a human
    `promote()`s staged -> active. Only active skills are register_into a ToolRegistry so
    retrieval offers them. Demotion flips a skill to demoted so the registry/retriever stop
    offering it (and, by convention, verdicts that used it are re-opened — the trust chain)."""

    def __init__(self, db_path: str, gate: Optional[GraduationGate] = None):
        self.db_path = str(db_path)
        self.gate = gate or GraduationGate()
        self._fns: dict[str, Callable] = {}
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def graduate(self, name: str, fn: Callable, gold_cases: list[GoldCase], *,
                 source: str = "", code: str = "", description: str = "",
                 inputs: Optional[list[dict]] = None, outputs: Optional[list[dict]] = None,
                 tags: Optional[list[str]] = None) -> GraduationResult:
        """Run the gate; on pass, STAGE the skill with provenance (awaiting a human promote).

        `inputs`/`outputs` are serialized IOField dicts (see contract.IOField.to_dict) so the
        skill can be reconstituted as a well-formed, callable Tool. Returns the gate result."""
        result = self.gate.evaluate(fn, gold_cases)
        if result.promoted:
            schema_json = json.dumps({"inputs": inputs or [], "outputs": outputs or [],
                                      "tags": tags or []})
            with self._conn() as c:
                c.execute("INSERT OR REPLACE INTO skills(name, origin, source, validated_on, "
                          "held_out_pass_rate, validated_at, status, demoted_reason, demoted_at, "
                          "code, description, schema_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                          (name, "graduated", source, result.n_held_out,
                           result.held_out_pass_rate, datetime.now(timezone.utc).isoformat(), "staged",
                           "", "", code, description, schema_json))
            self._fns[name] = fn
        return result

    def promote(self, name: str) -> bool:
        """The HUMAN GATE: move a staged skill to active so retrieval starts offering it."""
        with self._conn() as c:
            cur = c.execute("UPDATE skills SET status='active' WHERE name=? AND status='staged'",
                            (name,))
            return cur.rowcount > 0

    def demote(self, name: str, reason: str) -> bool:
        """Flip a staged/active skill to demoted (re-open any verdict that used it — trust chain)."""
        with self._conn() as c:
            cur = c.execute("UPDATE skills SET status='demoted', demoted_reason=?, demoted_at=? "
                            "WHERE name=? AND status IN ('staged','active')",
                            (reason, datetime.now(timezone.utc).isoformat(), name))
            changed = cur.rowcount > 0
        self._fns.pop(name, None)
        return changed

    def provenance(self, name: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM skills WHERE name=?", (name,)).fetchone()
        return dict(r) if r else None

    def _by_status(self, status: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM skills WHERE status=? ORDER BY validated_at",
                             (status,)).fetchall()
        return [dict(r) for r in rows]

    def active(self) -> list[dict]:
        return self._by_status("active")

    def staged(self) -> list[dict]:
        return self._by_status("staged")

    def all_skills(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM skills ORDER BY validated_at").fetchall()
        return [dict(r) for r in rows]

    def _default_make_tool(self, name: str, fn: Callable, prov: dict) -> Tool:
        """Turn a graduated skill (fn + persisted schema) into a well-formed, callable Tool."""
        schema = json.loads(prov.get("schema_json") or "{}")
        inputs = [IOField(**f) for f in schema.get("inputs", [])]
        outputs = [IOField(**f) for f in schema.get("outputs", [])]
        tags = list(schema.get("tags", [])) + ["graduated"]
        desc = (prov.get("description") or f"Graduated skill '{name}'.") + (
            f" [graduated: validated on {prov.get('validated_on')} held-out cases, "
            f"pass rate {prov.get('held_out_pass_rate')}]")
        return Tool(name=name, description=desc, fn=fn, inputs=inputs, outputs=outputs,
                    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                                          requires_network=False, cost_hint="seconds"),
                    tags=tags)

    def register_into(self, registry, make_tool: Optional[Callable[[str, Callable, dict], Any]] = None) -> int:
        """Add every active graduated skill (with a live fn) to a ToolRegistry so retrieval sees it."""
        make_tool = make_tool or self._default_make_tool
        n = 0
        for prov in self.active():
            fn = self._fns.get(prov["name"])
            if fn is None:
                continue
            try:
                registry.register(make_tool(prov["name"], fn, prov))
                n += 1
            except Exception:
                pass
        return n
