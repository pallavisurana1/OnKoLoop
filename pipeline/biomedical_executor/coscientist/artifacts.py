"""Per-run artifact tree — one traceable file per hypothesis per agent.

The chain hands five objects between five agents. Previously they lived only in memory and
surfaced as interleaved lines in one master log, so "why did hypothesis 3 get that verdict?"
meant reading a thousand lines and hoping the interleaving was unambiguous. Now each agent
writes its own artifact per hypothesis, and `chain.json` indexes them:

    outputs/demo/run_260719_2102/
      summary.log            agent 5 — the deliverable
      hyp/  h1.log h1.json   agent 1 — statement, predictions, NEXT STEP, scores
      req/  h1.log h1.json   agent 2 — triage, resources, KB notes, guard report
      prov/ h1.log h1.json   agent 3 — staged files + digests, libs, sandbox wiring
      exec/ h1.log           agent 4 — the agentic loop log, written in place
      chain.json             hypothesis_id -> every artifact path

`hN` is rank by the generator's own `overall_score`, not the uuid — a reader wants "the
top-ranked one", and the uuid is in the file header when they need it.

Division of formats follows the house rule: `.log` is what a human reads, `.json` exists
only so the next agent can consume structure. Nothing human-facing is JSON.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

from .. import instrument

_RULE = "=" * 78
_SUB = "-" * 78

AGENTS = ("hyp", "req", "prov", "exec")


class Trace:
    """Plain-text trace. Written to disk and optionally echoed to stdout.

    Moved here from demo_pipeline so the per-agent artifacts and the master run log share ONE
    writer. Two writers drift, and a trace that disagrees with itself is worse than no trace.
    """

    def __init__(self, path: Optional[Path], echo: bool = True, prefix: str = ""):
        self.path = path
        self.echo = echo
        self.prefix = prefix
        self.lines: list[str] = []

    def __call__(self, msg: str = "") -> None:
        self.lines.append(msg)
        if self.echo:
            print(f"{self.prefix}{msg}", flush=True)

    def rule(self, title: str = "") -> None:
        self(_RULE)
        if title:
            self(title)
            self(_RULE)

    def sub(self, title: str = "") -> None:
        self(_SUB)
        if title:
            self(title)
            self(_SUB)

    def tee(self, other: "Trace") -> None:
        """Copy accumulated lines into another trace (per-agent → master run log)."""
        for line in self.lines:
            other.lines.append(line)

    def flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


@dataclass
class ChainEntry:
    """Where every artifact for one hypothesis lives."""
    rank: int
    hypothesis_id: str
    statement: str
    overall_score: Optional[float] = None
    paths: dict[str, str] = field(default_factory=dict)
    status: str = "pending"

    def to_dict(self) -> dict[str, Any]:
        return {"rank": self.rank, "hypothesis_id": self.hypothesis_id,
                "statement": self.statement, "overall_score": self.overall_score,
                "status": self.status, "paths": self.paths}


def fmt_duration(seconds: float) -> str:
    """`6m 31s` / `48s` / `0.4s` — the plan's timing.log format, not raw float seconds."""
    if seconds < 10:
        return f"{seconds:.1f}s"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    m, s = divmod(total, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


@dataclass
class Span:
    """One timed stage. `name` is dotted — `executor.coder` is a sub-agent of `executor`.

    Counters are incremented by the LLM client through `instrument`, not by the agent, so a
    stage cannot look free merely because someone forgot to report. `queue=True` marks time
    spent WAITING (a Galaxy job queue, a PBS allocation): real wall-clock the user feels, but
    not our latency, and conflating the two makes a fast pipeline look slow on a busy cluster.
    """
    name: str
    hyp: Optional[int] = None
    queue: bool = False
    started: float = field(default_factory=time.perf_counter)
    ended: Optional[float] = None
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempts: int = 0
    failures: int = 0
    notes: dict[str, Any] = field(default_factory=dict)

    # -- counter sinks (called by `instrument`) --------------------------------------
    def add_llm_call(self, *, model: str = "", prompt_tokens: int = 0,
                     completion_tokens: int = 0, attempts: int = 1,
                     failed: bool = False) -> None:
        self.llm_calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.attempts += attempts
        self.failures += bool(failed)
        if model:
            self.notes.setdefault("model", model)

    def add_note(self, key: str, value: Any) -> None:
        self.notes[key] = value

    # -- derived ---------------------------------------------------------------------
    @property
    def elapsed(self) -> float:
        return (self.ended if self.ended is not None else time.perf_counter()) - self.started

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def depth(self) -> int:
        return self.name.count(".")

    @property
    def parent(self) -> Optional[str]:
        return self.name.rsplit(".", 1)[0] if "." in self.name else None

    @property
    def leaf(self) -> str:
        return self.name.rsplit(".", 1)[-1]

    def note_text(self) -> str:
        """The free-text right-hand column: retries first, then whatever the stage attached."""
        bits = []
        if self.attempts > self.llm_calls and self.llm_calls:
            n = self.attempts - self.llm_calls
            bits.append(f"{n} retr{'y' if n == 1 else 'ies'}")
        if self.failures:
            bits.append(f"{self.failures} failed")
        if self.queue:
            bits.append("WAITING, not compute")
        for k, v in self.notes.items():
            if k == "model":
                continue
            bits.append(f"{k}={v}" if not isinstance(v, str) else v)
        return " · ".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "hyp": self.hyp, "queue": self.queue,
                "seconds": round(self.elapsed, 3), "llm_calls": self.llm_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "attempts": self.attempts, "failures": self.failures, "notes": self.notes}


class Timing:
    """The timing tree for one run: spans in start order, rendered as agent → sub-agent.

    Deliberately capped at two levels when rendering. Deeper nesting makes the log unreadable
    and the instrumentation a chore, and the diagnostic question it answers — was it the model,
    our retries, or the cluster? — is already answered at two.
    """

    #: Rendering stops here. Deeper spans still record; they just roll up to their parent.
    MAX_RENDER_DEPTH = 1

    def __init__(self):
        self.spans: list[Span] = []
        self._stack: list[Span] = []

    @contextmanager
    def timed(self, name: str, *, hyp: Optional[int] = None,
              queue: bool = False) -> Iterator[Span]:
        """Time a stage. Nest by passing a dotted name; counters land on the innermost span.

        The span becomes the active `instrument` target for its duration, which is how LLM
        calls attribute themselves without any agent's cooperation. On exception the span is
        still closed and recorded — a stage that blew up after four minutes is exactly the
        row you want in the log.

        An unspecified `hyp` is INHERITED from the enclosing span. Inner components (the
        coder, the sandbox) have no idea which hypothesis is being processed — that is the
        orchestrator's concern — and without inheritance their spans would carry `hyp=None`,
        fail to match their parent, and vanish from the rendered tree while still counting
        toward totals. Inheriting is also the only reading that can be right: a span opened
        inside hypothesis 1's executor belongs to hypothesis 1.
        """
        if hyp is None and self._stack:
            hyp = self._stack[-1].hyp
        span = Span(name=name, hyp=hyp, queue=queue)
        self.spans.append(span)
        self._stack.append(span)
        token = instrument.set_active(span)
        try:
            yield span
        finally:
            span.ended = time.perf_counter()
            instrument.reset_active(token)
            self._stack.pop()

    @property
    def active(self) -> Optional[Span]:
        return self._stack[-1] if self._stack else None

    # -- aggregation -----------------------------------------------------------------
    def roots(self) -> list[Span]:
        """Top-level spans — the ones whose time is summed into the total.

        A span is a root when no OTHER recorded span is its dotted prefix. Summing every span
        would double-count: `executor.coder`'s seconds are already inside `executor`'s.
        """
        names = {s.name for s in self.spans}
        return [s for s in self.spans if not (s.parent and s.parent in names)]

    def children_of(self, span: Span) -> list[Span]:
        return [s for s in self.spans
                if s.parent == span.name and s.hyp == span.hyp]

    def total_seconds(self) -> float:
        return sum(s.elapsed for s in self.roots())

    def queue_seconds(self) -> float:
        """Wall-clock spent waiting. Counted in the total, reported separately, not compute."""
        return sum(s.elapsed for s in self.spans if s.queue)

    def compute_seconds(self) -> float:
        return self.total_seconds() - self.queue_seconds()

    def totals(self) -> dict[str, int]:
        return {"llm_calls": sum(s.llm_calls for s in self.spans),
                "llm_tokens": sum(s.tokens for s in self.spans),
                "attempts": sum(s.attempts for s in self.spans)}

    # -- rendering -------------------------------------------------------------------
    def render(self, header: Optional[dict[str, Any]] = None) -> str:
        """`timing.log` — plain text, per the house rule that humans never read JSON."""
        lines: list[str] = []
        if header:
            lines.append("  ·  ".join(f"{k}={v}" for k, v in header.items()))
            lines.append("")
        lines.append(f"{'stage / sub-agent':<28}{'wall':>10}{'llm_calls':>12}"
                     f"{'llm_tokens':>13}   notes")

        def row(label: str, span: Span) -> str:
            calls = str(span.llm_calls) if span.llm_calls else "—"
            toks = f"{span.tokens:,}" if span.tokens else "—"
            return (f"{label:<28}{fmt_duration(span.elapsed):>10}{calls:>12}"
                    f"{toks:>13}   {span.note_text()}").rstrip()

        for root in self.roots():
            tag = f"{root.name}" + (f"  h{root.hyp}" if root.hyp is not None else "")
            lines.append(row(tag[:28], root))
            kids = [k for k in self.children_of(root) if k.depth <= self.MAX_RENDER_DEPTH]
            for i, kid in enumerate(kids):
                branch = "└─" if i == len(kids) - 1 else "├─"
                lines.append(row(f"  {branch} {kid.leaf}"[:28], kid))

        t = self.totals()
        lines.append("─" * 78)
        lines.append(f"{'TOTAL':<28}{fmt_duration(self.total_seconds()):>10}"
                     f"{t['llm_calls']:>12}{t['llm_tokens']:>13,}")
        if self.queue_seconds():
            lines.append(f"{'  of which queue/wait':<28}"
                         f"{fmt_duration(self.queue_seconds()):>10}"
                         f"{'':>12}{'':>13}   excluded from compute time")
            lines.append(f"{'  compute':<28}{fmt_duration(self.compute_seconds()):>10}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        """The machine copy that rides in `chain.json` so the sweep never parses text."""
        return {"total_seconds": round(self.total_seconds(), 3),
                "queue_seconds": round(self.queue_seconds(), 3),
                "compute_seconds": round(self.compute_seconds(), 3),
                **self.totals(),
                "spans": [s.to_dict() for s in self.spans]}


def git_sha(cwd: Optional[Path] = None) -> str:
    """The commit a run was produced at. `unknown` when git is unavailable — never fatal."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=str(cwd or Path(__file__).resolve().parent),
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class RunDir:
    """The artifact tree for one run. Creates directories lazily on first write."""

    def __init__(self, base: str | Path, stamp: Optional[str] = None):
        self.stamp = stamp or datetime.now().strftime("%y%m%d_%H%M")
        self.base = Path(base)
        self.root = self.base / f"run_{self.stamp}"
        self.entries: dict[int, ChainEntry] = {}
        self.timing = Timing()

    # ── paths ──────────────────────────────────────────────────────────────────
    @property
    def master_log(self) -> Path:
        return self.base / f"run_{self.stamp}.log"

    @property
    def summary_log(self) -> Path:
        return self.root / "summary.log"

    @property
    def chain_json(self) -> Path:
        return self.root / "chain.json"

    @property
    def input_dir(self) -> Path:
        """EXACTLY what the user supplied, so a run is reproducible from its own folder."""
        return self.root / "input"

    @property
    def config_log(self) -> Path:
        return self.input_dir / "config.log"

    @property
    def run_log(self) -> Path:
        """The master human-readable trace — every agent, in order."""
        return self.root / "run.log"

    @property
    def timing_log(self) -> Path:
        return self.root / "timing.log"

    @property
    def report_md(self) -> Path:
        return self.root / "report.md"

    @property
    def figures_dir(self) -> Path:
        return self.root / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.root / "tables"

    def analysis_dir(self, rank: int) -> Path:
        """Where the Executor writes the analysis a scientist reads — tables, figures, stats.

        Produced where the data lives and never sent to a model; the Summarizer only embeds
        what lands here.
        """
        return self.root / "analysis" / f"h{rank}"

    def path(self, agent: str, rank: int, ext: str = "log") -> Path:
        if agent not in AGENTS:
            raise ValueError(f"unknown agent {agent!r}; expected one of {AGENTS}")
        return self.root / agent / f"h{rank}.{ext}"

    # ── timing ─────────────────────────────────────────────────────────────────
    def timed(self, name: str, *, hyp: Optional[int] = None, queue: bool = False):
        """`with run.timed('executor', hyp=1):` — see `Timing.timed`."""
        return self.timing.timed(name, hyp=hyp, queue=queue)

    def write_timing(self, header: Optional[dict[str, Any]] = None) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        self.timing_log.write_text(self.timing.render(header), encoding="utf-8")
        return self.timing_log

    # ── inputs & provenance ────────────────────────────────────────────────────
    def save_input(self, src: str | Path, name: Optional[str] = None) -> Path:
        """Copy a user input into `input/`. The run folder must not depend on outside paths."""
        src = Path(src)
        self.input_dir.mkdir(parents=True, exist_ok=True)
        dest = self.input_dir / (name or src.name)
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dest)
        return dest

    def save_input_text(self, name: str, text: str) -> Path:
        """Persist a non-file input (the prompt) verbatim."""
        self.input_dir.mkdir(parents=True, exist_ok=True)
        dest = self.input_dir / name
        dest.write_text(text, encoding="utf-8")
        return dest

    def write_config(self, *, mode: str = "", models: Optional[dict[str, str]] = None,
                     flags: Optional[dict[str, Any]] = None,
                     seeds: Optional[dict[str, Any]] = None,
                     command: str = "", extra: Optional[dict[str, Any]] = None) -> Path:
        """`input/config.log` — what was asked, what served it, and how to re-run it.

        Written BEFORE the pipeline starts, so a run that dies halfway still says what it was.
        The resolved model tag matters more than the role name: 'executor: qwen2.5-32b-vllm
        (vllm/Qwen2.5-32B-Instruct)' is checkable months later; 'the local model' is not.
        """
        self.input_dir.mkdir(parents=True, exist_ok=True)
        t = Trace(self.config_log, echo=False)
        header(t, f"RUN {self.stamp}  ·  configuration", {
            "mode": mode or "—",
            "started": datetime.now().isoformat(timespec="seconds"),
            "git sha": git_sha(),
            "python": sys.version.split()[0],
        })
        if models:
            t("MODELS (resolved per role)")
            width = max(len(k) for k in models)
            for role, tag in models.items():
                t(f"  {role:<{width}} : {tag}")
            t("")
        for title, block in (("FLAGS", flags), ("SEEDS", seeds), ("", extra)):
            if not block:
                continue
            if title:
                t(title)
            width = max(len(str(k)) for k in block)
            for k, v in block.items():
                t(f"  {k:<{width}} : {v}")
            t("")
        if command:
            t("RE-RUN")
            t(f"  {command}")
        t.flush()
        return self.config_log

    # ── writers ────────────────────────────────────────────────────────────────
    def trace(self, agent: str, rank: int, echo: bool = False) -> Trace:
        """A Trace bound to this agent's artifact for this hypothesis."""
        p = self.path(agent, rank, "log")
        p.parent.mkdir(parents=True, exist_ok=True)
        return Trace(p, echo=echo)

    def write_json(self, agent: str, rank: int, obj: Any) -> Path:
        p = self.path(agent, rank, "json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
        return p

    def register(self, rank: int, hypothesis_id: str, statement: str,
                 overall_score: Optional[float] = None) -> ChainEntry:
        entry = ChainEntry(rank=rank, hypothesis_id=hypothesis_id,
                           statement=statement[:400], overall_score=overall_score)
        self.entries[rank] = entry
        return entry

    def record(self, rank: int, agent: str, path: Path | str) -> None:
        """Note that `agent` produced `path` for this hypothesis. Paths stay run-relative."""
        entry = self.entries.get(rank)
        if entry is None:
            return
        try:
            rel = str(Path(path).relative_to(self.root))
        except ValueError:
            rel = str(path)
        entry.paths[agent] = rel

    def set_status(self, rank: int, status: str) -> None:
        if rank in self.entries:
            self.entries[rank].status = status

    def write_chain(self, meta: Optional[dict] = None) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        # The timing tree rides along machine-readably so the model sweep can aggregate
        # across runs without parsing `timing.log`'s human formatting.
        payload = {"run": self.stamp, "root": str(self.root),
                   "meta": meta or {},
                   "timing": self.timing.to_dict(),
                   "hypotheses": [self.entries[r].to_dict() for r in sorted(self.entries)]}
        self.chain_json.write_text(json.dumps(payload, indent=2, default=str),
                                   encoding="utf-8")
        return self.chain_json

    def merge_chain(self, meta: Optional[dict] = None) -> Path:
        """Fold this run's timing + meta into an EXISTING chain.json without clobbering it.

        The entrypoint (`run.py`) and the orchestrator (`demo_pipeline`) both hold a `RunDir`
        for the same folder: the orchestrator owns the hypothesis index and the central claim;
        the entrypoint owns the timing tree and the invocation provenance. A plain `write_chain`
        from the entrypoint would overwrite the orchestrator's rich index with an empty one.
        This preserves the on-disk `hypotheses` and overlays new keys instead.
        """
        existing: dict[str, Any] = {}
        if self.chain_json.exists():
            try:
                existing = json.loads(self.chain_json.read_text())
            except (OSError, json.JSONDecodeError):
                existing = {}
        # Keep the orchestrator's hypotheses unless this RunDir has its own registered.
        if self.entries:
            existing["hypotheses"] = [self.entries[r].to_dict() for r in sorted(self.entries)]
        existing.setdefault("hypotheses", [])
        existing["run"] = self.stamp
        existing["root"] = str(self.root)
        existing["timing"] = self.timing.to_dict()
        merged_meta = dict(existing.get("meta") or {})
        merged_meta.update(meta or {})
        existing["meta"] = merged_meta
        self.root.mkdir(parents=True, exist_ok=True)
        self.chain_json.write_text(json.dumps(existing, indent=2, default=str), encoding="utf-8")
        return self.chain_json

    def relpaths(self) -> dict[int, dict[str, str]]:
        return {r: dict(e.paths) for r, e in sorted(self.entries.items())}


def header(trace: Trace, title: str, fields: dict[str, Any]) -> None:
    """Standard artifact header: what this is, and the provenance to check it against."""
    trace(_RULE)
    trace(title)
    trace(_RULE)
    width = max((len(k) for k in fields), default=0)
    for k, v in fields.items():
        trace(f"  {k:<{width}} : {v}")
    trace(_SUB)
