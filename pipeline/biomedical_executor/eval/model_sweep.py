"""The 10-model sweep (HYP-37) — vary ONE role's model, hold everything else fixed.

The headline question of the whole project: does a **local open-weight model + the target's
tools** match a frontier cloud model alone? That quantifies the sovereignty tax, and if it is
~zero, that is the paper. This harness is what measures it.

**One knob at a time.** It holds the hypotheses, the Galaxy instance, the KG and the lake
fixed and sweeps `roles.<role>` across a list of registry keys, so a difference in the
scoreboard is a difference in that ONE model, not a confound. This is the same discipline that
produced the 2/2-vs-0/3 number: change one thing, measure, attribute.

**It reads `chain.json`, never parses `timing.log`.** Every run already writes a machine copy
of its timing tree and hypothesis index; the sweep aggregates those. So the numbers the sweep
reports are the same numbers a single run recorded — there is no second measurement path to
drift.

**Decision-useful, not just accuracy.** A model that is 3% more accurate but 5× slower or 10×
more expensive is usually the wrong default, so the scoreboard reports **accuracy-per-minute**
and **accuracy-per-1k-tokens** beside raw coverage/correctness, with queue time excluded from
compute (a busy cluster is not the model's fault). Reproducibility across ≥2 seeds is a column,
because a model that answers differently on a rerun cannot be trusted with a verdict.

Offline by default: `--backend stub` sweeps the *plumbing* over the registry with no network,
which is what `test_model_sweep.py` exercises. A real sweep points `--backend` at OpenRouter or
a local vLLM/Ollama and lists actual model keys. Plain-text scoreboard per
`[[feedback-output-format]]`; never JSON for run output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from ..loop import registry as REG


@dataclass
class RunRecord:
    """What one (model, seed) run produced, read back from its chain.json."""
    model: str
    seed: int
    run_dir: str
    n_hypotheses: int = 0
    n_verdicts: int = 0                 # reached a validated/not-validated/uncertain verdict
    n_correct: int = 0                  # matched textbook gold (when a gold map is supplied)
    n_gold: int = 0                     # how many had a gold label to compare against
    wall_s: float = 0.0
    compute_s: float = 0.0
    queue_s: float = 0.0
    llm_calls: int = 0
    llm_tokens: int = 0
    verdicts: list[str] = field(default_factory=list)   # per-hypothesis status, order-stable
    error: str = ""

    @property
    def coverage(self) -> float:
        return self.n_verdicts / self.n_hypotheses if self.n_hypotheses else 0.0

    @property
    def accuracy(self) -> Optional[float]:
        return self.n_correct / self.n_gold if self.n_gold else None


def read_chain(run_dir: Path) -> dict:
    """Load a run's chain.json — the single source the sweep aggregates from."""
    p = run_dir / "chain.json"
    if not p.exists():
        raise FileNotFoundError(f"no chain.json in {run_dir}")
    return json.loads(p.read_text())


_VERDICT_STATES = {"validated", "not_validated", "uncertain", "supported", "refuted",
                   "contradicted"}


def score_run(model: str, seed: int, run_dir: Path,
              gold: Optional[dict[str, str]] = None) -> RunRecord:
    """Turn one run's chain.json into a RunRecord. `gold` maps hypothesis_id -> expected status."""
    rec = RunRecord(model=model, seed=seed, run_dir=str(run_dir))
    try:
        chain = read_chain(run_dir)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        rec.error = str(e)
        return rec
    hyps = chain.get("hypotheses") or []
    rec.n_hypotheses = len(hyps)
    for h in hyps:
        status = str(h.get("status", "")).lower()
        rec.verdicts.append(status)
        if status in _VERDICT_STATES:
            rec.n_verdicts += 1
        if gold:
            want = gold.get(str(h.get("hypothesis_id", "")))
            if want:
                rec.n_gold += 1
                if status == want.lower():
                    rec.n_correct += 1
    timing = chain.get("timing") or {}
    rec.wall_s = float(timing.get("total_seconds", 0.0))
    rec.compute_s = float(timing.get("compute_seconds", rec.wall_s))
    rec.queue_s = float(timing.get("queue_seconds", 0.0))
    rec.llm_calls = int(timing.get("llm_calls", 0))
    rec.llm_tokens = int(timing.get("llm_tokens", 0))
    return rec


def reproducibility(records: list[RunRecord]) -> Optional[float]:
    """Fraction of hypotheses that got the SAME verdict across every seed of one model.

    A model that answers differently on a rerun cannot be trusted with a verdict, so this is a
    first-class column, not a footnote. `None` when there is only one seed to compare.
    """
    seeds = [r for r in records if not r.error and r.verdicts]
    if len(seeds) < 2:
        return None
    n = min(len(r.verdicts) for r in seeds)
    if n == 0:
        return None
    stable = sum(1 for i in range(n) if len({r.verdicts[i] for r in seeds}) == 1)
    return stable / n


# ── the sweep driver ─────────────────────────────────────────────────────────────────
def run_sweep(models: list[str], *, role: str = "executor", seeds: int = 1,
              runner: Callable[..., Path], gold: Optional[dict[str, str]] = None,
              **run_kwargs) -> dict[str, list[RunRecord]]:
    """Run `runner` once per (model, seed), overriding only `role`'s model. Returns records.

    `runner(models={role: key}, stamp=..., **run_kwargs) -> run_dir`. Injected so the sweep is
    testable with a fake runner and, in production, is exactly `coscientist.run.run`.
    """
    out: dict[str, list[RunRecord]] = {}
    for key in models:
        recs: list[RunRecord] = []
        for seed in range(seeds):
            stamp = datetime.now().strftime("%y%m%d_%H%M%S") + f"_{_slug(key)}_s{seed}"
            try:
                run_dir = runner(models={role: key}, stamp=stamp, seed=seed, **run_kwargs)
            except Exception as e:
                rec = RunRecord(model=key, seed=seed, run_dir="",
                                error=f"{type(e).__name__}: {e}")
                recs.append(rec)
                continue
            recs.append(score_run(key, seed, Path(run_dir), gold=gold))
        out[key] = recs
    return out


def _slug(key: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in key)[:24]


# ── scoreboard ───────────────────────────────────────────────────────────────────────
def _agg(recs: list[RunRecord]) -> dict[str, Any]:
    """Aggregate a model's seeds: means for rates, the row's headline numbers."""
    ok = [r for r in recs if not r.error]
    if not ok:
        return {"error": recs[0].error if recs else "no runs"}
    n = len(ok)
    acc = [r.accuracy for r in ok if r.accuracy is not None]
    mean_acc = sum(acc) / len(acc) if acc else None
    mean_compute = sum(r.compute_s for r in ok) / n
    mean_tokens = sum(r.llm_tokens for r in ok) / n
    return {
        "coverage": sum(r.coverage for r in ok) / n,
        "accuracy": mean_acc,
        "compute_s": mean_compute,
        "queue_s": sum(r.queue_s for r in ok) / n,
        "llm_calls": sum(r.llm_calls for r in ok) / n,
        "llm_tokens": mean_tokens,
        # Decision-useful ratios: accuracy is worth little if it costs 5x the time or tokens.
        "acc_per_min": (mean_acc / (mean_compute / 60)) if (mean_acc and mean_compute) else None,
        "acc_per_ktok": (mean_acc / (mean_tokens / 1000)) if (mean_acc and mean_tokens) else None,
        "reproducibility": reproducibility(ok),
        "sovereign": _is_sovereign(ok[0].model),
    }


def _is_sovereign(model: str) -> Optional[bool]:
    try:
        return REG.load_registry().get(model).sovereign
    except REG.RegistryError:
        return None


def _fmt(v, spec="", dash="—"):
    if v is None:
        return dash
    if spec:
        return format(v, spec)
    return str(v)


def render_scoreboard(sweep: dict[str, list[RunRecord]], *, role: str,
                      header: Optional[dict] = None) -> str:
    """Plain-text scoreboard. Sovereign models first, then the cloud reference ceiling."""
    L: list[str] = []
    if header:
        L.append("  ·  ".join(f"{k}={v}" for k, v in header.items()))
        L.append("")
    L.append(f"MODEL SWEEP — varying the {role} model, all else fixed")
    L.append("")
    cols = (f"{'model':<28}{'sov':>4}{'cov':>7}{'acc':>7}{'repro':>7}"
            f"{'compute':>9}{'queue':>8}{'tokens':>9}{'acc/min':>9}{'acc/ktok':>9}")
    L.append(cols)
    L.append("-" * len(cols))

    rows = [(key, _agg(recs)) for key, recs in sweep.items()]
    # Sovereign candidates first (the point of the sweep), then the reference ceiling; within
    # each, best coverage on top.
    rows.sort(key=lambda kr: (not (kr[1].get("sovereign") is True),
                              -(kr[1].get("coverage") or 0)))
    for key, a in rows:
        if a.get("error"):
            L.append(f"{key:<28}  ERROR: {a['error'][:60]}")
            continue
        sov = "yes" if a["sovereign"] else ("NO" if a["sovereign"] is False else "?")
        L.append(
            f"{key:<28}{sov:>4}"
            f"{_fmt(a['coverage'], '.2f'):>7}"
            f"{_fmt(a['accuracy'], '.2f'):>7}"
            f"{_fmt(a['reproducibility'], '.2f'):>7}"
            f"{_fmt(a['compute_s'], '.0f') + 's':>9}"
            f"{_fmt(a['queue_s'], '.0f') + 's':>8}"
            f"{_fmt(a['llm_tokens'], ',.0f'):>9}"
            f"{_fmt(a['acc_per_min'], '.2f'):>9}"
            f"{_fmt(a['acc_per_ktok'], '.3f'):>9}")
    L.append("")
    L.append("sov=sovereign (local weights). acc/min and acc/ktok make a slow-but-accurate or")
    L.append("expensive model comparable to a fast local one — the sovereignty-tax numbers.")
    L.append("Queue/wait time is excluded from compute (a busy cluster is not the model).")
    return "\n".join(L) + "\n"


# ── CLI ──────────────────────────────────────────────────────────────────────────────
def _load_gold(path: Optional[str]) -> Optional[dict[str, str]]:
    if not path:
        return None
    return {str(k): str(v) for k, v in json.loads(Path(path).read_text()).items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the 10-model sweep (HYP-37)")
    ap.add_argument("--role", default="executor",
                    help="which role's model to sweep (default: executor)")
    ap.add_argument("--models", required=True,
                    help="comma-separated registry keys to sweep across")
    ap.add_argument("--paper", help="paper to run (paper mode)")
    ap.add_argument("--seeds", type=int, default=1, help="reruns per model (>=2 for repro)")
    ap.add_argument("--backend", default="stub", help="LLM backend for the run")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--gold", help="hypothesis_id -> expected status JSON, for accuracy")
    ap.add_argument("--out-dir", default="outputs/sweep")
    ap.add_argument("--model-profile", default="dry_run")
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    reg = REG.load_registry()
    unknown = [m for m in models if m not in reg]
    if unknown:
        print(f"error: unknown model key(s): {', '.join(unknown)}", file=sys.stderr)
        print(f"known: {', '.join(reg.keys())}", file=sys.stderr)
        return 2

    from ..coscientist import run as RUN

    def _runner(models, stamp, seed, **kw):
        return RUN.run("paper", paper=args.paper, models=models, top_k=args.top_k,
                       backend=args.backend, out_dir=args.out_dir, stamp=stamp,
                       quiet=True, model_profile=args.model_profile)

    sweep = run_sweep(models, role=args.role, seeds=args.seeds, runner=_runner,
                      gold=_load_gold(args.gold))

    ts = datetime.now().strftime("%y%m%d_%H%M")
    board = render_scoreboard(sweep, role=args.role,
                              header={"run": ts, "backend": args.backend,
                                      "seeds": args.seeds, "role": args.role})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"sweep_{ts}.log"
    log_path.write_text(board, encoding="utf-8")
    print(board)
    print(f"[scoreboard saved] {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
