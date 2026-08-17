"""Contract for the model sweep harness (HYP-37), fully offline.

The sweep must:
  * vary exactly ONE role's model per run and hold the rest fixed (the discipline that makes a
    scoreboard difference attributable to that model);
  * read numbers back from chain.json, never a second measurement path;
  * compute the decision-useful ratios (accuracy-per-minute, accuracy-per-1k-tokens) and
    reproducibility across seeds — a model that is more accurate but far slower or
    non-reproducible is not automatically the winner;
  * rank sovereign candidates ahead of the cloud reference ceiling;
  * survive a run that errored without sinking the whole sweep.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.eval.test_model_sweep
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from . import model_sweep as MS


def _write_chain(run_dir: Path, hyps: list[dict], timing: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "chain.json").write_text(json.dumps({
        "run": run_dir.name, "hypotheses": hyps, "timing": timing}))


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_sweep_"))

    # ── score_run reads chain.json ────────────────────────────────────────────────────
    print("== score_run reads coverage / accuracy / timing from chain.json ==")
    rd = tmp / "run_A"
    _write_chain(rd, [
        {"hypothesis_id": "h1", "status": "validated"},
        {"hypothesis_id": "h2", "status": "uncertain"},
        {"hypothesis_id": "h3", "status": "not_tested"},
    ], {"total_seconds": 120.0, "compute_seconds": 90.0, "queue_seconds": 30.0,
        "llm_calls": 12, "llm_tokens": 40000})
    gold = {"h1": "validated", "h2": "validated"}     # h2 was wrong (uncertain)
    rec = MS.score_run("qwen2.5-32b-vllm", 0, rd, gold=gold)
    check("n_hypotheses read", rec.n_hypotheses == 3)
    check("coverage counts only real verdicts (validated+uncertain, not not_tested)",
          abs(rec.coverage - 2 / 3) < 1e-9)
    check("accuracy is over the GOLD-labelled subset", rec.n_gold == 2 and rec.n_correct == 1)
    check("  …so accuracy is 0.5", abs(rec.accuracy - 0.5) < 1e-9)
    check("compute and queue read separately", rec.compute_s == 90.0 and rec.queue_s == 30.0)
    check("tokens read from timing", rec.llm_tokens == 40000)

    print("\n== a run with no chain.json records an error, does not raise ==")
    rec_err = MS.score_run("x", 0, tmp / "does_not_exist")
    check("missing chain.json -> error field, no exception", bool(rec_err.error))
    check("  …and accuracy is None (nothing to score)", rec_err.accuracy is None)

    # ── reproducibility across seeds ──────────────────────────────────────────────────
    print("\n== reproducibility across seeds ==")
    r0 = MS.RunRecord("m", 0, "d", verdicts=["validated", "uncertain", "validated"])
    r1 = MS.RunRecord("m", 1, "d", verdicts=["validated", "validated", "validated"])
    check("reproducibility is the fraction of hypotheses stable across seeds",
          abs(MS.reproducibility([r0, r1]) - 2 / 3) < 1e-9)
    check("a single seed -> reproducibility is None (nothing to compare)",
          MS.reproducibility([r0]) is None)
    r0b = MS.RunRecord("m", 0, "d", verdicts=["validated"])
    r1b = MS.RunRecord("m", 1, "d", verdicts=["validated"])
    check("identical verdicts -> reproducibility 1.0",
          MS.reproducibility([r0b, r1b]) == 1.0)

    # ── the sweep driver varies ONE role ──────────────────────────────────────────────
    print("\n== run_sweep varies exactly one role, holds the rest fixed ==")
    seen_models: list[dict] = []

    def _fake_runner(models, stamp, seed, **kw):
        seen_models.append(models)
        rd = tmp / f"sweep/{stamp}"
        # Give the two models different quality so ranking has something to do.
        if "32b" in models["executor"]:
            hyps = [{"hypothesis_id": "h1", "status": "validated"},
                    {"hypothesis_id": "h2", "status": "validated"}]
            timing = {"total_seconds": 100, "compute_seconds": 100, "llm_tokens": 50000,
                      "llm_calls": 10}
        else:
            hyps = [{"hypothesis_id": "h1", "status": "validated"},
                    {"hypothesis_id": "h2", "status": "uncertain"}]
            timing = {"total_seconds": 40, "compute_seconds": 40, "llm_tokens": 12000,
                      "llm_calls": 6}
        _write_chain(rd, hyps, timing)
        return rd

    gold2 = {"h1": "validated", "h2": "validated"}
    sweep = MS.run_sweep(["qwen2.5-7b-vllm", "qwen2.5-32b-vllm"], role="executor",
                         seeds=1, runner=_fake_runner, gold=gold2)
    check("every model in the list was run", set(sweep) == {"qwen2.5-7b-vllm", "qwen2.5-32b-vllm"})
    check("each run overrode ONLY the executor role",
          all(set(m) == {"executor"} for m in seen_models))
    check("the override targeted the swept model",
          {m["executor"] for m in seen_models} == {"qwen2.5-7b-vllm", "qwen2.5-32b-vllm"})

    print("\n== a failing run does not sink the sweep ==")
    def _flaky(models, stamp, seed, **kw):
        if "7b" in models["executor"]:
            raise RuntimeError("model server 500")
        rd = tmp / f"flaky/{stamp}"
        _write_chain(rd, [{"hypothesis_id": "h1", "status": "validated"}],
                     {"total_seconds": 10, "compute_seconds": 10})
        return rd
    sw2 = MS.run_sweep(["qwen2.5-7b-vllm", "qwen2.5-32b-vllm"], runner=_flaky, seeds=1)
    check("the failed model is recorded with an error", sw2["qwen2.5-7b-vllm"][0].error)
    check("  …and the other model still ran", not sw2["qwen2.5-32b-vllm"][0].error)

    # ── scoreboard ────────────────────────────────────────────────────────────────────
    print("\n== the scoreboard: decision-useful, sovereign-first ==")
    board = MS.render_scoreboard(sweep, role="executor",
                                 header={"run": "test", "backend": "stub"})
    check("the scoreboard names the swept role", "executor" in board)
    check("coverage and accuracy columns present", "cov" in board and "acc" in board)
    check("the decision-useful ratios are present", "acc/min" in board and "acc/ktok" in board)
    check("reproducibility is a column", "repro" in board)
    check("queue time is separated from compute", "queue" in board and "compute" in board)
    check("both swept models appear", "qwen2.5-7b-vllm" in board and "qwen2.5-32b-vllm" in board)
    check("the scoreboard is plain text, not JSON", not board.lstrip().startswith("{"))
    # The 32b model is more accurate here; the 7b is faster. The board must expose BOTH so the
    # trade-off is visible rather than hidden behind raw accuracy.
    check("acc/min lets a fast model be compared to an accurate one", "acc/min" in board)

    print("\n== sovereign ranking ==")
    # Mix a sovereign and a cloud model (using real registry keys so `_is_sovereign` resolves).
    def _mixed_runner(models, stamp, seed, **kw):
        rd = tmp / f"mixed/{stamp}"
        _write_chain(rd, [{"hypothesis_id": "h1", "status": "validated"}],
                     {"total_seconds": 20, "compute_seconds": 20, "llm_tokens": 5000})
        return rd
    mixed = MS.run_sweep(["kimi-k3-cloud", "qwen2.5-32b-vllm"], runner=_mixed_runner, seeds=1)
    board2 = MS.render_scoreboard(mixed, role="executor")
    sov_line = board2.index("qwen2.5-32b-vllm")     # sovereign
    cloud_line = board2.index("kimi-k3-cloud")       # NON-sovereign
    check("sovereign candidates are listed ABOVE the cloud reference ceiling",
          sov_line < cloud_line)
    check("cloud models are flagged NOT sovereign", " NO" in board2)

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
