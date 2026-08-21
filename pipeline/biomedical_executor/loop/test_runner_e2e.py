"""End-to-end tests for the Planner→Coder→Executor→Synthesizer loop (`runner.run`).

Everything runs on the deterministic `stub` backend or a scripted fake — no model, no
network, no cost. What is pinned:

  * a whole run completes: plan → generated code executes → stdout captured → summary
  * the temp workspace is cleaned up; a caller-owned `workspace_dir` is preserved
  * `skip_planner` runs the task as a single step without a Planner call
  * a failing script is DIAGNOSED and retried with feedback, and recovery succeeds
  * an offline run refuses the pip-install recovery instead of reaching PyPI
  * the loop gives up loudly after `max_code_retries` and the Synthesizer still reports
  * each agent asks for its own ROLE, so per-role model config actually reaches the LLM layer

Requires the `academy` agent framework (pip install academy-py). When it is absent the suite
prints a SKIP and exits 0, so offline sandboxes don't report a false failure.

Run: python3 -m biomedical_executor.loop.test_runner_e2e
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path

try:
    import academy  # noqa: F401
    _HAVE_ACADEMY = True
except ImportError:
    _HAVE_ACADEMY = False

os.environ["EXECUTOR_LLM_BACKEND"] = "stub"
os.environ["BIOEXEC_OFFLINE"] = "1"

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


_TASK = "Compute and print the sum of the first 10 prime numbers."


def _run_loop(tmp: Path, name: str, **kw) -> str:
    from . import runner
    log_path = tmp / f"{name}.log"
    asyncio.run(runner.run(_TASK, local=True, log_path=log_path, **kw))
    return log_path.read_text(errors="replace")


def _run() -> int:
    if not _HAVE_ACADEMY:
        print("SKIP: the 'academy' package is not installed (pip install academy-py); "
              "the runner cannot be imported without it.")
        return 0

    from . import llm, runner

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ── a full stub run completes end to end ────────────────────────────────
        text = _run_loop(tmp, "e2e")
        check("planner produced exactly one step (stub mirrors depth=shallow)",
              "[PLANNER] 1 step(s):" in text)
        check("the step ran", "STEP 1/1" in text)
        check("generated code executed successfully", "[EXECUTOR] ✓" in text)
        check("…and computed the right answer (sum of first 10 primes)",
              re.search(r"^\s+129$", text, re.M) is not None)
        check("the synthesizer summarised the run", "SUMMARY" in text)
        check("the run recorded completion", "Completed :" in text)
        m = re.search(r"\[WORKSPACE\] (\S+)", text)
        check("the shared workspace was announced", m is not None)
        if m:
            check("the temp workspace was cleaned up after the run",
                  not Path(m.group(1)).exists(), m.group(1))

        # ── caller-owned workspace is preserved, with the script inside ────────
        ws = tmp / "caller_ws"
        text = _run_loop(tmp, "ws", workspace_dir=ws)
        check("caller-owned workspace_dir survives the run", ws.is_dir())
        check("…and holds the executed script", (ws / "script.py").is_file())

        # ── skip_planner: single step, no Planner call ──────────────────────────
        text = _run_loop(tmp, "shallow", skip_planner=True)
        check("skip_planner skips the Planner",
              "[PLANNER] skipped (depth=shallow)" in text)
        check("…and still executes", "[EXECUTOR] ✓" in text)

        # ── failure → diagnosis → retry → recovery (and the offline pip guard) ──
        real_complete = llm.complete
        coder_calls = {"n": 0}

        def scripted(prompt, *, model=None, role=None, temperature=0.1, system=None):
            if role == "planner":
                return json.dumps([_TASK])
            if role == "coder":
                coder_calls["n"] += 1
                if coder_calls["n"] == 1:
                    return "```python\nimport nonexistent_pkg_xyz12\n```"
                return "```python\nprint('recovered fine')\n```"
            return "scripted summary"

        try:
            llm.complete = scripted
            text = _run_loop(tmp, "retry", max_code_retries=3)
        finally:
            llm.complete = real_complete
        check("the first attempt failed", "[EXECUTOR] ✗" in text)
        check("the failure was diagnosed as a missing library",
              "DIAGNOSIS: missing library 'nonexistent_pkg_xyz12'" in text)
        check("an offline run refuses the pip install instead of reaching PyPI",
              "offline run (BIOEXEC_OFFLINE=1)" in text, text[-400:])
        check("the coder was re-asked with feedback", "attempt 2/3" in text)
        check("the retry recovered", "recovered fine" in text and "[EXECUTOR] ✓" in text)

        # ── exhausting retries gives up loudly, synthesizer still reports ──────
        def always_bad(prompt, *, model=None, role=None, temperature=0.1, system=None):
            if role == "planner":
                return json.dumps([_TASK])
            if role == "coder":
                return "```python\nraise RuntimeError('scripted failure')\n```"
            return "scripted summary of a failed run"

        try:
            llm.complete = always_bad
            text = _run_loop(tmp, "gaveup", max_code_retries=2)
        finally:
            llm.complete = real_complete
        check("the loop gives up after max_code_retries",
              "[GAVE UP after 2 attempts]" in text)
        check("…but the synthesizer still reports", "SUMMARY" in text)

        # ── per-role activation: each agent asks for its own role ──────────────
        roles_seen: set = set()

        def recorder(prompt, *, model=None, role=None, temperature=0.1, system=None):
            roles_seen.add(role)
            return real_complete(prompt, model=model, role=role,
                                 temperature=temperature, system=system)

        try:
            llm.complete = recorder
            _run_loop(tmp, "roles")
        finally:
            llm.complete = real_complete
        check("planner, coder and synthesizer each resolve their own role",
              {"planner", "coder", "synthesizer"} <= roles_seen, str(roles_seen))

    # ── the offline pip guard, unit-level (independent of any diagnosis path) ──
    ok, note = runner._pip_install_sandbox("requests", ["/tmp"], lambda m: None)
    check("_pip_install_sandbox refuses under BIOEXEC_OFFLINE=1",
          ok is False and "offline" in note, note)

    print(f"\n{_total - _failures}/{_total} passed")
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(_run())
