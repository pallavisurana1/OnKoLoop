"""Full multi-agent loop: Planner → Coder → Executor → (process verifier) → Synthesizer.

The verifier (Voyager §4, `verifier.py`) is a deterministic, soft process check between
Executor and step-done — not the old biology-judging Critic. On bio tasks it catches
"exited 0 but silently skipped items", feeding an advisory retry; returncode stays the
hard verdict.

Usage (from sovereign_biomedical_executor/):
    python -m biomedical_executor.loop.runner --task stats --backend openrouter
    python -m biomedical_executor.loop.runner --task primes --backend stub
    python -m biomedical_executor.loop.runner --task "free form task string"

Logs saved to: outputs/5-agent/run_YYMMDD_HHMM.log
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import os
import sys
from pathlib import Path

from academy.manager import Manager

_REPO_ROOT = Path(__file__).resolve().parents[3]   # geomicVar/ (git root, has .env)
_SBE_ROOT  = Path(__file__).resolve().parents[2]   # sovereign_biomedical_executor/
_OUTPUTS   = _SBE_ROOT / "outputs" / "5-agent"
# Standalone bundle copied into the executor sandbox when bio tools are selected.
# Scripts can then: from biomedical_tools import parse_vcf, query_clinvar, ...
_BUNDLE    = Path(__file__).resolve().parents[1] / "tools" / "biomedical_tools.py"
# Second capability bundle. Which bundles get copied is driven by the TAGS of the tools the
# retriever selected, so adding a domain means adding tools + a bundle entry — the loop
# itself never learns about domains.
_EXPR_BUNDLE = Path(__file__).resolve().parents[1] / "tools" / "expression_tools.py"
_BUNDLES_BY_TAG = {"variant": _BUNDLE, "expression": _EXPR_BUNDLE}


def _pip_install_sandbox(package: str, sys_path: list[str] | None, log) -> tuple[bool, str]:
    """Install a missing package into a sandbox lib dir on the subprocess PYTHONPATH, so the
    retry can import it. Recovery for the residual case the pre-installed baseline stack does
    not cover. Best-effort and safe: a bad/unresolvable name just fails and the retry proceeds
    with the failure recorded — never raises. Refuses anything that is not a plain package name.

    `--target` into the SAME dir the provisioner uses (already on PYTHONPATH), so the active
    interpreter is untouched. No network guard is tripped: the runner is outside the sandbox.
    """
    import re as _re
    import subprocess as _sp
    if os.environ.get("BIOEXEC_OFFLINE") == "1":
        return False, f"offline run (BIOEXEC_OFFLINE=1): '{package}' was not installed."
    if not _re.fullmatch(r"[A-Za-z0-9._-]{1,60}", package or ""):
        return False, f"'{package}' is not a plain package name; not installed."
    target = next((p for p in (sys_path or []) if p and Path(p).is_dir()), None)
    if target is None:
        return False, "no sandbox lib dir on PYTHONPATH to install into."
    try:
        proc = _sp.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", target,
                        package], capture_output=True, text=True, timeout=180)
    except Exception as e:                       # timeout / pip missing / etc.
        return False, f"install of '{package}' failed ({type(e).__name__})."
    if proc.returncode == 0:
        log(f"  [RECOVERY] installed missing library '{package}' -> {target}; retrying")
        return True, f"It has now been installed — import it and retry."
    return False, f"could not be installed (pip rc={proc.returncode})."


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip())

_load_dotenv(_REPO_ROOT / ".env")

from .agents import PlannerAgent, CoderAgent, ExecutorAgent, SynthesizerAgent  # noqa: E402
from .prompts import (CODER_SYSTEM_NO_FILES, CODER_SYSTEM_WITH_FILES, libraries_block,  # noqa: E402
                      tools_block)
from .verifier import (verify as verify_process, observations_feedback,  # noqa: E402
                       diagnose_failure)
from . import llm  # noqa: E402
from ..tools.variant import build_variant_registry  # noqa: E402
from .. import instrument  # noqa: E402
from ..tools.retriever import retrieve_tools_async  # noqa: E402

TOY_TASKS = {
    "primes": "Compute and print the sum of the first 10 prime numbers.",
    "stats":  "Analyze the dataset [3, 7, 15, 22, 4, 99, 8, 12, 41, 6]: compute mean and std dev, identify outliers (>2σ from mean), and list the non-outliers sorted ascending with their z-scores.",
    "fib":    "Print the first 15 Fibonacci numbers and their cumulative sum at each position.",
}

SEP  = "=" * 60
DASH = "─" * 60


class _Logger:
    """Tees every line to stdout and a .log file simultaneously."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = path.open("w", encoding="utf-8")
        self.path = path

    def __call__(self, line: str = "") -> None:
        print(line)
        self._f.write(line + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def _log_path() -> Path:
    _OUTPUTS.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%y%m%d_%H%M")
    path = _OUTPUTS / f"run_{ts}.log"
    # avoid silent collision if two runs start in the same minute
    n = 2
    while path.exists():
        path = _OUTPUTS / f"run_{ts}_{n}.log"
        n += 1
    return path


def _count_vcf_variants(files: list[Path] | None) -> int | None:
    """Number of variant records across any .vcf input (non-header, non-empty lines).

    Feeds the process verifier's N-in/N-out check (Voyager §4). Returns None when there is
    no VCF (check skipped) or on any read error (the verifier never blocks the run)."""
    if not files:
        return None
    total, found = 0, False
    for f in files:
        if str(f).lower().endswith(".vcf"):
            try:
                for line in Path(f).read_text().splitlines():
                    s = line.strip()
                    if s and not s.startswith("#"):
                        total += 1
                found = True
            except Exception:
                return None
    return total if found else None


async def run(
    task: str,
    *,
    files: list[Path] | None = None,
    max_code_retries: int = 3,
    model: str | None = None,
    timeout: float = 45.0,
    local: bool = False,
    skip_planner: bool = False,
    sys_path: list[str] | None = None,
    log_path: Path | None = None,
    libraries: list[str] | None = None,
    workspace_dir: Path | None = None,
) -> Path:
    """Run the full loop. Returns path of the saved log file.

    files: optional list of host paths to make available inside the executor
           sandbox. Each file is copied into the script's working directory
           and referenced by basename in generated code.
    skip_planner: depth routing (Phase 4.1) — treat the whole task as a single step
           and skip the Planner LLM call. Set by the intake router for shallow
           (trivial, single-step) Analyze tasks so they don't pay for planning.
    sys_path: directories to prepend to PYTHONPATH inside the sandbox, so libraries the
           PROVIDER staged with `pip --target` are importable by generated code.
    log_path: write the run log here instead of auto-naming it. The auto-namer appends
           `_2`, `_3` on same-minute collisions, which scrambles per-hypothesis logs when a
           caller runs five hypotheses inside one minute — the orchestrator names them
           `run_<stamp>/exec/hN.log` instead.
    workspace_dir: use this directory as the shared workspace instead of a throwaway temp
           dir, and do NOT delete it — the caller owns it. This is what lets the Provider's
           acquisition loop (Provider v3) recover the shaped table the generated code wrote:
           the code runs here, its output files persist here, and the caller reads them back.
           Default None preserves the original behaviour exactly (fresh temp dir, cleaned up).
    """
    _force_local = local
    file_paths  = [str(f.resolve()) for f in files] if files else []
    file_names  = [f.name for f in files] if files else None
    # coder_sys is built after tool retrieval below
    # §4 process verifier: soft, deterministic, bio-tasks only; at most one advisory retry.
    process_check = os.environ.get("BIOEXEC_PROCESS_CHECK", "1") != "0"
    max_process_retries = 1
    expected_items = _count_vcf_variants(files)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    log = _Logger(log_path or _log_path())
    started = datetime.datetime.now()

    log(SEP)
    log(f"RUN     : {log.path.stem}")
    log(f"Task    : {task}")
    if file_names:
        log(f"Files   : {', '.join(file_names)}")
    log(f"Backend : {llm.backend()}  |  Model: {model or llm.default_model()}")
    log(f"Executor: {'Polaris (Globus Compute)' if os.environ.get('GLOBUS_COMPUTE_ENDPOINT_ID') and not local else 'local'}")
    log(f"Started : {started.strftime('%Y-%m-%d %H:%M:%S')}")
    log(SEP)

    # ── Tool retrieval (our MOAT — contribution #1) ───────────────────────────
    # Build the variant tool registry and ask the LLM which tools are relevant
    # for this specific task. The selected tools are injected into the Coder's
    # system prompt so it knows what logic to implement and what API shapes to use.
    # This only runs when files are provided (bio tasks). Toy tasks (no files) skip
    # retrieval and use the plain stdlib-only Coder system.
    registry = build_variant_registry()
    # Second domain in the same registry (expression/tissue-specificity). The retriever picks
    # per task, so a variant task still sees variant tools — this widens what CAN be offered,
    # it does not dilute what IS offered.
    from ..tools.expression import EXPRESSION_TOOLS
    registry.register_all(EXPRESSION_TOOLS)
    # Load any human-PROMOTED graduated skills (Phase 2.2) so the retriever can offer them.
    # No-op unless a skill library exists ($BIOEXEC_SKILLS or outputs/skills.sqlite with an
    # active skill). Promotion re-attaches code-reviewed fns by name — never execs stored code.
    from ..tools.skills import register_active_skills
    n_skills = register_active_skills(registry)
    if n_skills:
        log(f"[SKILLS] loaded {n_skills} promoted graduated skill(s) into the registry")
    selected_tools: list = []
    if files:
        log()
        log("[RETRIEVER] selecting relevant tools from registry...")
        # Pass a thin async wrapper so retrieval uses the same LLM backend
        # (stub / openrouter / argo) as the rest of the run.
        async def _llm_fn(prompt: str) -> str:
            return await llm.complete_async(prompt, temperature=0.0, role="retriever")
        with instrument.timed("executor.retriever"):
            selected_tools = await retrieve_tools_async(task, registry, _llm_fn)
        tool_names = [t.name for t in selected_tools]
        log(f"[RETRIEVER] selected {len(selected_tools)} tool(s): {tool_names}")

    # biomedical_tools.py is GENERAL infrastructure — vetted primitives such as parse_vcf,
    # acmg_pipeline and kg_resolve_id. The bundle is copied for any biomedical codegen task,
    # not only when a tagged tool was retrieved.
    if files:
        wanted: list[Path] = [_BUNDLE] if _BUNDLE.exists() else []
        # Domain-specific bundles (e.g. expression_tools) stay tag-driven, added on top.
        for tool in selected_tools:
            for tag in getattr(tool, "tags", []) or []:
                bundle = _BUNDLES_BY_TAG.get(tag)
                if bundle is not None and bundle != _BUNDLE and bundle.exists() \
                        and bundle not in wanted:
                    wanted.append(bundle)
        for bundle in wanted:
            file_paths.append(str(bundle))
            log(f"[RETRIEVER] bundle added to sandbox: {bundle.name}")

    exec_paths = file_paths or None

    # Build the Coder system prompt: base rules + file handling + tool signatures
    # Pass the ACTUAL staged data filenames so the worked example and the "these files exist"
    # rule reflect this run, not a template. Bundles are excluded — they are importable
    # modules, not data the tools open.
    _bundle_names = {b.name for b in _BUNDLES_BY_TAG.values()}
    staged_names = [Path(p).name for p in file_paths if Path(p).name not in _bundle_names]
    tool_section = tools_block(selected_tools, staged_names) + libraries_block(libraries)
    if files:
        coder_sys = CODER_SYSTEM_WITH_FILES + tool_section
    else:
        coder_sys = CODER_SYSTEM_NO_FILES
    if sys_path:
        log(f"[PROVIDER] sandbox PYTHONPATH += {', '.join(sys_path)}")
    if libraries:
        log(f"[PROVIDER] libraries declared importable: {', '.join(libraries)}")

    from academy.exchange.local import LocalExchangeFactory
    manager = await Manager.from_exchange_factory(LocalExchangeFactory())

    # ONE workspace for the whole run, shared by every step. This is what makes a multi-step
    # plan actually work: step 1 can write an intermediate file and step 4 can read it. Each
    # step previously got a fresh temp dir that was destroyed on exit, so a plan could only
    # ever be a sequence of amnesiac scripts — decomposition without any way to build on it.
    import tempfile as _tempfile
    if workspace_dir is not None:
        workspace_dir = Path(workspace_dir).resolve()   # absolute: cwd=workspace + a relative
        workspace_dir.mkdir(parents=True, exist_ok=True)  # script path would double (see agents.py)
        workspace = str(workspace_dir)
        _ws = None                         # caller-owned; not cleaned up here
    else:
        _ws = _tempfile.TemporaryDirectory(prefix="bioexec_run_")
        workspace = _ws.name
    log(f"[WORKSPACE] {workspace}  (shared by all {'1' if skip_planner else 'N'} step(s))")

    async with manager:
        planner     = await manager.launch(PlannerAgent,     kwargs={"model": model})
        coder       = await manager.launch(CoderAgent,       kwargs={"model": model})
        executor    = await manager.launch(ExecutorAgent,    kwargs={"local": _force_local, "log_fn": log})
        synthesizer = await manager.launch(SynthesizerAgent, kwargs={"model": model})

        # ── Plan (skipped for shallow/depth-routed tasks) ────────────────────
        log()
        if skip_planner:
            log("[PLANNER] skipped (depth=shallow) — task run as a single step")
            steps = [task]
        else:
            log("[PLANNER] decomposing task...")
            with instrument.timed("executor.planner"):
                steps = await planner.action("plan", task, file_names, selected_tools or None)
        log(f"[PLANNER] {len(steps)} step(s):")
        for i, s in enumerate(steps, 1):
            log(f"  {i}. {s}")

        # ── Coder → Executor per step (Biomni-style: returncode is the verdict) ──
        # No separate Critic agent. If the script exits 0 it passed. If it fails,
        # the stderr goes back to the Coder as feedback and it retries — and the failure is
        # DIAGNOSED (verifier.diagnose_failure) to route recovery: install a missing library,
        # record a missing dataset as a DATA-GAP, else retry the logic.
        step_outputs: list[dict] = []
        data_gaps: list[str] = []
        # LLM escalation for AMBIGUOUS failures only (deterministic handles import/file). Skipped
        # for the stub backend, where a canned reply carries no diagnostic signal.
        _diag_llm = None if llm.backend() == "stub" else (
            lambda p: llm.complete(p, temperature=0.0, role="executor"))

        for i, step in enumerate(steps, 1):
            log()
            log(DASH)
            log(f"STEP {i}/{len(steps)}: {step}")

            feedback: str | None = None
            prior_code: str | None = None
            step_done = False
            process_retries = 0

            for code_attempt in range(1, max_code_retries + 1):
                log()
                log(f"  [CODER] attempt {code_attempt}/{max_code_retries}")
                with instrument.timed("executor.coder"):
                    code = await coder.action("write_code", step, feedback, task, file_names, coder_sys, prior_code)

                log(f"  ── code ({len(code)} chars) ──────────────────────────")
                for line in code.splitlines():
                    log(f"  {line}")
                log(f"  ─────────────────────────────────────────────────────")

                log()
                log("  [EXECUTOR] running...")
                with instrument.timed("executor.sandbox"):
                    result = await executor.action("run_code", code, timeout, exec_paths,
                                                   sys_path, workspace)

                if result["success"]:
                    stdout = result["stdout"]
                    # §4 process verifier (soft channel): returncode==0 is the cheap first
                    # filter; this catches the "exited 0 but silently skipped items / swallowed
                    # a failed lookup" mode it is blind to. Advisory only — never a hard gate,
                    # and capped so a nitpick can't burn the whole retry budget.
                    verdict = None
                    if (process_check and files and process_retries < max_process_retries
                            and code_attempt < max_code_retries):
                        verdict = verify_process(code, stdout, expected_items=expected_items)
                    if verdict is not None and not verdict.complete:
                        process_retries += 1
                        log(f"  [VERIFIER] process check INCOMPLETE — advisory retry:")
                        for iss in verdict.issues:
                            log(f"    - {iss}")
                        for ob in verdict.observations:
                            log(f"    ~ {ob}")
                        feedback = verdict.feedback()
                        prior_code = code
                        continue
                    produced = result.get("workspace_files") or []
                    if produced:
                        log(f"  [WORKSPACE] now holds: {', '.join(produced)}")
                    log(f"  [EXECUTOR] ✓  stdout:")
                    for line in stdout.strip().splitlines():
                        log(f"    {line}")
                    if process_check and files:
                        log("  [VERIFIER] process check OK")
                    step_outputs.append({"step": step, "output": stdout})
                    step_done = True
                    break

                feedback = (
                    f"Execution failed (rc={result['returncode']}).\n"
                    f"stderr:\n{result['stderr'].strip()}"
                )
                # §5 environment-feedback: fold semantic runtime signals (rate-limit, 0-records,
                # timeouts) into the retry so the Coder fixes LOGIC, not just the crash.
                obs = observations_feedback(result.get("stdout", ""), result.get("stderr", ""))
                if obs:
                    feedback += "\n\n" + obs
                log(f"  [EXECUTOR] ✗  rc={result['returncode']}")
                for line in result["stderr"].strip().splitlines():
                    log(f"    {line}")

                # ── diagnose WHY it failed, and route the recovery ──────────────────
                # A missing library is installed (so the retry can import it); a missing dataset
                # is recorded as a DATA-GAP (the Executor->Provider signal) and named to the Coder;
                # a logic error just retries with the stderr feedback already built above.
                diag = diagnose_failure(result.get("stderr", ""), llm_fn=_diag_llm)
                if diag["kind"] == "library" and diag["detail"]:
                    ok, note = _pip_install_sandbox(diag["detail"], sys_path, log)
                    diagnosis = f"DIAGNOSIS: missing library '{diag['detail']}'. {note}"
                    log(f"  [{diagnosis}]")
                    feedback += f"\n\n{diagnosis}"
                elif diag["kind"] == "data" and diag["detail"]:
                    # The measurement the frequency experiment needs — greppable, and it names
                    # what the Provider failed to stage. (Auto-fetch-and-resume is the future edge.)
                    log(f"  [DATA-GAP] the analysis needs data not staged: {diag['detail']} "
                        f"(by={diag['by']})")
                    data_gaps.append(diag["detail"])
                    feedback += (f"\n\nDIAGNOSIS: the required data '{diag['detail']}' is not in "
                                 f"the working directory and was not provisioned. Do NOT fabricate "
                                 f"it; if it is essential, say so explicitly in your output.")
                prior_code = code

            if not step_done:
                out = f"[GAVE UP after {max_code_retries} attempts]"
                step_outputs.append({"step": step, "output": out})
                log(f"  {out}")

        # ── Synthesize ────────────────────────────────────────────────────────
        log()
        log(SEP)
        log("[SYNTHESIZER] generating summary...")
        with instrument.timed("executor.synthesizer"):
            summary = await synthesizer.action("summarize", task, step_outputs)
        log()
        log("SUMMARY")
        log(DASH)
        for line in summary.splitlines():
            log(line)

        elapsed = (datetime.datetime.now() - started).seconds
        log()
        log(SEP)
        log(f"Completed : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ({elapsed}s elapsed)")
        log(SEP)

        await planner.shutdown()
        await coder.shutdown()
        await executor.shutdown()
        await synthesizer.shutdown()

    log.close()
    if _ws is not None:
        try:
            _ws.cleanup()      # the shared workspace lives exactly as long as the run
        except Exception:
            pass
    print(f"\n[log saved] outputs/5-agent/{log.path.name}")
    return log.path


def main() -> int:
    parser = argparse.ArgumentParser(description="Full Planner→Coder→Executor→Synthesizer loop.")
    parser.add_argument("--task",    default="stats", help="Named toy task or free-form string.")
    parser.add_argument("--file",    action="append", dest="files", metavar="PATH",
                        help="Input file to make available in the sandbox (repeatable).")
    parser.add_argument("--backend", choices=["stub", "openrouter", "argo"])
    parser.add_argument("--model",   help="Model name override.")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--local",   action="store_true", help="Force local exchange even if GLOBUS_COMPUTE_ENDPOINT_ID is set.")
    args = parser.parse_args()

    if args.backend:
        os.environ["EXECUTOR_LLM_BACKEND"] = args.backend
    if args.model:
        os.environ["EXECUTOR_LLM"] = args.model

    task = TOY_TASKS.get(args.task, args.task)

    files: list[Path] | None = None
    if args.files:
        files = []
        for f in args.files:
            p = Path(f)
            if not p.exists():
                print(f"ERROR: file not found: {f}", file=sys.stderr)
                return 1
            files.append(p)

    print(f"Backend : {llm.backend()}")
    print(f"Model   : {llm.default_model()}")
    print(f"Task    : {task}")
    if files:
        print(f"Files   : {', '.join(f.name for f in files)}")

    asyncio.run(run(task, files=files, max_code_retries=args.retries, timeout=args.timeout, local=args.local))
    return 0


if __name__ == "__main__":
    sys.exit(main())
