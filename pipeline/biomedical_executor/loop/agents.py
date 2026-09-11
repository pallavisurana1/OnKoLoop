"""Academy agents for the executor loop.

Four roles that mirror TAF (vendor/agentic_lab_academy/academy_agents.py):
  PlannerAgent     : breaks a task into ordered steps (JSON list).
  CoderAgent       : writes (and revises) a self-contained Python script for a step.
  ExecutorAgent    : runs the script in an isolated subprocess (sandboxed vs TAF's raw run).
  SynthesizerAgent : combines step outputs into a plain-English summary.

There is deliberately NO CriticAgent: the old LLM critic was cut (2026-06-25) because it
false-REVISEd correct results (a `None` AlphaMissense score is correct, not a bug). Its job is
split between returncode==0 (the hard verdict) and the deterministic `verifier.py` (process
checks). See verifier.py's docstring for the rationale — the same "don't trust an unvalidated
LLM judge" lesson the ClinVar judge-validation harness enforces.

TAF also has BrowsingAgent, ResearchAgent, HPCAgent, CodeReviewerAgent — add as needed.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from academy.agent import Agent, action

from . import llm
from .prompts import (
    CODER_SYSTEM_NO_FILES, coder_user,
    PLANNER_SYSTEM, planner_user,
    SYNTHESIZER_SYSTEM, synthesizer_user,
    tools_block,
)


# ── PlannerAgent ──────────────────────────────────────────────────────────────

class PlannerAgent(Agent):
    """Decomposes a task into an ordered list of executable steps."""

    def __init__(self, *, model: str | None = None) -> None:
        super().__init__()
        self.model = model

    @action
    async def plan(self, task: str, files: list[str] | None = None, tools: list | None = None) -> list[str]:
        raw = await llm.complete_async(
            planner_user(task, files, tools),
            model=self.model,
            role="planner",
            temperature=0.2,
            system=PLANNER_SYSTEM,
        )
        # Strip <think> blocks and markdown fences, then parse JSON
        cleaned = llm.extract_code(raw) if "```" in raw else raw.strip()
        # Remove any <think>...</think> blocks
        import re
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
        try:
            steps = json.loads(cleaned)
            if isinstance(steps, list) and all(isinstance(s, str) for s in steps):
                return steps
        except json.JSONDecodeError:
            pass
        # Fallback: treat the whole response as a single step
        return [task]


# ── CoderAgent ────────────────────────────────────────────────────────────────

class CoderAgent(Agent):
    """Generates (and revises) a Python script for a step via the LLM backend."""

    def __init__(self, *, model: str | None = None) -> None:
        super().__init__()
        self.model = model

    @action
    async def write_code(
        self,
        step: str,
        feedback: str | None = None,
        task_context: str | None = None,
        files: list[str] | None = None,
        system: str | None = None,
        prior_code: str | None = None,
    ) -> str:
        raw = await llm.complete_async(
            coder_user(step, feedback, task_context, files, prior_code=prior_code),
            model=self.model,
            role="coder",
            temperature=0.1,
            system=system or CODER_SYSTEM_NO_FILES,
        )
        return llm.extract_code(raw)


# ── ExecutorAgent ─────────────────────────────────────────────────────────────

_SANDBOX_NETGUARD = '''\
"""Auto-imported by CPython at startup (site.py scans sys.path for sitecustomize).

Blocks outbound sockets inside the executor sandbox. Generated code was previously only
ASKED not to download; nothing stopped it, so a script could silently fetch data and make a
run unreproducible while the trace still claimed the PROVIDER was the only networked agent.
Loopback stays open so a local model endpoint keeps working.
"""
import socket as _s

_ALLOW_PREFIX = ("127.", "::1", "localhost", "0.0.0.0")
_real = _s.socket.connect
_real_create_connection = _s.create_connection


def _allowed(host):
    return not host or any(host.startswith(p) for p in _ALLOW_PREFIX)


def _blocked(host):
    return OSError(
        f"network blocked in the executor sandbox: {host}. Only the PROVIDER may fetch "
        f"data. Use the files already staged in your working directory."
    )


def _guarded(self, address, *a, **kw):
    host = str(address[0]).lower() if isinstance(address, tuple) and address else ""
    if not _allowed(host):
        raise _blocked(host)
    return _real(self, address, *a, **kw)


def _guarded_create_connection(address, *a, **kw):
    # urllib/http.client resolve DNS inside socket.create_connection before socket.connect.
    # Reject the hostname here so the policy is enforced even when DNS itself is unavailable,
    # and so callers receive the actionable PROVIDER message rather than a resolver error.
    host = str(address[0]).lower() if isinstance(address, tuple) and address else ""
    if not _allowed(host):
        raise _blocked(host)
    return _real_create_connection(address, *a, **kw)


_s.socket.connect = _guarded
_s.create_connection = _guarded_create_connection
'''


def _run_code_local(code: str, timeout: float, files: list[str] | None,
                    sys_path: list[str] | None = None,
                    workdir: str | None = None,
                    block_network: bool = True) -> dict:
    """Run code in a sandboxed working directory. Called directly or via Globus Compute.

    `workdir` is the SHARED workspace for a whole run. When given, it is reused across steps
    and NOT deleted here — which is what lets a plan actually be a plan. Each step used to get
    a fresh temp dir that was destroyed immediately, so nothing could pass from step 1 to
    step 2: a model planned three stages piping JSON through stdin, step 1 computed the right
    answer, and steps 2-3 received nothing and emitted an empty result with exit code 0.

    Decomposition is the whole point of planning — a model that cannot do a hard task in one
    shot can often do four easy ones — so the fix is to give the steps somewhere to put their
    intermediate results, not to stop planning.

    When `workdir` is None the old behaviour applies (one throwaway dir), which keeps
    single-shot callers and the existing tests working.

    `sys_path` makes PROVIDER-staged libraries importable inside the sandbox. Until this
    existed the subprocess inherited `os.environ` verbatim with no `env=`, so a `pip --target`
    directory was invisible — the staging half of provisioning worked and the consuming half
    silently did not.

    Passed explicitly rather than by mutating the parent's `os.environ` (an invisible global
    that never reaches the trace and does not travel to a Globus Compute node) and rather than
    injecting `sys.path.insert` lines into the generated code (which would mutate the artifact
    under audit — the code shown in the log must be the code that ran).
    """
    import contextlib, os, shutil, subprocess, sys, tempfile
    from pathlib import Path

    # A caller-supplied workspace persists across steps; otherwise make a throwaway one.
    if workdir:
        # MUST be absolute: the script is launched with `cwd=workdir` but referenced by
        # `str(Path(workdir)/"script.py")`. If workdir is relative, that path resolves a
        # SECOND time against cwd=workdir and doubles (outputs/x/outputs/x/script.py → not
        # found). Throwaway temp dirs are always absolute, so this only bites caller-supplied
        # workspaces (Provider v3's acquisition loop passed a repo-relative dir).
        workdir = str(Path(workdir).resolve())
        Path(workdir).mkdir(parents=True, exist_ok=True)
        ctx = contextlib.nullcontext(workdir)
    else:
        ctx = tempfile.TemporaryDirectory()

    with ctx as wd:
        if files:
            for fpath in files:
                src = Path(fpath)
                dst = Path(wd) / src.name
                # Skip the copy when the file is already staged — with a shared workspace
                # this runs once per RUN instead of once per step per retry, which for the
                # 12 MB expression mirror was hundreds of megabytes of pointless copying.
                if not src.exists() or dst.exists():
                    continue
                if src.is_dir():
                    # A caller can stage a whole directory (e.g. the Provider's "data"
                    # staging dir) rather than one file, so the Planner/Coder can reference
                    # it as a subdirectory ("data/loci.txt", etc.) inside the sandbox.
                    # shutil.copy2 raises IsADirectoryError on this -- every hypothesis whose
                    # file list included a bare staged directory failed both retry rounds
                    # with the same error before it ever reached generated code.
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)
        script = Path(wd) / "script.py"
        script.write_text(code)
        if block_network:
            # sitecustomize is imported by `site` before the script runs, and the workspace
            # is on sys.path (it is cwd and the script's directory), so this installs the
            # guard in the CHILD process. The parent's netguard cannot reach here — it
            # patches sockets in-process, and this is a separate interpreter.
            (Path(wd) / "sitecustomize.py").write_text(_SANDBOX_NETGUARD)
        env = dict(os.environ)
        # The workspace must be on PYTHONPATH for `site` to find sitecustomize at startup —
        # sys.path[0] is not yet the script directory when site runs, so relying on cwd
        # silently leaves the sandbox unguarded (verified: it reached the internet).
        entries = [p for p in (sys_path or []) if p]
        if block_network:
            entries.append(str(wd))
        if entries:
            existing = env.get("PYTHONPATH")
            env["PYTHONPATH"] = os.pathsep.join(
                entries + ([existing] if existing else []))
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=wd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            # Report what the step left behind, so a later step's inputs are auditable and a
            # missing intermediate is visible in the trace rather than surfacing as a
            # mysterious empty result two steps later.
            produced = sorted(p.name for p in Path(wd).iterdir()
                              if p.is_file() and p.name != "script.py")
            return {
                "success": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "workspace_files": produced,
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "returncode": -1, "stdout": "",
                    "stderr": f"Timed out after {timeout}s", "workspace_files": []}


class ExecutorAgent(Agent):
    """Runs a script either locally (sandboxed subprocess) or on Polaris via Globus Compute.

    When GLOBUS_COMPUTE_ENDPOINT_ID is set and --local is not passed, submits
    _run_code_local to the Polaris endpoint — Mac agents stay in-process, only
    execution moves to HPC. This is our Gap 2 contribution.
    """

    def __init__(self, *, local: bool = False, log_fn=None) -> None:
        super().__init__()
        self._endpoint = None if local else os.environ.get("GLOBUS_COMPUTE_ENDPOINT_ID")
        self._log = log_fn if log_fn is not None else lambda msg="": print(msg, flush=True)

    @action
    async def run_code(
        self,
        code: str,
        timeout: float = 15.0,
        files: list[str] | None = None,
        sys_path: list[str] | None = None,
        workdir: str | None = None,
    ) -> dict:
        if self._endpoint:
            from globus_compute_sdk import Executor as GCExecutor, Client as GCClient
            from globus_compute_sdk.serialize import ComputeSerializer, AllCodeStrategies
            import time
            loop = asyncio.get_running_loop()
            def _submit():
                with GCExecutor(self._endpoint) as gce:
                    gce.serializer = ComputeSerializer(strategy_code=AllCodeStrategies())
                    # NOTE: staged files and sys_path are HOST paths. On a remote endpoint
                    # `_run_code_local` skips anything that does not exist there, so a
                    # Globus run silently loses both unless the stage dir is on shared
                    # storage. The demo path passes local=True for exactly this reason.
                    fut = gce.submit(_run_code_local, code, timeout, files, sys_path, workdir)
                    task_id = getattr(fut, 'task_id', '?')
                    self._log(f"  [GC] task submitted  → {task_id}")
                    self._log(f"  [GC] endpoint        → {self._endpoint}")

                    gc_client = GCClient()
                    last_status = None
                    start = time.time()
                    while True:
                        try:
                            return fut.result(timeout=30)
                        except TimeoutError:
                            elapsed = int(time.time() - start)
                            try:
                                info = gc_client.get_task(task_id)
                                status = info.get('status', 'unknown')
                            except Exception:
                                status = 'unknown'
                            if status != last_status:
                                self._log(f"  [GC] status changed  → {status} ({elapsed}s)")
                                last_status = status
                            else:
                                self._log(f"  [GC] {status} ({elapsed}s elapsed)")
            return await loop.run_in_executor(None, _submit)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _run_code_local, code, timeout, files,
                                          sys_path, workdir)


# ── SynthesizerAgent ──────────────────────────────────────────────────────────

class SynthesizerAgent(Agent):
    """Combines outputs from all completed steps into a plain-English summary."""

    def __init__(self, *, model: str | None = None) -> None:
        super().__init__()
        self.model = model

    @action
    async def summarize(self, task: str, step_outputs: list[dict]) -> str:
        return await llm.complete_async(
            synthesizer_user(task, step_outputs),
            model=self.model,
            role="synthesizer",
            temperature=0.3,
            system=SYNTHESIZER_SYSTEM,
        )
