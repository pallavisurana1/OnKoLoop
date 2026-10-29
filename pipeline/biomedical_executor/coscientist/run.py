"""`run()` — the one function every interface calls.

The CLI is a thin wrapper over this. A web UI later becomes a second wrapper rather than a
rewrite, the model sweep drives it in-process instead of shelling out, and tests call it
directly. That is the whole point of the indirection: there is exactly one place where "a run"
is defined, and it is not inside an argument parser.

Two responsibilities, in this order, and the order matters:

  1. **Validate, before anything is paid for.** Mode, required inputs, readable paths, and
     model keys are all checked up front. A run that dies twenty minutes in because
     `--executor-model` was misspelled has burned the generator for nothing. Validation
     raises `InvalidRequest` naming the specific missing flag, which is what makes the
     non-interactive/PBS path (HYP-12) fail usefully instead of prompting into a void.
  2. **Set up the run folder, then dispatch.** Inputs are copied in and `input/config.log` is
     written BEFORE the pipeline starts, so a run that crashes still says what it was.

**Intent is required.** Data with no paper and no prompt is refused. Handed a bare matrix,
Requirements has no claim to decide and the Executor has no plan — it would either refuse or
invent a plausible-looking analysis and present it as meaningful. The second is worse, so the
refusal is structural rather than a matter of the model behaving well.

What is NOT here yet, deliberately: the Step-1 anchor (HYP-25), per-hypothesis data routing
(HYP-26), the prompt intent router (HYP-27) and the report/ZIP (HYP-28/29). Those modes raise
`NotImplementedError` naming their ticket rather than quietly running the paper path and
producing a plausible-looking result that answered a different question.
"""
from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .. import instrument
from ..loop import registry as REG
from . import inventory as INV
from .artifacts import RunDir

#: The three input modes (§2b). Every run needs a source of intent: a paper, a prompt, or both.
MODES = ("paper", "paper+data", "data+prompt")

#: mode -> the inputs it cannot run without, as (attribute, flag) pairs.
REQUIRED: dict[str, tuple[tuple[str, str], ...]] = {
    "paper": (("paper", "--paper"),),
    "paper+data": (("paper", "--paper"), ("data", "--data")),
    "data+prompt": (("data", "--data"), ("prompt", "--prompt")),
}

#: The refusal for data with no intent. Fixed wording — the plan and HYP-12 both quote it.
NO_INTENT_MESSAGE = ("Provide a question, hypothesis, or task describing what you want to "
                     "know about this data.")

#: Roles a caller may override per run.
OVERRIDABLE_ROLES = ("generator", "requirements", "provider", "executor", "summarizer")

#: Valid values for BIOEXEC_METHOD_POLICY (analysis-stage routing).
METHOD_POLICIES = frozenset({"validated", "hybrid", "agentic"})


class PipelineFailed(RuntimeError):
    """A dispatched pipeline reported a non-zero exit. Carries the run folder.

    Without this, a stage that fails *inside* the orchestrator (e.g. the generator refusing
    to run unguarded) returns a non-zero code that `_dispatch` discards, and the CLI exits 0
    on a run that produced no deliverable — the silent degradation this system exists to avoid.
    """

    def __init__(self, message: str, *, run_dir=None, code: int = 1):
        super().__init__(message)
        self.run_dir = run_dir
        self.code = code


class InvalidRequest(ValueError):
    """The request cannot start. Carries the flag the caller has to supply."""

    def __init__(self, message: str, *, flag: str = ""):
        super().__init__(message)
        self.flag = flag


@dataclass
class RunRequest:
    """A validated run. Constructing one is cheap; nothing here touches a model."""
    mode: str
    paper: list[str] = field(default_factory=list)
    supplement: list[str] = field(default_factory=list)
    data: list[str] = field(default_factory=list)
    prompt: str = ""
    models: dict[str, str] = field(default_factory=dict)   # role -> registry key override
    top_k: int = 5
    backend: str = "stub"
    out_dir: str = "outputs"
    stamp: Optional[str] = None
    offline: bool = False
    quiet: bool = False
    execute: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def inventories(self) -> list[INV.Inventory]:
        return INV.describe_all(self.data)

    def command(self) -> str:
        """The exact non-interactive command that reproduces this run."""
        parts = ["bioexec", "--mode", self.mode]
        for p in self.paper:
            parts += ["--paper", p]
        for p in self.supplement:
            parts += ["--supplement", p]
        for d in self.data:
            parts += ["--data", d]
        if self.prompt:
            parts += ["--prompt", self.prompt]
        for role, key in sorted(self.models.items()):
            parts += [f"--{role}-model", key]
        parts += ["--top-k", str(self.top_k), "--backend", self.backend]
        if self.offline:
            parts.append("--offline")
        return " ".join(shlex.quote(p) for p in parts)


def _as_list(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def validate(mode: Optional[str], *, paper=None, data=None, prompt: str = "",
             models: Optional[dict[str, str]] = None, top_k: int = 5,
             backend: str = "stub", out_dir: str = "outputs",
             stamp: Optional[str] = None, offline: bool = False, quiet: bool = False,
             execute: bool = True, **extra) -> RunRequest:
    """Check a request completely without calling anything. Raises `InvalidRequest`.

    Every failure names the flag the caller must supply, because this is what the PBS path
    prints when there is no human to prompt.
    """
    papers, datas = _as_list(paper), _as_list(data)
    supplements = _as_list(extra.pop("supplement", None))
    prompt = (prompt or "").strip()

    # Mode: infer it when unambiguous, so the API is usable without ceremony; refuse to guess
    # when the inputs are genuinely ambiguous rather than picking one and being wrong.
    if not mode:
        mode = _infer_mode(papers, datas, prompt)
    mode = mode.strip().lower().replace(" ", "")
    aliases = {"paper_only": "paper", "paperonly": "paper", "1": "paper",
               "paperdata": "paper+data", "paper_data": "paper+data", "2": "paper+data",
               "dataprompt": "data+prompt", "data_prompt": "data+prompt", "3": "data+prompt"}
    mode = aliases.get(mode, mode)
    if mode not in MODES:
        raise InvalidRequest(
            f"unknown mode {mode!r}. Expected one of: {', '.join(MODES)}.", flag="--mode")

    # THE intent rule, checked before anything else about the inputs: data with no paper and
    # no prompt has no claim to decide.
    if datas and not papers and not prompt:
        raise InvalidRequest(NO_INTENT_MESSAGE, flag="--prompt")

    for attr, flag in REQUIRED[mode]:
        value = {"paper": papers, "data": datas, "prompt": prompt}[attr]
        if not value:
            raise InvalidRequest(f"mode {mode!r} requires {flag}.", flag=flag)

    for label, paths in (("paper", papers), ("supplement", supplements), ("data", datas)):
        for p in paths:
            # ``Path("")`` means the current working directory.  Accepting an empty
            # shell variable therefore turns ``--data "$MISSING"`` into a request to
            # stage the whole checkout (and used to add the run's own ``stage/data``
            # directory as a dataset).  Refuse blank paths before pathlib can reinterpret
            # them as a real directory.
            if not str(p).strip():
                raise InvalidRequest(f"{label} path is empty.", flag=f"--{label}")
            path = Path(p).expanduser()
            if not path.exists():
                raise InvalidRequest(f"{label} not found: {p}", flag=f"--{label}")
            if not os.access(path, os.R_OK):
                raise InvalidRequest(f"{label} is not readable: {p}", flag=f"--{label}")

    if top_k < 1:
        raise InvalidRequest(f"--top-k must be at least 1 (got {top_k}).", flag="--top-k")

    # Model keys are checked against the registry NOW, so a typo fails in a second rather
    # than after the generator has already been paid for.
    models = dict(models or {})
    for role, key in models.items():
        if role not in OVERRIDABLE_ROLES:
            raise InvalidRequest(
                f"unknown role {role!r}. Overridable roles: {', '.join(OVERRIDABLE_ROLES)}.",
                flag=f"--{role}-model")
        try:
            REG.load_registry().get(key)
        except REG.RegistryError as e:
            raise InvalidRequest(str(e), flag=f"--{role}-model") from e

    # No SILENT dry-run generator on a real backend. `--backend stub` is the rehearsal path; any
    # real backend must run the generator ON the model (its config + profile), never fall back to
    # canned hypotheses while the rest of the loop uses the model — the exact silent degradation
    # that stubbed a live run. Opting into the stub generator explicitly (--model-profile dry_run)
    # is still allowed; only the SILENT default is refused (same posture as Requirements).
    prof = extra.get("model_profile")
    gconf = extra.get("generator_config")
    if backend and backend != "stub" and prof != "dry_run" and not gconf:
        raise InvalidRequest(
            f"a real run (--backend {backend}) runs the generator ON the model, not canned "
            f"hypotheses. Pass --generator-config <json> --model-profile <profile> (e.g. "
            f"configs/dgx_spark_nemotron120b.json --model-profile local_nvidia_nemotron). For a "
            f"stub-generator rehearsal use --backend stub, or --model-profile dry_run to accept "
            f"the stub generator explicitly.", flag="--generator-config")

    # Fail on a bad method policy HERE, not in hypothesis 1's analysis stage — everything
    # else in this function validates before spending; the policy env var must too.
    policy = os.environ.get("BIOEXEC_METHOD_POLICY", "hybrid").strip().lower()
    if policy not in METHOD_POLICIES:
        raise InvalidRequest(
            f"BIOEXEC_METHOD_POLICY={policy!r} is not one of {sorted(METHOD_POLICIES)}",
            flag="BIOEXEC_METHOD_POLICY")

    return RunRequest(mode=mode, paper=papers, supplement=supplements,
                      data=datas, prompt=prompt, models=models,
                      top_k=top_k, backend=backend, out_dir=out_dir, stamp=stamp,
                      offline=offline, quiet=quiet, execute=execute, extra=extra)


def _infer_mode(papers: list[str], datas: list[str], prompt: str) -> str:
    """Infer the mode from what was supplied, refusing only when it is genuinely ambiguous."""
    if papers and datas:
        return "paper+data"
    if papers:
        return "paper"
    if datas:
        # Prompt presence is not checked here — the intent rule in `validate` handles the
        # no-prompt case with a message that explains WHY, which is more useful than
        # "could not infer mode".
        return "data+prompt"
    raise InvalidRequest(
        "nothing to run: supply a paper, data, or both.", flag="--paper")


def resolved_models(req: RunRequest) -> dict[str, str]:
    """role -> the tag that will ACTUALLY serve it, for `input/config.log`.

    Recorded per run because "the local model" is not checkable months later and
    `qwen2.5-32b-vllm (vllm/Qwen2.5-32B-Instruct)` is.

    The subtlety worth being careful about: `--backend` is a second, older selection
    mechanism that the orchestrator honours by setting `$EXECUTOR_LLM_BACKEND`, and it wins
    over the registry's role defaults for any role not explicitly overridden. Reporting the
    registry's default anyway would print a model's name on numbers that model never
    produced — a stub rehearsal credited to gpt-4.1-mini is exactly the misattribution the
    orchestrator already refuses to make. So the backend is reflected here too.
    """
    try:
        reg = REG.load_registry()
    except REG.RegistryError as e:
        return {role: f"UNRESOLVED ({e})" for role in OVERRIDABLE_ROLES}

    out: dict[str, str] = {}
    for role in OVERRIDABLE_ROLES:
        override = req.models.get(role)
        if override:                      # an explicit registry key always wins
            out[role] = reg.get(override).tag()
        elif req.backend == "stub":
            out[role] = "stub (deterministic rehearsal — no model produced this)"
        elif req.backend:
            out[role] = f"{req.backend} / {_env_model_for(req)} (via --backend)"
        else:
            try:
                out[role] = reg.resolve(role).tag()
            except REG.RegistryError as e:
                out[role] = f"UNRESOLVED ({e})"
    return out


def _env_model_for(req: RunRequest) -> str:
    """The model id the legacy `--backend` path will use, without importing a client."""
    explicit = req.extra.get("model")
    if explicit:
        return str(explicit)
    return os.environ.get("EXECUTOR_LLM") or os.environ.get("BIOMNI_LLM") or "(backend default)"


def prepare(req: RunRequest) -> RunDir:
    """Create the run folder, copy the inputs in, and pin the configuration.

    Done before dispatch so a run that dies halfway still describes itself.
    """
    run = RunDir(Path(req.out_dir) / req.mode, stamp=req.stamp)
    run.root.mkdir(parents=True, exist_ok=True)
    for p in req.paper + req.supplement + req.data:
        try:
            run.save_input(p)
        except OSError as e:
            # A too-large input to copy must not sink the run; note it and carry on.
            run.save_input_text(f"{Path(p).name}.note", f"not copied: {e}\nsource: {p}\n")
    if req.prompt:
        run.save_input_text("prompt.txt", req.prompt)
    if req.data:
        run.save_input_text(
            "data_inventory.log",
            "Schema and shape only — no values are read from user data.\n\n"
            + INV.schema_only_block(req.inventories()) + "\n")

    run.write_config(
        mode=req.mode,
        models=resolved_models(req),
        flags={"top_k": req.top_k, "backend": req.backend, "offline": req.offline,
               "execute": req.execute,
               "paper": ", ".join(req.paper) or "—",
               "supplement": ", ".join(req.supplement) or "—",
               "data": ", ".join(req.data) or "—",
               "prompt": req.prompt or "—"},
        seeds={"note": "generation is not seeded; model determinism is per-backend"},
        command=req.command(),
    )
    return run


def _demo_argv(req: RunRequest, run: RunDir) -> list[str]:
    """Translate a validated request into the five-agent orchestrator's flags."""
    argv = ["--paper", req.paper[0],
            "--out-dir", str(run.base),
            "--stage-dir", str(run.root / "stage"),
            "--stamp", run.stamp,
            "--top-k", str(req.top_k),
            "--backend", req.backend]
    for supplement in req.supplement:
        argv += ["--supplement", supplement]
    exec_model = req.models.get("executor")
    if exec_model:
        argv += ["--model", exec_model]
    if req.offline:
        argv.append("--offline")
    if req.quiet:
        argv.append("--quiet")
    if req.execute:
        argv.append("--execute")
    if req.prompt:
        argv += ["--prompt", req.prompt]
    profile = req.extra.get("model_profile")
    if profile:
        argv += ["--model-profile", str(profile)]
    config = req.extra.get("generator_config")
    if config:
        argv += ["--generator-config", str(config)]
    return argv


def run(mode: Optional[str] = None, *, paper=None, data=None, prompt: str = "",
        models: Optional[dict[str, str]] = None, top_k: int = 5, backend: str = "stub",
        out_dir: str = "outputs", stamp: Optional[str] = None, offline: bool = False,
        quiet: bool = False, execute: bool = True, dry_run: bool = False,
        **extra) -> Path:
    """Validate, set up a run folder, dispatch, and return the folder.

    `dry_run=True` stops after the folder is prepared — everything up to the first model call.
    That is what the CLI's `--dry-route` and the tests use to check wiring for free.
    """
    req = validate(mode, paper=paper, data=data, prompt=prompt, models=models, top_k=top_k,
                   backend=backend, out_dir=out_dir, stamp=stamp, offline=offline,
                   quiet=quiet, execute=execute, **extra)
    run_dir = prepare(req)

    if dry_run:
        return run_dir.root

    # Install this run's timing tree process-wide so the orchestrator's stages record into it
    # without having to be handed the RunDir (see `instrument.timed`).
    token = instrument.set_timing(run_dir.timing)
    try:
        _dispatch(req, run_dir)
    finally:
        instrument.reset_timing(token)

    run_dir.write_timing({"run": run_dir.stamp, "mode": req.mode,
                          "executor": resolved_models(req).get("executor", "—")})
    # Merge, don't clobber: the orchestrator already wrote chain.json with the hypothesis
    # index and the central claim; we only add our timing tree and invocation provenance.
    run_dir.merge_chain({"mode": req.mode, "top_k": req.top_k, "backend": req.backend,
                         "models": resolved_models(req), "command": req.command()})
    return run_dir.root


def _dispatch(req: RunRequest, run_dir: RunDir) -> None:
    """Send a validated request to the orchestrator for its mode.

    Modes whose distinguishing stages are not built yet raise rather than silently running the
    paper path: a mode-2 run that skipped the Step-1 anchor is not a mode-2 run, and returning
    a confident report for a question nobody asked is the failure this system exists to avoid.
    """
    if req.mode == "paper":
        from . import demo_pipeline
        rc = demo_pipeline.main(_demo_argv(req, run_dir))
        if rc:
            raise PipelineFailed(
                f"the paper pipeline failed (exit {rc}) — no deliverable was written. "
                f"See the trace under {run_dir.root}", run_dir=run_dir.root, code=rc)
        return

    from . import modes
    stage_dir = str(run_dir.root / "stage")
    common = dict(out_dir=req.out_dir, stage_dir=stage_dir, backend=req.backend,
                  model=req.models.get("executor"), top_k=req.top_k, stamp=run_dir.stamp,
                  offline=req.offline, execute=req.execute, quiet=req.quiet,
                  model_profile=str(req.extra.get("model_profile") or "dry_run"),
                  generator_config=req.extra.get("generator_config"))
    if req.mode == "paper+data":
        # Keep supplementary documents in the scientific context.  The old dispatch passed
        # only paper[0], despite recording every --paper value in config.log, so a supposedly
        # reproducible paper+supplement run silently ignored the supplement during generation.
        modes.run_paper_data(paper=req.paper, supplement=req.supplement,
                             data=req.data, prompt=req.prompt, **common)
        return
    if req.mode == "data+prompt":
        modes.run_data_prompt(data=req.data, prompt=req.prompt, **common)
        return
    raise NotImplementedError(f"unknown mode {req.mode!r}")


def main(argv=None) -> int:
    """Minimal passthrough so `python -m ...coscientist.run` works; the CLI is `cli.py`."""
    from .cli import main as cli_main
    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(main())
