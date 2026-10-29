"""`bioexec` — the front door. A wizard when run bare, flags when scripted.

The audience is scientists, and flags are a bad front door for them: you cannot discover
`--mode paper+data` by trying. So running `bioexec` with no arguments asks what you are
starting from, then asks only for what that choice needs.

The wizard does one thing beyond asking: it **echoes an inventory of every path at entry**
(`✓ tabular · 20,530 × 475`). A file that parsed as one column because it is a GCT with two
metadata lines is then visible in one second, rather than after a twenty-minute pipeline
produces a confidently wrong answer over a mis-read matrix.

Both paths converge on `run.validate()` → `run.run()`, so the wizard cannot accept a request
the flags would reject, or vice versa. In a non-interactive session (a PBS job, a sweep) the
wizard is never offered: a missing input exits non-zero naming the flag instead of blocking
forever on a `input()` that nothing will ever answer.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, Optional

from ..loop import registry as REG
from . import inventory as INV
from . import run as RUN

BANNER = "Sovereign Biomedical Executor"

_MODE_CHOICES = (
    ("1", "paper", "Paper only",
     "derive hypotheses from a paper and test them"),
    ("2", "paper+data", "Paper + Data",
     "test the paper's claim (and derived hypotheses) on your data"),
    ("3", "data+prompt", "Data + Prompt",
     "ask a question / state a hypothesis about your data"),
)


def is_interactive() -> bool:
    """True only when there is a human on both ends.

    Checked rather than assumed: a PBS job has no tty, and prompting there blocks the job
    until it hits the wall clock with nothing to show for it.
    """
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


# ── wizard ───────────────────────────────────────────────────────────────────────────
def _ask(prompt: str, ask: Callable[[str], str], default: str = "") -> str:
    raw = ask(prompt).strip()
    return raw or default


def _ask_mode(ask: Callable[[str], str], out: Callable[[str], None]) -> str:
    out("")
    out("  What are you starting from?")
    for num, _key, title, blurb in _MODE_CHOICES:
        out(f"    {num}) {title:<20} — {blurb}")
    while True:
        raw = _ask("  > ", ask).lower()
        for num, key, _title, _blurb in _MODE_CHOICES:
            if raw in (num, key, _title.lower()):
                return key
        out("  Please answer 1, 2 or 3.")


def _ask_path(label: str, ask: Callable[[str], str], out: Callable[[str], None]) -> str:
    """Ask for a path, and refuse to move on until it exists and parses into something.

    The inventory echo is the point: it converts "I typed a path" into "the system read the
    file I meant", which is the only version worth confirming.
    """
    while True:
        raw = _ask(f"  {label:<34}", ask)
        if not raw:
            out("  A path is required.")
            continue
        inv = INV.describe(raw)
        if inv.kind == "missing":
            out(f"  ✗ not found: {raw}")
            continue
        if inv.kind == "unknown" and inv.note == "not readable":
            out(f"  ✗ not readable: {raw}")
            continue
        out(f"      ✓ {inv.one_line()}")
        return str(Path(raw).expanduser())


def wizard(ask: Callable[[str], str] = input,
           out: Callable[[str], None] = print) -> Optional[RUN.RunRequest]:
    """Walk a user through a complete request. Returns None if they decline at the end.

    `ask`/`out` are injected so the whole flow is testable without a terminal — the wizard is
    the part most likely to drift from the flags, so it has to be exercised, not eyeballed.
    """
    out("")
    out(f"  {BANNER}")
    mode = _ask_mode(ask, out)

    papers: list[str] = []
    datas: list[str] = []
    if mode in ("paper", "paper+data"):
        papers.append(_ask_path("Path to the paper (pdf/txt):", ask, out))
    if mode in ("paper+data", "data+prompt"):
        datas.append(_ask_path("Path to your data (or a folder):", ask, out))

    out("")
    if mode == "data+prompt":
        # Required here: it is the ONLY source of intent, so an empty answer cannot be accepted.
        out("  What do you want to know about this data?")
        out("  (a question, a hypothesis, or a task — this is required)")
        prompt = ""
        while not prompt:
            prompt = _ask("  > ", ask)
            if not prompt:
                out(f"  {RUN.NO_INTENT_MESSAGE}")
    else:
        out("  Anything you want to add? (optional, free text — press Enter to skip)")
        prompt = _ask("  > ", ask)

    models: dict[str, str] = {}
    top_k = 5
    try:
        reg = REG.load_registry()
        defaults = reg.role_table()
    except REG.RegistryError:
        reg, defaults = None, {}
    out("")
    exec_tag = defaults.get("executor", "(unresolved)")
    req_tag = defaults.get("requirements", "(unresolved)")
    out(f"  Models   executor: {exec_tag}")
    out(f"           planner : {req_tag}")
    if _ask("  [Enter to accept, 'm' to change] ", ask).lower().startswith("m") and reg:
        out(f"  Available: {', '.join(reg.keys())}")
        for role in ("executor", "requirements"):
            choice = _ask(f"  {role} model (Enter to keep): ", ask)
            if choice:
                if choice in reg:
                    models[role] = choice
                else:
                    out(f"  ✗ unknown model {choice!r} — keeping the default")

    raw_k = _ask(f"  Top-k hypotheses to test: {top_k}   [Enter to accept] ", ask)
    if raw_k:
        try:
            top_k = max(1, int(raw_k))
        except ValueError:
            out(f"  ✗ not a number — keeping {top_k}")

    title = next(t for _n, k, t, _b in _MODE_CHOICES if k == mode)
    out("")
    out(f"  Ready:  {title}  ·  {len(papers)} paper  ·  {len(datas)} dataset"
        + ("  ·  note attached" if prompt else ""))
    if not _ask("  Proceed? [Y/n] ", ask, default="y").lower().startswith("y"):
        out("  Cancelled.")
        return None

    return RUN.validate(mode, paper=papers, data=datas, prompt=prompt, models=models,
                        top_k=top_k)


# ── flags ────────────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    """Every wizard answer has a flag, so the same run is reproducible and batchable."""
    ap = argparse.ArgumentParser(
        prog="bioexec", description=BANNER,
        epilog="Run with no arguments for an interactive wizard.")
    ap.add_argument("--mode", choices=list(RUN.MODES),
                    help="paper | paper+data | data+prompt (inferred from inputs if omitted)")
    ap.add_argument("--paper", action="append", default=None, help="a paper (pdf/txt)")
    ap.add_argument("--supplement", action="append", default=None,
                    help="supplementary paper material (pdf/txt); repeat as needed")
    ap.add_argument("--data", action="append", default=None, help="your data file or folder")
    ap.add_argument("--prompt", default="",
                    help="free-text steer (modes 1-2) or the REQUIRED intent (mode 3)")
    ap.add_argument("--top-k", type=int, default=5, help="hypotheses to carry through")
    ap.add_argument("--backend", default="stub",
                    help="LLM backend for our agents: stub | openrouter | ollama | vllm | argo")
    for role in RUN.OVERRIDABLE_ROLES:
        ap.add_argument(f"--{role}-model", default=None, dest=f"{role}_model",
                        help=f"registry key serving the {role} (see models.yaml)")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--stamp", default=None,
                    help="fixed run stamp — reuse the SAME run dir across invocations to RESUME "
                         "(per-hypothesis checkpoints skip already-finished hypotheses)")
    ap.add_argument("--offline", action="store_true", help="no downloads; mirror must be warm")
    ap.add_argument("--quiet", action="store_true", help="write the trace but do not echo")
    ap.add_argument("--model", default=None,
                    help="ONE registry key for EVERY agent (generator, requirements, provider, "
                         "executor, summarizer). The sovereign default — e.g. "
                         "nemotron-super-120b-dgx. A specific --<role>-model still overrides it.")
    ap.add_argument("--model-profile", default=None, help="generator profile (e.g. dry_run)")
    ap.add_argument("--generator-config", default=None, help="generator config json")
    ap.add_argument("--method-policy", choices=("validated", "hybrid", "agentic"),
                    default=None,
                    help="analysis execution policy; also recorded through "
                         "BIOEXEC_METHOD_POLICY for downstream stages")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate and build the run folder, then stop before any model call")
    ap.add_argument("--list-models", action="store_true",
                    help="print the model registry and exit")
    return ap


def _models_from_args(args) -> dict[str, str]:
    """Resolve the per-role model map. `--model` sets every role at once (the sovereign default
    — no per-role footgun); a specific `--<role>-model` still wins for that one role."""
    catch_all = getattr(args, "model", None)
    out = {role: catch_all for role in RUN.OVERRIDABLE_ROLES} if catch_all else {}
    for role in RUN.OVERRIDABLE_ROLES:
        if getattr(args, f"{role}_model"):
            out[role] = getattr(args, f"{role}_model")
    return out


def _print_registry(out: Callable[[str], None] = print) -> int:
    try:
        reg = REG.load_registry()
    except REG.RegistryError as e:
        out(f"error: {e}")
        return 2
    out(f"{BANNER} — model registry ({reg.path})")
    out("")
    out(f"  {'role':<14} {'model key':<32} serves")
    for role, tag in reg.role_table().items():
        out(f"  {role:<14} {reg.role_key(role):<32} {tag}")
    out("")
    out(f"  {'key':<32} {'backend':<11} {'sovereign':<10} model")
    for key in reg.keys():
        s = reg.get(key)
        out(f"  {key:<32} {s.backend:<11} {'yes' if s.sovereign else 'NO':<10} {s.model}")
    out("")
    out("  sovereign=NO means the request leaves the trust boundary — a benchmark reference")
    out("  ceiling or a method-only planner, never a data-touching role in a sovereign run.")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)

    # Batch benchmarks must not rely only on inherited scheduler state for this scientific
    # condition. An explicit CLI value wins and is propagated to the existing downstream
    # policy gate before validation or any model call.
    if args.method_policy:
        os.environ["BIOEXEC_METHOD_POLICY"] = args.method_policy

    # SOVEREIGNTY MODEL — the boundary is DIRECTIONAL, not a blanket network ban:
    #
    #   ALLOWED   pulling PUBLIC artifacts inbound (Galaxy/IWC workflows, tool catalogs,
    #             reference annotation). The Provider is the only agent that may do this.
    #   FORBIDDEN sending PROPRIETARY content outbound — data files, and any request whose
    #             *query string* encodes the user's paper, hypotheses, or gene lists.
    #
    # Note the second clause is the subtle one: a fetch is still an outbound transmission.
    # `literature.search("<hypothesis-derived terms>")` leaks the research direction to the
    # remote index even though nothing is "uploaded". Generic pulls (list workflows) do not.
    # netguard still hard-blocks Generator/Requirements; only the Provider is exempt.
    if args.offline:
        os.environ["BIOEXEC_OFFLINE"] = "1"

    # Install the transport cache shim. Without this, literature.py's Europe PMC calls have
    # no cache to read from offline and degrade silently to zero citations. Pure passthrough
    # no-op unless BIOEXEC_CACHE is set; with BIOEXEC_HTTP_MODE=pinned an unstaged source
    # raises OfflineCacheMiss naming exactly what to warm, instead of failing quietly.
    # (Previously this was only wired into demo_pipeline.py, not the real CLI path.)
    if os.environ.get("BIOEXEC_CACHE"):
        from .. import http_cache
        http_cache.install()

    if args.list_models:
        return _print_registry()

    bare = not (args.paper or args.data or args.prompt or args.mode)
    if bare:
        if not is_interactive():
            print("error: no inputs given and this is not an interactive session.\n"
                  "       Supply --mode with the inputs it needs, or run in a terminal "
                  "for the wizard.", file=sys.stderr)
            return 2
        try:
            req = wizard()
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled.")
            return 130
        if req is None:
            return 0
        req.backend = args.backend
        req.out_dir = args.out_dir
        req.offline = args.offline
    else:
        try:
            req = RUN.validate(
                args.mode, paper=args.paper, supplement=args.supplement,
                data=args.data, prompt=args.prompt,
                models=_models_from_args(args), top_k=args.top_k, backend=args.backend,
                out_dir=args.out_dir, stamp=args.stamp, offline=args.offline, quiet=args.quiet,
                execute=True,   # the product ALWAYS runs the codegen executor — no bypass path
                model_profile=args.model_profile, generator_config=args.generator_config)
        except RUN.InvalidRequest as e:
            flag = f" ({e.flag})" if e.flag else ""
            print(f"error: {e}{flag}", file=sys.stderr)
            return 2

    # Proprietary-data deployment: lake, KG, DB tools, and Galaxy are required, not optional
    # attachments, for any real run. The stub backend is exempt — it's a deliberate,
    # deterministic, zero-dependency rehearsal (Phase-1 sanity check), not a real result.
    #
    # Checked HERE, after validation, because the gate is now MODE-AWARE and the mode is not
    # known before `RUN.validate` (it may be inferred from the inputs). This matches the
    # per-mode table in check.sh Stage 6: a `--mode paper` run reasons over a paper and the
    # KG, so refusing it for an unset $GALAXY_URL it will never call was a false blocker.
    # Every integration a mode DOES use is still hard-required; nothing is downgraded.
    if req.backend != "stub":
        # Preflight runs before modes._setup_llm(), so propagate the CLI's backend/model into
        # the environment that preflight probes.  Without this, `--backend ollama` was reported
        # as backend=stub and every real data+prompt run was rejected before it started.
        os.environ["EXECUTOR_LLM_BACKEND"] = req.backend
        selected = req.models.get("executor") or getattr(args, "model", None)
        if selected:
            os.environ["EXECUTOR_LLM"] = selected
        from . import preflight as PF
        _off = PF.critical_off(mode=req.mode)
        if _off:
            print(f"PREFLIGHT FAILED — required integration(s) not connected for "
                  f"--mode {req.mode}: {', '.join(_off)}", file=sys.stderr)
            print(PF.banner(mode=req.mode), file=sys.stderr)
            return 1

    try:
        run_dir = RUN.run(req.mode, paper=req.paper, data=req.data, prompt=req.prompt,
                          models=req.models, top_k=req.top_k, backend=req.backend,
                          out_dir=req.out_dir, stamp=req.stamp, offline=req.offline,
                          quiet=req.quiet, execute=req.execute, dry_run=args.dry_run, **req.extra)
    except RUN.InvalidRequest as e:
        flag = f" ({e.flag})" if e.flag else ""
        print(f"error: {e}{flag}", file=sys.stderr)
        return 2
    except NotImplementedError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except RUN.PipelineFailed as e:
        print(f"error: {e}", file=sys.stderr)
        return 4

    print("")
    print(f"  run folder : {run_dir}")
    print(f"  config     : {run_dir / 'input' / 'config.log'}")
    if (run_dir / "timing.log").exists():
        print(f"  timing     : {run_dir / 'timing.log'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
