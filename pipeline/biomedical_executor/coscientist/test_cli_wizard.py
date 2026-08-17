"""Contract for the entrypoint, the wizard and the flags (HYP-10, HYP-11, HYP-12).

The assertions that matter most are the refusals. A pipeline that starts under-specified does
not fail — it produces a confident answer to a question nobody asked, which is worse than an
error. So:

  * data with no paper and no prompt is REFUSED, with the exact wording the plan specifies;
  * a non-interactive session never prompts; it exits non-zero NAMING the missing flag;
  * a typo'd model key fails before any model is called, not twenty minutes in;
  * the wizard and the equivalent flags produce the SAME validated request — otherwise the
    two front doors drift and only one of them is ever tested.

And one sovereignty assertion: the data inventory handed onward carries schema and shape, and
never a value out of the user's file.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_cli_wizard
"""
from __future__ import annotations

import io
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from . import cli
from . import inventory as INV
from . import run as RUN


class _Answers:
    """Feeds scripted answers to the wizard and records what it printed."""

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.out: list[str] = []

    def ask(self, _prompt: str) -> str:
        if not self.answers:
            raise EOFError("wizard asked more questions than the script answers")
        return self.answers.pop(0)

    def say(self, msg: str = "") -> None:
        self.out.append(msg)

    @property
    def text(self) -> str:
        return "\n".join(self.out)


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    def raises_invalid(name, fn, *, flag: str = "", contains: str = ""):
        nonlocal failures, total
        total += 1
        try:
            fn()
            ok, why = False, "no exception"
        except RUN.InvalidRequest as e:
            ok = True
            why = f"flag={e.flag!r}"
            if flag and e.flag != flag:
                ok, why = False, f"named {e.flag!r}, expected {flag!r}"
            if contains and contains.lower() not in str(e).lower():
                ok, why = False, f"message lacked {contains!r}: {e}"
        except Exception as e:
            ok, why = False, f"{type(e).__name__}: {e}"
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} ({why})")

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_cli_"))
    paper = tmp / "paper.txt"
    paper.write_text("LDHC is ectopically expressed in melanoma.\n")
    data = tmp / "skcm_expression.tsv"
    data.write_text("gene\tTCGA-A1\tTCGA-A2\nLDHC\t7.31\t2.44\nBORIS\t0.10\t9.99\n")
    out_dir = str(tmp / "outputs")

    # ══ HYP-10 · validation happens BEFORE anything is paid for ═══════════════════════
    print("== HYP-10 · mode → required-input matrix ==")
    req = RUN.validate("paper", paper=str(paper))
    check("mode 1 accepts a paper alone", req.mode == "paper" and req.paper == [str(paper)])
    raises_invalid("mode 1 without a paper is refused",
                   lambda: RUN.validate("paper"), flag="--paper")

    req = RUN.validate("paper+data", paper=str(paper), data=str(data))
    check("mode 2 accepts paper + data", req.mode == "paper+data" and len(req.data) == 1)
    raises_invalid("mode 2 without data is refused",
                   lambda: RUN.validate("paper+data", paper=str(paper)), flag="--data")
    raises_invalid("mode 2 without a paper is refused",
                   lambda: RUN.validate("paper+data", data=str(data), prompt="why?"),
                   flag="--paper")

    req = RUN.validate("data+prompt", data=str(data), prompt="is LDHC linked to survival?")
    check("mode 3 accepts data + prompt", req.mode == "data+prompt" and req.prompt)

    print("\n== HYP-12 · intent is required — data alone is not a request ==")
    raises_invalid("data with no prompt and no paper is REFUSED",
                   lambda: RUN.validate("data+prompt", data=str(data)), flag="--prompt")
    err = None
    try:
        RUN.validate("data+prompt", data=str(data))
    except RUN.InvalidRequest as e:
        err = str(e)
    check("the refusal uses the exact specified wording", err == RUN.NO_INTENT_MESSAGE)
    check("  …which tells the user what to supply, not what went wrong internally",
          "question, hypothesis, or task" in (err or ""))
    raises_invalid("a whitespace-only prompt does not satisfy the intent rule",
                   lambda: RUN.validate("data+prompt", data=str(data), prompt="   "),
                   flag="--prompt")
    raises_invalid("mode inference also refuses data with no intent",
                   lambda: RUN.validate(None, data=str(data)), flag="--prompt")

    print("\n== HYP-10 · bad inputs fail before any model call ==")
    raises_invalid("an unknown mode is refused", lambda: RUN.validate("discover"), flag="--mode")
    raises_invalid("a nonexistent paper is refused",
                   lambda: RUN.validate("paper", paper=str(tmp / "ghost.pdf")), flag="--paper")
    raises_invalid("a nonexistent data file is refused",
                   lambda: RUN.validate("data+prompt", data=str(tmp / "ghost.tsv"), prompt="q"),
                   flag="--data")
    raises_invalid("top-k below 1 is refused",
                   lambda: RUN.validate("paper", paper=str(paper), top_k=0), flag="--top-k")
    raises_invalid("a typo'd model key is caught up front, not mid-run",
                   lambda: RUN.validate("paper", paper=str(paper),
                                        models={"executor": "qwen2.5-32b-vlmm"}),
                   flag="--executor-model", contains="unknown model")
    raises_invalid("an unknown ROLE is refused",
                   lambda: RUN.validate("paper", paper=str(paper), models={"chef": "stub"}),
                   flag="--chef-model")
    check("a valid model key passes validation",
          RUN.validate("paper", paper=str(paper),
                       models={"executor": "stub"}).models == {"executor": "stub"})

    print("\n== HYP-10 · mode inference and aliases ==")
    check("paper alone infers mode 1", RUN.validate(None, paper=str(paper)).mode == "paper")
    check("paper + data infers mode 2",
          RUN.validate(None, paper=str(paper), data=str(data)).mode == "paper+data")
    check("data + prompt infers mode 3",
          RUN.validate(None, data=str(data), prompt="q").mode == "data+prompt")
    check("numeric alias '2' works (the wizard's own answer)",
          RUN.validate("2", paper=str(paper), data=str(data)).mode == "paper+data")
    check("underscore alias works", RUN.validate("paper_data", paper=str(paper),
                                                 data=str(data)).mode == "paper+data")
    raises_invalid("no inputs at all is refused", lambda: RUN.validate(None), flag="--paper")

    # ══ HYP-10 · run() builds a self-describing folder ════════════════════════════════
    print("\n== HYP-10 · run() produces a run folder ==")
    root = RUN.run("paper", paper=str(paper), out_dir=out_dir, stamp="260722_1500",
                   dry_run=True)
    check("run() returns the run directory", root.exists() and root.is_dir())
    check("the folder is namespaced by mode", root.parent.name == "paper")
    check("the input was copied in, not referenced", (root / "input" / "paper.txt").exists())
    check("config.log was written before any model call",
          (root / "input" / "config.log").exists())
    cfg = (root / "input" / "config.log").read_text()
    check("config.log records the mode", "paper" in cfg)
    check("config.log pins the resolved model per role", "executor" in cfg)
    check("config.log carries the re-run command", "bioexec --mode paper" in cfg)

    root2 = RUN.run("data+prompt", data=str(data), prompt="is LDHC linked to survival?",
                    out_dir=out_dir, stamp="260722_1501", dry_run=True)
    check("the prompt is persisted as an input",
          (root2 / "input" / "prompt.txt").read_text() == "is LDHC linked to survival?")
    check("a data inventory is written alongside",
          (root2 / "input" / "data_inventory.log").exists())

    print("\n== sovereignty · the inventory carries schema, never values ==")
    inv_text = (root2 / "input" / "data_inventory.log").read_text()
    check("column names ARE carried (a plan needs them)", "TCGA-A1" in inv_text)
    check("the shape is carried", "rows" in inv_text and "columns" in inv_text)
    check("NO measurement from the file appears", "7.31" not in inv_text
          and "2.44" not in inv_text and "9.99" not in inv_text)
    invs = INV.describe_all([str(data)])
    check("the same holds for the block handed to Requirements",
          "7.31" not in INV.schema_only_block(invs))
    check("Inventory has no field that could hold a cell value",
          not any(k.startswith("sample") or k in ("values", "head", "preview")
                  for k in invs[0].to_dict()))

    print("\n== inventory · shapes are read correctly ==")
    check("tabular rows exclude the header", invs[0].rows == 2)
    check("tabular columns counted", invs[0].columns == 3)
    check("delimiter sniffed", invs[0].delimiter == "\t")
    check("one-line summary is wizard-ready", "tabular" in invs[0].one_line()
          and "2 × 3" in invs[0].one_line())
    vcf = tmp / "v.vcf"
    vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\n"
                   "chr1\t100\t.\tA\tT\nchr2\t200\t.\tG\tC\n")
    vinv = INV.describe(vcf)
    check("a VCF is recognised and its variants counted",
          vinv.kind == "vcf" and vinv.rows == 2)
    gct = tmp / "g.gct"
    gct.write_text("#1.2\n3\t2\nName\tDescription\tS1\tS2\nA\ta\t1\t2\n")
    ginv = INV.describe(gct)
    check("a GCT's real header is found past its 2 metadata lines (the classic mis-parse)",
          ginv.columns == 4 and ginv.rows == 1)
    check("a missing file is a reportable state, not an exception",
          INV.describe(tmp / "nope.tsv").kind == "missing")
    check("a folder is described by its contents",
          INV.describe(tmp).kind == "folder")

    # `.txt` is used for BOTH papers and matrices, so it is decided by content. Guessing from
    # the suffix reports a paper as a 1-column table — the mis-parse the echo exists to catch.
    check("a .txt paper is a document, not a 1-column table",
          INV.describe(paper).kind == "document")
    txt_matrix = tmp / "expr.txt"
    txt_matrix.write_text("gene\tS1\tS2\nA\t1\t2\nB\t3\t4\n")
    tinv = INV.describe(txt_matrix)
    check("a .txt matrix IS read as tabular",
          tinv.kind == "tabular" and tinv.columns == 3 and tinv.rows == 2)
    prose = tmp / "prose.txt"
    prose.write_text("LDHC, a testis-restricted gene, is expressed in melanoma.\n"
                     "This was reported in several cohorts.\n")
    check("prose with commas is NOT mistaken for a table",
          INV.describe(prose).kind == "document")

    # ══ HYP-11 · the wizard ═══════════════════════════════════════════════════════════
    print("\n== HYP-11 · the wizard walks a complete request ==")
    a = _Answers(["2", str(paper), str(data), "focus on melanoma", "", "", "y"])
    req = cli.wizard(ask=a.ask, out=a.say)
    check("wizard returns a validated request", isinstance(req, RUN.RunRequest))
    check("  …with the chosen mode", req.mode == "paper+data")
    check("  …the paper", req.paper == [str(paper)])
    check("  …the data", req.data == [str(data)])
    check("  …and the free-text steer", req.prompt == "focus on melanoma")
    check("the wizard ECHOES the parsed inventory so a mis-parse is caught in one second",
          "2 × 3" in a.text and "tabular" in a.text)
    check("  …and the paper it read", "document" in a.text or "paper.txt" in a.text)
    check("the mode menu is shown", "Paper + Data" in a.text)
    check("the resolved models are shown before proceeding", "executor:" in a.text)
    check("a confirmation summary precedes the run", "Ready:" in a.text)

    print("\n== HYP-11 · the wizard validates as it goes ==")
    a = _Answers(["9", "banana", "1", str(paper), "", "", "", "y"])
    req = cli.wizard(ask=a.ask, out=a.say)
    check("an invalid mode answer re-asks rather than failing", req is not None)
    check("  …and says what is acceptable", "1, 2 or 3" in a.text)
    check("  …and mode 1 only asks for a paper", req.mode == "paper" and req.data == [])

    a = _Answers(["1", str(tmp / "ghost.pdf"), str(paper), "", "", "", "y"])
    req = cli.wizard(ask=a.ask, out=a.say)
    check("a nonexistent path is rejected AT ENTRY and re-asked", req is not None)
    check("  …naming the bad path", "not found" in a.text)

    print("\n== HYP-11 · mode 3 forces intent, modes 1-2 do not ==")
    a = _Answers(["3", str(data), "", "  ", "what drives resistance?", "", "", "y"])
    req = cli.wizard(ask=a.ask, out=a.say)
    check("an empty prompt in mode 3 is re-asked until given",
          req is not None and req.prompt == "what drives resistance?")
    check("  …with the specified refusal wording", RUN.NO_INTENT_MESSAGE in a.text)
    a = _Answers(["1", str(paper), "", "", "", "y"])
    req = cli.wizard(ask=a.ask, out=a.say)
    check("mode 1 accepts an empty prompt (it is only a steer)", req.prompt == "")

    print("\n== HYP-11 · model and top-k overrides ==")
    a = _Answers(["1", str(paper), "", "m", "stub", "", "3", "y"])
    req = cli.wizard(ask=a.ask, out=a.say)
    check("'m' opens model selection", req.models.get("executor") == "stub")
    check("  …and lists the available keys", "Available:" in a.text)
    check("top-k is overridable inline", req.top_k == 3)
    a = _Answers(["1", str(paper), "", "m", "not-a-key", "", "", "y"])
    req = cli.wizard(ask=a.ask, out=a.say)
    check("an unknown model in the wizard keeps the default rather than failing later",
          req.models == {} and "unknown model" in a.text)
    a = _Answers(["1", str(paper), "", "", "abc", "y"])
    req = cli.wizard(ask=a.ask, out=a.say)
    check("a non-numeric top-k keeps the default", req.top_k == 5)

    a = _Answers(["1", str(paper), "", "", "", "n"])
    check("declining at the confirmation returns nothing",
          cli.wizard(ask=a.ask, out=a.say) is None)

    # ══ HYP-12 · wizard and flags agree ═══════════════════════════════════════════════
    print("\n== HYP-12 · flags mirror the wizard exactly ==")
    a = _Answers(["2", str(paper), str(data), "focus on melanoma", "", "4", "y"])
    from_wizard = cli.wizard(ask=a.ask, out=a.say)
    args = cli.build_parser().parse_args(
        ["--mode", "paper+data", "--paper", str(paper), "--data", str(data),
         "--prompt", "focus on melanoma", "--top-k", "4"])
    from_flags = RUN.validate(args.mode, paper=args.paper, data=args.data,
                              prompt=args.prompt, models=cli._models_from_args(args),
                              top_k=args.top_k)
    check("same mode", from_wizard.mode == from_flags.mode)
    check("same paper", from_wizard.paper == from_flags.paper)
    check("same data", from_wizard.data == from_flags.data)
    check("same prompt", from_wizard.prompt == from_flags.prompt)
    check("same top-k", from_wizard.top_k == from_flags.top_k)
    check("the re-run command round-trips through the flags",
          from_wizard.command() == from_flags.command())
    check("every overridable role has a flag",
          all(hasattr(args, f"{r}_model") for r in RUN.OVERRIDABLE_ROLES))

    print("\n== HYP-12 · non-interactive sessions never prompt ==")
    err = io.StringIO()
    with redirect_stderr(err):
        code = cli.main([])
    check("bare invocation with no tty exits non-zero", code == 2)
    check("  …explaining that it is not interactive", "not an interactive session" in err.getvalue())
    check("  …and does NOT hang waiting for input (this test returned)", True)

    err = io.StringIO()
    with redirect_stderr(err):
        code = cli.main(["--mode", "paper+data", "--paper", str(paper)])
    check("a missing required flag exits non-zero", code == 2)
    check("  …naming the specific missing flag", "--data" in err.getvalue())

    err = io.StringIO()
    with redirect_stderr(err):
        code = cli.main(["--mode", "data+prompt", "--data", str(data)])
    check("data with no prompt is refused at the CLI", code == 2)
    check("  …with the specified wording", RUN.NO_INTENT_MESSAGE in err.getvalue())

    err = io.StringIO()
    with redirect_stderr(err):
        code = cli.main(["--mode", "paper", "--paper", str(paper),
                         "--executor-model", "nope-not-a-key"])
    check("a typo'd model flag exits non-zero before any model call", code == 2)
    check("  …listing the known keys", "Known keys" in err.getvalue())

    print("\n== modes 2 and 3 now run end to end (HYP-25/26/27) ==")
    # mode 2 (Paper+Data) runs the step-1 anchor + generation; a stub/offline run must complete
    # cleanly (exit 0), not raise NotImplementedError as it did before these tickets.
    out = io.StringIO()
    with redirect_stdout(out):
        code = cli.main(["--mode", "paper+data", "--paper", str(paper), "--data", str(data),
                         "--out-dir", out_dir, "--backend", "stub", "--quiet"])
    check("mode 2 completes (exit 0), no longer NotImplementedError", code == 0)
    check("  …and produces a run folder", "run folder" in out.getvalue())
    out = io.StringIO()
    with redirect_stdout(out):
        code = cli.main(["--mode", "data+prompt", "--data", str(data),
                         "--prompt", "Is LDHC associated with survival here?",
                         "--out-dir", out_dir, "--backend", "stub", "--quiet"])
    check("mode 3 completes (exit 0)", code == 0 and "run folder" in out.getvalue())

    print("\n== CLI plumbing ==")
    out = io.StringIO()
    with redirect_stdout(out):
        code = cli.main(["--list-models"])
    listing = out.getvalue()
    check("--list-models exits clean", code == 0)
    check("  …shows the role table", "executor" in listing)
    check("  …shows every registry key", "qwen2.5-32b-vllm" in listing)
    check("  …and flags which models leave the trust boundary", "sovereign" in listing)

    out = io.StringIO()
    with redirect_stdout(out):
        code = cli.main(["--mode", "paper", "--paper", str(paper),
                         "--out-dir", out_dir, "--dry-run"])
    check("a dry run exits clean", code == 0)
    check("  …and reports where the run folder is", "run folder" in out.getvalue())

    # ══ --model catch-all · one flag serves every agent, --<role>-model still overrides ═══
    print("\n== --model · one sovereign key for all agents (no per-role footgun) ==")
    a1 = cli.build_parser().parse_args(
        ["--mode", "paper", "--paper", str(paper), "--backend", "ollama",
         "--model", "nemotron-super-120b-dgx"])
    m1 = cli._models_from_args(a1)
    check("--model populates EVERY overridable role",
          sorted(m1) == sorted(RUN.OVERRIDABLE_ROLES))
    check("  …all pointed at the one key", set(m1.values()) == {"nemotron-super-120b-dgx"})
    a2 = cli.build_parser().parse_args(
        ["--mode", "paper", "--paper", str(paper), "--backend", "ollama",
         "--model", "nemotron-super-120b-dgx", "--executor-model", "qwen2.5-coder-32b-dgx"])
    m2 = cli._models_from_args(a2)
    check("a specific --<role>-model overrides --model for that role only",
          m2["executor"] == "qwen2.5-coder-32b-dgx"
          and m2["requirements"] == "nemotron-super-120b-dgx")

    # ══ No SILENT dry-run generator on a real backend (the live-run trap) ════════════════
    print("\n== guard · a real backend must not silently run the stub generator ==")
    try:
        RUN.validate("paper", paper=str(paper), backend="ollama",
                     models={"executor": "nemotron-super-120b-dgx"})
        check("real backend without a generator config RAISES", False)
    except RUN.InvalidRequest as e:
        check("real backend without a generator config RAISES", e.flag == "--generator-config")
    check("stub backend still runs (the rehearsal path)",
          RUN.validate("paper", paper=str(paper), backend="stub").backend == "stub")
    check("explicit --model-profile dry_run is still allowed on a real backend",
          RUN.validate("paper", paper=str(paper), backend="ollama",
                       model_profile="dry_run").backend == "ollama")
    check("a real backend WITH a generator config is allowed",
          RUN.validate("paper", paper=str(paper), backend="ollama",
                       generator_config="cfg.json",
                       model_profile="local_nvidia_nemotron").backend == "ollama")

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
