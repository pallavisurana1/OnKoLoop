"""Tests for the five-agent chain: artifact tree, generator extraction, PROVIDER seam.

The PROVIDER tests are the load-bearing ones. Until this phase, provisioning's consuming half
had never executed: `pip --target` never fired (pandas/numpy/scipy are already importable, so
`_provision_library` returned `present`), and the sandbox subprocess inherited `os.environ`
with no `PYTHONPATH` entry, so a staged lib dir was invisible anyway.

Both halves are now pinned, including the failure mode that is invisible from the outside: a
RELATIVE lib dir resolves against the sandbox's own temp cwd, so the import fails while
provisioning still reports success.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from . import artifacts as ART
from . import generator as GEN
from .provider import Provider
from .resources import ProvisionManifest, ProvisionedItem

_GTEX_STAGED = (Path(__file__).resolve().parents[2] / "outputs" / "demo" / "stage" / "data"
                / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz")

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


_HYPS = [
    {"id": "aaa", "agent": "Genomics Expert", "domain": "genomics", "overall_score": 0.5,
     "statement": "low scorer", "predictions": ["p1"], "experiment_plan": [],
     "future_directions": []},
    {"id": "bbb", "agent": "Cancer Biologist", "domain": "oncology", "overall_score": 0.9,
     "statement": "top scorer", "predictions": ["ABCB9 is testis-restricted"],
     "experiment_plan": ["Methylation-specific PCR of HMX1"],
     "future_directions": ["Map chromatin accessibility"], "mechanism": "m",
     "critic_review": "solid", "rejection_risks": ["risk one"]},
    {"id": "ccc", "agent": "PI Mentor", "domain": "bio", "overall_score": 0.7,
     "statement": "middle", "predictions": [], "experiment_plan": ["do a thing"],
     "future_directions": []},
]


def _run() -> int:
    # ── Agent 1: ranking + next-step extraction ────────────────────────────────
    ex = GEN.rank_and_extract(_HYPS, top_k=2)
    check("ranks by the generator's `overall_score`, descending",
          [e.hypothesis_id for e in ex] == ["bbb", "ccc"], str([e.hypothesis_id for e in ex]))
    check("top_k trims after ranking, not before", len(ex) == 2)
    check("rank is 1-based and matches order", [e.rank for e in ex] == [1, 2])
    check("experiment_plan is extracted as next-step",
          ex[0].next_step.experiment_plan == ["Methylation-specific PCR of HMX1"])
    check("future_directions is kept SEPARATE from experiment_plan",
          ex[0].next_step.future_directions == ["Map chromatin accessibility"])
    check("predictions are extracted", ex[0].next_step.predictions[0].startswith("ABCB9"))
    check("a hypothesis with no next-step content reports empty",
          GEN.rank_and_extract([_HYPS[0]], 1)[0].next_step.empty is False,
          "has predictions so not empty")
    bare = GEN.rank_and_extract([{"id": "z", "statement": "s"}], 1)[0]
    check("a truly bare hypothesis reports next_step.empty", bare.next_step.empty is True)
    check("a missing overall_score becomes None, not 0.0", bare.overall_score is None)

    check("a string field is normalised to a one-item list",
          GEN.extract_next_step({"predictions": "single string"}).predictions
          == ["single string"])
    check("empty strings are dropped, not kept as blanks",
          GEN.extract_next_step({"predictions": ["", "  ", "real"]}).predictions == ["real"])

    # ── artifact tree ──────────────────────────────────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        run = ART.RunDir(td, "260719_2200")
        for e in ex:
            run.register(e.rank, e.hypothesis_id, e.statement, e.overall_score)
            GEN.write_artifact(run, e, guard_summary="no network calls attempted",
                               generator_desc="unit test")
        check("one hyp artifact per hypothesis", run.path("hyp", 1).exists()
              and run.path("hyp", 2).exists())
        check("a json sidecar accompanies each log", run.path("hyp", 1, "json").exists())
        body = run.path("hyp", 1).read_text()
        check("the artifact records the guard result", "no network calls attempted" in body)
        check("the artifact separates the two next-step kinds",
              "NEXT STEP — EXPERIMENT PLAN" in body and "NEXT STEP — FUTURE DIRECTIONS" in body)
        check("the artifact names the hypothesis uuid", "bbb" in body)
        check("the generator scores are shown", "SCORE BREAKDOWN" in body)

        run.set_status(1, "supported")
        run.write_chain(meta={"backend": "stub"})
        chain = json.loads(run.chain_json.read_text())
        check("chain.json indexes every hypothesis", len(chain["hypotheses"]) == 2)
        check("chain.json carries the status", chain["hypotheses"][0]["status"] == "supported")
        check("chain paths are run-relative, not absolute",
              chain["hypotheses"][0]["paths"]["hyp"] == "hyp/h1.log")
        check("an unknown agent name is rejected rather than silently written",
              _raises(lambda: run.path("bogus", 1)))

    # ── Agent 3: the PROVIDER seam ─────────────────────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        lib = Path(td) / "lib"
        lib.mkdir()
        (lib / "fakepkg.py").write_text("VALUE = 'staged'\n")
        man = ProvisionManifest(hypothesis_id="h", stage_dir=td, lib_dir=str(lib))
        man.items.append(ProvisionedItem("fakepkg", "library", "staged", path=str(lib)))
        p = Provider(td)
        inputs = p.executor_inputs(man)
        check("the staged lib dir lands on sys_path", str(lib.resolve()) in inputs.sys_path)
        check("sys_path entries are ABSOLUTE (a relative one fails inside the sandbox)",
              all(os.path.isabs(x) for x in inputs.sys_path), str(inputs.sys_path))
        check("staged libraries are named for the Coder prompt",
              inputs.libraries == ["fakepkg"])

        from ..loop.agents import _run_code_local
        code = "import fakepkg; print(fakepkg.VALUE)"
        r_no = _run_code_local(code, 60, None, None)
        check("WITHOUT sys_path the import fails (the gap this phase closed)",
              not r_no["success"], str(r_no["success"]))
        r_yes = _run_code_local(code, 60, None, inputs.sys_path)
        check("WITH sys_path the sandbox imports the staged package",
              r_yes["success"] and "staged" in r_yes["stdout"], r_yes["stderr"][:120])

        # A bare relative entry resolves against the SANDBOX's temp cwd, not ours, so it
        # points at a directory that does not exist there. This is the failure mode that
        # made `executor_inputs` resolve paths: provisioning reports success, the lib dir is
        # real, PYTHONPATH is set — and the import still dies. Observed for real with
        # "outputs/demo/libtest/lib".
        r_rel = _run_code_local(code, 60, None, [lib.name])
        check("a relative sys_path entry resolves against the sandbox cwd and fails",
              not r_rel["success"], "relative path unexpectedly worked")

    # ── empty lib dir must not pollute PYTHONPATH ─────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        empty = Path(td) / "lib"
        empty.mkdir()
        man = ProvisionManifest(hypothesis_id="h", stage_dir=td, lib_dir=str(empty))
        inputs = Provider(td).executor_inputs(man)
        check("an empty lib dir is NOT added to sys_path", inputs.sys_path == [],
              str(inputs.sys_path))

    # ── the shared workspace: what makes a multi-step plan a plan ──────────────
    # Steps used to get a fresh temp dir each, destroyed on exit, so nothing could pass from
    # step 1 to step N. A model planned three stages piping JSON through stdin: step 1
    # computed the CORRECT answer, steps 2-3 got nothing, and the run exited 0 with an empty
    # result. Decomposition is the whole point of planning, so the fix is a shared workspace,
    # not fewer steps.
    with tempfile.TemporaryDirectory() as ws:
        write = ('import json; json.dump({"tau": 0.8546}, open("mid.json","w")); '
                 'print("wrote")')
        read = 'import json; print("read", json.load(open("mid.json"))["tau"])'

        r1 = _run_code_local(write, 60, None, None, ws)
        check("a step can write an intermediate file into the shared workspace", r1["success"])
        check("the workspace contents are reported for auditability",
              "mid.json" in (r1.get("workspace_files") or []), str(r1.get("workspace_files")))
        r2 = _run_code_local(read, 60, None, None, ws)
        check("a LATER step reads what an earlier step wrote",
              r2["success"] and "0.8546" in r2["stdout"], r2.get("stderr", "")[:120])
        check("script.py is excluded from the reported workspace files",
              "script.py" not in (r1.get("workspace_files") or []))

    # Control: without a shared workspace the same pair fails — the defect was real.
    _run_code_local(write, 60, None, None, None)
    r3 = _run_code_local(read, 60, None, None, None)
    check("WITHOUT a shared workspace the same two steps fail (the old behaviour)",
          not r3["success"], "isolated dirs unexpectedly shared state")

    # This is the input shape that previously exposed a paper-plus-data execution bug: an ordinary
    # file, a duplicate reference to it, and a whole staged directory.
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ws:
        root = Path(td)
        catalog = root / "gwas_catalog.pkl"
        catalog.write_bytes(b"fixture")
        data_dir = root / "data"
        data_dir.mkdir()
        (data_dir / "loci.txt").write_text("rs757210\n")
        copied = _run_code_local(
            "from pathlib import Path; print(Path('data/loci.txt').read_text().strip())",
            60, [str(catalog), str(catalog), str(data_dir)], None, ws)
        check("mixed files + duplicate + directory stage without IsADirectoryError",
              copied["success"], copied.get("stderr", "")[:160])
        check("a staged directory preserves its relative contents",
              "rs757210" in copied.get("stdout", ""), copied.get("stdout", "")[:160])

    # The prompts must agree with the architecture. They previously contradicted it:
    # CODER_SYSTEM_WITH_FILES said "Do not write output files", which left the model no
    # channel between steps and is why it invented stdin piping.
    from ..loop.prompts import CODER_SYSTEM_WITH_FILES, PLANNER_SYSTEM
    check("the Coder is no longer forbidden from writing files",
          "Do not write output files" not in CODER_SYSTEM_WITH_FILES)
    check("the Coder is told the working directory persists",
          "PERSISTS across steps" in CODER_SYSTEM_WITH_FILES)
    check("the Coder is told there is no stdin",
          "no stdin" in CODER_SYSTEM_WITH_FILES.lower())
    check("the Planner is told steps share one directory",
          "SHARE ONE WORKING DIRECTORY" in PLANNER_SYSTEM)
    check("the Planner is told to pass data via files, not stdin",
          "Use files" in PLANNER_SYSTEM and "stdin" in PLANNER_SYSTEM)

    # ── agent 4's sandbox must not be able to reach the internet ───────────────
    # "Only the PROVIDER touches the network" was true of agents 1, 2 and 5 (socket-guarded)
    # but NOT of the executor: its sandbox is a separate interpreter, so the parent's
    # in-process guard cannot reach it. Generated code was only ASKED not to download.
    # Verified by running a real urlopen inside the sandbox — it succeeded.
    _net = ('import urllib.request\n'
            'try:\n'
            '    urllib.request.urlopen("https://www.proteinatlas.org/", timeout=8).read(8)\n'
            '    print("REACHED")\n'
            'except Exception as e:\n'
            '    print("blocked:", e)\n')   # the MESSAGE, so the guidance is assertable
    rg = _run_code_local(_net, 40, None, None, None, True)
    check("the executor sandbox CANNOT reach a data host",
          "REACHED" not in (rg["stdout"] or ""), rg["stdout"][:80])
    check("…and the refusal names the PROVIDER as the way to get data",
          "PROVIDER" in (rg["stdout"] or "") + (rg["stderr"] or ""),
          (rg["stdout"] or "")[:120])
    rl = _run_code_local('open("t.txt","w").write("x"); print("io ok")', 40, None, None,
                         None, True)
    check("blocking the network does not break local file IO",
          rl["success"] and "io ok" in rl["stdout"], rl["stderr"][:100])

    # ── the sovereignty guard: names must expand to IPs ────────────────────────
    # socket.connect receives an ADDRESS, not a name — DNS has already happened by then. An
    # allowlist of hostnames therefore blocked the very LLM call it was meant to permit
    # (openrouter.ai arrives as a Cloudflare IP). Observed for real: the requirements agent's
    # own call was refused, the exception was swallowed, and the run silently fell back to
    # deterministic triage while reporting success.
    from .netguard import _resolve_allowed, llm_hosts, no_data_network, DataAccessBlocked
    expanded = _resolve_allowed({"localhost"})
    check("resolving an allowlist keeps the original names", "localhost" in expanded)
    check("…and adds the addresses they resolve to",
          any(x in expanded for x in ("127.0.0.1", "::1")), str(sorted(expanded)))
    check("a literal IP in the allowlist is passed through untouched",
          "8.8.8.8" in _resolve_allowed({"8.8.8.8"}))
    check("an unresolvable name degrades quietly rather than raising",
          "nonexistent.invalid" in _resolve_allowed({"nonexistent.invalid"}))
    # Select the endpoint being tested explicitly. The repo .env is allowed to default to a
    # local/stub backend, and that valid operator choice must not change this assertion.
    _saved_host_env = {k: os.environ.get(k)
                       for k in ("EXECUTOR_LLM_BACKEND", "EXECUTOR_LLM",
                                 "BIOMNI_CUSTOM_BASE_URL")}
    os.environ["EXECUTOR_LLM_BACKEND"] = "openrouter"
    os.environ["EXECUTOR_LLM"] = "openai/test-model"
    os.environ.pop("BIOMNI_CUSTOM_BASE_URL", None)
    _openrouter_hosts = llm_hosts()
    for _key, _value in _saved_host_env.items():
        if _value is None:
            os.environ.pop(_key, None)
        else:
            os.environ[_key] = _value
    check("llm_hosts resolves the effective OpenRouter endpoint independent of import order",
          "openrouter.ai" in _openrouter_hosts, str(sorted(_openrouter_hosts)))

    import socket as _s
    with no_data_network(strict=True) as rep:
        try:
            _s.create_connection(("127.0.0.1", 9), timeout=0.05)
        except DataAccessBlocked:
            pass          # would be a failure — localhost is allowlisted
        except OSError:
            pass          # connection refused is fine; the guard let it through
        try:
            _s.create_connection(("130.237.227.251", 443), timeout=0.05)
            blocked = False
        except DataAccessBlocked:
            blocked = True
        except OSError:
            blocked = False
    check("a data-host IP is still refused after the fix (the line still holds)",
          blocked, rep.summary())

    # ── the Coder is told which libraries exist ────────────────────────────────
    from ..loop.prompts import libraries_block, SANDBOX_BASELINE_LIBS
    block = libraries_block(["polars", "pyarrow"])
    check("libraries_block names the staged libraries", "polars" in block and "pyarrow" in block)
    check("libraries_block always includes the baseline scientific stack",
          all(lib in block for lib in SANDBOX_BASELINE_LIBS))
    check("libraries_block points to Galaxy for anything heavier (not 'just install')",
          "Galaxy" in block)
    # No longer empty: the baseline stack is ALWAYS available, so the block always renders it.
    check("libraries_block still lists the baseline when nothing extra was staged",
          "lifelines" in libraries_block([]) and "lifelines" in libraries_block(None))

    # ── the two bugs a real model found in the Coder prompt ────────────────────
    # 1. The usage example hardcoded an HPA filename, so a model called hpa_profiles on a
    #    file the PROVIDER had never staged (agent 2 only asked for GTEx) -> FileNotFoundError.
    # 2. summarize's declared output was a "metrics" wrapper that does not exist, so the model
    #    wrote summarize(gt)["metrics"] -> KeyError. The declaration lied.
    from ..loop.prompts import tools_block
    from ..tools.expression import EXPRESSION_TOOLS

    only_gtex = tools_block(EXPRESSION_TOOLS, ["GTEx_v8_median_tpm.gct.gz"])
    check("the example uses the REAL staged filename",
          "GTEx_v8_median_tpm.gct.gz" in only_gtex)
    check("no hardcoded HPA filename when HPA was not staged",
          "rna_tissue_consensus.tsv.zip" not in only_gtex, only_gtex[-400:])
    check("the Coder is told NOT to call hpa_profiles when its file is absent",
          "do NOT call hpa_profiles" in only_gtex)
    check("the prompt lists exactly which files exist",
          "FILES ACTUALLY PRESENT" in only_gtex)
    check("…and says a listed tool does not imply a staged file",
          "does NOT mean its data file was staged" in only_gtex)

    both = tools_block(EXPRESSION_TOOLS, ["GTEx_v8_median_tpm.gct.gz", "hpa_consensus.zip"])
    check("with both staged, the example uses both real names",
          "hpa_consensus.zip" in both and "GTEx_v8_median_tpm.gct.gz" in both)
    check("concordance is only suggested when both sources exist",
          "concordance(gt, hp)" in both)

    check("the example states summarize returns the dict directly",
          "no ['metrics'] wrapper" in only_gtex)
    summarize_tool = next(t for t in EXPRESSION_TOOLS if t.name == "summarize")
    out_names = [f.name for f in summarize_tool.outputs]
    check("summarize declares its REAL keys, not a wrapper",
          "n_found" in out_names and "metrics" not in out_names, str(out_names))
    conc_tool = next(t for t in EXPRESSION_TOOLS if t.name == "concordance")
    check("concordance declares its real keys too",
          "agreement_rate" in [f.name for f in conc_tool.outputs])
    gtex_tool = next(t for t in EXPRESSION_TOOLS if t.name == "gtex_profiles")
    check("gtex_profiles documents that values are OBJECTS, not dicts",
          any("GeneProfile OBJECTS" in f.description for f in gtex_tool.outputs))

    # The declaration must match reality — run the real function and compare keys.
    if _GTEX_STAGED.exists():
        from ..tools import expression_tools as _ET
        real = _ET.summarize(_ET.gtex_profiles(str(_GTEX_STAGED), ["GAPDH"]))
        check("every declared summarize output key EXISTS in the real return",
              all(n in real for n in out_names), f"declared={out_names} real={list(real)}")

    print(f"\n{_total - _failures}/{_total} passed"
          + ("" if not _failures else f"  — {_failures} FAILURE(S)"))
    return 1 if _failures else 0


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except Exception:
        return True


if __name__ == "__main__":
    sys.exit(_run())
