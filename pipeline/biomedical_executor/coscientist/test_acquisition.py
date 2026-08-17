"""Contract for the acquisition codegen loop (Provider v3, part 2). No live model — an async
stub `runner` stands in for loop.runner.run and simulates the generated code by writing a
table into the caller-owned workspace. That exercises the real task-building, output-recovery,
and verify-gating without paying for the 120B (whose codegen is validated live on the DGX).

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_acquisition
"""
from __future__ import annotations

import gzip
import sys
import tempfile
from pathlib import Path

from . import acquisition as A
from . import verify as V


class _Req:
    def __init__(self, statement="", testable_claim="", genes=None):
        self.statement = statement
        self.testable_claim = testable_claim
        self.genes = genes or []
        self.analysis_plan = []
        self.items = []
        self.data_gap = ""
        self.rationale = ""


def _transcript_matrix(target="ENST00000456328", n=40) -> str:
    hdr = "sample\tTCGA-01\tTCGA-02\tTCGA-03"
    rows = [f"{target}.5\t1.1\t2.2\t3.3"]
    for i in range(n):
        rows.append(f"ENST{900000 + i:06d}.2\t0.{i}\t1.{i}\t2.{i}")
    return "\n".join([hdr, *rows]) + "\n"


def _make_stub_runner(output_text: str | None, out_name: str = A.OUT_NAME, raise_exc=None):
    """Return an async runner that writes `output_text` to workspace_dir/out_name (unless None),
    mimicking a codegen loop, then returns a dummy log path."""
    async def _runner(task, *, files=None, model=None, timeout=None, max_code_retries=None,
                      local=None, sys_path=None, libraries=None, workspace_dir=None, **kw):
        if raise_exc is not None:
            raise raise_exc
        wd = Path(workspace_dir)
        wd.mkdir(parents=True, exist_ok=True)
        if output_text is not None:
            (wd / out_name).write_text(output_text)
        log_path = wd / "acq.log"
        log_path.write_text(f"RUN\nTask: {task[:80]}\n{A.MANIFEST_MARK} "
                            '{"path": "%s", "n_rows": 1, "columns": ["sample"]}\n' % out_name)
        return log_path
    return _runner


def _run() -> int:
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = Path(tempfile.mkdtemp(prefix="acq_test_"))
    req = _Req(testable_claim="ABCB9 isoform ENST00000456328 correlates with overall survival in GBM",
               genes=["ABCB9"])
    targets = V.extract_targets(req)

    # ══ shaping_needed ═════════════════════════════════════════════════════════════
    print("== shaping_needed ==")
    check("big file needs shaping", A.shaping_needed([("m.gz", A.BIG_BYTES + 1)]) is True)
    check("two files need shaping (a join)", A.shaping_needed([("a.tsv", 10), ("b.tsv", 20)]) is True)
    check("one small file does NOT need shaping", A.shaping_needed([("a.tsv", 1000)]) is False)

    # ══ build_task: method/shape only, no findings, real contract ═══════════════════
    print("== build_task ==")
    task = A.build_task(req, targets, [("TcgaTargetGtex_rsem_isoform_tpm.gz", 4_467_218_883)])
    check("names the target transcript", "ENST00000456328" in task)
    check("asks for transcript-level granularity", "isoform-level" in task or "TRANSCRIPT" in task)
    check("asks to join survival/clinical", "survival" in task.lower())
    check("MEMORY-CRITICAL stream directive for the big matrix", "MEMORY-CRITICAL" in task and "STREAM" in task)
    check("output contract names the file + manifest marker", A.OUT_NAME in task and A.MANIFEST_MARK in task)
    check("explicitly forbids computing statistics/verdict",
          "NOT compute" in task and "p-value" in task)
    check("forbids placeholder/all-NA rows", "placeholder" in task and "with NA" in task)
    check("carries no smuggled finding words (elevated/higher/confirms)",
          not any(w in task.lower() for w in ("elevated", "confirms", "we found", "significantly higher")))

    # a `brief` string (e.g. provider.py's schema note) actually renders in the task — this was
    # NEVER exercised before: every other build_task() call in this file omits brief entirely.
    task_with_brief = A.build_task(req, targets,
        [("TcgaTargetGtex_rsem_isoform_tpm.gz", 4_467_218_883)],
        brief="STAGED FILE SCHEMA: gtex.gct.gz: ['Name', 'Brain - Cortex', 'Brain - Cerebellum']")
    check("a non-empty brief renders in the task under the DATA-HANDLING BRIEF heading",
          "DATA-HANDLING BRIEF" in task_with_brief and "Brain - Cortex" in task_with_brief)
    check("an empty brief (the default) adds no such heading (no false alarm)",
          "DATA-HANDLING BRIEF" not in task)

    # ══ acquire: happy path (stub writes a valid transcript matrix) ═════════════════
    print("== acquire happy path ==")
    raw = tmp / "raw_isoform.tsv"
    raw.write_text(_transcript_matrix())
    out = tmp / "acq_ok"
    res = A.acquire(req, [raw], targets, out, model="x",
                    runner=_make_stub_runner(_transcript_matrix()))
    check("acquire ok", res.ok is True)
    check("  ... returns the produced table path", res.path.endswith(A.OUT_NAME))
    check("  ... produced table exists on disk", Path(res.path).exists())
    check("  ... verify summary recorded (exact entity match)",
          "exact" in res.verify_summary or "matched" in res.verify_summary)

    # ══ acquire: produced table fails verify (a stub table) -> honest failure ═══════
    print("== acquire produces an unusable table ==")
    out2 = tmp / "acq_stub"
    res = A.acquire(req, [raw], targets, out2, model="x",
                    runner=_make_stub_runner('{"error":"no data"}\n'))
    check("acquire fails when the produced table does not verify", res.ok is False)
    check("  ... reason names verification", "verif" in res.reason.lower())

    print("== acquire rejects fabricated all-missing target rows ==")
    out_na = tmp / "acq_all_na"
    res = A.acquire(req, [raw], targets, out_na, model="x",
                    runner=_make_stub_runner(
                        "feature\tS1\tS2\nENST00000456328\tNA\tNA\n"))
    check("target name alone cannot make an all-NA table usable", res.ok is False)

    # ══ acquire: model wrote a DIFFERENT filename that still verifies -> recovered ══
    print("== acquire output-name fallback ==")
    out3 = tmp / "acq_altname"
    res = A.acquire(req, [raw], targets, out3, model="x",
                    runner=_make_stub_runner(_transcript_matrix(), out_name="isoform_ready.tsv"))
    check("acquire recovers a differently-named table that verifies", res.ok is True)
    check("  ... path is the alt name", res.path.endswith("isoform_ready.tsv"))

    # ══ acquire: loop wrote nothing -> honest failure ═══════════════════════════════
    print("== acquire produced nothing ==")
    out4 = tmp / "acq_empty"
    res = A.acquire(req, [raw], targets, out4, model="x",
                    runner=_make_stub_runner(None))
    check("acquire fails when no table is produced", res.ok is False)
    check("  ... reason says no table", "no table" in res.reason.lower())

    # ══ acquire: runner raises -> caught, honest failure (never crashes provisioning) ═
    print("== acquire runner raises ==")
    out5 = tmp / "acq_raise"
    res = A.acquire(req, [raw], targets, out5, model="x",
                    runner=_make_stub_runner(None, raise_exc=RuntimeError("boom")))
    check("acquire catches a runner exception", res.ok is False and "raised" in res.reason)

    # ══ acquire: no raw files ════════════════════════════════════════════════════════
    print("== acquire no inputs ==")
    res = A.acquire(req, [], targets, tmp / "acq_none", model="x",
                    runner=_make_stub_runner(_transcript_matrix()))
    check("acquire with no raw files fails honestly", res.ok is False and "no raw" in res.reason)

    # ══ gzip input is handled by verify on the way out ════════════════════════════════
    print("== gzip round-trip ==")
    rawgz = tmp / "raw.tsv.gz"
    with gzip.open(rawgz, "wt") as fh:
        fh.write(_transcript_matrix())
    outgz = tmp / "acq_gz"
    res = A.acquire(req, [rawgz], targets, outgz, model="x",
                    runner=_make_stub_runner(_transcript_matrix()))
    check("acquire works with a gzipped raw input", res.ok is True)

    # ══ regression: a RELATIVE workspace must not double the script path ═════════════
    # (live DGX bug: acquire passed a repo-relative out_dir; the sandbox ran with cwd=workdir
    #  but referenced script.py by a relative path, so it resolved to
    #  outputs/x/outputs/x/script.py and never executed. The fix resolves workdir to absolute.)
    print("== relative-workspace regression (_run_code_local) ==")
    import os as _os
    from ..loop.agents import _run_code_local
    _base = tempfile.mkdtemp(prefix="relws_")
    _old = _os.getcwd()
    try:
        _os.chdir(_base)
        r = _run_code_local("open('made.txt','w').write('x')\nprint('DONE-OK')",
                            30, None, None, "rel/ws", False)
        check("relative workdir: code actually executes (script path not doubled)",
              r.get("success") is True and "DONE-OK" in (r.get("stdout") or ""))
        check("  ... and the output file is recovered from the workspace",
              "made.txt" in (r.get("workspace_files") or []))
    finally:
        _os.chdir(_old)

    # ══ parse_manifest ════════════════════════════════════════════════════════════════
    print("== parse_manifest ==")
    man = A.parse_manifest('noise\nACQUIRED_MANIFEST {"path": "acquired.tsv", "n_rows": 3, '
                           '"columns": ["sample", "OS"]}\nmore')
    check("manifest parsed", man is not None and man.get("n_rows") == 3)
    check("no manifest -> None", A.parse_manifest("nothing here") is None)

    # ══ mode G-a: granularity pre-check ═══════════════════════════════════════════════
    print("== granularity pre-check ==")
    _orig_big_bytes = A.BIG_BYTES
    A.BIG_BYTES = 200            # shrink the "big" threshold so test files stay tiny/fast

    def _big_file(name: str, rows: list[str], header="sample\tTCGA-01\tTCGA-02") -> Path:
        p = tmp / name
        text = "\n".join([header, *rows]) + "\n"
        text += "x" * A.BIG_BYTES        # pad past the (now tiny) BIG_BYTES threshold
        p.write_text(text)
        return p

    try:
        enst_matrix = _big_file("gcheck_enst.tsv",
                                [f"ENST{900000+i:06d}.{i%3+1}\t{i}.1\t{i}.2" for i in range(10)])
        ensg_matrix = _big_file("gcheck_ensg.tsv",
                                [f"ENSG{800000+i:06d}.{i%3+1}\t{i}.1\t{i}.2" for i in range(10)])
        symbol_matrix = _big_file("gcheck_symbol.tsv",
                                  [f"{g}\t{i}.1\t{i}.2" for i, g in
                                   enumerate(["HES6", "MYC", "ZNF460", "SP5", "ABCB9",
                                             "HMX1", "TP53", "BRCA1", "ESR1", "KIF3A"])])
        gtf_file = tmp / "genes.gtf"
        gtf_file.write_text('chr1\tHAVANA\ttranscript\t1\t100\t.\t+\t.\t'
                            'gene_id "ENSG00000174562"; gene_name "HES6"; '
                            'transcript_id "ENST00000456328";\n')

        gene_targets = V.Targets(genes={"HES6", "MYC"})
        transcript_targets = V.Targets(transcripts={"ENST00000456328"})

        gc = A.granularity_precheck([enst_matrix], gene_targets)
        check("transcript-indexed matrix + gene targets + NO gtf -> skip fast (doomed run caught)",
              gc.ok is False and "transcript-indexed" in gc.reason)

        gc2 = A.granularity_precheck([enst_matrix, gtf_file], gene_targets)
        check("same mismatch, but a GTF IS staged -> proceed with a mapping hint (mode D)",
              gc2.ok is True and gc2.needs_gene_transcript_map is True)
        check("  ...records which files to bridge", gc2.matrix_name == "gcheck_enst.tsv" and
              gc2.gtf_name == "genes.gtf")

        gc3 = A.granularity_precheck([ensg_matrix], gene_targets)
        check("gene-indexed (ENSG) matrix + gene targets -> matches, proceed normally",
              gc3.ok is True and gc3.needs_gene_transcript_map is False)

        gc4 = A.granularity_precheck([symbol_matrix], gene_targets)
        check("gene-indexed (symbol) matrix + gene targets -> matches, proceed normally",
              gc4.ok is True and gc4.needs_gene_transcript_map is False)

        gc5 = A.granularity_precheck([ensg_matrix], transcript_targets)
        check("gene-level matrix + TRANSCRIPT targets -> unfixable, skip fast (no GTF can help)",
              gc5.ok is False and "cannot supply that resolution" in gc5.reason)

        gc6 = A.granularity_precheck([enst_matrix], transcript_targets)
        check("transcript-indexed matrix + transcript targets -> matches, proceed", gc6.ok is True)

        small = tmp / "small.tsv"
        small.write_text("sample\tv\nENST00000456328.5\t1.0\n")
        gc7 = A.granularity_precheck([small], gene_targets)
        check("a small (non-BIG) file is never blocked -- pre-check only guards the streamed cost",
              gc7.ok is True)

        empty_targets = V.Targets()
        gc8 = A.granularity_precheck([enst_matrix], empty_targets)
        check("no gene/transcript targets at all -> fails open, nothing to check against",
              gc8.ok is True)

        ambiguous = _big_file("gcheck_mixed.tsv", ["weird:id:1\t1.0\t2.0", "###\t3.0\t4.0"])
        gc9 = A.granularity_precheck([ambiguous], gene_targets)
        check("unrecognized id shape fails open rather than guessing", gc9.ok is True)

        # the mapping hint actually reaches the prompt when build_task is called with it
        task_with_hint = A.build_task(req, gene_targets, [(enst_matrix.name, A.BIG_BYTES + 1)],
                                      gcheck=gc2)
        check("build_task includes the GTF gene->transcript bridge instruction when flagged",
              "GRANULARITY BRIDGE" in task_with_hint and "genes.gtf" in task_with_hint)
        task_without_hint = A.build_task(req, gene_targets, [(ensg_matrix.name, A.BIG_BYTES + 1)])
        check("...and is absent when there is nothing to bridge",
              "GRANULARITY BRIDGE" not in task_without_hint)

        # acquire() itself refuses the doomed case BEFORE ever calling the runner
        never_called = {"n": 0}

        async def _should_not_run(*a, **kw):
            never_called["n"] += 1
            raise AssertionError("the runner must not be invoked when the pre-check rejects")

        doomed_result = A.acquire(req, [enst_matrix], gene_targets, tmp / "doomed_out",
                                  runner=_should_not_run)
        check("acquire() honors the pre-check and never calls the runner on a doomed mismatch",
              doomed_result.ok is False and never_called["n"] == 0)
        check("  ...and the failure reason names the granularity mismatch",
              "granularity" in doomed_result.reason.lower())
    finally:
        A.BIG_BYTES = _orig_big_bytes

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
