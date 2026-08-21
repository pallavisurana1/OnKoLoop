"""Offline contract test for the generic Nextflow pipeline runner.

Runs WITHOUT nextflow/java: a fake pipelines directory (two versioned clones with
nextflow_schema.json background) plus a stub launcher validate discovery, name/version
resolution, default arg injection, pass-through args, and the command audit record.
"""
from __future__ import annotations

import json
import os
import stat
import tempfile
import textwrap
from pathlib import Path


def _fake_pipeline(root: Path, dirname: str, description: str) -> None:
    d = root / dirname
    d.mkdir(parents=True)
    (d / "main.nf").write_text("// stub\n")
    (d / "nextflow_schema.json").write_text(json.dumps(
        {"title": f"{dirname} params", "description": description}))


def _stub_launcher(root: Path) -> Path:
    stub = root / "nextflow"
    stub.write_text(textwrap.dedent("""\
        #!/usr/bin/env bash
        echo "$@" > "$STUB_ARGS_OUT"
    """))
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return stub


def main() -> int:
    from . import nf_pipelines

    root = Path(tempfile.mkdtemp(prefix="onkoloop_nfp_"))
    pipes = root / "pipelines"
    _fake_pipeline(pipes, "rnaseq-3.18.0", "RNA sequencing analysis pipeline")
    _fake_pipeline(pipes, "rnaseq-3.14.0", "older rnaseq")
    _fake_pipeline(pipes, "sarek-3.5.1", "variant calling on WGS/WES")
    (pipes / "not_a_pipeline").mkdir()  # no main.nf — must be ignored

    os.environ["ONKOLOOP_PIPELINES"] = str(pipes)
    os.environ["ONKOLOOP_NEXTFLOW"] = str(_stub_launcher(root))
    os.environ["STUB_ARGS_OUT"] = str(root / "args.txt")
    try:
        # 1) catalog: runnable pipelines only, with background from their own schema.
        cat = nf_pipelines.catalog()
        assert {e["name"] for e in cat} == {"rnaseq", "sarek"}, cat
        sarek = next(e for e in cat if e["name"] == "sarek")
        assert sarek["version"] == "3.5.1" and "variant calling" in sarek["description"], sarek

        # 2) unversioned name resolves to the newest tag; exact dir name still works.
        assert nf_pipelines.resolve("rnaseq").name == "rnaseq-3.18.0"
        assert nf_pipelines.resolve("rnaseq-3.14.0").name == "rnaseq-3.14.0"
        assert nf_pipelines.resolve("nope") is None

        # 3) run: defaults injected, caller args passed through, audit record written.
        out = root / "run1"
        res = nf_pipelines.run("sarek", ["--input", "sheet.csv", "-profile", "singularity"],
                               out_dir=out, log=print)
        assert res["ok"], res
        argv = (root / "args.txt").read_text().split()
        assert str(pipes / "sarek-3.5.1" / "main.nf") in argv
        assert "-work-dir" in argv and "--outdir" in argv and "--input" in argv, argv
        rec = json.loads((out / "nextflow_command.json").read_text())
        assert rec["returncode"] == 0 and "-profile" in rec["command"], rec

        # 4) caller-supplied --outdir wins (no duplicate injection).
        out2 = root / "run2"
        nf_pipelines.run("rnaseq", ["--outdir", str(out2 / "custom")], out_dir=out2)
        argv2 = (root / "args.txt").read_text().split()
        assert argv2.count("--outdir") == 1 and str(out2 / "custom") in argv2, argv2

        # 5) CLI: --out-dir after the pipeline name, pipeline args after -- (the exact
        # argv run_nf.sh builds; REMAINDER used to swallow --out-dir here).
        out3 = root / "run_cli"
        rc = nf_pipelines.main(["run", "sarek", "--out-dir", str(out3),
                                "--", "--input", "sheet.csv", "-profile", "singularity"])
        assert rc == 0, rc
        argv3 = (root / "args.txt").read_text().split()
        assert "--input" in argv3 and "-profile" in argv3 and "--" not in argv3, argv3
        assert (out3 / "nextflow_command.json").is_file()

        # 6) unknown pipeline / missing dir fail loudly, not with a traceback.
        missing = nf_pipelines.run("nope", [], out_dir=root / "run3")
        assert not missing["ok"] and "installed:" in missing["reason"], missing
        os.environ["ONKOLOOP_PIPELINES"] = str(root / "does_not_exist")
        assert nf_pipelines.catalog() == []
    finally:
        for var in ("ONKOLOOP_PIPELINES", "ONKOLOOP_NEXTFLOW", "STUB_ARGS_OUT"):
            os.environ.pop(var, None)

    print("ONKOLOOP_NF_PIPELINES_TEST: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
