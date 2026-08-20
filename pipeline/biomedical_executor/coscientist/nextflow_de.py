"""Nextflow-orchestrated differential expression adapter.

Runs the standalone ``nextflow/main.nf`` pipeline (validate -> DE -> annotate/enrich ->
figures) and returns the same ``LocalDEResult`` bundle as ``local_de``/``clawbio_de``, so
the report layer is agnostic to which orchestrator produced the artifacts. Selected with
``BIOEXEC_ANALYSIS_BACKEND=nextflow``.

The launcher is resolved from ``$ONKOLOOP_NEXTFLOW``, then ``<repo>/tools/nextflow`` (the
self-contained install written by ``experiments/00_setup_nextflow.sh``), then ``PATH``.
Everything runs offline (``NXF_OFFLINE=true``) on the local filesystem.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

from .local_de import LocalDEResult

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PIPELINE_NF = _REPO_ROOT / "nextflow" / "main.nf"


def _launcher() -> Optional[Path]:
    candidates = [os.environ.get("ONKOLOOP_NEXTFLOW", ""),
                  str(_REPO_ROOT / "tools" / "nextflow"),
                  shutil.which("nextflow") or ""]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return Path(cand)
    return None


def available() -> bool:
    return _launcher() is not None and _PIPELINE_NF.is_file()


def _remap_output(path_str: str, published_de: Path) -> str:
    """Outputs inside de_result.json point at the Nextflow work directory; remap them to
    the published (copied) location so downstream consumers read stable paths."""
    marker = "/de/"
    text = str(path_str)
    if marker in text:
        return str(published_de / text.split(marker, 1)[1])
    return str(published_de / Path(text).name)


def run(matrix_path: str | Path, clinical_path: str | Path, *, out_dir: str | Path,
        factor: str = "sample_type",
        contrast: tuple[str, str] = ("Primary Tumor", "Solid Tissue Normal"),
        log: Optional[Callable[[str], None]] = None,
        de_backend: str = "local") -> LocalDEResult:
    say = log or (lambda _: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = LocalDEResult()

    launcher = _launcher()
    if launcher is None:
        result.reason = ("nextflow launcher not found — run experiments/00_setup_nextflow.sh "
                         "or set ONKOLOOP_NEXTFLOW")
        return result
    if not _PIPELINE_NF.is_file():
        result.reason = f"pipeline entry point missing: {_PIPELINE_NF}"
        return result

    results_dir = out / "nf_results"
    work_dir = out / "nf_work"
    cmd = [str(launcher), "-q", "run", str(_PIPELINE_NF),
           "-profile", "local",
           "-work-dir", str(work_dir),
           "--matrix", str(Path(matrix_path).resolve()),
           "--clinical", str(Path(clinical_path).resolve()),
           "--factor", factor,
           "--contrast_a", contrast[0],
           "--contrast_b", contrast[1],
           "--backend", de_backend,
           "--outdir", str(results_dir)]
    env = dict(os.environ)
    env.setdefault("NXF_HOME", str(_REPO_ROOT / "tools" / "nxf_home"))
    env.setdefault("NXF_OFFLINE", "true")
    env.setdefault("NXF_DISABLE_CHECK_LATEST", "true")
    env["NXF_ANSI_LOG"] = "false"
    timeout = int(os.environ.get("BIOEXEC_NEXTFLOW_TIMEOUT", 4 * 3600))

    say(f"  [NEXTFLOW] {launcher} run {_PIPELINE_NF.name} (backend={de_backend}, "
        f"factor={factor}, contrast={contrast[0]!r} vs {contrast[1]!r})")
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, env=env,
                              cwd=str(_REPO_ROOT))
    except subprocess.TimeoutExpired:
        result.reason = f"nextflow run timed out after {timeout}s"
        return result
    (out / "nextflow_command.json").write_text(json.dumps({
        "command": cmd, "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-4000:], "stderr_tail": proc.stderr[-4000:],
    }, indent=2) + "\n")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        result.reason = "nextflow run failed: " + " | ".join(tail) if tail else \
            f"nextflow exited {proc.returncode}"
        say(f"  [NEXTFLOW] FAILED (exit {proc.returncode}); see nextflow_command.json")
        return result

    published_de = results_dir / "de"
    de_json = published_de / "de_result.json"
    if not de_json.is_file():
        result.reason = f"pipeline completed but {de_json} is missing"
        return result
    try:
        payload = json.loads(de_json.read_text())
    except Exception as exc:
        result.reason = f"could not parse de_result.json: {type(exc).__name__}: {exc}"
        return result

    result.ok = bool(payload.get("ok"))
    result.reason = str(payload.get("reason") or "")
    result.group_counts = payload.get("group_counts") or {}
    result.n_genes = int(payload.get("n_genes") or 0)
    result.top_table = payload.get("top_table") or []
    result.outputs = {label: _remap_output(value, published_de)
                      for label, value in (payload.get("outputs") or {}).items()}
    manifest = payload.get("manifest") or {}
    manifest["orchestrator"] = "nextflow"
    manifest["nextflow_results_dir"] = str(results_dir)
    result.manifest = manifest
    # Keep the standard manifest filename beside the published artifacts for the scripts
    # (e.g. 02_luad's method grep, make_paper_figures) that discover it by name.
    (published_de / "local_de_manifest.json").write_text(
        json.dumps(result.to_dict(), indent=2, default=str) + "\n")
    say(f"  [NEXTFLOW] completed; method={manifest.get('method')} genes={result.n_genes:,}")
    return result


def main(argv: Optional[list[str]] = None) -> int:
    """Tiny CLI mirror of run_clawbio_de for manual invocations."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--clinical", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--factor", default="sample_type")
    parser.add_argument("--tumour", default="Primary Tumor")
    parser.add_argument("--normal", default="Solid Tissue Normal")
    parser.add_argument("--de-backend", default="local", choices=["local", "clawbio"])
    args = parser.parse_args(argv)
    res = run(args.matrix, args.clinical, out_dir=args.out_dir, factor=args.factor,
              contrast=(args.tumour, args.normal), log=print, de_backend=args.de_backend)
    print(json.dumps(res.to_dict(), indent=2, default=str))
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
