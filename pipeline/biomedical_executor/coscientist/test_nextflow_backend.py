"""Offline contract test for the Nextflow DE backend.

Runs WITHOUT nextflow/java installed: a stub launcher script stands in for the real
engine and executes the same ``nextflow/bin`` process wrappers the pipeline runs, so this
validates argument passing, environment, artifact layout, output remapping, and the
capability routing — everything except the JVM workflow engine itself (exercised by
``tools/nextflow run nextflow/main.nf -profile test`` once 00_setup_nextflow.sh has run).
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import textwrap
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]


def _toy_inputs(root: Path):
    from .test_toy_end_to_end import _toy
    return _toy(root)


def _stub_launcher(root: Path) -> Path:
    """A fake `nextflow` that parses the adapter's CLI and runs the real bin/ wrappers."""
    stub = root / "nextflow"
    stub.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        set -euo pipefail
        MATRIX=""; CLINICAL=""; OUTDIR=""; FACTOR="sample_type"; CA=""; CB=""; BACKEND=local
        while [ $# -gt 0 ]; do
          case "$1" in
            --matrix) MATRIX="$2"; shift 2;;
            --clinical) CLINICAL="$2"; shift 2;;
            --outdir) OUTDIR="$2"; shift 2;;
            --factor) FACTOR="$2"; shift 2;;
            --contrast_a) CA="$2"; shift 2;;
            --contrast_b) CB="$2"; shift 2;;
            --backend) BACKEND="$2"; shift 2;;
            *) shift;;
          esac
        done
        mkdir -p "$OUTDIR"
        {sys.executable} "{_REPO}/nextflow/bin/onko_validate.py" \\
          --matrix "$MATRIX" --clinical "$CLINICAL" --factor "$FACTOR" \\
          --contrast-a "$CA" --contrast-b "$CB" --out "$OUTDIR/validation.json"
        {sys.executable} "{_REPO}/nextflow/bin/onko_de.py" \\
          --matrix "$MATRIX" --clinical "$CLINICAL" --out-dir "$OUTDIR/de" \\
          --factor "$FACTOR" --contrast-a "$CA" --contrast-b "$CB" --backend "$BACKEND"
    """))
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return stub


def main() -> int:
    from .analysis_contract import from_requirements
    from .capabilities import select
    from . import nextflow_de

    # 1) capability routing: backend=nextflow is a registered executable DE contract.
    spec = from_requirements(statement="tumour vs normal differential expression",
                             plan=["differential expression on the count matrix"])
    selection = select(spec, "nextflow")
    assert selection.executor == "nextflow_local_de" and selection.status == "executable", \
        selection.to_dict()

    # 2) output remapping from the Nextflow work dir to the published results dir.
    published = Path("/results/de")
    assert nextflow_de._remap_output("/w/ab/12/de/deseq2_results.tsv", published) == \
        str(published / "deseq2_results.tsv")
    assert nextflow_de._remap_output("/w/ab/12/de/clawbio_rnaseq_de/figures/pca.png",
                                     published) == \
        str(published / "clawbio_rnaseq_de/figures/pca.png")

    # 3) graceful, loud unavailability (no launcher anywhere).
    real_launcher = nextflow_de._launcher
    nextflow_de._launcher = lambda: None
    try:
        missing = nextflow_de.run("/x.tsv", "/y.tsv", out_dir=tempfile.mkdtemp())
        assert not missing.ok and "00_setup_nextflow.sh" in missing.reason
    finally:
        nextflow_de._launcher = real_launcher

    # 4) end-to-end through the adapter with the stub launcher (real bin wrappers).
    root = Path(tempfile.mkdtemp(prefix="onkoloop_nf_"))
    matrix, clinical = _toy_inputs(root)
    os.environ["ONKOLOOP_NEXTFLOW"] = str(_stub_launcher(root))
    try:
        result = nextflow_de.run(matrix, clinical, out_dir=root / "adapter",
                                 factor="sample_type",
                                 contrast=("Primary Tumor", "Solid Tissue Normal"),
                                 log=print)
    finally:
        os.environ.pop("ONKOLOOP_NEXTFLOW", None)
    assert result.ok, result.reason
    assert result.n_genes == 160, result.n_genes
    for label in ("DESeq2 results", "PCA", "MA plot"):
        assert label in result.outputs and Path(result.outputs[label]).exists(), \
            (label, result.outputs)
    assert result.manifest.get("orchestrator") == "nextflow"
    assert (root / "adapter" / "nextflow_command.json").is_file()
    assert (root / "adapter" / "nf_results" / "de" / "local_de_manifest.json").is_file()

    # 5) regression: the input sniffer accepts Ensembl_ID-headed matrices (Xena/toy format).
    from .demo_pipeline import _local_de_inputs
    from .resources import ProvisionManifest, ProvisionedItem
    man = ProvisionManifest(hypothesis_id="h_nextflow_test", items=[
        ProvisionedItem(id="matrix", kind="dataset", status="staged", tier="user",
                        bytes=matrix.stat().st_size, path=str(matrix), detail="toy matrix"),
        ProvisionedItem(id="clinical", kind="dataset", status="staged", tier="user",
                        bytes=clinical.stat().st_size, path=str(clinical), detail="toy clinical"),
    ])
    expr, clin = _local_de_inputs(man)
    assert expr is not None and Path(expr).name == "toy_xena.tsv", expr
    assert clin is not None and Path(clin).name == "toy_gdc.tsv", clin

    print("ONKOLOOP_NEXTFLOW_BACKEND_TEST: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
