"""Offline toy integration test for the OnKoLoop bulk-RNA contract and report surfaces.

It intentionally uses no external data, model endpoint, or literature request.  If ClawBio is
installed it also exercises the real skill adapter; otherwise the contract/figure/report test is
still complete and reports the missing optional dependency explicitly.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path


def _toy(root: Path) -> tuple[Path, Path]:
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(31)
    genes = [f"ENSG{i:011d}.{(i % 5) + 1}" for i in range(1, 161)]
    tumour = [f"TCGA-AA-{i:04d}-01A" for i in range(1, 5)]
    normal = [f"TCGA-BB-{i:04d}-11A" for i in range(1, 5)]
    counts = rng.poisson(70, size=(len(genes), len(tumour) + len(normal)))
    counts[:16, :len(tumour)] += 140
    counts[16:32, len(tumour):] += 140
    matrix = pd.DataFrame(np.log2(counts + 1), columns=tumour + normal)
    matrix.insert(0, "Ensembl_ID", genes)
    matrix_path = root / "toy_xena.tsv"; matrix.to_csv(matrix_path, sep="\t", index=False)
    rows = [{"sample_barcode": x, "sample_type": "Primary Tumor"} for x in tumour]
    rows += [{"sample_barcode": x, "sample_type": "Solid Tissue Normal"} for x in normal]
    clinical = pd.DataFrame(rows)
    clinical_path = root / "toy_gdc.tsv"; clinical.to_csv(clinical_path, sep="\t", index=False)
    return matrix_path, clinical_path


def main() -> int:
    from .prepare_clawbio_inputs import main as prepare
    from . import clawbio_de
    from .local_de import run as local_run
    root = Path(tempfile.mkdtemp(prefix="onkoloop_toy_"))
    matrix, clinical = _toy(root)
    prepared = root / "prepared"
    assert prepare(["--matrix", str(matrix), "--clinical", str(clinical), "--out-dir", str(prepared)]) == 0
    metadata = (prepared / "metadata.tsv").read_text()
    assert "sample_id\tsample_type" in metadata and metadata.count("Primary Tumor") == 4
    # This tests validated grouping, de-log, PyDESeq2/fallback handling, PCA and MA generation.
    native = local_run(matrix, clinical, out_dir=root / "native", log=print)
    assert native.ok, native.reason
    assert Path(native.outputs["DESeq2 results"]).exists()
    assert Path(native.outputs["PCA"]).exists()
    assert Path(native.outputs["MA plot"]).exists()
    summary = {"contract": "ok", "native_method": native.manifest.get("method"), "clawbio": "not installed"}
    if clawbio_de.available():
        result = clawbio_de.run(matrix, clinical, out_dir=root / "clawbio", factor="sample_type",
                                contrast=("Primary Tumor", "Solid Tissue Normal"), log=print)
        assert result.ok, result.reason
        assert Path(result.outputs["DESeq2 results"]).exists()
        assert Path(result.outputs["PCA"]).exists()
        summary["clawbio"] = result.manifest.get("method")
    print("ONKOLOOP_TOY_TEST:" + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
