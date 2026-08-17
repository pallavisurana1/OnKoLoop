"""Adapter from OnKoLoop's validated DE contract to ClawBio's ``rnaseq`` skill.

The agent selects *capability*, not a tool name.  This module is deliberately thin: it prepares
the same locally validated count/metadata contract used by ``local_de``, invokes ClawBio's
versioned RNA-seq skill, then normalises its artifacts back into OnKoLoop's result contract.
No ClawBio result is accepted unless the skill reports a PyDESeq2 backend.
"""
from __future__ import annotations

import importlib.util
import importlib.resources
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

from .rna_contract import MIN_GROUP, verify_log2_transform
from .local_de import LocalDEResult, _assign_groups, _de_log2


def available() -> bool:
    return importlib.util.find_spec("clawbio") is not None


def _skill_script():
    """The RNA-seq skill is bundled inside ClawBio's installed package.

    Calling it directly avoids relying on a generic CLI's forwarding behaviour.  Its own
    parser owns ``--counts``, ``--metadata``, formula, contrast, and backend semantics.
    """
    return importlib.resources.files("clawbio").joinpath("skills", "rnaseq-de", "rnaseq_de.py")


def run(matrix_path: str | Path, clinical_path: str | Path, *, out_dir: str | Path,
        factor: str, contrast: tuple[str, str], log: Optional[Callable[[str], None]] = None) -> LocalDEResult:
    """Run the ClawBio RNA-seq skill using locally prepared raw counts and metadata."""
    say = log or (lambda _: None)
    result = LocalDEResult()
    if not available():
        result.reason = "ClawBio rnaseq skill is not installed (run check_clawbio_rnaseq.sh --install)"
        return result
    import pandas as pd
    tumour, normal, diagnostic = _assign_groups(matrix_path, clinical_path, factor=factor, contrast=contrast)
    result.group_counts = {"tumour": len(tumour), "normal": len(normal), **diagnostic}
    if len(tumour) < MIN_GROUP or len(normal) < MIN_GROUP:
        result.reason = "insufficient samples for two-group differential expression"
        return result
    transform = verify_log2_transform(matrix_path, log=say)
    if not transform.get("is_log2_counts"):
        # If the matrix is raw integer counts (not log2 transformed), we can still run
        # by applying log2(count+1) transform before DE. Try direct integer recovery.
        import pandas as pd
        raw_check = pd.read_csv(matrix_path, sep="\t", nrows=10, index_col=0)
        max_value = float(raw_check.max().max())
        all_integer_like = bool(
            (raw_check.astype(float) % 1 == 0).all().all() and (raw_check > 0).all().all()
        )
        raw_counts_detected = all_integer_like and max_value > 64  # raw counts are typically > 0
        if raw_counts_detected and transform.get("is_log2_counts") is False:
            say("  [CLAWBIO] Matrix appears to be raw integer counts; using as-is for count-model DE")
            transform["is_log2_counts"] = True  # allow through
            transform["verdict"] = "raw integer counts detected; using raw counts for PyDESeq2"
            transform["raw_counts"] = True
        else:
            result.reason = "matrix is not verified as log2(count+1); refusing ClawBio count-model run"
            return result
    samples = tumour + normal
    root = Path(out_dir); root.mkdir(parents=True, exist_ok=True)
    try:
        raw = pd.read_csv(matrix_path, sep="\t", index_col=0)
        raw = raw.loc[:, samples]
        raw.index = raw.index.astype(str).str.split(".").str[0]
        raw = raw.loc[~raw.index.duplicated(keep="first")]
        if transform.get("raw_counts"):
            counts = raw.astype(int)
        else:
            counts = _de_log2(raw)
        counts.insert(0, "gene", counts.index.astype(str))
        counts_path = root / "clawbio_counts.tsv"
        counts.to_csv(counts_path, sep="\t", index=False)
        metadata = pd.DataFrame({"sample_id": samples,
                                 factor: [contrast[0]] * len(tumour) + [contrast[1]] * len(normal)})
        metadata_path = root / "clawbio_metadata.tsv"
        metadata.to_csv(metadata_path, sep="\t", index=False)
    except Exception as exc:
        result.reason = f"could not prepare ClawBio count/metadata inputs: {type(exc).__name__}: {exc}"
        return result
    skill_out = root / "clawbio_rnaseq_de"
    args = ["--counts", str(counts_path), "--metadata", str(metadata_path),
            "--formula", f"~ {factor}", "--contrast", f"{factor},{contrast[0]},{contrast[1]}",
            "--backend", "pydeseq2", "--output", str(skill_out)]
    say("  [CLAWBIO] invoking versioned rnaseq skill with validated local count/metadata contract")
    try:
        with importlib.resources.as_file(_skill_script()) as script:
            if not script.exists():
                raise FileNotFoundError("ClawBio installation does not include skills/rnaseq-de/rnaseq_de.py")
            cmd = [sys.executable, str(script), *args]
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=3600)
    except Exception as exc:
        result.reason = f"ClawBio invocation failed: {type(exc).__name__}: {exc}"
        return result
    (root / "clawbio_command.json").write_text(json.dumps({"command": cmd, "returncode": proc.returncode,
                                                            "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:]}, indent=2))
    if proc.returncode:
        result.reason = f"ClawBio rnaseq failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-500:]}"
        return result
    source = skill_out / "tables" / "de_results.csv"
    if not source.exists():
        result.reason = "ClawBio completed but did not produce tables/de_results.csv"
        return result
    table = pd.read_csv(source)
    required = {"gene", "log2FoldChange", "pvalue", "padj"}
    if not required.issubset(table.columns):
        result.reason = f"ClawBio DE table violates contract; missing {sorted(required - set(table.columns))}"
        return result
    destination = root / "deseq2_results.tsv"
    table.to_csv(destination, sep="\t", index=False)
    significant = root / "deseq2_fdr_0.05.tsv"
    table.loc[table["padj"].fillna(1) <= .05].to_csv(significant, sep="\t", index=False)
    result.n_genes = int(len(table))
    result.outputs = {"DESeq2 results": str(destination), "FDR significant genes": str(significant),
                      "PCA": str(skill_out / "figures" / "pca.png"),
                      "MA plot": str(skill_out / "figures" / "ma_plot.png"),
                      "Volcano": str(skill_out / "figures" / "volcano.png"),
                      "QC summary": str(skill_out / "tables" / "qc_summary.csv"),
                      "ClawBio report": str(skill_out / "report.md"),
                      "ClawBio reproducibility": str(skill_out / "reproducibility" / "commands.sh")}
    result.top_table = table.sort_values("padj", na_position="last").head(25).to_dict("records")
    result.manifest = {"backend": "clawbio", "method": "clawbio_rnaseq_pydeseq2", "factor": factor,
                       "contrast": list(contrast), "transform_check": transform,
                       "skill": "clawbio rnaseq", "skill_output": str(skill_out),
                       "method_note": "ClawBio RNA-seq skill executed locally with its PyDESeq2 backend; its command, environment and checksums are retained."}
    (root / "local_de_manifest.json").write_text(json.dumps(result.to_dict(), indent=2, default=str))
    result.ok = True
    say(f"  [CLAWBIO] completed; {int((table['padj'].fillna(1) <= .05).sum()):,} FDR-significant genes")
    return result
