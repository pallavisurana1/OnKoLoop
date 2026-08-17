"""Private, Python-native bulk RNA-seq differential expression.

This backend is intentionally separate from Galaxy: supplied files never leave the local
filesystem.  The agent chooses the question/design in Requirements; this module validates the
count and metadata contracts, runs PyDESeq2, and emits a stable result bundle for the existing
analyzer/report agents.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .rna_contract import MIN_GROUP, NORMAL_TYPES, TUMOUR_TYPES, assign_groups, verify_log2_transform


@dataclass
class LocalDEResult:
    ok: bool = False
    reason: str = ""
    group_counts: dict[str, Any] = field(default_factory=dict)
    n_genes: int = 0
    outputs: dict[str, str] = field(default_factory=dict)
    top_table: list[dict[str, Any]] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "group_counts": self.group_counts,
                "n_genes": self.n_genes, "outputs": self.outputs,
                "top_table": self.top_table[:25], "manifest": self.manifest}


def _de_log2(frame):
    import numpy as np
    # The transform verifier has already established this is log2(count+1), so converting to
    # integer counts is evidence-preserving rather than a model assumption.
    return np.maximum(0, np.rint(np.exp2(frame.astype(float)) - 1)).astype("int64")


def _assign_groups(matrix_path: str | Path, clinical_path: str | Path, *, factor: str,
                   contrast: tuple[str, str]):
    """Exact local sample-sheet join for TCGA and ordinary experimental studies."""
    import pandas as pd
    header = pd.read_csv(matrix_path, sep="\t", nrows=0).columns.tolist()[1:]
    clinical = pd.read_csv(clinical_path, sep="\t", dtype=str).fillna("")
    # Preserve the TCGA aliquot/sample normalization that was already validated separately.
    if {"sample_barcode", "sample_type"}.issubset(clinical.columns) and factor == "sample_type":
        return assign_groups(matrix_path, clinical_path, tumour_types=(contrast[0],),
                             normal_types=(contrast[1],))
    factor_col = factor if factor in clinical.columns else next(
        (c for c in ("condition", "group", "treatment", "sample_type") if c in clinical.columns), "")
    sample_col = next((c for c in ("sample_id", "sample", "sample_name", "Sample", "SampleID",
                                   "sample_barcode") if c in clinical.columns), "")
    if not sample_col or not factor_col:
        raise ValueError("sample sheet needs a sample identifier column (sample_id/sample) and "
                         f"a factor column ({factor!r} or condition/group)")
    by_sample = dict(zip(clinical[sample_col].astype(str), clinical[factor_col].astype(str)))
    first, second = contrast
    tumour = [s for s in header if by_sample.get(str(s)) == first]
    normal = [s for s in header if by_sample.get(str(s)) == second]
    unmatched = [s for s in header if str(s) not in by_sample]
    diagnostic = {"matrix_columns": len(header), "joined": len(header) - len(unmatched),
                  "unmatched_columns": len(unmatched), "unmatched_examples": unmatched[:5],
                  "factor_column": factor_col, "sample_id_column": sample_col,
                  "levels_used": list(contrast)}
    return tumour, normal, diagnostic


def _pca_plot(counts, metadata, path: Path) -> Optional[str]:
    """Simple deterministic PCA over log-normalized counts; no raw matrix leaves disk."""
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        library = counts.sum(axis=1).replace(0, 1)
        normalized = counts.div(library, axis=0) * float(library.median())
        # One point per sample: rows are samples and columns are genes. Transposing here
        # produces one point per gene, then fails when sample-level group labels are applied.
        x = np.log2(normalized + 1)
        x = x.sub(x.mean(axis=0), axis=1)
        u, s, _ = np.linalg.svd(x.to_numpy(), full_matrices=False)
        pc = u[:, :2] * s[:2]
        denom = max(1, len(counts) - 1)
        explained = (s ** 2) / max(float((s ** 2).sum()), 1.0)
        fig, ax = plt.subplots(figsize=(6, 5))
        for level, colour in [("Primary Tumor", "#c0392b"),
                              ("Solid Tissue Normal", "#2874a6")]:
            mask = metadata["sample_type"].eq(level).to_numpy()
            ax.scatter(pc[mask, 0], pc[mask, 1], s=16, alpha=.75, label=level, c=colour)
        ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
        return str(path)
    except Exception:
        return None


def _ma_plot(table, path: Path) -> Optional[str]:
    """Write an MA plot whenever a result table exposes base mean and log fold change."""
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        base = table.get("baseMean")
        effect = table.get("log2FoldChange")
        if base is None or effect is None:
            return None
        significant = table.get("padj", 1).fillna(1).astype(float).le(.05)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(np.log10(base.astype(float).clip(lower=.1)), effect.astype(float),
                   s=4, alpha=.3, c="#9aa4ad", rasterized=True)
        ax.scatter(np.log10(base[significant].astype(float).clip(lower=.1)),
                   effect[significant].astype(float), s=5, alpha=.55, c="#c0392b",
                   rasterized=True, label="FDR ≤ 0.05")
        ax.axhline(0, color="#555", lw=.7); ax.set_xlabel("log10 mean normalized count")
        ax.set_ylabel("log2 fold change"); ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
        return str(path)
    except Exception:
        return None


def _bh_adjust(pvalues):
    """Benjamini--Hochberg adjustment; local fallback when PyDESeq2 is unavailable."""
    import numpy as np
    p = np.asarray(pvalues, dtype=float)
    valid = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    if not valid.any():
        return out
    order = np.argsort(p[valid]); ranked = p[valid][order]; n = len(ranked)
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    target = np.empty(n); target[order] = adjusted; out[valid] = target
    return out


def _welch_log_expression(counts_by_sample, metadata, *, factor: str,
                          contrast: tuple[str, str]):
    """Transparent fallback for log2(count+1) matrices, not a substitute for DESeq2.

    This keeps a local, dependency-light path usable on an HPC image without PyDESeq2.
    It reports its method explicitly so a paper can distinguish exploratory Welch/BH results
    from a negative-binomial count-model analysis.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import ttest_ind
    first = metadata.index[metadata[factor].eq(contrast[0])]
    second = metadata.index[metadata[factor].eq(contrast[1])]
    lib = counts_by_sample.sum(axis=1).replace(0, 1)
    normalized = counts_by_sample.div(lib, axis=0) * float(lib.median())
    logx = np.log2(normalized + 1)
    a = logx.loc[first]; b = logx.loc[second]
    test = ttest_ind(a.to_numpy(), b.to_numpy(), axis=0, equal_var=False, nan_policy="omit")
    effect = a.mean(axis=0) - b.mean(axis=0)
    table = pd.DataFrame({"gene": counts_by_sample.columns.astype(str),
                          "baseMean": normalized.mean(axis=0).to_numpy(),
                          "log2FoldChange": effect.to_numpy(),
                          "stat": np.asarray(test.statistic), "pvalue": np.asarray(test.pvalue)})
    table["padj"] = _bh_adjust(table["pvalue"].to_numpy())
    return table


def run(matrix_path: str | Path, clinical_path: str | Path, *, out_dir: str | Path,
        factor: str = "sample_type", contrast: tuple[str, str] = TUMOUR_TYPES + NORMAL_TYPES,
        log: Optional[Callable[[str], None]] = None) -> LocalDEResult:
    """Run two-group PyDESeq2 locally and save an auditable result bundle."""
    say = log or (lambda _: None)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    result = LocalDEResult()
    try:
        import pandas as pd
    except Exception as exc:
        result.reason = f"local DE requires pandas: {type(exc).__name__}: {exc}"
        return result
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
        have_pydeseq2 = True
    except Exception:
        have_pydeseq2 = False

    tumour, normal, diagnostic = _assign_groups(matrix_path, clinical_path, factor=factor,
                                                 contrast=contrast)
    result.group_counts = {"tumour": len(tumour), "normal": len(normal), **diagnostic}
    say(f"  [LOCAL-DE] groups: {len(tumour)} tumour vs {len(normal)} normal")
    if len(tumour) < MIN_GROUP or len(normal) < MIN_GROUP:
        result.reason = "insufficient samples for two-group differential expression"
        return result

    transform = verify_log2_transform(matrix_path, log=say)
    if not transform["is_log2_counts"]:
        result.reason = ("matrix is not verified as raw counts or log2(count+1) of raw counts; "
                         "PyDESeq2 is refused to avoid fitting a count model to normalized data")
        return result
    samples = tumour + normal
    try:
        raw = pd.read_csv(matrix_path, sep="\t", index_col=0, usecols=lambda c: c == "Ensembl_ID" or c in samples)
        raw = raw.loc[:, samples]
        raw.index = raw.index.astype(str).str.split(".").str[0]
        raw = raw.loc[~raw.index.duplicated(keep="first")]
        counts_by_sample = _de_log2(raw).T
        # Independent prefilter applied without group knowledge.
        keep = (counts_by_sample >= 10).sum(axis=0) >= max(3, int(.10 * len(samples)))
        counts_by_sample = counts_by_sample.loc[:, keep]
        metadata = pd.DataFrame({factor: [contrast[0]] * len(tumour) + [contrast[1]] * len(normal)},
                                index=samples)
    except Exception as exc:
        result.reason = f"could not construct local count/design matrices: {type(exc).__name__}: {exc}"
        return result
    result.n_genes = int(counts_by_sample.shape[1])
    say(f"  [LOCAL-DE] {('PyDESeq2' if have_pydeseq2 else 'SciPy Welch/BH fallback')}: "
        f"{result.n_genes:,} filtered genes x {len(samples)} samples")

    fallback_reason = ""
    try:
        if have_pydeseq2:
            try:
                # PyDESeq2 may fail after fitting because restricted HPC/container
                # filesystems deny one of its temporary operations. This is an
                # environment failure, not grounds to throw away a valid local
                # exploratory result; retain the precise exception in the manifest
                # and proceed with the explicitly non-DESeq2 fallback.
                dds = DeseqDataSet(counts=counts_by_sample, metadata=metadata, design_factors=factor,
                                    refit_cooks=True, n_cpus=1)
                dds.deseq2()
                stats = DeseqStats(dds, contrast=[factor, contrast[0], contrast[1]])
                stats.summary()
                table = stats.results_df.copy()
                table.insert(0, "gene", table.index.astype(str))
                method = "pydeseq2"
            except Exception as exc:
                fallback_reason = f"PyDESeq2 failed: {type(exc).__name__}: {exc}"
                say(f"  [LOCAL-DE] {fallback_reason}; using SciPy Welch/BH fallback")
                table = _welch_log_expression(counts_by_sample, metadata, factor=factor, contrast=contrast)
                method = "scipy_welch_ttest_bh_exploratory"
        else:
            table = _welch_log_expression(counts_by_sample, metadata, factor=factor, contrast=contrast)
            method = "scipy_welch_ttest_bh_exploratory"
        table_path = out / "deseq2_results.tsv"
        table.to_csv(table_path, sep="\t", index=False)
        significant_path = out / "deseq2_fdr_0.05.tsv"
        table.loc[table["padj"].fillna(1) <= .05].to_csv(significant_path, sep="\t", index=False)
        pca = _pca_plot(counts_by_sample, metadata.rename(columns={factor: "sample_type"}), out / "pca.png")
        ma = _ma_plot(table, out / "ma_plot.png")
    except Exception as exc:
        result.reason = f"PyDESeq2 execution failed: {type(exc).__name__}: {exc}"
        return result

    result.outputs = {"DESeq2 results": str(table_path), "FDR significant genes": str(significant_path)}
    if pca:
        result.outputs["PCA"] = pca
    if ma:
        result.outputs["MA plot"] = ma
    result.top_table = table.sort_values("padj", na_position="last").head(25).to_dict("records")
    result.manifest = {"backend": "local_python", "method": method,
                       "factor": factor, "contrast": list(contrast), "transform_check": transform,
                       "prefilter": "count >= 10 in >= max(3, 10% of samples)",
                       "matrix": str(matrix_path), "clinical": str(clinical_path),
                       "pydeseq2_fallback_reason": fallback_reason or None,
                       "method_note": ("Negative-binomial count model fitted by PyDESeq2."
                                       if method == "pydeseq2" else
                                       "Exploratory Welch t-test on library-size-normalized log expression, with Benjamini--Hochberg correction; not a DESeq2 replacement.")}
    (out / "local_de_manifest.json").write_text(json.dumps(result.to_dict(), indent=2, default=str))
    result.ok = True
    say(f"  [LOCAL-DE] completed; {int((table['padj'].fillna(1) <= .05).sum()):,} FDR-significant genes")
    return result
