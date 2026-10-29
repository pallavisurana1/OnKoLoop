"""Offline contract for the local Harmonizome context store."""
from __future__ import annotations

import csv
import gzip
import tempfile
from pathlib import Path

from .harmonizome import (DATASETS, HarmonizomeStore, _DownloadPageParser, _connect,
                          _ingest, _safe_distribution_path, select_profile_datasets,
                          CatalogDataset)


def _fixture(path: Path) -> None:
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["source", "source_desc", "source_id", "target", "target_desc",
                         "target_id", "weight"])
        writer.writerow(["GeneSym", "NA", "GeneID", "Pathway", "NA", "NA", "weight"])
        writer.writerow(["CHMP4C", "na", "29082", "ESCRT III complex", "na", "-1", "1"])
        writer.writerow(["TIPARP", "na", "25976", "DNA damage response", "na", "-2", "0.8"])


def _run() -> int:
    root = Path(tempfile.mkdtemp(prefix="onkoloop_harmonizome_"))
    raw = root / "fixture.txt.gz"
    _fixture(raw)
    con = _connect(root / "harmonizome.sqlite")
    try:
        with con:
            count = _ingest(con, DATASETS["reactome24"], raw,
                            source_url="https://example.test/fixture.txt.gz")
    finally:
        con.close()
    store = HarmonizomeStore(root)
    assert count == 2
    assert store.available()
    assert store.summary()["associations"] == 2
    rows = store.query_genes(["chmp4c"])
    assert len(rows) == 1 and rows[0]["attribute"] == "ESCRT III complex"
    assert rows[0]["evidence_role"] == "gene_prioritization"
    block = store.context_block(["TIPARP"])
    assert "NOT statistical validation" in block
    assert "independence_group" in block
    focused = store.query_genes(["TIPARP"], concepts="TIPARP controls DNA damage response")
    assert len(focused) == 1 and focused[0]["attribute"] == "DNA damage response"
    assert focused[0]["concept_filter"] == "matched"
    # Strict mode preserves the old return-empty contract.
    assert store.query_genes(["TIPARP"], concepts="unrelated ovarian angiogenesis",
                             strict_concepts=True) == []
    # Default mode now falls back to unfiltered priors instead of silently skipping,
    # and labels the rows so reports can distinguish the two paths.
    fallback = store.query_genes(["TIPARP"], concepts="unrelated ovarian angiogenesis")
    assert fallback and all(r["concept_filter"] == "no_overlap_fallback" for r in fallback)
    assert store.query_genes(["NOT_A_GENE"]) == []
    assert store.query_genes([None, "none", ""]) == []
    parser = _DownloadPageParser()
    parser.feed("""<table><tr><td><a href='resource/R'>Resource R</a></td>
      <td><a href='dataset/Test+Dataset'>Test Dataset</a></td><td>Description</td>
      <td>genomics</td><td>SNP</td><td>12</td><td>false</td></tr></table>""")
    assert len(parser.rows) == 1 and parser.rows[0].name == "Test Dataset"
    cancer = select_profile_datasets([
        CatalogDataset("CCLE", "CCLE Cell Line Gene Expression Profiles", "dataset/ccle",
                       "cell line data", "transcriptomics", "cell line"),
        CatalogDataset("Reactome", "Reactome Pathways 2024", "dataset/reactome",
                       "pathways", "annotations", "pathway"),
        CatalogDataset("Generic", "Generic Brain Expression", "dataset/brain",
                       "expression", "transcriptomics", "tissue"),
    ], "cancer")
    assert [dataset.name for dataset in cancer] == [
        "CCLE Cell Line Gene Expression Profiles", "Reactome Pathways 2024"]
    safe = _safe_distribution_path(
        root, "https://maayanlab.cloud/static/hdfs/harmonizome/data/test25/file.txt.gz")
    assert safe == root / "raw" / "test25" / "file.txt.gz"
    print("ONKOLOOP_HARMONIZOME_TEST: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run())
