#!/usr/bin/env python3
"""Fetch GWAS Catalog associations for a publication (GWAS adapter implementation)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

CATALOG_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gwas/releases/latest/"
    "gwas-catalog-associations-full.zip"
)
DEFAULT_PUBMED_ID = "23535730"

FIELDS = {
    "pubmed_id": ("PUBMEDID",), "study": ("STUDY",), "trait": ("DISEASE/TRAIT",),
    "initial_sample": ("INITIAL SAMPLE SIZE",),
    "replication_sample": ("REPLICATION SAMPLE SIZE",), "region": ("REGION",),
    "reported_gene": ("REPORTED GENE(S)",), "rsid": ("SNPS", "SNP_ID_CURRENT"),
    "risk_allele": ("STRONGEST SNP-RISK ALLELE",), "pvalue": ("P-VALUE",),
    "pvalue_text": ("P-VALUE (TEXT)",), "or_beta": ("OR or BETA",),
    "ci": ("95% CI (TEXT)",), "mapped_gene": ("MAPPED_GENE",),
    "study_accession": ("STUDY ACCESSION",),
}
OUTPUT_FIELDS = ("relation", "paper_lead", *FIELDS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pick(row: dict, names: tuple[str, ...]) -> str:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return str(value)
    return ""


def _catalog_archive(cache_dir: Path) -> tuple[Path, dict]:
    """Download the bulk release once and reuse it for every GWAS paper in later runs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "gwas-catalog-associations-full.zip"
    metadata_path = cache_dir / "gwas-catalog-associations-full.meta.json"
    if archive.is_file() and zipfile.is_zipfile(archive):
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        return archive, {**metadata, "cache_status": "hit"}

    partial = archive.with_suffix(".zip.partial")
    response = requests.get(
        CATALOG_URL, stream=True, timeout=(20, 900),
        headers={"User-Agent": "OnKoLoop/0.2 reproducible paper-data resolver"},
    )
    response.raise_for_status()
    with partial.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
    if not zipfile.is_zipfile(partial):
        partial.unlink(missing_ok=True)
        raise RuntimeError("Downloaded GWAS Catalog release is not a valid ZIP archive")
    partial.replace(archive)
    metadata = {
        "source_url": CATALOG_URL,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "etag": response.headers.get("ETag", ""),
        "last_modified": response.headers.get("Last-Modified", ""),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": _sha256(archive),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return archive, {**metadata, "cache_status": "downloaded"}


def fetch(out_dir: Path, *, pubmed_id: str = DEFAULT_PUBMED_ID,
          cache_dir: Path | None = None,
          output_name: str = "gwasmeta_gwas_catalog_associations.tsv",
          paper_title: str = "", lead_rsids: list[str] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    archive, release = _catalog_archive(cache_dir or out_dir / ".cache")
    lead_set = {str(rs).lower() for rs in (lead_rsids or [])}
    source_rows = []
    with zipfile.ZipFile(archive) as bundle:
        members = [name for name in bundle.namelist()
                   if name.lower().endswith((".tsv", ".txt"))]
        if not members:
            raise RuntimeError("GWAS Catalog ZIP contains no TSV/TXT association table")
        with bundle.open(members[0]) as binary:
            reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig"),
                                    delimiter="\t")
            for raw in reader:
                if _pick(raw, FIELDS["pubmed_id"]) != pubmed_id:
                    continue
                row = {name: _pick(raw, aliases) for name, aliases in FIELDS.items()}
                row["relation"] = "source_publication"
                row["paper_lead"] = "true" if row["rsid"].lower() in lead_set else "false"
                source_rows.append(row)
    if not source_rows:
        raise RuntimeError(f"GWAS Catalog returned no associations for PMID {pubmed_id}")

    # Comparable data means the same catalog phenotype in other publications—not a convenient
    # but unrelated cancer cohort. Exact case-insensitive matching is intentionally conservative.
    traits = {row["trait"].strip().casefold() for row in source_rows if row["trait"].strip()}
    comparable_rows = []
    with zipfile.ZipFile(archive) as bundle:
        members = [name for name in bundle.namelist()
                   if name.lower().endswith((".tsv", ".txt"))]
        with bundle.open(members[0]) as binary:
            reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig"),
                                    delimiter="\t")
            for raw in reader:
                other_pmid = _pick(raw, FIELDS["pubmed_id"])
                trait = _pick(raw, FIELDS["trait"])
                if other_pmid == pubmed_id or trait.strip().casefold() not in traits:
                    continue
                row = {name: _pick(raw, aliases) for name, aliases in FIELDS.items()}
                row["relation"] = "comparable_publication"
                row["paper_lead"] = "true" if row["rsid"].lower() in lead_set else "false"
                comparable_rows.append(row)
    rows = source_rows + comparable_rows
    rows.sort(key=lambda row: (row["relation"], row["pubmed_id"], row["rsid"],
                               row["pvalue"]))
    table = out_dir / output_name
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    provenance = {
        "adapter": "gwas_catalog",
        "source": "NHGRI-EBI GWAS Catalog full associations download",
        "source_url": CATALOG_URL,
        "source_pubmed_id": pubmed_id,
        "paper_title": paper_title or rows[0].get("study", ""),
        "accessed_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(rows),
        "source_publication_rows": len(source_rows),
        "comparable_publication_rows": len(comparable_rows),
        "comparable_pubmed_ids": sorted({row["pubmed_id"] for row in comparable_rows}),
        "matched_traits": sorted(traits),
        "paper_lead_rsids": sorted(lead_set),
        "table": str(table),
        "table_sha256": _sha256(table),
        "release": release,
        "scope": (
            "literature-curated top associations from the source and phenotype-matched other "
            "publications; other-publication rows provide external comparison but are not full "
            "summary statistics or individual-level genotypes"
        ),
    }
    provenance_path = out_dir / "paper_public_data_provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    # Compatibility name for the original one-paper experiment.
    legacy = out_dir / "gwasmeta_public_data_provenance.json"
    if legacy != provenance_path:
        shutil.copyfile(provenance_path, legacy)
    print(json.dumps({"provenance": str(provenance_path), **provenance}, indent=2))
    return provenance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--pubmed-id", default=DEFAULT_PUBMED_ID)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-name", default="gwasmeta_gwas_catalog_associations.tsv")
    args = parser.parse_args()
    fetch(args.out_dir, pubmed_id=args.pubmed_id, cache_dir=args.cache_dir,
          output_name=args.output_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
