"""Validated audit for paper-resolved GWAS Catalog association tables.

This capability does not infer non-replication from absence. The Catalog is a curated set of
reported associations, not a complete matrix of every tested variant in every cohort.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Optional

from .resources import ProvisionManifest

REQUIRED = {"relation", "paper_lead", "pubmed_id", "rsid", "pvalue", "or_beta"}


def _compatible_table(manifest: ProvisionManifest) -> Optional[Path]:
    for item in manifest.items:
        if item.kind != "dataset" or not item.path or item.status not in {"staged", "cached"}:
            continue
        path = Path(item.path)
        if path.suffix.lower() not in {".tsv", ".txt", ".csv"}:
            continue
        try:
            with path.open(encoding="utf-8-sig", errors="replace") as handle:
                header = handle.readline().rstrip("\r\n").split("\t")
        except OSError:
            continue
        if REQUIRED <= set(header):
            return path
    return None


def _number(value: Any) -> Optional[float]:
    try:
        number = float(str(value).replace("<", "").replace(">", "").strip())
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def run_if_compatible(manifest: ProvisionManifest, *, out_dir: Path, log=None) -> Optional[dict]:
    path = _compatible_table(manifest)
    if path is None:
        return None
    emit = log or (lambda _message: None)
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    leads = sorted({row["rsid"] for row in rows
                    if row["relation"] == "source_publication"
                    and row["paper_lead"].strip().lower() == "true"})
    if not leads:
        emit("    [GWAS-AUDIT] compatible table has no paper_lead rows; declining capability")
        return None

    per_variant: dict[str, dict[str, Any]] = {}
    for rsid in leads:
        source = [row for row in rows
                  if row["relation"] == "source_publication" and row["rsid"] == rsid]
        external = [row for row in rows
                    if row["relation"] == "comparable_publication" and row["rsid"] == rsid]
        source_p = [value for value in (_number(row["pvalue"]) for row in source)
                    if value is not None and value > 0]
        external_p = [value for value in (_number(row["pvalue"]) for row in external)
                      if value is not None and value > 0]
        pubs = sorted({row["pubmed_id"] for row in external if row["pubmed_id"]})
        per_variant[rsid] = {
            "source_rows": len(source),
            "source_min_p": min(source_p) if source_p else None,
            "source_genomewide_significant": bool(source_p and min(source_p) <= 5e-8),
            "source_effects": [value for value in (_number(row["or_beta"]) for row in source)
                               if value is not None],
            "external_catalog_rows": len(external),
            "external_pubmed_ids": pubs,
            "external_min_p": min(external_p) if external_p else None,
            "external_recurrence_observed": bool(external),
            "replication_interpretation": (
                "catalog recurrence observed; cohort independence still requires review"
                if external else
                "not assessable: absence from curated significant-association rows is not non-replication"
            ),
        }

    n_source_sig = sum(bool(row["source_genomewide_significant"])
                       for row in per_variant.values())
    n_external = sum(bool(row["external_recurrence_observed"])
                     for row in per_variant.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    table = out_dir / "gwas_association_audit.tsv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["rsid", "source_min_p", "source_genomewide_significant",
                         "external_catalog_rows", "external_pubmed_ids",
                         "external_recurrence_observed", "replication_interpretation"])
        for rsid, result in per_variant.items():
            writer.writerow([rsid, result["source_min_p"],
                             result["source_genomewide_significant"],
                             result["external_catalog_rows"],
                             ";".join(result["external_pubmed_ids"]),
                             result["external_recurrence_observed"],
                             result["replication_interpretation"]])
    emit(f"    [GWAS-AUDIT] {len(leads)} abstract-named lead variants; "
         f"{n_source_sig} genome-wide significant in source rows; "
         f"{n_external} with external catalog recurrence")
    return {
        "n": len(leads),
        "n_lead_variants": len(leads),
        "n_source_genomewide_significant": n_source_sig,
        "n_external_catalog_recurrence": n_external,
        "source_claim_recuration_only": True,
        "replication_assessable": n_external > 0,
        "directional_verdict_allowed": n_external > 0,
        "per_variant": per_variant,
        "audit_table": str(table),
        "evidence_scope": (
            "Source significance is catalog recuration. External recurrence is descriptive; "
            "absence is not evidence of failed replication."
        ),
        "produced_by": "validated_gwas_catalog_audit",
    }
