"""Validated audit for paper-resolved GWAS Catalog association tables.

This capability does not infer non-replication from absence. The Catalog is a curated set of
reported associations, not a complete matrix of every tested variant in every cohort.
"""
from __future__ import annotations

import csv
import math
import re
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


GWAS_ANALYSIS_KINDS = {
    "gwas_association", "gwas_catalog_audit", "gwas_catalog_recurrence",
    "association_replication", "variant_association", "locus_replication",
}


def run_if_compatible(manifest: ProvisionManifest, *, out_dir: Path,
                      analysis_spec: Optional[dict] = None, claim_text: str = "",
                      log=None) -> Optional[dict]:
    """Run only when both the data *and the requested scientific test* are compatible.

    A GWAS table being present is not enough: an association audit cannot test enhancer
    activity, expression, methylation, chromatin, or another mechanistic claim.
    """
    emit = log or (lambda _message: None)
    spec = analysis_spec or {}
    kind = str(spec.get("kind", "")).strip().lower()
    capability_text = " ".join(map(str, spec.get("capability_terms") or [])).lower()
    if (kind == "other" and "gwas" in capability_text
            and any(term in capability_text for term in ("association", "recurrence", "replication"))):
        kind = "gwas_association"
    if kind not in GWAS_ANALYSIS_KINDS:
        emit(f"    [GWAS-AUDIT] declined: analysis kind {kind or 'unspecified'} is not a GWAS association/recurrence test")
        return None
    path = _compatible_table(manifest)
    if path is None:
        return None
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    leads = sorted({row["rsid"] for row in rows
                    if row["relation"] == "source_publication"
                    and row["paper_lead"].strip().lower() == "true"})
    if not leads:
        emit("    [GWAS-AUDIT] compatible table has no paper_lead rows; declining capability")
        return None

    requested_rsids = {x.lower() for x in re.findall(r"\brs\d+\b", claim_text, re.I)}
    if requested_rsids:
        matched = [rsid for rsid in leads if rsid.lower() in requested_rsids]
        if not matched:
            emit("    [GWAS-AUDIT] declined: claim-named variant is absent from paper lead rows")
            return None
        leads = matched

    per_variant: dict[str, dict[str, Any]] = {}
    for rsid in leads:
        source = [row for row in rows
                  if row["relation"] == "source_publication" and row["rsid"] == rsid]
        external = [row for row in rows
                    if row["relation"] == "comparable_publication" and row["rsid"] == rsid]
        source_p = [value for value in (_number(row["pvalue"]) for row in source)
                    if value is not None and 0 < value <= 1]
        external_p = [value for value in (_number(row["pvalue"]) for row in external)
                      if value is not None and 0 < value <= 1]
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
        "replication_assessable": False,
        "directional_verdict_allowed": False,
        # Catalog rows do not establish cohort independence or harmonized effects.
        "catalog_recurrence_observed": n_external > 0,
        "per_variant": per_variant,
        "audit_table": str(table),
        "evidence_scope": (
            "Source significance is catalog recuration. External recurrence is descriptive; "
            "absence is not evidence of failed replication."
        ),
        "produced_by": "validated_gwas_catalog_audit",
    }
