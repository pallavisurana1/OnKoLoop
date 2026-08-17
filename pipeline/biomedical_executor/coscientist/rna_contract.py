"""Validated local input contract for bulk RNA-seq differential expression."""
from __future__ import annotations

import csv
import gzip
from pathlib import Path
from typing import Callable, Optional

TUMOUR_TYPES = ("Primary Tumor",)
NORMAL_TYPES = ("Solid Tissue Normal",)
MIN_GROUP = 3


def _sample_key(value: str) -> str:
    """Normalise TCGA aliquot identifiers to sample-level keys; preserve other IDs exactly."""
    value = str(value or "").strip()
    parts = value.split("-")
    if len(parts) >= 4 and parts[0].upper() == "TCGA":
        sample = parts[3].upper()
        if len(sample) >= 2 and sample[:2].isdigit():
            sample = sample[:2]
        return "-".join([p.upper() for p in parts[:3]] + [sample])
    return value


def assign_groups(matrix_path: str | Path, clinical_path: str | Path, *,
                  tumour_types: tuple = TUMOUR_TYPES,
                  normal_types: tuple = NORMAL_TYPES) -> tuple[list[str], list[str], dict]:
    """Join a gene-by-sample matrix to GDC sample metadata with exact group labels."""
    matrix_path = Path(matrix_path)
    opener = gzip.open if matrix_path.suffix == ".gz" else open
    with opener(matrix_path, "rt", encoding="utf-8", errors="replace") as handle:
        columns = handle.readline().rstrip("\n").split("\t")[1:]
    with open(clinical_path, encoding="utf-8", errors="replace") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    labels = {_sample_key(r.get("sample_barcode", "")): r.get("sample_type", "")
              for r in rows if r.get("sample_barcode")}
    keys = {column: _sample_key(column) for column in columns}
    tumour = [column for column in columns if labels.get(keys[column]) in tumour_types]
    normal = [column for column in columns if labels.get(keys[column]) in normal_types]
    unmatched = [column for column in columns if keys[column] not in labels]
    other = [column for column in columns if keys[column] in labels and column not in tumour and column not in normal]
    breakdown: dict[str, int] = {}
    for column in columns:
        label = labels.get(keys[column], "(not in clinical table)")
        breakdown[label] = breakdown.get(label, 0) + 1
    return tumour, normal, {"matrix_columns": len(columns), "joined": len(columns) - len(unmatched),
                             "unmatched_columns": len(unmatched), "unmatched_examples": unmatched[:5],
                             "sample_type_breakdown": breakdown, "tumour_types_used": list(tumour_types),
                             "normal_types_used": list(normal_types), "excluded_from_test": len(other),
                             "note": "Groups match exact sample_type; blood-derived normals are excluded."}


def verify_log2_transform(matrix_path: str | Path, *, n_rows: int = 2000, tol: float = .01,
                          log: Optional[Callable[[str], None]] = None) -> dict:
    """Confirm whether ``2**x - 1`` recovers integer counts before a count-model run."""
    say = log or (lambda _: None)
    path = Path(matrix_path); opener = gzip.open if path.suffix == ".gz" else open
    checked = noninteger = 0; worst = mx = 0.0
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        next(handle, None)
        for i, line in enumerate(handle):
            if i >= n_rows: break
            for token in line.rstrip("\n").split("\t")[1:]:
                try: value = float(token)
                except ValueError: continue
                checked += 1; mx = max(mx, value)
                if value > 64:
                    noninteger += 1; worst = max(worst, 1.0); continue
                recovered = 2.0 ** value - 1.0
                deviation = abs(recovered - round(recovered))
                if deviation > max(tol, 1e-4 * abs(recovered)):
                    noninteger += 1; worst = max(worst, deviation / max(1.0, abs(recovered)))
    fraction = noninteger / checked if checked else 1.0
    is_counts = checked > 0 and fraction < .01
    verdict = ("log2(count+1) of integer counts confirmed" if is_counts else
               "values are not recoverable integer counts; do not use a count-model backend")
    say(f"  [RNA-CONTRACT] transform check: {checked:,} values; {fraction:.2%} non-integer after recovery")
    return {"checked": checked, "fraction_non_integer": round(fraction, 5),
            "worst_deviation": round(worst, 5), "max_value": round(mx, 3),
            "is_log2_counts": is_counts, "verdict": verdict,
            "recommended_delog2": is_counts}
