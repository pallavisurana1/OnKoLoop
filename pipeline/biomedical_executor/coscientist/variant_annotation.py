"""Aggregate variant annotation for rsids named by a hypothesis — the deterministic "look it
up on the web" step.

Observed live failure this exists for: an rsid hypothesis (rs757210 × HNF1B) could only be
tested at aggregate scale, but nothing staged aggregate variant data, so the coder invented
per-sample files and the run died. This module fetches what IS publicly knowable about each
rsid — alleles, MAF, consequence, mapped phenotypes — from the Ensembl variation REST API
(the reliable dbSNP-equivalent; no search engine, no LLM) and stages it as a small TSV with
per-row provenance (source URL + UTC timestamp), the same labelled posture as the
Harmonizome online fallback. This is ANNOTATION, never individual-level data, and the
`detail` on its manifest item says so.

Fail-safe: every failure returns None and logs why; nothing here can block a run.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

_RSID_RE = re.compile(r"\brs\d{3,}\b", re.IGNORECASE)
_ENSEMBL_URL = "https://rest.ensembl.org/variation/human/{rsid}?phenotypes=1"
_TIMEOUT = 30.0
_MAX_RSIDS = 8

COLUMNS = ("rsid", "alleles", "maf", "most_severe_consequence", "var_class",
           "mapped_genes", "phenotypes", "source_url", "accessed_utc")


def extract_rsids(text: str) -> list[str]:
    """Every distinct rsid in `text`, order preserved, capped at 8."""
    seen: dict[str, None] = {}
    for m in _RSID_RE.finditer(text or ""):
        seen.setdefault(m.group(0).lower(), None)
    return list(seen)[:_MAX_RSIDS]


def _default_get(url: str) -> Optional[dict]:
    import requests
    r = requests.get(url, headers={"Accept": "application/json"}, timeout=_TIMEOUT)
    if r.status_code != 200:
        return None
    return r.json()


def fetch(rsids: list[str], out_dir: Path, *, log=None,
          http_get: Callable[[str], Optional[dict]] = _default_get) -> Optional[Path]:
    """Stage `<out_dir>/variant_annotation.tsv` for the rsids that resolve. None if none did."""
    say = log or (lambda _msg: None)
    rows = []
    for rsid in rsids:
        url = _ENSEMBL_URL.format(rsid=rsid)
        try:
            data = http_get(url)
        except Exception as e:                      # network/parse trouble is a miss, not a crash
            say(f"  [VARIANT] {rsid}: lookup failed ({type(e).__name__}: {e})")
            continue
        if not isinstance(data, dict) or not data:
            say(f"  [VARIANT] {rsid}: no record at Ensembl")
            continue
        mappings = data.get("mappings") or []
        phen = data.get("phenotypes") or []
        genes = sorted({str(p.get("genes")) for p in phen if p.get("genes")})
        rows.append({
            "rsid": rsid,
            "alleles": (mappings[0].get("allele_string", "") if mappings else ""),
            "maf": data.get("MAF", ""),
            "most_severe_consequence": data.get("most_severe_consequence", ""),
            "var_class": data.get("var_class", ""),
            "mapped_genes": ";".join(genes),
            "phenotypes": ";".join(str(p.get("trait", ""))[:80] for p in phen[:12]),
            "source_url": url,
            "accessed_utc": datetime.now(timezone.utc).isoformat(),
        })
        say(f"  [VARIANT] {rsid}: annotated ({rows[-1]['most_severe_consequence'] or 'no consequence'}, "
            f"{len(phen)} phenotype record(s))")
    if not rows:
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "variant_annotation.tsv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return path


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Stage Ensembl variant annotation for rsids.")
    ap.add_argument("text", help="Free text containing rsids (e.g. the hypothesis statement).")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args(argv)
    rsids = extract_rsids(args.text)
    path = fetch(rsids, Path(args.out_dir), log=print)
    print(json.dumps({"rsids": rsids, "staged": str(path) if path else None}))
    return 0 if path else 1


if __name__ == "__main__":
    raise SystemExit(main())
