#!/usr/bin/env python3
"""Resolve a paper to compatible public data through explicit registry adapters.

The resolver never chooses a cancer cohort merely because it is locally available. It derives
paper identity from the PDF, resolves DOI/PMID through Europe PMC, classifies the study design,
and calls a compatible adapter. Downloads are cached across sessions and every choice is logged.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import requests

from fetch_gwasmeta_public_data import fetch as fetch_gwas_catalog

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)
PMID_RE = re.compile(r"(?:PMID\s*[: ]\s*|pubmed(?:\.ncbi\.nlm\.nih\.gov/)?)(\d{6,9})", re.I)


def _pdf_identity(path: Path) -> dict:
    metadata: dict[str, str] = {}
    text = ""
    try:
        import fitz
        with fitz.open(path) as document:
            metadata = document.metadata or {}
            # load_page(i) works in every PyMuPDF version; slicing a Document does not.
            text = "\n".join(
                document.load_page(i).get_text("text") for i in range(min(3, document.page_count))
            )
    except ImportError:
        # pdfinfo is available on many HPC login nodes and exposes enough metadata to resolve
        # normal publisher PDFs. PyMuPDF remains the richer path in the production environment.
        try:
            result = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True,
                                    timeout=30, check=True)
            for line in result.stdout.splitlines():
                key, separator, value = line.partition(":")
                if separator:
                    metadata[key.strip().lower()] = value.strip()
        except (FileNotFoundError, subprocess.SubprocessError):
            text = path.read_bytes()[:2_000_000].decode("latin-1", errors="ignore")
    joined = "\n".join(str(metadata.get(key, "")) for key in ("title", "subject")) + "\n" + text
    dois = DOI_RE.findall(joined)
    doi = dois[0].rstrip(".,;)]") if dois else ""
    pmids = PMID_RE.findall(joined)
    title = str(metadata.get("title") or "").strip()
    if not title:
        title = next((line.strip() for line in text.splitlines() if len(line.strip()) > 25), "")
    return {"title": title, "doi": doi.lower(), "pmid": pmids[0] if pmids else "",
            "text_sample": text[:20000]}


def _europe_pmc(identity: dict) -> dict:
    if identity["pmid"]:
        query = f'EXT_ID:{identity["pmid"]}'
    elif identity["doi"]:
        query = f'DOI:"{identity["doi"]}"'
    elif identity["title"]:
        query = f'TITLE:"{identity["title"]}"'
    else:
        raise RuntimeError("Could not extract a title, DOI, or PMID from the PDF")
    response = requests.get(EUROPE_PMC, params={"query": query, "format": "json",
                                                "resultType": "core", "pageSize": 5},
                            timeout=60, headers={"User-Agent": "OnKoLoop/0.2 paper-data resolver"})
    response.raise_for_status()
    results = response.json().get("resultList", {}).get("result", [])
    if not results:
        raise RuntimeError(f"Europe PMC could not resolve the paper ({query})")
    result = results[0]
    abstract = str(result.get("abstractText") or "")
    return {"pmid": str(result.get("pmid") or identity["pmid"]),
            "doi": str(result.get("doi") or identity["doi"]).lower(),
            "title": str(result.get("title") or identity["title"]),
            "journal": str(result.get("journalTitle") or ""),
            "publication_year": str(result.get("pubYear") or ""),
            "abstract": abstract,
            "abstract_rsids": list(dict.fromkeys(re.findall(r"\brs\d+\b", abstract, re.I))),
            "query": query}


def _study_type(identity: dict, record: dict) -> str:
    haystack = " ".join((identity["text_sample"], record["title"])).lower()
    if "genome-wide association" in haystack or re.search(r"\bgwas\b", haystack):
        return "gwas"
    return "unsupported"


def resolve(paper: Path, out_dir: Path, cache_dir: Path) -> dict:
    if not paper.is_file() or not paper.stat().st_size:
        raise RuntimeError(f"Paper is missing or empty: {paper}")
    out_dir.mkdir(parents=True, exist_ok=True)
    identity = _pdf_identity(paper)
    record = _europe_pmc(identity)
    study_type = _study_type(identity, record)
    decision = {
        "paper": str(paper), "pdf_identity": {k: v for k, v in identity.items() if k != "text_sample"},
        "resolved_publication": record, "study_type": study_type,
        "resolved_utc": datetime.now(timezone.utc).isoformat(),
    }
    if study_type != "gwas":
        decision.update({"status": "unsupported", "reason": (
            "No compatible deterministic adapter is installed for this study design. "
            "OnKoLoop refused to substitute an unrelated cohort."
        )})
        (out_dir / "paper_data_resolution.json").write_text(json.dumps(decision, indent=2) + "\n")
        raise RuntimeError(decision["reason"])

    provenance = fetch_gwas_catalog(
        out_dir, pubmed_id=record["pmid"], cache_dir=cache_dir / "gwas_catalog",
        output_name="paper_public_data.tsv", paper_title=record["title"],
        lead_rsids=record["abstract_rsids"],
    )
    decision.update({"status": "resolved", "adapter": "gwas_catalog",
                     "data_path": provenance["table"],
                     "provenance_path": str(out_dir / "paper_public_data_provenance.json"),
                     "scope": provenance["scope"]})
    manifest = out_dir / "paper_data_resolution.json"
    manifest.write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2))
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    args = parser.parse_args()
    resolve(args.paper, args.out_dir, args.cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
