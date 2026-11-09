"""Data the source paper itself points to: accessions and repositories in its text.

Most papers name where their data live (a "Data availability" section, GEO accessions in the
methods, a GitHub link). The browsing agent used to search by keyword and never tried these,
so they are turned into direct URLs and handed to it as its first leads.
"""
from __future__ import annotations

import re

# (pattern, label, url template). Templates take the matched id as {id}.
_PATTERNS = [
    (r"\bGSE\d{3,7}\b", "GEO series", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={id}"),
    (r"\b(?:PRJNA|PRJEB)\d{3,8}\b", "BioProject", "https://www.ncbi.nlm.nih.gov/bioproject/{id}"),
    (r"\b(?:SRP|ERP)\d{4,9}\b", "SRA study", "https://www.ncbi.nlm.nih.gov/sra/?term={id}"),
    (r"\bphs\d{6}(?:\.v\d+\.p\d+)?\b", "dbGaP study (controlled access)",
     "https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id={id}"),
    (r"\bEGA[SD]\d{11}\b", "EGA dataset (controlled access)", "https://ega-archive.org/search/{id}"),
    (r"\bE-[A-Z]{4}-\d{1,7}\b", "ArrayExpress", "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/{id}"),
    (r"\bPXD\d{6}\b", "PRIDE proteomics", "https://www.ebi.ac.uk/pride/archive/projects/{id}"),
    (r"\bMTBLS\d{1,6}\b", "MetaboLights", "https://www.ebi.ac.uk/metabolights/{id}"),
    (r"\bST\d{6}\b", "Metabolomics Workbench",
     "https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?StudyID={id}"),
    (r"\bsyn\d{6,10}\b", "Synapse", "https://www.synapse.org/#!Synapse:{id}"),
]
_ZENODO = re.compile(r"10\.5281/zenodo\.(\d+)", re.I)
_FIGSHARE = re.compile(r"10\.6084/m9\.figshare\.(\d+)", re.I)
_GITHUB = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", re.I)


def _geo_suppl(acc: str) -> str:
    stem = acc[:-3] + "nnn" if len(acc) > 6 else "GSEnnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{stem}/{acc}/suppl/"


def accession_leads(text: str, limit: int = 8) -> list[str]:
    """Leads for the browsing agent, one per dataset the paper names, most direct first."""
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text or "")   # rejoin hyphenated line breaks
    leads: list[str] = []
    seen: set[str] = set()

    def add(key: str, lead: str) -> None:
        if key not in seen:
            seen.add(key)
            leads.append(lead)

    for pat, label, url in _PATTERNS:
        for acc in re.findall(pat, text):
            extra = f"; supplementary files: {_geo_suppl(acc)}" if acc.startswith("GSE") else ""
            add(acc, f"The source paper names {label} {acc}: {url.format(id=acc)}{extra}")
    for rid in _ZENODO.findall(text):
        add(f"zenodo{rid}", f"The source paper names Zenodo record {rid}: "
                            f"https://zenodo.org/api/records/{rid} (file list under 'files')")
    for rid in _FIGSHARE.findall(text):
        add(f"figshare{rid}", f"The source paper names figshare item {rid}: "
                              f"https://api.figshare.com/v2/articles/{rid}")
    for owner, repo in _GITHUB.findall(text):
        repo = re.sub(r"\.(git|$)", "", repo).rstrip(".")
        add(f"gh{owner}/{repo}".lower(), f"The source paper's code/data repository is GitHub "
                                        f"{owner}/{repo}: https://api.github.com/repos/{owner}/{repo}/contents")
    return leads[:limit]


def _get(url: str, timeout: float = 20.0) -> str:
    """Full body or ''. Not discovery.http_get, which truncates and would break JSON."""
    import requests
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "sovereign-biomedical-executor/0.1"})
        return r.text if r.status_code < 400 else ""
    except Exception:
        return ""


def _describe_geo(acc: str) -> str:
    txt = _get(f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=brief")
    field = lambda k: next((l.split("=", 1)[1].strip() for l in txt.splitlines()
                            if l.startswith(f"!Series_{k} =")), "")
    n_samples = sum(l.startswith("!Series_sample_id") for l in txt.splitlines())
    files = re.findall(r'href="([^"/?]+\.(?:gz|csv|tsv|txt|xlsx?|h5|h5ad|rds|tar|zip|mtx))"',
                       _get(_geo_suppl(acc)))
    return (f"GEO {acc}: {field('title')[:150]} | type: {field('type')} | samples: {n_samples} | "
            f"summary: {field('summary')[:300]} | files: {', '.join(files[:8]) or 'none listed'}")


def _describe_zenodo(rid: str) -> str:
    import json
    try:
        d = json.loads(_get(f"https://zenodo.org/api/records/{rid}") or "{}")
    except ValueError:
        return ""
    files = [f.get("key", "") for f in d.get("files", [])]
    return f"Zenodo {rid}: {d.get('metadata', {}).get('title', '')[:150]} | files: {', '.join(files[:8])}"


def _describe_github(owner: str, repo: str) -> str:
    import json
    try:
        items = json.loads(_get(f"https://api.github.com/repos/{owner}/{repo}/contents") or "[]")
    except ValueError:
        return ""
    names = [i.get("name", "") for i in items if isinstance(i, dict)]
    return f"GitHub {owner}/{repo}: top-level {', '.join(names[:15])}"


def describe_paper_data(text: str, limit_chars: int = 2500) -> str:
    """Short, verified description of the open datasets the paper names, for Requirements.

    Metadata and file names only. Fetched here, on the networked side, because Requirements
    has no network access.
    """
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text or "")
    lines: list[str] = []
    for acc in dict.fromkeys(re.findall(r"\bGSE\d{3,7}\b", text)):
        lines.append(_describe_geo(acc))
    for rid in dict.fromkeys(_ZENODO.findall(text)):
        lines.append(_describe_zenodo(rid))
    for owner, repo in dict.fromkeys(_GITHUB.findall(text)):
        lines.append(_describe_github(owner, re.sub(r"\.git$", "", repo).rstrip(".")))
    for pat, label, _ in _PATTERNS:
        if label.startswith(("GEO", "dbGaP", "EGA")):
            continue
        for acc in dict.fromkeys(re.findall(pat, text)):
            note = " (controlled access)" if "controlled" in label else ""
            lines.append(f"{label} {acc}{note}: named in the paper, contents not listed")
    for acc in dict.fromkeys(re.findall(r"\b(?:phs\d{6}|EGA[SD]\d{11})\b", text)):
        lines.append(f"{acc}: controlled access, not downloadable by the pipeline")
    out = "\n".join(f"  - {l}" for l in lines if l)
    return out[:limit_chars]
