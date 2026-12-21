#!/usr/bin/env python3
"""Check every external API and local resource the OnKoLoop runs depend on, from THIS node.

Run it on a compute node (that is where jobs run), e.g.:
  srun -p tier1q -c 1 --mem=2G -t 00:10:00 --export=ALL python experiments/manuscript2026/check_apis.py

Each line: OK / FAIL, HTTP status, latency, and what uses that service. A real minimal query is
sent (not just a ping), so "OK" means the service answered with data.
"""
from __future__ import annotations

import os
import socket
import time
from pathlib import Path

import requests

UA = {"User-Agent": "onkoloop-check/1.0 (research use)"}
CHECKS = [
    # (name, url, params, used by)
    ("Europe PMC", "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
     {"query": "IDO1 epacadostat", "format": "json", "pageSize": 1}, "claim literature checks"),
    ("Semantic Scholar", "https://api.semanticscholar.org/graph/v1/paper/search",
     {"query": "IDO1 ovarian cancer", "limit": 1, "fields": "title"}, "related-paper discovery"),
    ("OpenAlex", "https://api.openalex.org/works", {"search": "IDO1 epacadostat", "per-page": 1}, "literature lookups"),
    ("NCBI E-utilities", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
     {"db": "pubmed", "term": "IDO1", "retmode": "json", "retmax": 1}, "PubMed lookups"),
    ("Harmonizome API", "https://maayanlab.cloud/Harmonizome/api/1.0/gene/IDO1", None, "gene-attribute priors (online fallback)"),
    ("Ensembl REST", "https://rest.ensembl.org/lookup/symbol/homo_sapiens/IDO1",
     {"content-type": "application/json"}, "gene/ID mapping"),
    ("UCSC Genome API", "https://api.genome.ucsc.edu/getData/track",
     {"genome": "hg38", "track": "knownGene", "chrom": "chr8", "start": 39913000, "end": 39929000}, "genome annotation"),
    ("cBioPortal API", "https://www.cbioportal.org/api/studies/paad_utsw_2015", None, "cohort metadata"),
    ("cBioPortal DataHub", "https://cbioportal-datahub.s3.amazonaws.com/acbc_mskcc_2015.tar.gz", "HEAD", "BioDSA-1K cohort download"),
    ("Hugging Face", "https://huggingface.co/api/datasets/zifeng-ai/BioDSA-1K", None, "dataset download"),
    ("Gemini API", "https://generativelanguage.googleapis.com/v1beta/models",
     {"key": os.getenv("GEMINI_API_KEY", "")}, "Gemini models"),
    ("NVIDIA NIM", "https://integrate.api.nvidia.com/v1/models", None, "NIM models / judge"),
    ("OpenRouter", "https://openrouter.ai/api/v1/models", None, "OpenRouter models (blocked on Randi so far)"),
    ("Ollama cloud", "https://ollama.com/api/tags", None, ":cloud models (e.g. kimi-k2.6:cloud)"),
]


def check(name, url, params):
    started = time.perf_counter()
    try:
        if params == "HEAD":
            r = requests.head(url, headers=UA, timeout=20, allow_redirects=True)
        else:
            headers = dict(UA)
            if "nvidia.com" in url and os.getenv("NVIDIA_NIM_API_KEY"):
                headers["Authorization"] = f"Bearer {os.getenv('NVIDIA_NIM_API_KEY')}"
            r = requests.get(url, params=params, headers=headers, timeout=20)
        ms = (time.perf_counter() - started) * 1000
        ok = r.status_code < 400 and (params == "HEAD" or len(r.content) > 20)
        return ok, f"HTTP {r.status_code}", ms
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:90]}", (time.perf_counter() - started) * 1000


def main() -> int:
    print(f"node: {socket.gethostname()}   https_proxy={os.getenv('https_proxy') or os.getenv('HTTPS_PROXY') or '-'}\n")
    print("== External services")
    fails = 0
    for name, url, params, used in CHECKS:
        ok, msg, ms = check(name, url, params)
        fails += not ok
        print(f"  {'OK  ' if ok else 'FAIL'} {name:20s} {msg:42s} {ms:7.0f} ms   ({used})")
    print("\n== Local resources (from hpc.env / paths.sh)")
    local = [("OptimusKG requirements subset", os.getenv("BIOEXEC_KG"), ["nodes.parquet", "edges.parquet"]),
             ("OptimusKG executor subset", os.getenv("BIOEXEC_KG_EXEC"), ["nodes.parquet"]),
             ("Harmonizome local store", os.getenv("BIOEXEC_HARMONIZOME"), []),
             ("Ollama model store", os.getenv("OLLAMA_MODELS"), []),
             ("SciFact", (os.getenv("ONKO_DATA_ROOT") or "") + "/scifact", ["claims_dev.jsonl", "corpus.jsonl"]),
             ("BioDSA-1K", (os.getenv("ONKO_DATA_ROOT") or "") + "/BioDSA-1K", ["biodsa_1k_hypothesis.parquet"])]
    for name, root, files in local:
        p = Path(root or "")
        if not root or not p.exists():
            print(f"  MISSING {name:30s} {root or '(env var not set: source experiments/hpc/paths.sh)'}"); fails += 1; continue
        missing = [f for f in files if not (p / f).exists()]
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.is_dir() and not files else None
        print(f"  {'OK     ' if not missing else 'PARTIAL'} {name:30s} {p}" + (f"  missing {missing}" if missing else "")
              + (f"  ({size:.1f} GB)" if size else ""))
    print(f"\n{fails} problem(s). FAIL on a service only matters if your runs use it (see the right-hand column).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
