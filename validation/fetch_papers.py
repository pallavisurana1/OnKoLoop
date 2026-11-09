#!/usr/bin/env python3
"""Fetch papers + supplements for the OnKoLoop validation pairs, one directory per pair.

Engine: fulltext-article-downloader (pip install fulltext-article-downloader), which chains publisher
APIs, Unpaywall, Europe PMC, OSTI, Semantic Scholar, arXiv, etc., verifies the PDF title, and can fetch
supplements. This script adds: id resolution from the manifest (Europe PMC API), the per-pair directory
layout, provenance records, a PMC-cloud (AWS) text/XML fallback, and a status table.

Layout (under --root, default ./pairs):
  <pair_id>/pair.json
  <pair_id>/{flawed,comparator}/{paper,supplement,results}/
  <pair_id>/critique/NN_*/{paper,supplement}/

Setup:  pip install fulltext-article-downloader      (optional extras: [tls] for hosts that reject plain clients)
        export UNPAYWALL_EMAIL=pallavigungun@gmail.com          (needed by Unpaywall/Crossref; stays local)
        optional keys: ELSEVIER_API_KEY, WILEY_API_KEY, SPRINGER_API_KEY, SEMANTIC_SCHOLAR_API_KEY, NCBI_API_KEY
        (or run `fulltext-config`). Paywalled papers succeed only where your key/network is entitled
        (e.g. on the UChicago VPN or campus network); otherwise MANUAL_DOWNLOAD.txt is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
UA = "onkoloop-validation-fetcher/2.0 (research use)"
SLEEP = float(os.environ.get("FETCH_SLEEP", "0.4"))
SUPP_EXT = {".zip", ".pdf", ".txt", ".csv", ".tsv", ".xls", ".xlsx", ".doc", ".docx", ".r", ".rnw", ".rda", ".rdata", ".gz", ".tgz", ".html"}
VERBOSE = True

S = requests.Session()
S.headers.update({"User-Agent": UA})


def log(msg: str):
    print(msg, flush=True)


def slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n] or "item"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def get(url, **kw):
    time.sleep(SLEEP)
    kw.setdefault("timeout", 60)
    kw.setdefault("allow_redirects", True)
    try:
        r = S.get(url, **kw)
    except Exception as exc:
        if VERBOSE:
            print(f"      GET {url}\n        -> ERROR {type(exc).__name__}: {exc}", flush=True)
        raise
    if VERBOSE:
        print(f"      GET {url}\n        -> {r.status_code} {r.headers.get('Content-Type', '?').split(';')[0]} "
              f"{len(r.content):,} B", flush=True)
    return r


def save_bytes(path: Path, data: bytes, prov: list, source: str, url: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    prov.append({"file": str(path.name), "source": source, "url": url, "sha256": sha256(path),
                 "bytes": len(data), "retrieved": datetime.now(timezone.utc).isoformat()})
    log(f"   saved {path} ({len(data):,} bytes) via {source}")


# ---------------------------------------------------------------- id resolution (Europe PMC API)
def resolve_ids(rec: dict) -> dict:
    """Fill pmid/pmcid/doi/title from Europe PMC. Never overwrites ids you supplied."""
    q = None
    if rec.get("pmcid"):
        q = f"PMCID:{rec['pmcid']}"
    elif rec.get("pmid"):
        q = f"EXT_ID:{rec['pmid']} AND SRC:MED"
    elif rec.get("doi"):
        q = f"DOI:\"{rec['doi']}\""
    elif rec.get("search_query"):
        q = rec["search_query"]
    if not q:
        return rec
    if rec.get("doi") and rec.get("pmcid"):
        return rec
    try:
        r = get(f"{EPMC}/search", params={"query": q, "format": "json", "resultType": "core", "pageSize": 5})
        r.raise_for_status()
        hits = r.json().get("resultList", {}).get("result", [])
        if not hits and rec.get("search_query") and q != rec["search_query"]:
            r = get(f"{EPMC}/search", params={"query": rec["search_query"], "format": "json", "resultType": "core", "pageSize": 5})
            hits = r.json().get("resultList", {}).get("result", [])
    except Exception as exc:
        log(f"   id lookup failed ({q}): {exc}")
        return rec
    if not hits:
        log(f"   no Europe PMC record for: {q}")
        return rec
    notice = re.compile(r"^\s*(retraction|retracted:? retraction|erratum|correction|expression of concern|"
                        r"comment|reply|corrigendum)\b", re.I)

    def is_notice(h):
        types = json.dumps(h.get("pubTypeList") or {}).lower()
        return bool(notice.match(h.get("title") or "")) or "retraction of publication" in types or "published erratum" in types

    good = [h for h in hits if not is_notice(h)]
    if not good:
        log("   only retraction/correction notices matched; add a doi or pmid for the original article")
        return rec
    h = good[0]
    for key in ("pmid", "pmcid", "doi", "title"):
        if not rec.get(key) and h.get(key):
            rec[key] = h[key]
    return rec


# ---------------------------------------------------------------- fulltext-article-downloader
def have_engine() -> bool:
    try:
        import fulltext_article_downloader  # noqa: F401
        return True
    except Exception:
        return False


def identifiers_for(rec: dict) -> list[str]:
    ids = []
    if rec.get("doi"):
        ids.append(rec["doi"])
    if rec.get("arxiv"):
        ids.append(f"arXiv:{rec['arxiv']}")
    if rec.get("pmcid"):
        ids.append(rec["pmcid"])
    return ids


def engine_fetch(rec: dict, side_dir: Path, prov: list) -> dict:
    """Run fulltext-article-downloader for each identifier until a PDF is obtained; supplements go to supplement/."""
    from fulltext_article_downloader import fetch
    paper_dir, supp_dir = side_dir / "paper", side_dir / "supplement"
    out = {"pdf": False, "supp": False, "errors": []}
    existing = [p for p in paper_dir.glob("*.pdf") if not p.name.startswith(".")]
    if existing:
        log(f"   PDF already present: {existing[0].name}")
        out["pdf"] = True
    for ident in ([] if out["pdf"] else identifiers_for(rec)):
        log(f"   fulltext-article-downloader <- {ident}")
        r = fetch(ident, str(paper_dir), supplements=True)
        prov.append({"file": Path(r["path"]).name if r.get("path") else None, "source": f"fulltext-article-downloader:{r.get('source')}",
                     "identifier": ident, "note": r.get("note"), "success": r.get("success"),
                     "attempts": r.get("attempts"), "retrieved": datetime.now(timezone.utc).isoformat()})
        for sp in r.get("supplements") or []:
            sp = Path(sp if isinstance(sp, str) else sp.get("path", ""))
            if sp.is_file():
                supp_dir.mkdir(parents=True, exist_ok=True)
                dest = supp_dir / sp.name
                shutil.move(str(sp), dest)
                prov.append({"file": f"supplement/{sp.name}", "source": "fulltext-article-downloader", "sha256": sha256(dest),
                             "retrieved": datetime.now(timezone.utc).isoformat()})
                out["supp"] = True
        if r.get("success") and r.get("path"):
            log(f"   OK via {r.get('source')}: {r['path']}" + (f"  [{r['note']}]" if r.get("note") else ""))
            out["pdf"] = str(r["path"]).lower().endswith(".pdf")
            break
        out["errors"].append(r.get("error") or "unknown failure")
        log(f"   failed: {(r.get('error') or '')[:300]}")
    return out


# ---------------------------------------------------------------- PMC cloud service (AWS open data)
S3_BUCKETS = [b for b in os.environ.get("PMC_S3_BUCKETS", "pmc-oa-opendata").split(",") if b]


def fetch_aws(rec: dict, side_dir: Path, prov: list) -> dict:
    """PMC's open-data bucket: lists keys under <PMCID>.<version>/ and downloads the newest version.
    PDF, JATS XML, text and metadata go to paper/; any other file (media, supplements) to supplement/.
    Only open-access-licensed articles are present; an empty listing just means 'not in the bucket'."""
    res = {"pdf": False, "xml": False, "supp": False}
    pmcid = rec.get("pmcid")
    if not pmcid:
        return res
    from urllib.parse import quote
    for bucket in S3_BUCKETS:
        base = f"https://{bucket}.s3.amazonaws.com"
        try:
            r = get(f"{base}/", params={"list-type": "2", "prefix": f"{pmcid}."})
        except Exception:
            continue
        keys = re.findall(r"<Key>([^<]+)</Key>", r.text) if r.ok else []
        versions = {}
        for k in keys:
            m = re.match(rf"^{pmcid}\.(\d+)/", k)
            if m:
                versions.setdefault(int(m.group(1)), []).append(k)
        if not versions:
            log(f"   not in s3://{bucket} (not an open-access-licensed article, or no such id)")
            continue
        ver = max(versions)
        log(f"   s3://{bucket}: {len(versions[ver])} object(s) for {pmcid}.{ver}")
        for k in sorted(versions[ver]):
            rel = k.split("/", 1)[1] if "/" in k else k
            if not rel or k.endswith("/"):
                continue
            ext = Path(rel).suffix.lower()
            is_main = "/" not in rel and ext in {".pdf", ".xml", ".txt", ".json"}
            out = (side_dir / ("paper" if is_main else "supplement") / rel)
            if out.exists():
                res["pdf"] |= ext == ".pdf" and is_main
                continue
            try:
                rr = get(f"{base}/{quote(k)}", timeout=300)
            except Exception:
                continue
            if rr.ok:
                save_bytes(out, rr.content, prov, f"s3:{bucket}", f"{base}/{k}")
                res["pdf"] |= ext == ".pdf" and is_main and is_pdf(rr.content)
                res["xml"] |= ext == ".xml" and is_main
                res["supp"] |= not is_main
        return res
    return res


def jats_to_text(xml_bytes: bytes) -> str:
    """Plain text from a JATS full-text XML (title, abstract, body, figure/table captions)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_bytes)

    def txt(el):
        return " ".join("".join(el.itertext()).split())

    out = []
    t = root.find(".//article-title")
    if t is not None:
        out.append(txt(t))
    a = root.find(".//abstract")
    if a is not None:
        out += ["", "ABSTRACT", txt(a)]
    body = root.find(".//body")
    if body is not None:
        for sec in body.iter("sec"):
            title = sec.find("title")
            if title is not None:
                out += ["", txt(title).upper()]
            for p in sec.findall("p"):
                out.append(txt(p))
        for cap in body.iter("caption"):
            out.append("CAPTION: " + txt(cap))
    return "\n".join(out).strip() + "\n"


def xml_to_text_file(paper_dir: Path, prov: list) -> bool:
    for xml in paper_dir.glob("PMC*.xml"):
        target = xml.with_suffix(".txt")
        if target.exists():
            return True
        try:
            target.write_text(jats_to_text(xml.read_bytes()))
            prov.append({"file": target.name, "source": "derived-from-jats", "url": str(xml.name),
                         "sha256": sha256(target), "retrieved": datetime.now(timezone.utc).isoformat()})
            log(f"   wrote text version {target.name} (no PDF; usable as pipeline input)")
            return True
        except Exception as exc:
            log(f"   JATS->text failed: {exc}")
    return False



def crawl(url: str, dest: Path, prov: list, limit: int = 100):
    """Download an index page and same-site linked data files (static supplement sites)."""
    dest.mkdir(parents=True, exist_ok=True)
    r = get(url)
    r.raise_for_status()
    save_bytes(dest / "index.html", r.content, prov, "crawl", url)
    base = urlparse(url)
    links = []
    for href in re.findall(r'href="([^"#?]+)"', r.text):
        full = urljoin(url, href)
        p = urlparse(full)
        if p.netloc == base.netloc and p.path.startswith(base.path.rsplit("/", 1)[0]) and Path(p.path).suffix.lower() in SUPP_EXT:
            links.append(full)
    for full in sorted(set(links))[:limit]:
        name = Path(urlparse(full).path).name
        out = dest / name
        if out.exists():
            continue
        try:
            rr = get(full, timeout=120)
            if rr.ok:
                save_bytes(out, rr.content, prov, "crawl", full)
        except Exception as exc:
            log(f"   crawl skip {full}: {exc}")


def write_manual(side_dir: Path, rec: dict, why: str):
    lines = [f"Manual download needed: {rec.get('label', '')}", f"Reason: {why}", ""]
    if rec.get("doi"):
        lines.append(f"DOI:  https://doi.org/{rec['doi']}")
    if rec.get("pmid"):
        lines.append(f"PubMed: https://pubmed.ncbi.nlm.nih.gov/{rec['pmid']}/")
    if rec.get("pmcid"):
        lines.append(f"PMC: https://pmc.ncbi.nlm.nih.gov/articles/{rec['pmcid']}/")
    if rec.get("manual_url"):
        lines.append(f"Link: {rec['manual_url']}")
    if rec.get("title"):
        lines.append(f"Title: {rec['title']}")
    lines += ["", "Save the PDF into paper/ and any supplements into supplement/, then re-run (existing files are kept).",
              "Retracted papers: download the original article, not only the retraction notice."]
    (side_dir / "MANUAL_DOWNLOAD.txt").write_text("\n".join(lines) + "\n")


def process_side(side_dir: Path, rec: dict, dry: bool, with_results: bool = True) -> dict:
    for sub in ("paper", "supplement") + (("results",) if with_results else ()):
        (side_dir / sub).mkdir(parents=True, exist_ok=True)
    if rec.get("open_slot"):
        (side_dir / "OPEN_SLOT.txt").write_text("No comparator assigned yet. Add ids to pairs.json or place a PDF in paper/.\n")
        log(f"   open slot: {rec.get('label')}")
        return rec
    if rec.get("local_note"):
        (side_dir / "LOCAL_DATA.txt").write_text(rec["local_note"] + "\n")
        return rec
    if dry:
        log(f"   [dry-run] would resolve + fetch: {rec.get('label')}")
        return rec
    prov: list = []
    rec = resolve_ids(rec)
    if rec.get("crawl_url"):
        crawl(rec["crawl_url"], side_dir / "supplement", prov)
    else:
        got_pdf, got_supp, errors = False, False, []
        if have_engine():
            res = engine_fetch(rec, side_dir, prov)
            got_pdf, got_supp, errors = res["pdf"], res["supp"], res["errors"]
        else:
            log("   fulltext-article-downloader not installed: pip install fulltext-article-downloader")
        if not got_pdf:                       # PMC cloud copy (XML/text/metadata, sometimes supplements)
            aws = fetch_aws(rec, side_dir, prov)
            got_pdf = aws["pdf"]
            got_supp = got_supp or aws["supp"]
        got_text = xml_to_text_file(side_dir / "paper", prov)
        if not got_pdf and got_text:
            write_manual(side_dir, rec, "PDF not retrievable; a text version is in paper/ (figures/tables missing). "
                                        "Add the PDF manually for a full run.")
        elif not got_pdf:
            write_manual(side_dir, rec, "not retrievable with the configured routes/entitlements. " + " | ".join(errors)[:600])
            log(f"   NEEDS MANUAL DOWNLOAD: {rec.get('label')}")
        if not got_supp:
            log("   no supplementary files found (may not exist, or not accessible)")
    pj = side_dir / "provenance.json"
    old = json.loads(pj.read_text()) if pj.exists() else []
    pj.write_text(json.dumps(old + prov, indent=2) + "\n")
    return rec


def status(root: Path) -> int:
    """Table of what each pair folder holds, and which papers still need a manual PDF."""
    rows, need = [], []
    for pdir in sorted(p for p in root.glob("*") if p.is_dir()):
        sides = [(f"{pdir.name}/{s}", pdir / s) for s in ("flawed", "comparator")]
        sides += [(f"{pdir.name}/critique/{c.name}", c) for c in sorted((pdir / "critique").glob("*")) if c.is_dir()]
        for name, d in sides:
            paper, supp = d / "paper", d / "supplement"
            def vis(p):   # ignore macOS ._* / .DS_Store and Jupyter checkpoint files
                return not any(part.startswith(".") for part in p.relative_to(d).parts)
            pdfs = len([p for p in paper.glob("*.pdf") if vis(p)])
            txt = len([t for ext in ("*.txt", "*.md") for t in paper.glob(ext) if vis(t)])
            nsupp = len([x for x in supp.rglob("*") if x.is_file() and vis(x)]) if supp.exists() else 0
            usable = "yes" if (pdfs or txt) else "NO"
            rows.append((name, pdfs, txt, nsupp, usable))
            if usable == "NO" and not (d / "LOCAL_DATA.txt").exists() and "critique" not in name:
                need.append(d)
    w = max((len(r[0]) for r in rows), default=10)
    log(f"{'folder':<{w}}  pdf  text  suppl  runnable")
    for n, a, b, c, u in rows:
        log(f"{n:<{w}}  {a:>3}  {b:>4}  {c:>5}  {u}")
    if need:
        log("\nStill need a manual PDF (see MANUAL_DOWNLOAD.txt in each folder):")
        for d in need:
            log(f"  {d}/paper/")
    return 0


def diagnose() -> int:
    """Check the engine, credentials, and a known open article."""
    log(f"engine installed: {have_engine()}")
    for k in ("UNPAYWALL_EMAIL", "ELSEVIER_API_KEY", "WILEY_API_KEY", "SPRINGER_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "NCBI_API_KEY"):
        log(f"  {k}: {'set' if os.environ.get(k) else 'not set'}")
    log(f"  ~/.fulltext_keys exists: {Path('~/.fulltext_keys').expanduser().exists()}")
    log(f"proxy env: http_proxy={os.environ.get('http_proxy')} https_proxy={os.environ.get('https_proxy')}")
    if have_engine():
        import tempfile
        from fulltext_article_downloader import fetch
        for ident in ("arXiv:1010.1092", "10.1371/journal.pone.0171501"):
            with tempfile.TemporaryDirectory() as d:
                r = fetch(ident, d)
                log(f"-- {ident}: success={r['success']} source={r.get('source')} error={(r.get('error') or '')[:200]}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(Path(__file__).with_name("pairs.json")))
    ap.add_argument("--root", default=str(Path(__file__).with_name("pairs")))
    ap.add_argument("--only", help="process only pair ids containing this substring")
    ap.add_argument("--dry-run", action="store_true", help="create directories only; no network")
    ap.add_argument("--status", action="store_true", help="show what each folder contains, then exit")
    ap.add_argument("--diagnose", action="store_true", help="check engine, credentials and connectivity, then exit")
    args = ap.parse_args(argv)
    if args.diagnose:
        return diagnose()
    if args.status:
        return status(Path(args.root))
    if not args.dry_run and not os.environ.get("UNPAYWALL_EMAIL"):
        log("note: UNPAYWALL_EMAIL is not set; Unpaywall/Crossref routes will be skipped (export it or run fulltext-config)")

    manifest = json.loads(Path(args.manifest).read_text())
    root = Path(args.root)
    n = 0
    for pair in manifest["pairs"]:
        if args.only and args.only not in pair["id"]:
            continue
        n += 1
        pdir = root / pair["id"]
        log(f"== {pair['id']}")
        pdir.mkdir(parents=True, exist_ok=True)
        for side in ("flawed", "comparator"):
            log(f" -- {side}")
            pair[side] = process_side(pdir / side, dict(pair[side]), args.dry_run)
        for i, crit in enumerate(pair.get("critique", []), 1):
            log(f" -- critique {i}")
            cdir = pdir / "critique" / f"{i:02d}_{slug(crit.get('label', 'item'))}"
            pair["critique"][i - 1] = process_side(cdir, dict(crit), args.dry_run, with_results=False)
        (pdir / "pair.json").write_text(json.dumps(pair, indent=2) + "\n")
    log(f"done: {n} pair(s) under {root}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
