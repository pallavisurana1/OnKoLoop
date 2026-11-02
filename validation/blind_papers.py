#!/usr/bin/env python3
"""Make blinded text copies of the fetched papers so a model cannot see retraction marks (or, at level 2,
the paper's identity). Originals in paper/ are never modified.

Output per paper folder:
  paper_blinded/L1/paper_L1.txt    level 1: retraction / erratum / expression-of-concern markers removed
  paper_blinded/L2/paper_L2.txt    level 2: level 1 + running headers/footers, journal/publisher/DOI lines,
                                   reference list, and title / redact_terms replaced
  paper_blinded/blinding_report.json   every removed line or sentence, plus a leftover-keyword scan

Apply it to BOTH sides of every pair so the two papers are treated identically.
Review the report: removal is regex-based and can occasionally drop a legitimate sentence.
Author names are not auto-detected; list them (and other identifying strings) per paper in pairs.json as
"redact_terms": ["Potti", "Duke", ...] for a stronger level 2.

Needs PyMuPDF (in the onkoloop environment): pip install pymupdf
Usage: python blind_papers.py [--root pairs] [--only pair4] [--levels 1,2] [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

SPACED_RETRACT = r"r\s?e\s?t\s?r\s?a\s?c\s?t\s?(?:i\s?o\s?n|e\s?d)"
L1_TERMS = re.compile(SPACED_RETRACT + r"|retract(?:ed|ion|ions)?\b|expression of concern|\berratum\b|\berrata\b|\bcorrigendum\b|"
                      r"research misconduct", re.I)
LEFTOVER = re.compile(SPACED_RETRACT + r"|retract|expression of concern|erratum|corrigendum|misconduct|withdrawn|"
                      r"this article has been|was retracted", re.I)
IDENT_LINE = re.compile(r"doi[:\s]|https?://|www\.|©|copyright|all rights reserved|^\s*(received|accepted|published|"
                        r"online|epub)\b|pmid|pmcid|\bPMC\d{5,}|author manuscript|hhs public access|"
                        r"nih public access|downloaded from|reprints?\b|correspondence", re.I)
JOURNALS = re.compile(r"nature (publishing group|america|medicine)|american society of clinical oncology|"
                      r"elsevier|the lancet( oncology)?|massachusetts medical society|n engl j med|"
                      r"new england journal of medicine|proc natl acad sci|\bpnas\b|oxford university press|"
                      r"\bjama\b|american medical association|journal of clinical oncology|\bj clin oncol|"
                      r"\bnat med\b|lancet oncol|\bbioinformatics\b|annals of applied statistics|"
                      r"institute of mathematical statistics|\bnature\b\s*\d{3}", re.I)
REF_HEAD = re.compile(r"^\s*(references?|literature cited|bibliography)\s*:?\s*$", re.I)


def visible(p: Path, base: Path) -> bool:
    return not any(part.startswith(".") for part in p.relative_to(base).parts)


def extract_text(pdf: Path) -> str:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    out = []
    with fitz.open(pdf) as doc:
        for page in doc:
            out.append(page.get_text("text"))
    text = "\n\f\n".join(out)                                   # form-feed line marks page breaks
    return re.sub(r"-\n(?=[a-z])", "", text)                      # rejoin hyphenated line breaks


def split_sentences(line: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", line)


NOTICE_CUES = [re.compile(p, re.I) for p in (
    SPACED_RETRACT, r"wish to retract|formally retract|retraction (of|notice)|has been retracted|was retracted",
    r"corrigend|erratum", r"unable to reproduce|corruption of|cannot be reproduced",
    r"retracted\s+\d{1,2}\s+\w+\s+\d{4}")]


ARTICLE_MARKERS = re.compile(r"^\s*(abstract|background|methods|results|conclusions?|introduction|summary)\b", re.I | re.M)


def is_notice_page(page: str) -> bool:
    """The journal's retraction notice, not an article page. Needs several cues; with only two cues the
    page must also lack abstract/section headings (an article's first page can carry a retraction banner)."""
    if len(page) >= 3500:
        return False
    cues = sum(bool(c.search(page)) for c in NOTICE_CUES)
    return cues >= 3 or (cues >= 2 and not ARTICLE_MARKERS.search(page))


def level1(text: str, log: list, keep_pages: bool = True) -> str:
    out_pages = []
    for page in text.split("\f"):
        if is_notice_page(page):
            log.append({"level": 1, "action": "drop_notice_page", "text": " ".join(page.split())[:200]})
            continue
        kept = []
        for line in page.split("\n"):
            if L1_TERMS.search(line):
                if len(line.strip()) <= 200:
                    log.append({"level": 1, "action": "drop_line", "text": line.strip()})
                    continue
                sents = split_sentences(line)
                good = [s for s in sents if not L1_TERMS.search(s)]
                for s in sents:
                    if L1_TERMS.search(s):
                        log.append({"level": 1, "action": "drop_sentence", "text": s.strip()[:300]})
                line = " ".join(good)
            kept.append(line)
        out_pages.append("\n".join(kept))
    return "\f".join(out_pages)


def level2(text: str, rec: dict, log: list) -> str:
    lines = text.splitlines()
    # cut the reference list (after 40% of the text, to avoid matching a heading in the front matter)
    cut = None
    for i, line in enumerate(lines):
        if i > len(lines) * 0.4 and REF_HEAD.match(line):
            cut = i
            break
    if cut is not None:
        log.append({"level": 2, "action": "cut_references", "text": f"{len(lines) - cut} lines from line {cut}"})
        lines = lines[:cut]
    # running headers/footers: only the first/last 3 non-empty lines of a page, repeated on several pages
    norm = lambda t: re.sub(r"\d+", "#", t.strip().lower())
    pages = [pg.split("\n") for pg in "\n".join(lines).split("\f")]
    edge_counts: Counter = Counter()
    for pg in pages:
        nz = [l for l in pg if l.strip()]
        for l in set(nz[:3] + nz[-3:]):
            if 0 < len(l.strip()) <= 120 and norm(l) not in {"#", ""}:
                edge_counts[norm(l)] += 1
    need = 3 if len(pages) >= 5 else 2
    repeated = {k for k, v in edge_counts.items() if v >= need}
    kept_pages = []
    for pg in pages:
        nz_idx = [i for i, l in enumerate(pg) if l.strip()]
        edge = set(nz_idx[:3] + nz_idx[-3:])
        keep = []
        for i, l in enumerate(pg):
            if i in edge and norm(l) in repeated:
                log.append({"level": 2, "action": "drop_repeated_header_footer", "text": l.strip()})
                continue
            keep.append(l)
        kept_pages.append(keep)
    lines = [l for pg in kept_pages for l in pg + [""]]
    # front matter: drop title/authors/affiliations before the first Abstract/Summary/Background heading
    head_re = re.compile(r"^\s*(abstract|summary|background|introduction)\s*[:.]?\s*$", re.I)
    for i, l in enumerate(lines[:140]):
        if head_re.match(l):
            if i > 0:
                log.append({"level": 2, "action": "cut_front_matter", "text": f"{i} lines before heading '{l.strip()}'"})
                lines = lines[i:]
            break
    out = []
    for line in lines:
        s_ = line.strip()
        if s_ and len(s_) <= 160 and (IDENT_LINE.search(s_) or JOURNALS.search(s_)):
            log.append({"level": 2, "action": "drop_identifying_line", "text": s_})
            continue
        out.append(line)
    text = "\n".join(out)
    terms = list(rec.get("redact_terms") or [])
    for key in ("title", "doi", "pmid", "pmcid"):
        if rec.get(key):
            terms.append(str(rec[key]))
    for t in sorted(set(terms), key=len, reverse=True):
        if not t.strip():
            continue
        n = len(re.findall(re.escape(t), text, flags=re.I))
        if n:
            text = re.sub(re.escape(t), "[REDACTED]", text, flags=re.I)
            log.append({"level": 2, "action": "redact_term", "text": f"{t[:80]} x{n}"})
    text = JOURNALS.sub("[JOURNAL]", text)
    return text


# ---------------------------------------------------------------- supplements -> one blinded text file
SUPP_PER_FILE = {"table": 8000, "pdf": 15000, "text": 8000}
SUPP_TOTAL = 120000


def table_text(df, max_rows: int = 40, max_cols: int = 30, cell_w: int = 40) -> str:
    n_rows, n_cols = df.shape
    sub = df.iloc[:max_rows, :max_cols].astype(str)
    lines = ["\t".join(str(c)[:cell_w] for c in sub.columns)]
    for _, row in sub.iterrows():
        lines.append("\t".join(v[:cell_w] for v in row.tolist()))
    note = f"[table shown: first {min(n_rows, max_rows)} of {n_rows} rows, first {min(n_cols, max_cols)} of {n_cols} columns]"
    return "\n".join(lines) + "\n" + note


def convert_supplement(path: Path):
    """-> (kind, text) for one supplementary file, or (None, reason) if it cannot be read."""
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            return "pdf", extract_text(path).replace("\f", "\n")
        if ext in {".txt", ".md"}:
            raw = path.read_text(errors="replace").splitlines()
            head = "\n".join(raw[:80])
            return "text", head + (f"\n[text file: first 80 of {len(raw)} lines]" if len(raw) > 80 else "")
        if ext in {".csv", ".tsv"}:
            import pandas as pd
            df = pd.read_csv(path, sep="\t" if ext == ".tsv" else ",", low_memory=False, on_bad_lines="skip")
            return "table", table_text(df)
        if ext in {".xlsx", ".xls", ".xlsm"}:
            import pandas as pd
            sheets = pd.read_excel(path, sheet_name=None, header=0)
            parts = [f"-- sheet: {name} --\n" + table_text(df) for name, df in list(sheets.items())[:12]]
            if len(sheets) > 12:
                parts.append(f"[{len(sheets)} sheets in file; first 12 shown]")
            return "table", "\n".join(parts)
    except ImportError as exc:
        return None, f"missing library ({exc}); pip install openpyxl xlrd"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return None, f"unsupported type {ext}"


def level2_light(text: str, rec: dict, log: list) -> str:
    """Level 2 for supplements: identifying lines, journal names, title / redact_terms (no reference cut)."""
    out = []
    for line in text.splitlines():
        t = line.strip()
        if t and len(t) <= 160 and (IDENT_LINE.search(t) or JOURNALS.search(t)):
            log.append({"level": 2, "action": "drop_identifying_line", "text": t})
            continue
        out.append(line)
    text = "\n".join(out)
    terms = list(rec.get("redact_terms") or []) + [str(rec[k]) for k in ("title", "doi", "pmid", "pmcid") if rec.get(k)]
    for t in sorted(set(terms), key=len, reverse=True):
        if t.strip() and re.search(re.escape(t), text, flags=re.I):
            text = re.sub(re.escape(t), "[REDACTED]", text, flags=re.I)
            log.append({"level": 2, "action": "redact_term", "text": t[:80]})
    return JOURNALS.sub("[JOURNAL]", text)


def build_supplement(side_dir: Path, rec: dict, levels: set, check_only: bool, total_cap: int):
    supp = side_dir / "supplement"
    files = sorted(p for p in supp.rglob("*") if p.is_file() and visible(p, side_dir)) if supp.exists() else []
    if not files:
        return None
    items, skipped = [], []
    for i, f in enumerate(files, 1):
        kind, text = convert_supplement(f)
        if kind is None:
            skipped.append({"file": f.name, "reason": text})
            continue
        cap = SUPP_PER_FILE[kind]
        truncated = len(text) > cap
        items.append({"i": len(items) + 1, "file": f.name, "kind": kind, "chars": len(text),
                      "truncated": truncated, "text": text[:cap] + ("\n[...truncated]" if truncated else "")})
    report = {"files_found": len(files), "converted": len(items), "skipped": skipped, "variants": {}}
    variants = {"raw": 0, "L1": 1, "L2": 2}
    for name, lvl in variants.items():
        if lvl and lvl not in levels:
            continue
        parts, log, used = [], [], 0
        for it in items:
            body = it["text"]
            if lvl >= 1:
                body = level1(body, log).replace("\f", "\n")
            if lvl >= 2:
                body = level2_light(body, rec, log)
            block = f"=== Supplementary item {it['i']} ({it['kind']}) ===\n{body.strip()}\n"
            if used + len(block) > total_cap:
                parts.append(f"[supplement text truncated: total cap {total_cap} characters reached at item {it['i']}]")
                break
            parts.append(block)
            used += len(block)
        text = "\n".join(parts)
        report["variants"][name] = {"chars": len(text), "removed": log,
                                    "leftover": dict(Counter(m.group(0).lower() for m in LEFTOVER.finditer(text))) if lvl else None}
        if not check_only:
            out = side_dir / "supplement_blinded" / name
            out.mkdir(parents=True, exist_ok=True)
            (out / f"supplement_{name}.txt").write_text(text)
    report["items"] = [{k: v for k, v in it.items() if k != "text"} for it in items]
    if not check_only:
        (side_dir / "supplement_blinded").mkdir(exist_ok=True)
        (side_dir / "supplement_blinded" / "supplement_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def side_dirs(root: Path, only: str | None):
    for pdir in sorted(p for p in root.glob("*") if p.is_dir() and not p.name.startswith(".")):
        if only and only not in pdir.name:
            continue
        for side in ("flawed", "comparator"):
            d = pdir / side
            if d.is_dir():
                yield pdir, side, d


def process(side_dir: Path, rec: dict, levels: set, check_only: bool) -> dict | None:
    pdfs = sorted(p for p in (side_dir / "paper").glob("*.pdf") if visible(p, side_dir))
    if not pdfs:
        return None
    pdf = pdfs[0]
    raw = extract_text(pdf)
    report = {"source_pdf": pdf.name, "pdf_count": len(pdfs), "chars_raw": len(raw),
              "leftover_raw": dict(Counter(m.group(0).lower() for m in LEFTOVER.finditer(raw))), "removed": {}, "leftover": {}}
    texts = {}
    log1: list = []
    t1 = level1(raw, log1)
    texts["L1"] = (t1, log1)
    if 2 in levels:
        log2: list = []
        texts["L2"] = (level2(t1, rec, log2), log1 + log2)
    for name, (txt, log) in texts.items():
        lvl = int(name[1])
        if lvl not in levels:
            continue
        report["removed"][name] = log
        report["leftover"][name] = dict(Counter(m.group(0).lower() for m in LEFTOVER.finditer(txt)))
        report.setdefault("chars", {})[name] = len(txt)
        txt = txt.replace("\f", "\n")
        if not check_only:
            out = side_dir / "paper_blinded" / name
            out.mkdir(parents=True, exist_ok=True)
            (out / f"paper_{name}.txt").write_text(txt)
    if not check_only:
        (side_dir / "paper_blinded").mkdir(exist_ok=True)
        (side_dir / "paper_blinded" / "blinding_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).with_name("pairs")))
    ap.add_argument("--only")
    ap.add_argument("--levels", default="1,2")
    ap.add_argument("--check", action="store_true", help="report only; write nothing")
    ap.add_argument("--no-supplements", action="store_true", help="skip supplement conversion")
    ap.add_argument("--max-supp-chars", type=int, default=SUPP_TOTAL, help="total characters per supplement text file")
    args = ap.parse_args(argv)
    levels = {int(x) for x in args.levels.split(",") if x.strip()}
    rows, bad, supp_rows = [], 0, []
    for pdir, side, d in side_dirs(Path(args.root), args.only):
        pj = pdir / "pair.json"
        rec = {}
        if pj.exists():
            try:
                rec = json.loads(pj.read_text()).get(side, {})
            except Exception:
                rec = {}
        rep = process(d, rec, levels, args.check)
        name = f"{pdir.name}/{side}"
        if not args.no_supplements:
            sr = build_supplement(d, rec, levels, args.check, args.max_supp_chars)
            if sr:
                supp_rows.append((name, sr))
        if rep is None:
            rows.append((name, "no PDF", "", "", ""))
            continue
        left = {k: sum(v.values()) for k, v in rep["leftover"].items()}
        bad += sum(left.values())
        removed = {k: len(v) for k, v in rep["removed"].items()}
        rows.append((name, rep["source_pdf"][:28], str(sum(rep["leftover_raw"].values())),
                     "/".join(f"{k}:{removed[k]}" for k in removed), "/".join(f"{k}:{left[k]}" for k in left)))
    w = max((len(r[0]) for r in rows), default=10)
    print(f"{'paper':<{w}}  {'pdf':<28}  raw-marks  removed   leftover-marks")
    for r in rows:
        print(f"{r[0]:<{w}}  {r[1]:<28}  {r[2]:>9}  {r[3]:<8}  {r[4]}")
    if supp_rows:
        print(f"\n{'supplements':<{w}}  files  read  skipped  chars(L1)  leftover(L1)")
        for nm, sr in supp_rows:
            v = sr["variants"].get("L1", {})
            lo = sum((v.get("leftover") or {}).values())
            bad += lo
            print(f"{nm:<{w}}  {sr['files_found']:>5}  {sr['converted']:>4}  {len(sr['skipped']):>7}  {v.get('chars', 0):>9}  {lo}")
        print("Skipped/truncated items are listed in each supplement_blinded/supplement_report.json")
    if bad:
        print(f"\nWARNING: {bad} leftover marker(s) after blinding. Open blinding_report.json and the text file to check.")
    print("\nReview each blinding_report.json: removals are regex-based. Add author names etc. as redact_terms in pairs.json for level 2.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
