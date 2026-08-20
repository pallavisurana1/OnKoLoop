from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import pandas as pd

try:
    import fitz  # PyMuPDF
except Exception:  # pragma: no cover
    fitz = None

try:
    import pypdf
except Exception:  # pragma: no cover
    pypdf = None


def read_paper(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == ".pdf":
        if fitz is not None:
            doc = fitz.open(str(p))
            return "\n".join(page.get_text("text") for page in doc)
        # pypdf is already a declared dependency (requirements.txt) and was never wired
        # as a fallback, so any environment without PyMuPDF (e.g. no compiled-wheel
        # access) could not read a PDF at all even though a pure-Python extractor was
        # already available. Layout fidelity is slightly worse than PyMuPDF's but the
        # text is faithful, which is what claim extraction and retrieval need.
        if pypdf is not None:
            reader = pypdf.PdfReader(str(p))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        raise RuntimeError("Install pymupdf or pypdf to read PDFs")
    return p.read_text(errors="ignore")


def expand_inputs(paths: str | Sequence[str] | None, suffixes: set[str] | None = None) -> List[Path]:
    if not paths:
        return []
    raw = [paths] if isinstance(paths, str) else list(paths)
    out: List[Path] = []
    for item in raw:
        p = Path(item)
        if p.is_dir():
            candidates = sorted(x for x in p.rglob("*") if x.is_file())
            if suffixes:
                candidates = [x for x in candidates if x.suffix.lower() in suffixes]
            out.extend(candidates)
        else:
            out.append(p)
    seen = set()
    deduped = []
    for p in out:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return deduped


def read_papers(paths: str | Sequence[str] | None) -> Dict[str, str]:
    papers = {}
    for p in expand_inputs(paths, {".pdf", ".txt", ".md"}):
        papers[str(p)] = read_paper(str(p))
    return papers


def read_data(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if p.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(p, sep=sep)
        summary = {
            "path": str(p),
            "shape": list(df.shape),
            "columns": list(map(str, df.columns)),
            "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
            "missing_fraction": {str(k): float(v) for k, v in df.isna().mean().items()},
        }
        numeric = df.select_dtypes(include="number")
        if len(numeric.columns):
            summary["numeric_describe"] = json.loads(numeric.describe().to_json())
        return json.dumps(summary, indent=2)[:20000]
    if p.suffix.lower() == ".json":
        return json.dumps(json.loads(p.read_text()), indent=2)[:20000]
    return p.read_text(errors="ignore")[:20000]


def read_datasets(paths: str | Sequence[str] | None) -> Dict[str, str]:
    datasets = {}
    for p in expand_inputs(paths, {".csv", ".tsv", ".json", ".txt", ".md"}):
        datasets[str(p)] = read_data(str(p))
    return datasets


def combine_named_texts(items: Dict[str, str], max_chars_per_item: int = 20000) -> str:
    parts = []
    for path, text in items.items():
        parts.append(f"## SOURCE: {Path(path).name}\n{text[:max_chars_per_item]}")
    return "\n\n".join(parts)


def split_sections(text: str) -> Dict[str, str]:
    headings = ["abstract", "introduction", "methods", "results", "discussion", "conclusion", "references"]
    lower = text.lower()
    hits = []
    for h in headings:
        m = re.search(rf"\n\s*{h}\s*\n", lower)
        if m:
            hits.append((m.start(), h))
    hits.sort()
    if not hits:
        return {"full_text": text}
    sections: Dict[str, str] = {}
    for i, (start, h) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(text)
        sections[h] = text[start:end].strip()
    if "abstract" not in sections:
        sections["abstract_or_beginning"] = text[:2500]
    return sections


def chunk_text(text: str, chunk_words: int = 320, overlap_words: int = 60, source: str = "") -> List[Dict[str, str]]:
    words = text.split()
    chunks = []
    step = max(1, chunk_words - overlap_words)
    for idx, start in enumerate(range(0, len(words), step)):
        part = " ".join(words[start : start + chunk_words]).strip()
        if len(part) > 80:
            chunks.append({"id": f"{source}:{idx}", "source": source, "text": part})
    return chunks
