from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import pandas as pd

from .paper_extractor import extract_paper


def read_paper(path: str) -> str:
    return extract_paper(path).text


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
    """Recognize plain and extractor-generated Markdown headings with page provenance."""
    names = "materials and methods|abstract|introduction|methods|results|discussion|conclusion|references"
    pattern = re.compile(rf"^[ \t]*(?:#{{1,6}}[ \t]+)?({names})(?:[ \t]+\[[^\]\n]*\])?[ \t]*:?[ \t]*$",
                         re.IGNORECASE | re.MULTILINE)
    hits = list(pattern.finditer(text))
    if not hits:
        return {"full_text": text}
    sections: Dict[str, str] = {}
    for index, hit in enumerate(hits):
        end = hits[index + 1].start() if index + 1 < len(hits) else len(text)
        key = hit.group(1).lower()
        part = text[hit.start():end].strip()
        sections[key] = f"{sections[key]}\n\n{part}" if key in sections else part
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
