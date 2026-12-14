"""Structure-preserving scientific-paper extraction.

The model should see a compact, provenance-preserving representation of a paper,
not an unbounded PDF text dump.  This module deliberately uses local parsers only:
PyMuPDF when available and pypdf as a pure-Python fallback.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List

try:
    import fitz
except Exception:  # pragma: no cover - optional import is tested through fallback paths
    fitz = None

try:
    import pypdf
except Exception:  # pragma: no cover
    pypdf = None


SECTION_NAMES = (
    "abstract",
    "introduction",
    "background",
    "methods",
    "materials and methods",
    "results",
    "discussion",
    "conclusion",
    "limitations",
    "references",
    "supplementary information",
    "auditable output",
    "reproducibility",
    "acknowledgments",
    "acknowledgements",
)
_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*[\s.)-]+)?([A-Za-z][A-Za-z &/-]{2,80})$"
)
_WHITESPACE_RE = re.compile(r"[ \t]+")


@dataclass
class PaperPage:
    page: int
    text: str
    source: str


@dataclass
class PaperSection:
    name: str
    text: str
    pages: List[int] = field(default_factory=list)


@dataclass
class PaperDocument:
    source: str
    title: str
    pages: List[PaperPage]
    sections: List[PaperSection]
    text: str
    extraction_method: str
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def model_context(self, max_chars: int = 18000) -> str:
        """Return section-labelled context while preserving page provenance."""
        parts: List[str] = []
        preferred = {"title", "abstract", "introduction", "results", "discussion",
                     "conclusion", "limitations", "methods", "materials and methods"}
        preferred_sections = [s for s in self.sections if s.name in preferred and s.text.strip()]
        remaining_sections = [s for s in self.sections if s.name not in preferred and s.text.strip()]
        sections = preferred_sections + remaining_sections
        for section in sections:
            page_label = ",".join(str(page) for page in section.pages) or "?"
            parts.append(f"## {section.name.upper()} [pages {page_label}]\n{section.text}")
        return "\n\n".join(parts)[:max_chars]


def _clean_lines(lines: Iterable[str]) -> List[str]:
    cleaned: List[str] = []
    for line in lines:
        line = _WHITESPACE_RE.sub(" ", line.replace("\u00ad", "")).strip()
        if not line:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        if cleaned and line == cleaned[-1]:
            continue
        cleaned.append(line)
    while cleaned and cleaned[-1] == "":
        cleaned.pop()
    return cleaned


def clean_extracted_text(text: str) -> str:
    """Normalize common PDF artefacts without rewriting scientific content."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    return "\n".join(_clean_lines(text.splitlines()))


def _looks_like_heading(line: str) -> bool:
    raw = line.strip()
    prefix = re.match(r"^([A-Za-z][A-Za-z &/-]{2,80})\s*[—–-]\s+\S", raw)
    if prefix and prefix.group(1).strip().lower() in SECTION_NAMES:
        return True
    candidate = re.sub(r"\s*[—–-]\s*$", "", raw).strip(":")
    if not candidate or len(candidate) > 90 or len(candidate.split()) > 12:
        return False
    match = _HEADING_RE.match(candidate)
    if not match:
        return False
    label = match.group(1).strip().lower()
    if label in SECTION_NAMES:
        return True
    return False


def _canonical_section(line: str) -> str:
    label = re.split(r"\s*[—–-]\s+", line.strip(), maxsplit=1)[0]
    label = re.sub(r"\s*[—–-]\s*$", "", label)
    label = re.sub(r"^\d+(?:\.\d+)*[\s.)-]+", "", label.strip().strip(":"))
    label = re.sub(r"\s+", " ", label).lower()
    return label if label in SECTION_NAMES else label


def _extract_title(page_text: str, source: str) -> str:
    for line in page_text.splitlines():
        candidate = line.strip()
        if 8 <= len(candidate) <= 220 and len(candidate.split()) >= 2:
            if not _looks_like_heading(candidate) and not candidate.lower().startswith(("abstract", "doi:")):
                return candidate
    return Path(source).stem.replace("_", " ")


def _layout_title(page, candidate: str) -> str:
    """Join wrapped PDF title lines, stopping when typography changes or authors start."""
    for block in page.get_text("dict").get("blocks", []):
        lines = block.get("lines", [])
        for index, line in enumerate(lines):
            spans = line.get("spans", [])
            text = "".join(span.get("text", "") for span in spans).strip()
            if text != candidate or not spans:
                continue
            size = max(span.get("size", 0) for span in spans)
            title = [text]
            for next_line in lines[index + 1:]:
                next_spans = next_line.get("spans", [])
                next_text = "".join(span.get("text", "") for span in next_spans).strip()
                if (not next_spans or any(abs(span.get("size", 0) - size) > 0.5 for span in next_spans)
                        or re.search(r"[†*]", next_text) or len(" ".join(title + [next_text])) > 220):
                    break
                title.append(next_text)
            return " ".join(title)
    return candidate


def _sections_from_pages(pages: List[PaperPage]) -> List[PaperSection]:
    sections: List[PaperSection] = []
    current_name = "front_matter"
    current_lines: List[str] = []
    current_pages: List[int] = []

    def flush() -> None:
        text = clean_extracted_text("\n".join(current_lines))
        if text:
            sections.append(PaperSection(current_name, text, sorted(set(current_pages))))

    for page in pages:
        for line in page.text.splitlines():
            if _looks_like_heading(line):
                flush()
                current_name = _canonical_section(line)
                current_lines = []
                current_pages = [page.page]
                remainder = re.split(r"\s*[—–-]\s+", line.strip(), maxsplit=1)
                if len(remainder) == 2 and remainder[1].strip():
                    current_lines.append(remainder[1].strip())
            else:
                current_lines.append(line)
                if current_lines and page.page not in current_pages:
                    current_pages.append(page.page)
    flush()
    return sections


def extract_paper(path: str) -> PaperDocument:
    """Extract a PDF or text paper into a serializable document."""
    source = str(Path(path))
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(path)
    pages: List[PaperPage] = []
    warnings: List[str] = []
    layout_title = ""
    if file_path.suffix.lower() == ".pdf":
        if fitz is not None:
            with fitz.open(source) as document:
                if len(document):
                    first = document[0]
                    layout_title = _layout_title(first, _extract_title(first.get_text("text"), source))
                for index, page in enumerate(document):
                    pages.append(PaperPage(index + 1, clean_extracted_text(page.get_text("text")), source))
            method = "pymupdf"
        elif pypdf is not None:
            reader = pypdf.PdfReader(source)
            for index, page in enumerate(reader.pages):
                pages.append(PaperPage(index + 1, clean_extracted_text(page.extract_text() or ""), source))
            method = "pypdf"
            warnings.append("PyMuPDF was unavailable; layout fidelity may be reduced.")
        else:
            raise RuntimeError("Install pymupdf or pypdf to read PDFs")
    else:
        pages = [PaperPage(1, clean_extracted_text(file_path.read_text(errors="ignore")), source)]
        method = "text"

    if not any(page.text.strip() for page in pages):
        warnings.append("No selectable text was extracted; this may be a scanned PDF requiring OCR.")
    sections = _sections_from_pages(pages)
    text = clean_extracted_text("\n\n".join(page.text for page in pages))
    title = layout_title or _extract_title(pages[0].text if pages else "", source)
    return PaperDocument(source, title, pages, sections, text, method, warnings)
