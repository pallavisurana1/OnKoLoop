from __future__ import annotations

import csv
import json
import re
from itertools import chain
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import pandas as pd

try:
    import pymupdf as fitz
except Exception:  # pragma: no cover
    try:
        import fitz  # Older PyMuPDF compatibility
    except Exception:  # pragma: no cover
        fitz = None

try:
    import pypdf
except Exception:  # pragma: no cover
    pypdf = None


def read_paper(path: str) -> str:
    return "\n\n".join(page["text"] for page in read_paper_pages(path))


def read_paper_pages(path: str) -> List[Dict[str, object]]:
    """Extract text with page numbers so retrieved passages remain citable."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == ".pdf":
        if fitz is not None:
            doc = fitz.open(str(p))
            return [{"page": index + 1, "text": page.get_text("text")}
                    for index, page in enumerate(doc)]
        if pypdf is not None:
            reader = pypdf.PdfReader(str(p))
            return [{"page": index + 1, "text": page.extract_text() or ""}
                    for index, page in enumerate(reader.pages)]
        raise RuntimeError("Install pymupdf or pypdf to read PDFs")
    return [{"page": None, "text": p.read_text(errors="ignore")}]


def expand_inputs(paths: str | Sequence[str] | None, suffixes: set[str] | None = None) -> List[Path]:
    if not paths:
        return []
    raw = [paths] if isinstance(paths, str) else list(paths)
    out: List[Path] = []
    for item in raw:
        p = Path(item)
        if p.is_dir():
            candidates = sorted(x for x in p.rglob("*") if x.is_file())
        else:
            candidates = [p]
        if suffixes:
            candidates = [x for x in candidates if x.suffix.lower() in suffixes]
        out.extend(candidates)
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
        if p.suffix.lower() == ".txt" and is_delimited_table(p):
            continue
        papers[str(p)] = read_paper(str(p))
    return papers


def is_delimited_table(path: str | Path) -> bool:
    p = Path(path)
    if p.suffix.lower() not in {".txt", ".tsv", ".csv"}:
        return False
    with p.open(encoding="utf-8", errors="replace") as stream:
        sample = stream.readline(10000)
    return sample.count("\t") >= 3 or (p.suffix.lower() == ".csv" and sample.count(",") >= 3)


def _cell_text(value: object, max_chars: int = 500) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    return text[:max_chars]


def _unique_headers(values: Sequence[object]) -> List[str]:
    headers = []
    counts: Dict[str, int] = {}
    for index, value in enumerate(values, start=1):
        base = _cell_text(value) or f"column_{index}"
        counts[base] = counts.get(base, 0) + 1
        headers.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return headers


def _header_index(rows: Sequence[Sequence[object]]) -> int:
    populated = [
        sum(
            bool(re.search(r"[A-Za-z]", text)) and not bool(re.search(r"\d{2,}", text))
            for value in row if (text := _cell_text(value))
        )
        for row in rows
    ]
    best = max(populated, default=0)
    if best < 2:
        return next(
            (i for i, row in enumerate(rows)
             if any(value is not None and _cell_text(value) for value in row)),
            0,
        )
    return populated.index(best)


def _composed_headers(rows: Sequence[Sequence[object]], header_index: int) -> List[str]:
    width = max((len(row) for row in rows[:header_index + 1]), default=0)
    prefixes: List[List[str]] = [[] for _ in range(width)]
    for row in rows[:header_index]:
        if sum(bool(value is not None and _cell_text(value)) for value in row) < 2:
            continue
        current = ""
        for index in range(width):
            value = _cell_text(row[index]) if index < len(row) else ""
            if value:
                current = value
            if current and current not in prefixes[index]:
                prefixes[index].append(current)

    raw_headers = rows[header_index]
    headers = []
    for index in range(width):
        value = _cell_text(raw_headers[index]) if index < len(raw_headers) else ""
        parts = prefixes[index] + ([value] if value else [])
        headers.append("_".join(dict.fromkeys(parts)) or f"column_{index + 1}")
    return _unique_headers(headers)


def _table_row_chunks(
    source: str,
    sheet: str,
    title: str,
    headers: Sequence[str],
    rows: Iterable[tuple[int, Sequence[object]]],
    *,
    document_type: str = "supplement_table",
    row_limit: int = 40,
    char_limit: int = 18000,
) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    headers = list(headers)
    chunks: List[Dict[str, object]] = []
    nonempty = [0] * len(headers)
    numeric_min: List[float | None] = [None] * len(headers)
    numeric_max: List[float | None] = [None] * len(headers)
    sample_rows: List[str] = []
    sample_records: List[Dict[str, object]] = []
    row_count = 0
    block: List[str] = []
    block_start = block_end = None
    chunk_index = 0

    def flush() -> None:
        nonlocal block, block_start, block_end, chunk_index
        if not block:
            return
        chunks.append({
            "id": f"{document_type}:{source}:{sheet}:{chunk_index}",
            "source": source,
            "document_type": document_type,
            "section": sheet,
            "sections": [sheet],
            "crosses_sections": False,
            "figure_table_refs": [sheet] if re.fullmatch(r"S\d+", sheet, re.I) else [],
            "page_start": None,
            "page_end": None,
            "sheet": sheet,
            "row_start": block_start,
            "row_end": block_end,
            "table_title": title,
            "dense_retrieval": False,
            "text": (
                f"Supplementary table {sheet}: {title}\n"
                f"Columns: {' | '.join(headers)}\n"
                + "\n".join(block)
            ),
        })
        chunk_index += 1
        block = []
        block_start = block_end = None

    for row_number, values in rows:
        values = list(values)
        if not any(value is not None and _cell_text(value) for value in values):
            continue
        row_values = []
        for index, value in enumerate(values[:len(headers)]):
            text = _cell_text(value)
            row_values.append(text)
            if not text:
                continue
            nonempty[index] += 1
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                numeric = None
            if numeric is not None:
                numeric_min[index] = numeric if numeric_min[index] is None else min(numeric_min[index], numeric)
                numeric_max[index] = numeric if numeric_max[index] is None else max(numeric_max[index], numeric)
        if len(values) > len(headers):
            row_values.extend(_cell_text(value) for value in values[len(headers):])
        if not any(row_values):
            continue
        row_text = f"row {row_number}:\t" + "\t".join(row_values)
        row_count += 1
        if len(sample_rows) < 3:
            sample_rows.append(row_text)
            sample_records.append({
                "row": row_number,
                "values": {
                    header: value for header, value in zip(headers, row_values) if value
                },
            })
        if block and (len(block) >= row_limit or sum(map(len, block)) + len(row_text) > char_limit):
            flush()
        if block_start is None:
            block_start = row_number
        block_end = row_number
        block.append(row_text)
    flush()

    numeric_ranges = [
        f"{headers[index]}: {numeric_min[index]:g}–{numeric_max[index]:g}"
        for index in range(len(headers)) if numeric_min[index] is not None
    ]
    numeric_range_map = {
        headers[index]: [numeric_min[index], numeric_max[index]]
        for index in range(len(headers)) if numeric_min[index] is not None
    }
    summary = {
        "id": f"{document_type}:{source}:{sheet}:summary",
        "source": source,
        "document_type": document_type,
        "section": sheet,
        "sections": [sheet],
        "crosses_sections": False,
        "figure_table_refs": [sheet] if re.fullmatch(r"S\d+", sheet, re.I) else [],
        "page_start": None,
        "page_end": None,
        "sheet": sheet,
        "row_start": None,
        "row_end": None,
        "table_title": title,
        "dense_retrieval": True,
        "text": (
            f"Supplementary table {sheet}: {title}\n"
            f"Data rows: {row_count}\n"
            f"Columns: {' | '.join(headers)}\n"
            f"Non-empty counts by column: "
            + "; ".join(f"{header}={count}" for header, count in zip(headers, nonempty))
            + ("\nNumeric ranges: " + "; ".join(numeric_ranges) if numeric_ranges else "")
            + ("\nSample records:\n" + "\n".join(sample_rows) if sample_rows else "")
        ),
    }
    return [summary, *chunks], {
        "source": source, "sheet": sheet, "title": title,
        "data_rows": row_count, "columns": len(headers), "chunk_count": len(chunks),
        "column_names": headers,
        "nonempty_counts": dict(zip(headers, nonempty)),
        "numeric_ranges": numeric_range_map,
        "sample_records": sample_records,
    }


def read_supplement_table_chunks(
    paths: str | Sequence[str] | None,
) -> tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Stream spreadsheet and delimited supplementary tables into traceable row chunks."""
    chunks: List[Dict[str, object]] = []
    tables: List[Dict[str, object]] = []
    for path in expand_inputs(paths, {".xlsx", ".xlsm", ".csv", ".tsv", ".txt"}):
        suffix = path.suffix.lower()
        if suffix not in {".xlsx", ".xlsm", ".csv", ".tsv", ".txt"}:
            continue
        if suffix in {".txt", ".csv", ".tsv"}:
            if suffix == ".txt" and not is_delimited_table(path):
                continue
            with path.open(encoding="utf-8", errors="replace") as sample_stream:
                first_line = sample_stream.readline(10000)
            delimiter = "\t" if suffix == ".tsv" or (
                suffix == ".txt" and "\t" in first_line) else ","
            with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
                reader = csv.reader(stream, delimiter=delimiter)
                headers = next(reader, [])
                rows = ((index, row) for index, row in enumerate(reader, start=2))
                table_chunks, table = _table_row_chunks(
                    path.name, path.stem, path.stem, _unique_headers(headers), rows,
                )
                chunks.extend(table_chunks)
                tables.append(table)
            continue

        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("Install openpyxl to read Excel supplementary tables") from exc
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            for worksheet in workbook.worksheets:
                iterator = worksheet.iter_rows(values_only=True)
                header_scan = []
                for _ in range(12):
                    try:
                        header_scan.append(next(iterator))
                    except StopIteration:
                        break
                if not header_scan:
                    continue
                header_offset = _header_index(header_scan)
                headers = _composed_headers(header_scan, header_offset)
                title = next(
                    (_cell_text(value) for row in header_scan[:header_offset + 1]
                     for value in row if _cell_text(value)),
                    worksheet.title,
                )
                preceding_rows = header_scan[header_offset + 1:]
                rows = (
                    (row_number, row)
                    for row_number, row in enumerate(chain(preceding_rows, iterator),
                                                       start=header_offset + 2)
                )
                table_chunks, table = _table_row_chunks(
                    path.name, worksheet.title, title, headers, rows,
                )
                chunks.extend(table_chunks)
                tables.append(table)
        finally:
            workbook.close()
    return chunks, tables


def _read_excel_data_summary(path: Path) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("Install openpyxl to read Excel data files") from exc
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheets = []
    try:
        for worksheet in workbook.worksheets:
            iterator = worksheet.iter_rows(values_only=True)
            scan = []
            for _ in range(12):
                try:
                    scan.append(next(iterator))
                except StopIteration:
                    break
            if not scan:
                continue
            header_offset = _header_index(scan)
            headers = _composed_headers(scan, header_offset)
            samples = []
            row_count = 0
            nonempty = [0] * len(headers)
            numeric_min: List[float | None] = [None] * len(headers)
            numeric_max: List[float | None] = [None] * len(headers)
            for row in chain(scan[header_offset + 1:], iterator):
                if any(value is not None and _cell_text(value) for value in row):
                    row_count += 1
                    for index, value in enumerate(row[:len(headers)]):
                        if value is None or not _cell_text(value):
                            continue
                        nonempty[index] += 1
                        try:
                            numeric = float(value)
                        except (TypeError, ValueError):
                            continue
                        numeric_min[index] = numeric if numeric_min[index] is None else min(numeric_min[index], numeric)
                        numeric_max[index] = numeric if numeric_max[index] is None else max(numeric_max[index], numeric)
                    if len(samples) < 5:
                        samples.append({
                            header: value for header, value in zip(headers, row)
                            if value is not None
                        })
            numeric_ranges = {
                header: [numeric_min[index], numeric_max[index]]
                for index, header in enumerate(headers) if numeric_min[index] is not None
            }
            sheets.append({
                "sheet": worksheet.title,
                "rows": row_count,
                "columns": headers,
                "nonempty_counts": dict(zip(headers, nonempty)),
                "numeric_ranges": numeric_ranges,
                "sample_records": samples,
            })
    finally:
        workbook.close()
    return json.dumps({"path": str(path), "worksheets": sheets}, indent=2, default=str)[:20000]


def read_data(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() in {".xlsx", ".xlsm"}:
        return _read_excel_data_summary(p)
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
    for p in expand_inputs(paths, {".csv", ".tsv", ".json", ".txt", ".md", ".xlsx", ".xlsm"}):
        datasets[str(p)] = read_data(str(p))
    return datasets


def combine_named_texts(items: Dict[str, str], max_chars_per_item: int = 20000) -> str:
    parts = []
    for path, text in items.items():
        parts.append(f"## SOURCE: {Path(path).name}\n{text[:max_chars_per_item]}")
    return "\n\n".join(parts)


def split_sections(text: str) -> Dict[str, str]:
    sections: Dict[str, str] = {}
    for start, end, name in _section_ranges(text):
        body = text[start:end].strip()
        if not body:
            continue
        key = name
        repeat = 2
        while key in sections:
            key = f"{name}_{repeat}"
            repeat += 1
        sections[key] = body
    if not sections:
        return {"full_text": text}
    return sections


_SECTION_ALIASES = {
    "abstract": "abstract", "summary": "abstract",
    "introduction": "introduction", "background": "introduction",
    "related work": "related work", "related literature": "related work",
    "methods": "methods", "methodology": "methods", "materials and methods": "methods",
    "supplementary methods": "supplementary methods", "supplemental methods": "supplementary methods",
    "supplementary results": "supplementary results", "supplemental results": "supplementary results",
    "supplementary tables": "supplementary tables", "supplementary figures": "supplementary figures",
    "supplementary information": "supplementary materials",
    "supplemental tables": "supplementary tables", "supplemental figures": "supplementary figures",
    "figure legends": "figure legends", "table legends": "table legends",
    "results": "results", "findings": "results",
    "discussion": "discussion", "conclusions": "conclusion", "conclusion": "conclusion",
    "limitations": "limitations", "references": "references",
    "acknowledgements": "acknowledgements", "acknowledgments": "acknowledgements",
}


def _section_ranges(text: str) -> List[tuple[int, int, str]]:
    matches = []
    heading_pattern = (
        r"(?m)^[ \t]*(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z])[.)]?[ \t]+)?"
        r"([^\n]{2,100})[ \t]*$"
    )
    for match in re.finditer(heading_pattern, text):
        title = match.group(1).strip().strip("#* ")
        normalized = re.sub(r"\s+", " ", title.lower()).rstrip(":.")
        if normalized.startswith("abstract") and re.match(r"^abstract\s*[—–-]\s*\S", normalized):
            normalized = "abstract"
        if normalized in _SECTION_ALIASES:
            matches.append((match.start(), match.end(), _SECTION_ALIASES[normalized]))
    if not matches:
        return [(0, len(text), "unsectioned")]
    ranges = []
    if matches[0][0] > 0:
        ranges.append((0, matches[0][0], "front matter"))
    for index, (start, _, section) in enumerate(matches):
        end = matches[index + 1][0] if index + 1 < len(matches) else len(text)
        ranges.append((start, end, section))
    return ranges


def chunk_text(
    text: str,
    chunk_words: int = 320,
    overlap_words: int = 60,
    source: str = "",
    *,
    strategy: str = "fixed",
    pages: List[Dict[str, object]] | None = None,
    document_type: str = "paper",
) -> List[Dict[str, object]]:
    """Chunk text while preserving section and PDF page provenance.

    ``section`` boundaries prevent a chunk from crossing between major paper sections.
    The fixed strategy remains available as a controlled baseline.
    """
    if strategy not in {"fixed", "section"}:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    text = text or ""
    words = list(re.finditer(r"\S+", text))
    if not words:
        return []
    step = max(1, chunk_words - overlap_words)
    all_sections = _section_ranges(text)
    if strategy == "section":
        ranges = all_sections
    else:
        ranges = [(0, len(text), "unsectioned")]

    page_spans = []
    cursor = 0
    for page in pages or []:
        page_text = str(page.get("text") or "")
        start = text.find(page_text, cursor) if page_text else -1
        if start < 0:
            continue
        end = start + len(page_text)
        page_spans.append((start, end, page.get("page")))
        cursor = end

    chunks: List[Dict[str, object]] = []
    index = 0
    for section_start, section_end, section in ranges:
        section_words = [word for word in words
                         if word.start() >= section_start and word.start() < section_end]
        for word_start in range(0, len(section_words), step):
            selected = section_words[word_start:word_start + chunk_words]
            if not selected:
                continue
            start, end = selected[0].start(), selected[-1].end()
            part = text[start:end].strip()
            if len(part) <= 80:
                continue
            covered_pages = [page for page_start, page_end, page in page_spans
                             if page_start < end and page_end > start and page is not None]
            covered_sections = list(dict.fromkeys(
                name for range_start, range_end, name in all_sections
                if range_start < end and range_end > start
            ))
            figure_table_refs = list(dict.fromkeys(re.findall(
                r"\b(?:fig(?:ure)?|table)(?:\s+S)?[\s._-]*[A-Z]?\d+[A-Z]?\b",
                part, flags=re.IGNORECASE,
            )))
            chunks.append({
                "id": f"{document_type}:{source}:{index}",
                "source": source,
                "document_type": document_type,
                "section": section if strategy == "section" else " / ".join(covered_sections),
                "sections": covered_sections,
                "crosses_sections": len(covered_sections) > 1,
                "figure_table_refs": figure_table_refs,
                "page_start": min(covered_pages) if covered_pages else None,
                "page_end": max(covered_pages) if covered_pages else None,
                "text": part,
            })
            index += 1
    return chunks
