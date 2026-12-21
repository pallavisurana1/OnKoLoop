from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .llm import BaseLLM, extract_json
from .loaders import read_data
from .report import esc, pdf_safe_text


RESULTS_PROMPT = """
You are a reproducibility analyst for a biology paper.
Extract the important reported results and tables/figures that should be reproduced.

Paper/corpus context:
{paper_context}

Available original data files:
{data_files}

Return JSON exactly as:
{{
  "important_results": [
    {{"result":"...", "evidence_from_paper":"...", "needed_data":["..."], "reproducibility_notes":"..."}}
  ],
  "tables_to_reproduce": [
    {{"table_id":"Table 1", "description":"...", "needed_data":["..."], "expected_columns":["..."], "methods_summary":"..."}}
  ]
}}
"""

SCRIPT_PROMPT = """
You are an autonomous analysis agent. Write one Python script to reproduce one table from original data.

Rules:
- Use only Python standard library plus pandas/numpy.
- Do not use network, shell commands, subprocess, pathlib writes outside the output path, or hidden files.
- Read the input data path exactly as provided.
- Write the reproduced table as CSV to the output path exactly as provided.
- Keep the analysis conservative. If methods are underspecified, produce the closest auditable table and add a notes JSON.

Table spec:
{table_spec}

Input data path:
{input_path}

Output CSV path:
{output_csv}

Notes JSON path:
{notes_json}

Return only Python code. No markdown fences.
"""


@dataclass
class TableComparison:
    table_id: str
    original_path: str
    reproduced_path: str
    n_original_rows: int = 0
    n_reproduced_rows: int = 0
    n_original_cols: int = 0
    n_reproduced_cols: int = 0
    compared_cells: int = 0
    matching_cells: int = 0
    mismatching_cells: int = 0
    shape_match: bool = False
    divergence_examples: List[Dict[str, Any]] = field(default_factory=list)
    error_classification: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


class ReproductionRunner:
    def __init__(self, llm: BaseLLM, cfg: Dict[str, Any]):
        self.llm = llm
        self.cfg = cfg

    def run(self, paper_context: str, data_items: Dict[str, str], out_dir: str) -> Dict[str, str]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        scripts_dir = out / "scripts"
        tables_dir = out / "reproduced_tables"
        scripts_dir.mkdir(exist_ok=True)
        tables_dir.mkdir(exist_ok=True)

        results = self.extract_results(paper_context, list(data_items.keys()))
        (out / "important_results.json").write_text(json.dumps(results, indent=2))

        tables = results.get("tables_to_reproduce") or []
        if not tables:
            tables = self.default_table_specs(data_items)

        comparisons = []
        scripts = []
        for idx, spec in enumerate(tables, 1):
            data_path = self.choose_data_file(spec, data_items)
            if not data_path:
                continue
            safe_id = safe_name(str(spec.get("table_id") or f"table_{idx}"))
            output_csv = (tables_dir / f"{safe_id}.csv").resolve()
            notes_json = (tables_dir / f"{safe_id}_notes.json").resolve()
            script_path = (scripts_dir / f"reproduce_{safe_id}.py").resolve()
            input_path = str(Path(data_path).resolve())
            code = self.generate_script(spec, input_path, str(output_csv), str(notes_json))
            script_path.write_text(code)
            run = self.run_script(script_path)
            scripts.append({"table_id": spec.get("table_id", safe_id), "script": str(script_path), "run": run})
            if output_csv.exists():
                comparisons.append(compare_tables(input_path, str(output_csv), str(spec.get("table_id", safe_id))).to_dict())

        result = {
            "important_results": results.get("important_results", []),
            "tables_to_reproduce": tables,
            "scripts": scripts,
            "comparisons": comparisons,
        }
        json_path = out / "reproduction_report.json"
        json_path.write_text(json.dumps(result, indent=2))
        md_path = out / "reproduction_report.md"
        md_path.write_text(to_markdown(result))
        pdf_path = out / "reproduction_report.pdf"
        to_pdf(result, str(pdf_path))
        return {"json": str(json_path), "markdown": str(md_path), "pdf": str(pdf_path)}

    def extract_results(self, paper_context: str, data_files: List[str]) -> Dict[str, Any]:
        prompt = RESULTS_PROMPT.format(
            paper_context=paper_context[:24000],
            data_files=json.dumps(data_files, indent=2),
        )
        raw = self.llm.generate(prompt, system="Return compact JSON only.", model_role="bio", json_mode=True)
        obj = extract_json(raw)
        return obj if isinstance(obj, dict) else {"important_results": [], "tables_to_reproduce": []}

    def default_table_specs(self, data_items: Dict[str, str]) -> List[Dict[str, Any]]:
        specs = []
        for path in data_items:
            specs.append({
                "table_id": Path(path).stem,
                "description": "Reproduce the supplied data table exactly as a baseline audit.",
                "needed_data": [path],
                "expected_columns": [],
                "methods_summary": "Exact table copy baseline because no explicit table specification was extracted.",
            })
        return specs

    def choose_data_file(self, spec: Dict[str, Any], data_items: Dict[str, str]) -> str:
        needed = " ".join(str(x) for x in spec.get("needed_data", []))
        for path in data_items:
            if Path(path).name in needed or path in needed:
                return path
        return next(iter(data_items.keys()), "")

    def generate_script(self, spec: Dict[str, Any], input_path: str, output_csv: str, notes_json: str) -> str:
        prompt = SCRIPT_PROMPT.format(
            table_spec=json.dumps(spec, indent=2),
            input_path=input_path,
            output_csv=output_csv,
            notes_json=notes_json,
        )
        raw = self.llm.generate(prompt, system="Return only Python code.", model_role="reasoning", json_mode=False)
        code = strip_code_fences(raw)
        if not is_script_allowed(code):
            return fallback_copy_script(input_path, output_csv, notes_json, "Generated script failed safety checks.")
        return code

    def run_script(self, script_path: Path) -> Dict[str, Any]:
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(script_path.parent),
                capture_output=True,
                text=True,
                timeout=int(self.cfg.get("analysis", {}).get("script_timeout", 120)),
            )
            return {"returncode": proc.returncode, "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:]}
        except Exception as e:
            return {"returncode": -1, "stdout": "", "stderr": f"{type(e).__name__}: {e}"}


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def is_script_allowed(code: str) -> bool:
    banned = ["import os", "import subprocess", "import socket", "requests", "urllib", "http", "open('/", 'open("/']
    return all(token not in code for token in banned)


def fallback_copy_script(input_path: str, output_csv: str, notes_json: str, reason: str) -> str:
    return f"""import json
import pandas as pd

input_path = {input_path!r}
output_csv = {output_csv!r}
notes_json = {notes_json!r}

sep = '\\t' if input_path.lower().endswith('.tsv') else ','
df = pd.read_csv(input_path, sep=sep)
df.to_csv(output_csv, index=False)
with open(notes_json, 'w') as f:
    json.dump({{'method':'fallback_exact_copy', 'reason':{reason!r}}}, f, indent=2)
"""


def compare_tables(original_path: str, reproduced_path: str, table_id: str) -> TableComparison:
    original = read_table(original_path)
    reproduced = read_table(reproduced_path)
    comp = TableComparison(
        table_id=table_id,
        original_path=original_path,
        reproduced_path=reproduced_path,
        n_original_rows=len(original),
        n_reproduced_rows=len(reproduced),
        n_original_cols=len(original.columns),
        n_reproduced_cols=len(reproduced.columns),
        shape_match=original.shape == reproduced.shape,
    )
    rows = min(len(original), len(reproduced))
    cols = [c for c in original.columns if c in reproduced.columns]
    for r in range(rows):
        for c in cols:
            comp.compared_cells += 1
            a = normalize_cell(original.iloc[r][c])
            b = normalize_cell(reproduced.iloc[r][c])
            if a == b:
                comp.matching_cells += 1
            else:
                comp.mismatching_cells += 1
                if len(comp.divergence_examples) < 20:
                    comp.divergence_examples.append({"row": r, "column": str(c), "original": a, "reproduced": b})
    comp.error_classification = classify_divergence(comp)
    return comp


def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".json":
        return pd.read_json(p)
    sep = "\t" if p.suffix.lower() == ".tsv" else ","
    return pd.read_csv(p, sep=sep)


def normalize_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value).strip()


def classify_divergence(comp: TableComparison) -> str:
    if comp.shape_match and comp.mismatching_cells == 0:
        return "exact_match"
    if not comp.shape_match:
        return "agent_or_method_error_shape_mismatch"
    return "cell_value_divergence_review_required"


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower() or "table"


def to_markdown(result: Dict[str, Any]) -> str:
    lines = ["# Results Reproduction Report", "", "## Important Results"]
    for item in result.get("important_results", []):
        lines.append(f"- **Result:** {item.get('result', '')}")
        lines.append(f"  - Evidence: {item.get('evidence_from_paper', '')}")
        lines.append(f"  - Notes: {item.get('reproducibility_notes', '')}")
    lines += ["", "## Table Reproduction Evaluation"]
    for comp in result.get("comparisons", []):
        lines.append(f"- **{comp['table_id']}**: {comp['matching_cells']}/{comp['compared_cells']} cells match; {comp['error_classification']}")
    return "\n".join(lines)


def to_pdf(result: Dict[str, Any], path: str) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    doc = SimpleDocTemplate(path, pagesize=letter, rightMargin=42, leftMargin=42, topMargin=42, bottomMargin=42)
    styles = getSampleStyleSheet()
    story = [Paragraph("Results Reproduction Report", styles["Title"]), Spacer(1, 12)]
    story.append(Paragraph("Important Results", styles["Heading2"]))
    for item in result.get("important_results", []):
        story.append(Paragraph(f"<b>Result:</b> {esc(item.get('result', ''))}", styles["BodyText"]))
        story.append(Paragraph(f"<b>Evidence:</b> {esc(item.get('evidence_from_paper', ''))}", styles["BodyText"]))
        story.append(Paragraph(f"<b>Notes:</b> {esc(item.get('reproducibility_notes', ''))}", styles["BodyText"]))
        story.append(Spacer(1, 8))
    story.append(Paragraph("Table Reproduction Evaluation", styles["Heading2"]))
    for comp in result.get("comparisons", []):
        text = f"{comp['table_id']}: {comp['matching_cells']}/{comp['compared_cells']} cells match; {comp['error_classification']}"
        story.append(Paragraph(esc(text), styles["BodyText"]))
        for ex in comp.get("divergence_examples", [])[:5]:
            story.append(Paragraph(esc(f"row {ex['row']} col {ex['column']}: original={ex['original']} reproduced={ex['reproduced']}"), styles["BodyText"]))
        story.append(Spacer(1, 8))
    doc.build(story)
