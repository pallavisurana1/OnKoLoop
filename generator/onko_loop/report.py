from __future__ import annotations

import json
import html
import re
import unicodedata
from pathlib import Path
from typing import Dict, List

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors

from .metrics import validation_metrics, evidence_balance
from .schemas import Hypothesis


def clean_report_text(value, *, preserve_newlines: bool = False) -> str:
    """Decode extraction/JSON escapes and repair PDF line-wrap artifacts.

    Some PDF extractors preserve ``\\n`` and ``\\uXXXX`` as literal characters.  Rendering
    those strings verbatim produced text such as ``sec\\u00ad\\nond`` in reports.
    """
    text = str(value or "")
    text = re.sub(r"\\u([0-9a-fA-F]{4})",
                  lambda m: chr(int(m.group(1), 16)), text)
    text = re.sub(r"\\x([0-9a-fA-F]{2})",
                  lambda m: chr(int(m.group(1), 16)), text)
    # A soft hyphen marks a word split. Remove the adjacent line break too, joining the word.
    text = re.sub("\u00ad(?:\\\\[nr]|\\r?\\n)?", "", text)
    text = text.replace("\u2212", "-").replace("\u00d7", "x")
    text = text.replace("\u2264", "<=").replace("\u2265", ">=")
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    text = text.replace("\\t", " ")
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    if preserve_newlines:
        text = re.sub(r" *\n *", "\n", text)
        return text.strip()
    return re.sub(r"\s+", " ", text).strip()


def esc(s: str) -> str:
    return pdf_safe_text(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def pdf_safe_text(value) -> str:
    text = clean_report_text(value)
    replacements = {
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta",
        "\u03bc": "micro",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def is_rejected(h: Hypothesis) -> bool:
    """A hypothesis is audit material, never ranked output, when the deterministic
    comparison gate found a fatal issue or it was reconstructed from unparsed prose."""
    validation = getattr(h, "comparison_validation", {}) or {}
    return bool(getattr(h, "parse_fallback", False) or validation.get("fatal"))


def write_outputs(out_dir: str, hypotheses: List[Hypothesis], run_meta: Dict) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ranked = sorted((h for h in hypotheses if not is_rejected(h)),
                    key=lambda h: h.overall_score, reverse=True)
    rejected = sorted((h for h in hypotheses if is_rejected(h)),
                      key=lambda h: h.overall_score, reverse=True)
    raw_events = run_meta.get("raw_llm_events", [])
    visible_meta = {k: v for k, v in run_meta.items() if k != "raw_llm_events"}
    json_path = out / "hypotheses.json"
    json_path.write_text(json.dumps({
        "run_meta": visible_meta,
        "metrics": validation_metrics(ranked),
        "hypotheses": [h.to_dict() for h in ranked],
        "rejected_hypotheses": [h.to_dict() for h in rejected],
        "rejection_policy": ("Hypotheses with a fatal comparison-gate issue or reconstructed "
                             "from unparseable model output are excluded from the ranked list "
                             "and retained here for audit only."),
    }, indent=2))
    metrics_path = out / "run_metrics.json"
    metrics_path.write_text(json.dumps({"execution_metrics": visible_meta.get("execution_metrics", {}),
                                        "hypothesis_metrics": validation_metrics(ranked),
                                        "n_rejected_fatal_or_fallback": len(rejected)}, indent=2))
    claims_path = out / "source_claim_ledger.json"
    claims_path.write_text(json.dumps(visible_meta.get("source_claim_ledger", []), indent=2))
    claim_rows = visible_meta.get("source_claim_ledger", []) or []
    claim_map_path = out / "paper_claim_evidence_map.md"
    claim_map_path.write_text(to_paper_claim_map(claim_rows, visible_meta))
    table_summary_path = out / "supplement_table_summary.md"
    table_summary_path.write_text(to_supplement_table_summary(visible_meta))
    if any((row.get("evidence_api") or {}).get("status") for row in claim_rows):
        opportunities_path = out / "manuscript_opportunities.md"
        opportunities_path.write_text(to_manuscript_opportunities(claim_rows))
    else:
        opportunities_path = None
    portfolio_path = out / "claim_portfolio.json"
    portfolio_path.write_text(json.dumps(visible_meta.get("claim_portfolio", {}), indent=2))
    graph_path = out / "evidence_graph.json"
    graph_path.write_text(json.dumps(visible_meta.get("evidence_graph", {}), indent=2))
    if raw_events:
        (out / "raw_llm_events.json").write_text(json.dumps(raw_events, indent=2))
    md_path = out / "hypotheses_report.md"
    md_path.write_text(to_markdown(ranked, visible_meta, rejected=rejected))
    pdf_path = out / "hypotheses_report.pdf"
    to_pdf(ranked, visible_meta, str(pdf_path), rejected=rejected)
    outputs = {"json": str(json_path), "metrics": str(metrics_path), "claim_ledger": str(claims_path),
            "paper_claim_evidence_map": str(claim_map_path),
            "supplement_table_summary": str(table_summary_path),
            "claim_portfolio": str(portfolio_path), "evidence_graph": str(graph_path),
            "markdown": str(md_path), "pdf": str(pdf_path)}
    if opportunities_path:
        outputs["manuscript_opportunities"] = str(opportunities_path)
    return outputs


def to_paper_claim_map(claims: List[Dict], run_meta: Dict) -> str:
    diagnostics = run_meta.get("input_diagnostics", {}) or {}
    lines = [
        "# Paper claim-to-evidence map",
        "",
        f"- **Paper files:** {', '.join(Path(x).name for x in run_meta.get('papers', [])) or 'none'}",
        f"- **Supplement files:** {', '.join(Path(x).name for x in run_meta.get('supplements', [])) or 'none'}",
        f"- **Chunking:** {diagnostics.get('chunking_strategy', 'unknown')} "
        f"({diagnostics.get('n_paper_chunks', 0)} paper, "
        f"{diagnostics.get('n_supplement_chunks', 0)} supplement chunks)",
    ]
    tables = diagnostics.get("supplement_tables", []) or []
    if tables:
        lines.append(
            f"- **Supplementary tables indexed:** {len(tables)} worksheets/files, "
            f"{diagnostics.get('n_supplement_table_chunks', 0)} row/summary chunks"
        )
        lines += ["", "## Indexed supplementary tables"]
        lines.extend(
            f"- `{table.get('source')}` / `{table.get('sheet')}`: "
            f"{table.get('title')} ({table.get('data_rows')} rows, "
            f"{table.get('columns')} columns)"
            for table in tables
        )
    if diagnostics.get("supplement_referenced_but_missing"):
        lines += ["", "> The paper appears to reference supplementary material, but no supplement "
                  "was supplied. Claims depending on those materials may be incomplete."]
    for claim in claims:
        lines += ["", f"## {claim.get('id', 'Claim')}: {claim.get('claim', '')}", "",
                  f"- **Type/status:** {claim.get('claim_type', '')} / {claim.get('status', '')}",
                  f"- **Scope:** {claim.get('scope', '')}",
                  f"- **Extracted excerpt:** {claim.get('excerpt', '')}"]
        locations = claim.get("source_evidence", []) or []
        located = [item for item in locations if item.get("status") == "located"]
        if located:
            for item in located:
                page = (f"p. {item.get('page_start')}" if item.get("page_start") == item.get("page_end")
                        else f"pp. {item.get('page_start')}-{item.get('page_end')}"
                        if item.get("page_start") is not None else "page not available")
                if item.get("sheet"):
                    page = f"sheet {item['sheet']}"
                    if item.get("row_start") is not None:
                        page += f", rows {item['row_start']}-{item.get('row_end')}"
                lines.append(
                    f"- **Source location:** {item.get('document_type')} "
                    f"`{item.get('source')}`, {item.get('section')}, {page} "
                    f"(chunk `{item.get('chunk_id')}`)"
                    + (f"; references {', '.join(item.get('figure_table_refs', []))}"
                       if item.get("figure_table_refs") else ""))
        else:
            status = locations[0].get("status", "not located") if locations else "not mapped"
            lines.append(f"- **Source location:** {status}; manually verify against the document.")
        if claim.get("caveat"):
            lines.append(f"- **Caveat:** {claim['caveat']}")
    return "\n".join(lines).rstrip() + "\n"


def to_supplement_table_summary(run_meta: Dict) -> str:
    diagnostics = run_meta.get("input_diagnostics", {}) or {}
    tables = diagnostics.get("supplement_tables", []) or []
    lines = [
        "# Supplementary table summaries",
        "",
        "> Descriptive workbook/text-table inventory and sample rows for review. These summaries "
        "do not validate the study's statistical claims. Numeric ranges aggregate numeric cells "
        "by column; mixed-measure rows may make them unsuitable as statistical summaries.",
        "",
    ]
    if not tables:
        return "\n".join(lines + ["No supplementary tabular files were supplied."]) + "\n"
    for table in tables:
        lines += [
            f"## {table.get('source')} — {table.get('sheet')}",
            "",
            f"**{table.get('title')}**",
            "",
            f"- Rows: {table.get('data_rows')}; columns: {table.get('columns')}; "
            f"retrieval chunks: {table.get('chunk_count')}",
            f"- Columns: {', '.join(table.get('column_names', []))}",
        ]
        numeric_ranges = table.get("numeric_ranges", {}) or {}
        if numeric_ranges:
            ranges = "; ".join(
                f"{column}: {bounds[0]:g}–{bounds[1]:g}"
                for column, bounds in numeric_ranges.items()
            )
            lines.append(f"- Aggregated numeric-cell ranges: {ranges}")
        samples = table.get("sample_records", []) or []
        if samples:
            lines.append("- Sample records:")
            for sample in samples:
                values = "; ".join(
                    f"{key}={value}".replace("`", "\\`")
                    for key, value in sample.get("values", {}).items()
                )
                lines.append(f"  - Row {sample.get('row')}: `{values}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def to_manuscript_opportunities(claims: List[Dict]) -> str:
    """Render an auditable, candidate-only checklist for human manuscript review."""
    lines = [
        "# Literature opportunities for manuscript review",
        "",
        "> Candidate literature signals only. This report does not validate claims or edit the "
        "manuscript. Inspect the cited passages, full articles, study populations, methods, "
        "and retraction notices before changing text or references.",
        "",
    ]
    for claim in claims:
        evidence = claim.get("evidence_api") or {}
        if not evidence.get("status"):
            continue
        lines += [f"## {claim.get('id', 'Claim')}: {claim.get('claim', '')}", ""]
        if evidence.get("status") != "available":
            lines += [f"Evidence API status: **{evidence.get('status')}**.",
                      f"Reason: {evidence.get('error', 'not available')}", ""]
            continue
        counts = evidence.get("counts") or {}
        lines += [
            f"Retrieved passage counts: supports {counts.get('supports', 0)}, "
            f"refutes {counts.get('refutes', 0)}, neutral {counts.get('neutral', 0)}.",
            f"Evidence model version: {evidence.get('model_version') or 'not supplied'}.",
            "",
        ]
        for side in ("supports", "refutes", "neutral"):
            for item in evidence.get(side, []) or []:
                paper = item.get("paper") or {}
                title = paper.get("title") or "Untitled record"
                lines += [f"### {side.title()}: {title}", ""]
                lines.append(f"- Evidence passage: {item.get('evidence') or 'not supplied'}")
                lines.append(f"- Candidate citation: {paper.get('journal') or 'journal not supplied'} "
                             f"{paper.get('year') or ''}; PMID {paper.get('pmid') or 'not supplied'}; "
                             f"DOI {paper.get('doi') or 'not supplied'}")
                lines.append(f"- Europe PMC identifier check: **{item.get('europe_pmc_status')}**")
                api_retracted = paper.get("retracted")
                epmc_retracted = item.get("europe_pmc_retracted")
                lines.append(
                    f"- Retraction status (Evidence API / Europe PMC): "
                    f"{api_retracted if api_retracted is not None else 'unknown'} / "
                    f"{epmc_retracted if epmc_retracted is not None else 'unknown'}")
                if api_retracted is True or epmc_retracted is True:
                    lines.append("- **Retraction warning:** at least one source flags this paper as retracted.")
                if item.get("citation_url"):
                    lines.append(f"- Link: {item['citation_url']}")
                if item.get("europe_pmc_status") != "verified":
                    lines.append("- Do not add this candidate to the bibliography until independently verified.")
                if side == "refutes":
                    lines.append("- Review opportunity: inspect whether this study conflicts with or narrows "
                                 "the manuscript claim; discuss only if its design and population are relevant.")
                elif side == "supports":
                    lines.append("- Review opportunity: compare the study's population, design, and findings "
                                 "before adding it as supporting context.")
                else:
                    lines.append("- Review opportunity: treat as background context, not direct support or "
                                 "contradiction.")
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"



def _citations(h) -> list:
    """Citation-bearing evidence for one hypothesis, de-duplicated, order preserved.

    Reads ALL of `h.evidence`, not the first five. The evidence list is
    paper-chunks-then-literature, so a `[:5]` slice showed only manuscript passages and
    the real references were silently cut — which is why enabling the PubMed axis
    appeared to do nothing.
    """
    out, seen = [], set()
    for e in getattr(h, "evidence", []) or []:
        src = getattr(e, "source", "") or ""
        if not (src.startswith("PMID:") or src.startswith("DOI:")):
            continue
        key = src.split(" ", 1)[0]
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def _all_citations(hypotheses) -> list:
    out, seen = [], set()
    for h in hypotheses:
        for e in _citations(h):
            key = (getattr(e, "source", "") or "").split(" ", 1)[0]
            if key not in seen:
                seen.add(key)
                out.append(e)
    return out

def to_markdown(hypotheses: List[Hypothesis], run_meta: Dict,
                rejected: List[Hypothesis] | None = None) -> str:
    lines = ["# OnKoLoop hypothesis comparison report", "", "## Run metadata", "", "```json", json.dumps(run_meta, indent=2), "```", "", "## Metrics", "", "```json", json.dumps(validation_metrics(hypotheses), indent=2), "```"]
    claims = run_meta.get("source_claim_ledger", []) or []
    if claims:
        portfolio = run_meta.get("claim_portfolio", {}) or {}
        if portfolio:
            lines += ["", "## Claim-portfolio coverage",
                      f"- **Coverage:** {portfolio.get('n_claims_with_hypotheses', 0)}/{portfolio.get('n_source_claims', 0)} paper claims ({portfolio.get('coverage_rate', 0):.1%})",
                      f"- **Covered:** {', '.join(portfolio.get('covered_claim_ids', [])) or 'none'}",
                      f"- **Uncovered:** {', '.join(portfolio.get('uncovered_claim_ids', [])) or 'none'}",
                      "- Coverage means a concept received a hypothesis; it does not mean the claim was validated."]
        lines += ["", "## Source claim ledger"]
        lines += ["See `paper_claim_evidence_map.md` for page-, section-, and figure/table-level "
                  "source locations."]
        for c in claims:
            lines += [f"- **{c.get('id', '')} · {c.get('claim_type', '')} · {c.get('status', '')}:** {c.get('claim', '')}",
                      f"  - Scope: {c.get('scope', '')}; direction: {c.get('direction', '')}",
                      f"  - Paper excerpt: {c.get('excerpt', '')}",
                      f"  - Caveat: {c.get('caveat', '')}",
                      f"  - Independent literature status: {c.get('literature_status', 'not requested')}; assessment: {c.get('literature_assessment', 'not assessed')}",
                      f"  - Literature caveat: {c.get('literature_caveat', '')}"]
            for rec in c.get("literature_records", []) or []:
                lines.append(f"    - Literature context: {rec.get('source', '')} — {rec.get('url', '')}")
    graph = run_meta.get("evidence_graph", {}) or {}
    if graph:
        lines += ["", "## Evidence graph", f"{len(graph.get('nodes', []))} nodes and {len(graph.get('edges', []))} edges connect source claims, comparison cards, evidence, and analysis contracts."]
    lines += ["", "## Ranked comparison cards"]
    for i, h in enumerate(hypotheses, 1):
        lines += [
            f"\n### {i}. {h.statement}",
            f"- **Agent/domain:** {h.agent} / {h.domain}",
            f"- **Overall score:** {h.overall_score}",
            f"- **Paper claim(s):** {', '.join(h.source_claim_ids) or 'not linked'} — {h.source_claim_summary}",
            f"- **Claim type / scope:** {h.claim_type} / {h.scope}",
            f"- **Alternative hypothesis:** {h.alternative}",
            f"- **Shared observation:** {h.shared_observation}",
            f"- **Null/confounder:** {h.null_confounder}",
            f"- **Discriminating prediction:** {h.discriminating_prediction}",
            f"- **Decisive test:** {h.decisive_test}",
            f"- **Known vs speculative:** {h.known_vs_speculative}",
            f"- **Comparison gate:** {h.comparison_validation}",
            f"- **Typed analysis contract:** {h.analysis_contract}",
            f"- **Dataset suitability gate:** {h.dataset_suitability}",
            f"- **Replication plan:** {h.replication_plan}",
            f"- **Mechanism:** {h.mechanism}",
            f"- **Predictions:** " + "; ".join(h.predictions),
            f"- **Future directions:** " + "; ".join(h.future_directions),
            f"- **Experiment plan:** " + "; ".join(h.experiment_plan),
            f"- **Evidence balance:** {evidence_balance(h)}",
            f"- **Critic review:** {h.critic_review}",
            f"- **Rejection risks:** " + "; ".join(h.rejection_risks),
        ]
        for e in h.evidence[:5]:
            provenance = getattr(e, "provenance", {}) or {}
            location = ""
            if provenance:
                page = f"p. {provenance.get('page_start')}" if provenance.get("page_start") else ""
                location = " [" + ", ".join(str(x) for x in (
                    provenance.get("document_type"), provenance.get("section"), page
                ) if x) + "]"
            lines.append(f"  - `{e.label}` {e.source}{location}: {e.text[:350]}...")
        cites = _citations(h)
        if cites:
            lines.append("")
            lines.append("**References consulted for this hypothesis**")
            for e in cites:
                lines.append(f"  - `{e.label}` {e.source} — {e.url}")

    if rejected:
        lines += ["", "## Rejected hypotheses (audit only — excluded from ranking)", "",
                  "These proposals failed the deterministic comparison gate with a fatal issue "
                  "or were reconstructed from unparseable model output. They are retained for "
                  "audit and model-debugging purposes and are NOT scientific output."]
        for i, h in enumerate(rejected, 1):
            reason = ("reconstructed from unstructured model prose (parse fallback)"
                      if getattr(h, "parse_fallback", False)
                      else "; ".join((h.comparison_validation or {}).get("issues", [])) or
                      "fatal comparison-gate issue")
            lines += [f"\n### R{i}. {h.statement}",
                      f"- **Agent/domain:** {h.agent} / {h.domain}",
                      f"- **Rejection reason:** {reason}"]

    allc = _all_citations(hypotheses)
    if allc:
        lines += ["", "## References", ""]
        for i, e in enumerate(allc, 1):
            lines.append(f"{i}. {e.source} — {e.url}")
    return clean_report_text("\n".join(lines), preserve_newlines=True)


def to_pdf(hypotheses: List[Hypothesis], run_meta: Dict, path: str,
           rejected: List[Hypothesis] | None = None) -> None:
    doc = SimpleDocTemplate(path, pagesize=letter, rightMargin=42, leftMargin=42, topMargin=42, bottomMargin=42)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontName="Helvetica", fontSize=8, leading=10))
    story = [Paragraph("OnKoLoop hypothesis comparison report", styles["Title"]), Spacer(1, 12)]
    story.append(Paragraph("Run metadata", styles["Heading2"]))
    for label, value in metadata_summary(run_meta):
        story.append(Paragraph(f"<b>{esc(label)}:</b> {esc(value)}", styles["Small"]))
        story.append(Spacer(1, 3))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Quantitative metrics", styles["Heading2"]))
    metrics = validation_metrics(hypotheses)
    data = [[Paragraph("<b>Metric</b>", styles["Small"]), Paragraph("<b>Value</b>", styles["Small"])]]
    data += [[Paragraph(esc(k), styles["Small"]), Paragraph(esc(v), styles["Small"])] for k, v in metrics.items()]
    tbl = Table(data, colWidths=[220, 280])
    tbl.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey),
        ("GRID", (0, 0), (-1, -1), 0.15, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(tbl)
    story.append(PageBreak())
    claims = run_meta.get("source_claim_ledger", []) or []
    if claims:
        portfolio = run_meta.get("claim_portfolio", {}) or {}
        if portfolio:
            story.append(Paragraph("Claim-portfolio coverage", styles["Heading2"]))
            story.append(Paragraph(esc(
                f"{portfolio.get('n_claims_with_hypotheses', 0)}/"
                f"{portfolio.get('n_source_claims', 0)} paper claims covered "
                f"({float(portfolio.get('coverage_rate', 0)):.1%}). Covered: "
                f"{', '.join(portfolio.get('covered_claim_ids', [])) or 'none'}. "
                f"Uncovered: {', '.join(portfolio.get('uncovered_claim_ids', [])) or 'none'}. "
                "Coverage means a concept received a hypothesis; it is not validation."
            ), styles["BodyText"]))
            story.append(Spacer(1, 8))
        story.append(Paragraph("Source claim ledger", styles["Heading2"]))
        story.append(Paragraph(
            "See paper_claim_evidence_map.md for page-, section-, and figure/table-level source locations.",
            styles["Small"]))
        for c in claims:
            text = (f"<b>{esc(c.get('id', ''))} · {esc(c.get('claim_type', ''))}:</b> {esc(c.get('claim', ''))}<br/>"
                    f"<b>Scope:</b> {esc(c.get('scope', ''))}<br/>"
                    f"<b>Excerpt:</b> {esc(c.get('excerpt', ''))}<br/>"
                    f"<b>Literature status:</b> {esc(c.get('literature_status', 'not requested'))}; "
                    f"{esc(c.get('literature_assessment', 'not assessed'))}<br/>"
                    f"<b>Literature caveat:</b> {esc(c.get('literature_caveat', ''))}")
            story.append(Paragraph(text, styles["BodyText"]))
            for rec in c.get("literature_records", []) or []:
                story.append(Paragraph(f"Literature context: {esc(rec.get('source', ''))} — {esc(rec.get('url', ''))}",
                                       styles["Small"]))
            story.append(Spacer(1, 6))
        story.append(PageBreak())
    graph = run_meta.get("evidence_graph", {}) or {}
    if graph:
        story.append(Paragraph("Evidence graph", styles["Heading2"]))
        story.append(Paragraph(esc(f"{len(graph.get('nodes', []))} nodes and {len(graph.get('edges', []))} edges connect source claims, comparison cards, evidence, and analysis contracts."), styles["BodyText"]))
        story.append(Spacer(1, 8))
    for i, h in enumerate(hypotheses, 1):
        story.append(Paragraph(f"{i}. {esc(h.statement)}", styles["Heading2"]))
        for label, value in [
            ("Agent/domain", f"{h.agent} / {h.domain}"),
            ("Overall score", str(h.overall_score)),
            ("Paper claim(s)", f"{', '.join(h.source_claim_ids) or 'not linked'} — {h.source_claim_summary}"),
            ("Claim type / scope", f"{h.claim_type} / {h.scope}"),
            ("Alternative hypothesis", h.alternative),
            ("Shared observation", h.shared_observation),
            ("Null/confounder", h.null_confounder),
            ("Discriminating prediction", h.discriminating_prediction),
            ("Decisive test", h.decisive_test),
            ("Known vs speculative", h.known_vs_speculative),
            ("Comparison gate", str(h.comparison_validation)),
            ("Typed analysis contract", str(h.analysis_contract)),
            ("Dataset suitability gate", str(h.dataset_suitability)),
            ("Replication plan", str(h.replication_plan)),
            ("Mechanism", h.mechanism),
            ("Predictions", "; ".join(h.predictions)),
            ("Future directions", "; ".join(h.future_directions)),
            ("Experiment plan", "; ".join(h.experiment_plan)),
            ("Evidence balance", str(evidence_balance(h))),
            ("Critic review", h.critic_review),
            ("Rejection risks", "; ".join(h.rejection_risks)),
        ]:
            story.append(Paragraph(f"<b>{label}:</b> {esc(value)}", styles["BodyText"]))
            story.append(Spacer(1, 4))
        story.append(Paragraph("Evidence snippets", styles["Heading3"]))
        for e in h.evidence[:5]:
            provenance = getattr(e, "provenance", {}) or {}
            location = ", ".join(str(x) for x in (
                provenance.get("document_type"), provenance.get("section"),
                f"p. {provenance.get('page_start')}" if provenance.get("page_start") else "",
            ) if x)
            label = f"{esc(e.label)}</b> {esc(e.source)}"
            if location:
                label += f" <i>[{esc(location)}]</i>"
            story.append(Paragraph(f"<b>{label}: {esc(e.text[:700])}", styles["BodyText"]))
            story.append(Spacer(1, 4))
        cites = _citations(h)
        if cites:
            story.append(Paragraph("References consulted", styles["Heading3"]))
            for e in cites:
                story.append(Paragraph(f"<b>{esc(e.label)}</b> {esc(e.source)} — {esc(e.url)}",
                                       styles["BodyText"]))
                story.append(Spacer(1, 4))
        story.append(Spacer(1, 10))

    if rejected:
        story.append(PageBreak())
        story.append(Paragraph("Rejected hypotheses (audit only — excluded from ranking)",
                               styles["Heading2"]))
        story.append(Paragraph(esc(
            "These proposals failed the deterministic comparison gate with a fatal issue or "
            "were reconstructed from unparseable model output. They are retained for audit "
            "and model-debugging purposes and are NOT scientific output."), styles["BodyText"]))
        story.append(Spacer(1, 8))
        for i, h in enumerate(rejected, 1):
            reason = ("reconstructed from unstructured model prose (parse fallback)"
                      if getattr(h, "parse_fallback", False)
                      else "; ".join((h.comparison_validation or {}).get("issues", [])) or
                      "fatal comparison-gate issue")
            story.append(Paragraph(f"R{i}. {esc(h.statement)}", styles["Heading3"]))
            story.append(Paragraph(f"<b>Agent/domain:</b> {esc(f'{h.agent} / {h.domain}')}",
                                   styles["Small"]))
            story.append(Paragraph(f"<b>Rejection reason:</b> {esc(reason)}", styles["Small"]))
            story.append(Spacer(1, 6))

    allc = _all_citations(hypotheses)
    if allc:
        story.append(PageBreak())
        story.append(Paragraph("References", styles["Heading2"]))
        for i, e in enumerate(allc, 1):
            story.append(Paragraph(f"{i}. {esc(e.source)} — {esc(e.url)}", styles["BodyText"]))
            story.append(Spacer(1, 4))
    doc.build(story)


def metadata_summary(run_meta: Dict) -> List[tuple[str, str]]:
    diag = run_meta.get("input_diagnostics", {}) or {}
    agents = run_meta.get("agents", []) or []
    agent_names = ", ".join(a.get("name", "") for a in agents if isinstance(a, dict))
    return [
        ("Created", run_meta.get("created_at", "")),
        ("Mode", run_meta.get("mode", "")),
        ("Provider", run_meta.get("provider", "")),
        ("Model profile", run_meta.get("model_profile", "")),
        ("Internet", str(run_meta.get("internet", False))),
        ("Papers", "; ".join(run_meta.get("papers", []) or [])),
        ("Data", "; ".join(run_meta.get("data", []) or []) or "none"),
        ("Paper characters", json.dumps(diag.get("paper_characters", {}))),
        ("Retrieval chunks", str(diag.get("n_retrieval_chunks", ""))),
        ("Selected agents", agent_names),
    ]
