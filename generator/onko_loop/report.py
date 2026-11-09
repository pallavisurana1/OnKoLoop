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
    metrics = validation_metrics(ranked)
    if hypotheses:
        # Gate rate over everything generated; rejected cards used to be dropped first.
        passed = sum(bool((h.comparison_validation or {}).get("passed")) for h in hypotheses)
        metrics["comparison_gate_pass_rate"] = round(passed / len(hypotheses), 4)
        metrics["n_generated"] = len(hypotheses)
        metrics["n_rejected"] = len(rejected)
    json_path = out / "hypotheses.json"
    json_path.write_text(json.dumps({
        "run_meta": visible_meta,
        "metrics": metrics,
        "hypotheses": [h.to_dict() for h in ranked],
        "rejected_hypotheses": [h.to_dict() for h in rejected],
        "rejection_policy": ("Hypotheses with a fatal comparison-gate issue or reconstructed "
                             "from unparseable model output are excluded from the ranked list "
                             "and retained here for audit only."),
    }, indent=2))
    metrics_path = out / "run_metrics.json"
    metrics_path.write_text(json.dumps({"execution_metrics": visible_meta.get("execution_metrics", {}),
                                        "hypothesis_metrics": metrics,
                                        "n_rejected_fatal_or_fallback": len(rejected)}, indent=2))
    claims_path = out / "source_claim_ledger.json"
    claims_path.write_text(json.dumps(visible_meta.get("source_claim_ledger", []), indent=2))
    portfolio_path = out / "claim_portfolio.json"
    portfolio_path.write_text(json.dumps(visible_meta.get("claim_portfolio", {}), indent=2))
    graph_path = out / "evidence_graph.json"
    graph_path.write_text(json.dumps(visible_meta.get("evidence_graph", {}), indent=2))
    evidence_map_path = out / "evidence_map.md"
    evidence_map_path.write_text(to_evidence_map(hypotheses, visible_meta))
    if raw_events:
        (out / "raw_llm_events.json").write_text(json.dumps(raw_events, indent=2))
    md_path = out / "hypotheses_report.md"
    md_path.write_text(to_markdown(ranked, visible_meta, rejected=rejected))
    pdf_path = out / "hypotheses_report.pdf"
    to_pdf(ranked, visible_meta, str(pdf_path), rejected=rejected)
    return {"json": str(json_path), "metrics": str(metrics_path), "claim_ledger": str(claims_path),
            "claim_portfolio": str(portfolio_path), "evidence_graph": str(graph_path),
            "evidence_map": str(evidence_map_path),
            "markdown": str(md_path), "pdf": str(pdf_path)}


def _mermaid_label(value: str, limit: int = 96) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    text = text[:limit - 1] + "…" if len(text) > limit else text
    return (text.replace('"', "'").replace("[", "(").replace("]", ")")
            .replace("|", "/").replace("`", "'").replace("<", "‹").replace(">", "›"))


def _mermaid_graph(graph: Dict) -> str:
    nodes = graph.get("nodes", []) or []
    edges = graph.get("edges", []) or []
    aliases = {node.get("id"): f"N{i}" for i, node in enumerate(nodes) if node.get("id")}
    if not aliases:
        return "_No paper evidence graph was generated._"
    lines = ["```mermaid", "flowchart LR"]
    for node in nodes:
        node_id = node.get("id")
        if node_id not in aliases:
            continue
        kind = str(node.get("type", "node")).replace("_", " ")
        label = _mermaid_label(f"{kind}: {node.get('label', '')}")
        lines.append(f'  {aliases[node_id]}["{label}"]')
    for edge in edges:
        source, target = edge.get("source"), edge.get("target")
        if source in aliases and target in aliases:
            relation = _mermaid_label(str(edge.get("relation", "related")), 32)
            lines.append(f"  {aliases[source]} -->|{relation}| {aliases[target]}")
    lines.append("```")
    return "\n".join(lines)


def _text_fence(text: str) -> str:
    runs = [len(match.group(0)) for match in re.finditer(r"`+", text)]
    return "`" * max(3, max(runs, default=0) + 1)


def to_evidence_map(hypotheses: List[Hypothesis], run_meta: Dict) -> str:
    """Write an auditable paper-to-decision map, not model chain-of-thought."""
    claims = run_meta.get("source_claim_ledger", []) or []
    graph = run_meta.get("evidence_graph", {}) or {}
    lines = [
        "# Paper evidence map",
        "",
        "Source-claim excerpts are the explicit paper anchors supplied to proposal agents. "
        "Retrieved passages are selected and classified after generation as evidence for each "
        "proposal; they are not presented as the cause of the generated hypothesis. The map "
        "also shows the structured alternative, prediction, and test. This is an evidence audit "
        "trail, not private step-by-step model reasoning or scientific validation.",
    ]
    if graph:
        lines += ["", "## Map", "", _mermaid_graph(graph)]
    if claims:
        lines += ["", "## Source claims and text excerpts"]
        for claim in claims:
            lines += [
                f"\n### {claim.get('id', '')} · {claim.get('claim_type', '')} · {claim.get('status', '')}",
                f"- **Claim:** {claim.get('claim', '')}",
                f"- **Scope:** {claim.get('scope', '')}",
                f"- **Excerpt extracted from the supplied paper text:** {claim.get('excerpt', '')}",
                f"- **Caveat:** {claim.get('caveat', '') or 'None recorded.'}",
            ]
    if hypotheses:
        lines += ["", "## Decision traces"]
        claim_by_id = {str(c.get("id", "")): c for c in claims}
        for index, hypothesis in enumerate(hypotheses, 1):
            valid_claims = [claim_by_id[cid] for cid in hypothesis.source_claim_ids
                            if cid in claim_by_id]
            lines += [
                f"\n### H{index} · {hypothesis.statement}",
                f"- **Agent/domain:** {hypothesis.agent} / {hypothesis.domain}",
                f"- **Source claim(s):** {', '.join(c.get('id', '') for c in valid_claims) or 'not linked'}",
                f"- **Alternative / mechanism:** {hypothesis.alternative} / {hypothesis.mechanism}",
                f"- **Shared observation:** {hypothesis.shared_observation}",
                f"- **Null or confounder considered:** {hypothesis.null_confounder}",
                f"- **Discriminating prediction:** {hypothesis.discriminating_prediction}",
                f"- **Decisive test:** {hypothesis.decisive_test}",
                f"- **Known vs speculative:** {hypothesis.known_vs_speculative}",
            ]
            evidence = hypothesis.evidence or []
            if evidence:
                lines.append("- **Retrieved evidence passages:**")
                for item in evidence:
                    note = item.rationale or "No concise evidence note was returned by the classifier."
                    score_label = (f"{item.score:.3f} ({item.score_basis})"
                                   if item.score_basis else f"{item.score:.3f}")
                    lines += [
                        f"  - **{item.source_kind} · {item.label} · score {score_label}** "
                        f"from `{item.source}` · chunk `{item.chunk_id or 'not recorded'}`",
                        "    - Passage:",
                    ]
                    fence = _text_fence(item.text)
                    lines.append(f"      {fence}text")
                    lines.extend(f"      {line}" for line in item.text.splitlines())
                    lines += [f"      {fence}", f"    - Evidence note: {note}"]
            else:
                lines.append("- **Retrieved evidence passages:** none retained.")
    lines += [
        "",
        "Evidence labels and scores are model assessments, not calibrated confidence or proof. "
        "Passages are the text retained by retrieval/classification; absence from this map does "
        "not mean the proposal agents never encountered other paper text in their supplied "
        "manuscript context.",
    ]
    return "\n".join(lines)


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
        for c in claims:
            lines += [f"- **{c.get('id', '')} · {c.get('claim_type', '')} · {c.get('status', '')}:** {c.get('claim', '')}",
                      f"  - Scope: {c.get('scope', '')}; direction: {c.get('direction', '')}",
                      f"  - Paper excerpt: {c.get('excerpt', '')}",
                      f"  - Caveat: {c.get('caveat', '')}",
                      f"  - Independent literature status: {c.get('literature_status', 'not requested')}; assessment: {c.get('literature_assessment', 'not assessed')}",
                      f"  - Literature caveat: {c.get('literature_caveat', '')}"]
            for rec in c.get("literature_records", []) or []:
                lines.append(f"    - Literature context: {rec.get('source', '')} — {rec.get('url', '')}")
            if c.get("related_status"):
                lines.append(f"  - Related papers (Semantic Scholar, neighbours of the source paper, not independent): "
                             f"{c.get('related_status')}; {c.get('related_assessment', '')} {c.get('related_caveat', '')}".rstrip())
            for rec in c.get("related_records", []) or []:
                lines.append(f"    - Related paper: {rec.get('source', '')} — {rec.get('url', '')}")
    graph = run_meta.get("evidence_graph", {}) or {}
    if graph:
        lines += ["", "## Paper evidence map",
                  "This graph traces source claims and retrieved passages to each structured "
                  "alternative and its proposed test; it records evidence, not private model "
                  "chain-of-thought or scientific validation.", "", _mermaid_graph(graph)]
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
            note = f" — Evidence note: {e.rationale}" if e.rationale else ""
            lines.append(f"  - `{e.source_kind} · {e.label}` {e.source}: {e.text[:350]}...{note}")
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
            for rec in c.get("related_records", []) or []:
                story.append(Paragraph(f"Related paper (not independent): {esc(rec.get('source', ''))} — {esc(rec.get('url', ''))}",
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
            story.append(Paragraph(
                f"<b>{esc(e.source_kind)} · {esc(e.label)}</b> {esc(e.source)}: "
                f"{esc(e.text[:700])}<br/><b>Evidence note:</b> "
                f"{esc(e.rationale or 'No concise evidence note was returned.')}",
                styles["BodyText"]))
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
