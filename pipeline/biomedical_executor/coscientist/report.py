"""The deliverable — `report.md` and a downloadable ZIP (HYP-28, HYP-29).

The product's final output is "a report with the data analysis embedded", not a verdict line.
The Summarizer **assembles** it; it does not compute. Every number here was produced upstream:
the Executor computed the metrics where the data lives, `analysis_artifacts` rendered the
table and figure, and this reads those artifacts and narrates around them. That division is
the sovereignty guarantee — assembling a report never puts raw data in front of a model.

The report carries **up to three axes per hypothesis, never conflated** (paper modes): the
*stance* toward the paper's claim (a reasoning judgment), the *validation* against data (an
evidence judgment), and — when available — *independent literature corroboration* (cited, and
kept strictly separate from the data verdict; never laundered into "validated"). Their
combination is the science — "supports the paper, UNCERTAIN on our data, but corroborated by an
independent cohort" is a real, honest finding, and the report is what makes it legible.

It also closes the loop the plan insists on: a **"what we could not test, and why"** section
lists every action item triaged bench-only plus untried future directions, so the reader sees
the whole proposed programme and exactly which parts the system could and could not decide.

Graceful degradation throughout: a hypothesis with no result shows its reason instead of a
figure; the report is always produced. An optional LLM narrative is appended beneath the
deterministic report and sees only the structured rollup, never a cell.
"""
from __future__ import annotations

import csv
import html
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from . import artifacts as ART

_MAX_TABLE_ROWS = 25            # a report embeds a readable slice, not a 20k-row matrix
_VALIDATED = {"validated", "supported", "confirmed"}
_NOT_VALIDATED = {"not_validated", "refuted", "contradicted"}

# PDF palette (RGB) — the clinical/teal scheme, matched to the report's subject.
_C_ACCENT = (14, 107, 99)      # deep teal — rules, headers
_C_INK = (23, 33, 31)          # near-black, cool
_C_MUTED = (88, 106, 102)      # cool grey text
_C_FAINT = (125, 143, 139)
_C_RULE = (198, 210, 206)
_C_OK = (47, 125, 81)          # validated (green)
_C_OK_BG = (230, 242, 234)
_C_NO = (169, 74, 41)          # not validated (terracotta)
_C_NO_BG = (248, 236, 229)
_C_CHIP_BG = (226, 239, 236)


def _clean_report_text(value: Any, *, preserve_newlines: bool = False) -> str:
    """Decode literal extractor escapes and remove soft-hyphen line-wrap artifacts."""
    text = str(value or "")
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    text = re.sub(r"\\x([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), text)
    text = re.sub("\u00ad(?:\\\\[nr]|\\r?\\n)?", "", text)
    text = text.replace("\u2212", "-").replace("\u00d7", "x")
    text = text.replace("\u2264", "<=").replace("\u2265", ">=")
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
    text = text.replace("\\t", " ")
    text = html.unescape(text)
    text = re.sub(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s[^<>\n]*)?/?>|<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"[ \t]+", " ", text)
    if preserve_newlines:
        return re.sub(r" *\n *", "\n", text).strip()
    return re.sub(r"\s+", " ", text).strip()


# ── small renderers ────────────────────────────────────────────────────────────────────
def _verdict_word(status: str) -> str:
    s = (status or "").lower()
    if s in _VALIDATED:
        return "VALIDATED"
    if s in _NOT_VALIDATED:
        return "NOT VALIDATED"
    if s == "uncertain":
        return "UNCERTAIN"
    if s in ("not_testable", "not_computationally_testable"):
        return "NOT COMPUTATIONALLY TESTABLE"
    if s == "execution_failed":
        return "EXECUTION FAILED — NO REVIEWABLE EVIDENCE"
    if s == "provision_failed":
        return "DATA COULD NOT BE PROVISIONED"
    if s == "requirements_failed":
        return "REQUIREMENTS STAGE FAILED"
    return (status or "not tested").upper()


def _table_to_markdown(tsv_path: Path, max_rows: int = _MAX_TABLE_ROWS) -> str:
    """Embed a result table as a Markdown table — a readable slice of the real `table.tsv`."""
    try:
        with tsv_path.open() as fh:
            rows = list(csv.reader(fh, delimiter="\t"))
    except OSError:
        return ""
    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    shown = body[:max_rows]
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in shown]
    if len(body) > max_rows:
        out.append(f"\n_({len(body) - max_rows} more rows in `{tsv_path.name}`)_")
    return "\n".join(out)


def _relpath(path: str, root: Path) -> str:
    try:
        return str(Path(path).relative_to(root))
    except (ValueError, TypeError):
        return str(path)


# ── the report ─────────────────────────────────────────────────────────────────────────
def assemble_report(run: ART.RunDir, results: list[dict], *,
                    central_claim: Optional[dict] = None,
                    meta: Optional[dict] = None,
                    step1: Optional[dict] = None,
                    llm_fn: Optional[Callable[[str], str]] = None) -> Path:
    """Write `report.md`. Returns its path. Assembles only — never computes a result."""
    meta = meta or {}
    claim = central_claim or (meta.get("central_claim") if isinstance(meta.get("central_claim"),
                                                                      dict) else None)
    L: list[str] = []
    w = L.append

    # 1 · Header ------------------------------------------------------------------------
    w(f"# Analysis report — run {run.stamp}")
    w("")
    w(f"*Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · mode "
      f"`{meta.get('mode', '?')}`*")
    w("")
    if claim and claim.get("statement"):
        w(f"**Paper's central claim.** {claim['statement']}")
        w("")
    models = meta.get("models") or {}
    if models:
        w("**Models.** " + " · ".join(f"{r}: `{t}`" for r, t in models.items()))
        w("")
    total = _timing_total(run)
    if total:
        w(f"**Wall-clock.** {total}")
        w("")

    # Step-1 anchor (Paper+Data): the paper's own claim tested on the user's data. Reported,
    # gates nothing.
    if step1:
        w("## Step 1 — the paper's own claim, on your data")
        w("")
        w(f"> {step1.get('statement', '')}")
        w("")
        w(f"**Result:** {_verdict_word(step1.get('status', ''))}. "
          f"{step1.get('rationale', '')}")
        w("")
        w("*This is reported, not used to gate anything — even a paper claim that fails here "
          "is a finding, and generation proceeds.*")
        w("")

    # 2 · Per hypothesis ---------------------------------------------------------------
    w("## Hypotheses")
    w("")
    for i, r in enumerate(results, 1):
        _one_hypothesis(w, run, r, i)
        _native_execution_markdown(w, run, r)
        _evidence_context_markdown(w, r)
        _result_literature_markdown(w, r)
        _followup_markdown(w, r)
        narrative = r.get("analysis_narrative") or {}
        if narrative.get("summary"):
            w("\n**Analyzer summary.** " + str(narrative["summary"]))
        if narrative.get("statistical_interpretation"):
            w("\n**Statistical interpretation.** " + str(narrative["statistical_interpretation"]))
        if narrative.get("biological_interpretation"):
            w("\n**Biological interpretation.** " + str(narrative["biological_interpretation"]))
        for label in ("caveats", "hypotheses", "follow_up_analyses"):
            vals = narrative.get(label) or []
            if vals:
                w(f"\n**{label.replace('_', ' ').title()}.**")
                for v in vals:
                    w(f"\n- {v}")

    # Every Europe PMC row handled by the run, including neutral and excluded records.  This is
    # an audit trail, not model chain-of-thought and not a fourth validation axis.
    _references_markdown(w, results)

    # 3 · What we could not test -------------------------------------------------------
    _could_not_test(w, results)

    # 4 · Rollup -----------------------------------------------------------------------
    _rollup(w, results, claim)

    # 5 · Provenance -------------------------------------------------------------------
    w("## Provenance & reproducibility")
    w("")
    if meta.get("command"):
        w("Re-run this exact analysis:")
        w("")
        w("```")
        w(str(meta["command"]))
        w("```")
        w("")
    prov_bits = []
    if meta.get("git_sha"):
        prov_bits.append(f"git `{meta['git_sha']}`")
    if models:
        prov_bits.append(f"{len(models)} model role(s) pinned above")
    if prov_bits:
        w("· ".join(prov_bits))
        w("")

    # Optional narrative — appended beneath, sees only the structured rollup.
    if llm_fn is not None:
        prose = _narrative(results, claim, llm_fn)
        if prose:
            w("## Narrative")
            w("")
            w("*Generated by a model over the structured rollup only — no raw data. Check it "
              "against the numbers above.*")
            w("")
            w(prose)
            w("")

    run.report_md.parent.mkdir(parents=True, exist_ok=True)
    run.report_md.write_text(_clean_report_text("\n".join(L), preserve_newlines=True) + "\n",
                             encoding="utf-8")
    return run.report_md


def _one_hypothesis(w, run: ART.RunDir, r: dict, rank: int) -> None:
    w(f"### H{rank}. {r.get('statement', '(no statement)')}")
    w("")
    # The two axes, side by side.
    stance = (r.get("stance") or {}).get("label")
    axes = []
    if stance and stance != "UNKNOWN":
        axes.append(f"**Stance toward the paper:** {stance}")
    axes.append(f"**Validation:** {_verdict_word(r.get('status', ''))}")
    corr = r.get("corroboration") or {}
    if corr:
        lit_status = corr.get("status", "none")
        axes.append("**Literature:** " + (lit_status.upper() if lit_status != "none"
                                           else "NO DIRECT CORROBORATION"))
    w("  ·  ".join(axes))
    w("")
    if r.get("rationale"):
        w(f"{r['rationale']}")
        w("")

    # The analysis — embed the table, reference the figure.
    art = r.get("analysis") or {}
    if art.get("table"):
        md = _table_to_markdown(Path(art["table"]))
        if md:
            w("**Result:**")
            w("")
            w(md)
            w("")
    if art.get("figure"):
        rel = _relpath(art["figure"], run.root)
        w(f"![{art.get('caption', 'figure')}]({rel})")
        w("")
        if art.get("caption"):
            w(f"*{art['caption']}*")
            w("")
    if not art.get("table") and not art.get("figure") and art.get("note"):
        w(f"*No analysis figure: {art['note']}.*")
        w("")

    # How it was validated — the leakage-free discipline, made visible.
    how = []
    if r.get("judge"):
        how.append(f"judge: {r['judge']}")
    if r.get("agrees_with_rule") is not None:
        how.append("deterministic rule " + ("agreed" if r["agrees_with_rule"] else "DISAGREED"))
    if how:
        w(f"*How validated: {'; '.join(how)}. Leakage-free — the answer edge was not read "
          f"during reasoning.*")
        w("")

    # Predicted vs observed — the hypothesis's own genes and directions against the actual DE
    # table. This is the falsification the hypothesis promised; it must be visible per gene.
    dc = r.get("direction_check")
    if isinstance(dc, dict) and dc.get("verdict") and dc.get("verdict") != "error":
        w(f"**Predicted vs observed ({dc['verdict'].upper()}"
          + (", decisive" if dc.get("decisive") else "") + "):** "
          f"{dc.get('n_match', 0)} matched, {dc.get('n_contradict', 0)} contradicted, "
          f"{dc.get('n_significant', 0)} significant of {dc.get('n_measured', 0)} measured "
          f"({dc.get('n_expected', 0)} expected genes; FDR≤{dc.get('fdr_threshold')})")
        w("")
        pg_rows = [pg for pg in (dc.get("per_gene") or []) if pg]
        if pg_rows:
            w("| gene | expected | observed | log2FC | padj | outcome |")
            w("|---|---|---|---|---|---|")
            for pg in pg_rows[:12]:
                lfc = pg.get("log2fc")
                padj = pg.get("padj")
                w(f"| {pg.get('gene','')} | {pg.get('expected') or '—'} "
                  f"| {pg.get('observed') or '—'} "
                  f"| {f'{lfc:.2f}' if isinstance(lfc, (int, float)) else '—'} "
                  f"| {f'{padj:.3g}' if isinstance(padj, (int, float)) else '—'} "
                  f"| {pg.get('outcome','')} |")
            w("")
        if dc.get("note"):
            w(f"*{dc['note']}*")
            w("")

    # Literature corroboration — a SEPARATE axis (never merged into the data validation above).
    # Independent published evidence, each line a real citation; especially informative when the
    # data verdict is UNCERTAIN.
    if corr:
        records = _corroboration_records(corr)
        w(f"**Independent-literature audit ({corr.get('status', 'none')}):** "
          f"*{corr.get('independence_note', '')}*")
        w("")
        if corr.get("query"):
            w(f"Query: `{corr['query']}`")
            w("")
        for e in records:
            tag = _literature_tag(e.get("relation", "unassessed"))
            title = f" — {e.get('title', '')}" if e.get("title") else ""
            confidence = f"; confidence={e.get('confidence')}" if e.get("confidence") else ""
            w(f"- **{tag}** — {e.get('citation','')}{title} — {e.get('evidence','')}"
              f"{confidence}  [{e.get('url','')}]")
        if not records:
            w("- **NO RECORDS RETAINED** — the search returned no assessable independent record.")
        w("")

    # Caveats to state honestly.
    caveats = list(r.get("rejection_risks") or []) + list(r.get("assumptions") or [])
    if r.get("resolution_mismatch"):
        caveats.append("verdict binds only the gene-level reading (isoform claim vs "
                       "gene-level data)")
    if caveats:
        w("**Caveats:** " + "; ".join(str(c) for c in caveats[:5]))
        w("")


def _native_execution_markdown(w, run: ART.RunDir, r: dict) -> None:
    """Render the validated executor bundle, including DE method and native QC plots."""
    bundle = r.get("execution_bundle") or {}
    if not bundle:
        return
    manifest = bundle.get("manifest") or {}
    outputs = bundle.get("outputs") or {}
    w("**Validated analysis bundle.** " + str(manifest.get("method_note") or ""))
    details = []
    if manifest.get("method"):
        details.append(f"method `{manifest['method']}`")
    if manifest.get("contrast"):
        details.append("contrast " + " vs ".join(map(str, manifest["contrast"])))
    if bundle.get("group_counts"):
        g = bundle["group_counts"]
        details.append(f"groups tumour={g.get('tumour', '?')}, normal={g.get('normal', '?')}, joined={g.get('joined', '?')}/{g.get('matrix_columns', '?')}")
    if details:
        w("")
        w("  ·  ".join(details))
    w("")
    table = outputs.get("DESeq2 results")
    if table and Path(table).exists():
        md = _table_to_markdown(Path(table), max_rows=15)
        if md:
            w("**Top differential-expression results (ranked by adjusted p-value):**")
            w("")
            w(md)
            w("")
    for title in ("PCA", "MA plot"):
        path = outputs.get(title)
        if path and Path(path).exists():
            w(f"![{title}]({_relpath(path, run.root)})")
            w("")
            w(f"*{title} produced by the local executor.*")
            w("")
    pathway = bundle.get("pathway_analysis") or {}
    resource = pathway.get("pathway_resource") or {}
    if resource.get("status") == "available":
        w("**Direction-specific pathway enrichment.** Over-representation testing used the tested, KG-mapped genes as background and a verified local gene-set resource. These results are interpretive follow-up, not a replacement for gene-level DE statistics.")
        w("")
        for direction, info in (pathway.get("directions") or {}).items():
            path = info.get("table")
            if path and Path(path).exists():
                md = _table_to_markdown(Path(path), max_rows=10)
                w(f"*{direction.title()} genes:* {info.get('query_genes', 0)} genes; {info.get('fdr_significant_pathways', 0)} FDR-significant pathways.")
                w("")
                if md:
                    w(md)
                    w("")
    elif pathway:
        w(f"**Pathway enrichment:** unavailable — {resource.get('reason') or pathway.get('reason') or 'no verified local gene-set resource'}.")
        w("")


def _evidence_context_markdown(w, r: dict) -> None:
    context = r.get("evidence_context") or {}
    prior = context.get("optimuskg_prior") or {}
    lake = context.get("biomni_lake") or {}
    harmonizome = context.get("harmonizome_prior") or {}
    if not prior and not lake and not harmonizome:
        return
    w("**Biological context used for interpretation (not statistical evidence).**")
    w("")
    if prior.get("available"):
        matched = []
        for gene in prior.get("genes") or []:
            text = f"{gene.get('symbol') or gene.get('proposed')} → {gene.get('ensembl_id') or 'unresolved'}"
            if gene.get("ensembl_matches_optimuskg"):
                text += " (OptimusKG ENSG match)"
            rels = gene.get("relationships") or []
            if rels:
                text += "; " + "; ".join(map(str, rels[:2]))
            matched.append(text)
        if matched:
            w("- OptimusKG: " + "\n- OptimusKG: ".join(matched[:12]))
    resources = lake.get("selected_resources") or []
    if resources:
        w("- Biomni lake / staged resources: " + "; ".join(
            f"{x.get('id')} ({x.get('status')}, {x.get('bytes', 0):,} bytes)" for x in resources[:8]))
    hz_rows = harmonizome.get("associations") or []
    if hz_rows:
        label = ("Harmonizome public-API priors (online fallback)"
                 if harmonizome.get("path") == "online_fallback" else "Harmonizome local priors")
        w(f"- {label}: " + "; ".join(
            f"{x.get('gene')} → {x.get('attribute')} [{x.get('dataset_id')}]" for x in hz_rows[:12]))
        w("- Harmonizome policy: processed associations guide interpretation and gene prioritization; they are not counted as independent validation.")
    elif harmonizome:
        # Never render nothing: a broken index, a missing index, and a genuinely empty
        # query must be distinguishable in the report itself.
        if harmonizome.get("error"):
            w(f"- Harmonizome priors: unavailable — query failed ({harmonizome['error']}).")
        elif not harmonizome.get("available"):
            w("- Harmonizome priors: no local index attached (BIOEXEC_HARMONIZOME unset or "
              "index missing); concept priors were not consulted.")
        elif harmonizome.get("path") == "skipped_no_genes":
            w("- Harmonizome priors: skipped — no gene symbols were resolved for this hypothesis.")
        else:
            w("- Harmonizome priors: index attached but returned no associations for the "
              "resolved genes.")
    w("")


def _result_literature_markdown(w, r: dict) -> None:
    """Render Europe PMC records derived after the completed analysis, never as validation."""
    context = r.get("result_literature") or {}
    if not context:
        return
    w("**Europe PMC context for completed results (not statistical evidence).**")
    w("")
    w(f"Query: `{context.get('query', 'not available')}`. {context.get('note', '')}")
    w("")
    for record in (context.get("records") or [])[:6]:
        w(f"- **CONTEXT ONLY — NOT ASSESSED FOR SUPPORT** — {record.get('citation', '')} — "
          f"{record.get('title', '')}  [{record.get('url', '')}]")
    if not context.get("records"):
        w(f"- No records retained: {context.get('reason', 'no matching Europe PMC record')}")
    w("")


def _literature_tag(relation: str) -> str:
    return {
        "supports": "SUPPORTS",
        "refutes": "REFUTES",
        "neutral": "NEUTRAL",
        "excluded_not_independent": "EXCLUDED — NOT INDEPENDENT",
        "unassessed": "UNASSESSED",
        "context_only": "CONTEXT ONLY — NOT ASSESSED FOR SUPPORT",
    }.get(str(relation or "").lower(), str(relation or "UNASSESSED").upper())


def _corroboration_records(corr: dict) -> list[dict]:
    """Return the complete new-format audit, with backward compatibility for old runs."""
    records = list(corr.get("records_assessed") or [])
    if records:
        return records
    out = []
    for relation, key in (("supports", "supporting"), ("refutes", "refuting")):
        out.extend({**entry, "relation": relation} for entry in (corr.get(key) or []))
    return out


def _reference_rows(results: list[dict]) -> list[dict]:
    rows = []
    for rank, result in enumerate(results, 1):
        for record in _corroboration_records(result.get("corroboration") or {}):
            rows.append({**record, "hypothesis": f"H{rank}", "axis": "independent corroboration"})
        for record in ((result.get("result_literature") or {}).get("records") or []):
            rows.append({**record, "relation": "context_only", "hypothesis": f"H{rank}",
                         "axis": "post-analysis context"})
    return rows


def _references_markdown(w, results: list[dict]) -> None:
    rows = _reference_rows(results)
    if not rows:
        return
    w("## References and literature audit trail")
    w("")
    w("Every record below came from Europe PMC during this run. Tags state how it was used; "
      "they are an auditable evidence trail, not private model reasoning and not statistical evidence.")
    w("")
    seen = set()
    number = 0
    for record in rows:
        ident = record.get("pmid") or record.get("doi") or record.get("url") or record.get("citation")
        key = (record.get("hypothesis"), ident, record.get("relation"))
        if not ident or key in seen:
            continue
        seen.add(key)
        number += 1
        title = f" — {record.get('title', '')}" if record.get("title") else ""
        evidence = f" — {record.get('evidence', '')}" if record.get("evidence") else ""
        w(f"{number}. **{_literature_tag(record.get('relation', 'unassessed'))} · "
          f"{record.get('hypothesis')} · {record.get('axis')}** — "
          f"{record.get('citation', '')}{title}{evidence}  [{record.get('url', '')}]")
    w("")


def _followup_markdown(w, r: dict) -> None:
    followups = r.get("followup_recommendations") or {}
    recs = followups.get("recommendations") or []
    if not recs:
        return
    w("**Suggested next analyses — not executed automatically.**")
    w("")
    for rec in recs:
        network = rec.get("network_access", "none")
        w(f"- `{rec.get('skill', '')}`: {rec.get('goal', '')} *Why now:* {rec.get('why_now', '')} "
          f"(network: {network}; scientist confirmation required)")
    w("")


def _could_not_test(w, results: list[dict]) -> None:
    items: list[str] = []
    for r in results:
        for ti in (r.get("untestable_items") or []):
            items.append(f"{ti.get('text', '')} — {ti.get('reason', 'needs a bench')}")
        # A whole hypothesis triaged bench-only.
        if r.get("triage") == "wet_lab_only":
            items.append(f"{r.get('statement', '')} — requires bench work, not compute")
        # Attempted but produced no reviewable evidence — say WHY, not just a status token.
        if r.get("status") in ("execution_failed", "provision_failed", "requirements_failed"):
            why = str(r.get("error") or "no usable metrics after all executor rounds")[:300]
            items.append(f"{r.get('statement', '')} — {r.get('status')}: {why}")
    # Untried future directions across all hypotheses.
    futures = []
    for r in results:
        futures += [str(f) for f in (r.get("future_directions") or [])]
    if not items and not futures:
        return
    w("## What we could not test, and why")
    w("")
    if items:
        for it in items[:20]:
            w(f"- {it}")
        w("")
    if futures:
        w("*Proposed future directions not attempted:*")
        w("")
        for f in futures[:10]:
            w(f"- {f}")
        w("")


def _rollup(w, results: list[dict], claim: Optional[dict]) -> None:
    w("## Summary across hypotheses")
    w("")
    dist: dict[str, int] = {}
    for r in results:
        v = _verdict_word(r.get("status", ""))
        dist[v] = dist.get(v, 0) + 1
    reached = sum(1 for r in results if (r.get("status") or "").lower()
                  in (_VALIDATED | _NOT_VALIDATED | {"uncertain"}))
    w(f"**{len(results)} hypotheses entered validation; {reached} reached an evidence "
      f"verdict.** Outcomes: "
      + ", ".join(f"{v} ({c})" for v, c in sorted(dist.items())) + ".")
    w("")
    # The combination that is the science (paper modes).
    if claim and claim.get("statement"):
        both = [(r.get("stance", {}).get("label"), _verdict_word(r.get("status", "")))
                for r in results]
        supports_validated = sum(1 for s, v in both if s == "SUPPORTS" and v == "VALIDATED")
        supports_not = sum(1 for s, v in both if s == "SUPPORTS" and v == "NOT VALIDATED")
        if supports_validated:
            w(f"- {supports_validated} hypothesis(es) both **support the paper and validated** "
              f"— confirmation.")
        if supports_not:
            w(f"- {supports_not} **support the paper but did not validate** — a claim the paper "
              f"leans on that this data does not back.")
        w("")


def _narrative(results: list[dict], claim: Optional[dict],
               llm_fn: Callable[[str], str]) -> str:
    """A short prose summary over the STRUCTURED rollup only — never raw data."""
    evidence_statuses = _VALIDATED | _NOT_VALIDATED | {"uncertain"}
    reached = sum(1 for result in results
                  if (result.get("status") or "").lower() in evidence_statuses)
    if results and reached == 0:
        return (f"None of the {len(results)} hypotheses reached an evidence verdict. "
                "Execution or provisioning outcomes provide no statistical support for or "
                "against the hypotheses. Stance labels describe logical agreement with the "
                "paper only; they are not validation evidence.")
    lines = [f"Paper claim: {(claim or {}).get('statement', 'n/a')}", "", "Hypotheses:"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r.get('statement', '')[:160]} | stance="
                     f"{(r.get('stance') or {}).get('label', 'n/a')} | verdict="
                     f"{_verdict_word(r.get('status', ''))}")
    prompt = ("Write 3-4 sentences summarising these hypothesis-test results for a scientist. "
              "Do not invent numbers. Stance means logical relationship to the source paper, "
              "not statistical support. EXECUTION_FAILED and PROVISION_FAILED mean no evidence "
              "verdict was obtained and must never be described as support or refutation.\n\n"
              + "\n".join(lines))
    try:
        return str(llm_fn(prompt)).strip()
    except Exception:
        return ""


def _timing_total(run: ART.RunDir) -> str:
    try:
        from .artifacts import fmt_duration
        secs = run.timing.total_seconds()
        return fmt_duration(secs) if secs > 0 else ""
    except Exception:
        return ""


# ── the PDF deliverable ──────────────────────────────────────────────────────────────
def _dejavu_fonts() -> Optional[tuple[str, str]]:
    """Locate a full-unicode TTF pair. The report carries τ, α, ₂, ¹³C, non-breaking hyphens —
    core PDF fonts are latin-1 and would mangle them. matplotlib (already a dependency, for the
    figures) bundles DejaVu Sans, so we borrow it: no extra binary in the repo, full unicode."""
    try:
        import matplotlib
        base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        reg, bold = base / "DejaVuSans.ttf", base / "DejaVuSans-Bold.ttf"
        if reg.exists() and bold.exists():
            return str(reg), str(bold)
    except Exception:
        pass
    return None


def build_pdf(run: ART.RunDir, results: list[dict], *,
              central_claim: Optional[dict] = None, meta: Optional[dict] = None,
              step1: Optional[dict] = None) -> Optional[Path]:
    """Render `report.pdf` — the filable/shareable deliverable. Returns the path, or None when
    the PDF stack is unavailable (fpdf2 / a unicode font), so a run never fails for lack of it.

    Deterministic and sovereign: it renders the SAME assembled content as `report.md` — the
    verdicts, the result tables, the figures the Executor already produced — with no model and
    no network. The Markdown stays the machine-diffable source; the PDF is what a scientist files.
    """
    meta = meta or {}
    fonts = _dejavu_fonts()
    try:
        from fpdf import FPDF
    except Exception:
        return None
    if fonts is None:
        return None
    reg, bold = fonts

    pdf = FPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(20, 18, 20)
    pdf.add_font("DV", "", reg)
    pdf.add_font("DV", "B", bold)
    pdf.add_page()
    W = pdf.epw   # effective page width

    def rule(color=_C_RULE, h_before=3, h_after=4):
        pdf.ln(h_before)
        pdf.set_draw_color(*color)
        pdf.set_line_width(0.3)
        y = pdf.get_y()
        pdf.line(pdf.l_margin, y, pdf.l_margin + W, y)
        pdf.ln(h_after)

    def para(text, size=10.5, color=_C_INK, style="", lh=5.4, gap=1.5):
        pdf.set_font("DV", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(W, lh, _clean_report_text(text))
        pdf.ln(gap)

    def label(text, color=_C_FAINT):
        pdf.set_font("DV", "B", 7.5)
        pdf.set_text_color(*color)
        pdf.cell(0, 4, text.upper())
        pdf.ln(5)

    # ── header ──
    pdf.set_font("DV", "B", 7.5)
    pdf.set_text_color(*_C_ACCENT)
    pdf.cell(0, 4, "SOVEREIGN BIOMEDICAL EXECUTOR  ·  ANALYSIS REPORT")
    pdf.ln(7)
    title = meta.get("title") or (central_claim or {}).get("statement") \
        or f"Hypothesis test report — run {run.stamp}"
    para(title, size=16, style="B", color=_C_INK, lh=7, gap=2)
    metabits = [f"run {run.stamp}", f"mode {meta.get('mode', '?')}"]
    total = _timing_total(run)
    if total:
        metabits.append(f"wall {total}")
    ex = (meta.get("models") or {}).get("executor")
    para("  ·  ".join(metabits), size=8.5, color=_C_MUTED, lh=4, gap=1)
    if ex:
        para(f"Executor: {ex}", size=8.5, color=_C_MUTED, lh=4, gap=1)
    if central_claim and central_claim.get("statement") and title != central_claim["statement"]:
        para(f"Paper's central claim: {central_claim['statement']}", size=9, color=_C_MUTED,
             style="", lh=4.6)

    # ── step-1 anchor (paper+data) ──
    if step1:
        rule(_C_ACCENT)
        label("Step 1 — the paper's own claim, on your data")
        para(step1.get("statement", ""), size=10, style="", color=_C_INK)
        _verdict_chip(pdf, _verdict_word(step1.get("status", "")))
        para(step1.get("rationale", "") + "  (Reported — gates nothing; generation proceeds.)",
             size=8.5, color=_C_MUTED)

    rule(_C_ACCENT)
    label("Hypotheses")
    for i, r in enumerate(results, 1):
        _pdf_hypothesis(pdf, run, r, i, W, para, label)
        _pdf_native_execution_bundle(pdf, run, r, W, para, label)
        _pdf_evidence_context(pdf, r, W, para, label)
        _pdf_result_literature(pdf, r, W, para, label)
        _pdf_followups(pdf, r, W, para, label)

    reference_rows = _reference_rows(results)
    if reference_rows:
        rule()
        label("References and literature audit trail")
        para("Tags show how each Europe PMC record was used. This audit is separate from the "
             "computed data verdict.", size=8.5, color=_C_MUTED)
        for i, record in enumerate(reference_rows, 1):
            title = f" — {record.get('title', '')}" if record.get("title") else ""
            basis = f" — {record.get('evidence', '')}" if record.get("evidence") else ""
            para(f"{i}. [{_literature_tag(record.get('relation', 'unassessed'))}] "
                 f"{record.get('hypothesis')} · {record.get('axis')} · "
                 f"{record.get('citation', '')}{title}{basis} · {record.get('url', '')}",
                 size=8.1, color=_C_INK, gap=.7)

    # ── what we could not test ──
    items = _collect_untested(results)
    if items:
        rule()
        label("What we could not test, and why")
        para("These require bench work — no computation over the provided data can decide them. "
             "Listed so the full experimental programme is visible.", size=8.5, color=_C_MUTED)
        pdf.set_font("DV", "", 9)
        for text, why in items[:14]:
            pdf.set_text_color(*_C_INK)
            pdf.multi_cell(W, 4.8, f"•  {text}")
            if why:
                pdf.set_text_color(*_C_MUTED)
                pdf.set_font("DV", "", 8)
                pdf.multi_cell(W, 4.2, f"    {why}")
                pdf.set_font("DV", "", 9)
            pdf.ln(1)
        if len(items) > 14:
            para(f"…and {len(items) - 14} further bench-only items in the full deliverable.",
                 size=8, color=_C_FAINT)

    # ── summary ──
    rule()
    label("Summary")
    dist: dict[str, int] = {}
    for r in results:
        v = _verdict_word(r.get("status", ""))
        dist[v] = dist.get(v, 0) + 1
    para(f"{len(results)} hypotheses entered validation.  "
         + ",  ".join(f"{v}: {c}" for v, c in sorted(dist.items())), size=10, style="B")

    # ── provenance ──
    rule()
    label("Provenance & reproducibility")
    prov = []
    if meta.get("git_sha"):
        prov.append(f"git {meta['git_sha']}")
    prov.append("leakage-free — the answer edge was not read during reasoning")
    para(" · ".join(prov), size=8.5, color=_C_MUTED)
    if meta.get("command"):
        para("Re-run:", size=8, style="B", color=_C_FAINT, gap=0.5)
        para(str(meta["command"]), size=8, color=_C_MUTED)
    flagged = sum(1 for r in results if "disagree" in str(r.get("rationale", "")).lower()
                  or r.get("agrees_with_rule") is False)
    if flagged:
        para("Note: some verdicts carry a flag where the LLM judge and the deterministic rule "
             "disagreed — these are contestable claims; treat contested verdicts as provisional.",
             size=8, color=_C_NO)

    dest = run.root / "report.pdf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(dest))
    return dest


def _verdict_chip(pdf, word: str) -> None:
    """A colored verdict pill: green for validated, terracotta for not, teal otherwise."""
    up = word.upper()
    if "NOT" in up or up in ("REFUTED", "CONTRADICTED"):
        fg, bg = _C_NO, _C_NO_BG
    elif up in ("VALIDATED", "SUPPORTED", "CONFIRMED"):
        fg, bg = _C_OK, _C_OK_BG
    else:
        fg, bg = _C_MUTED, _C_CHIP_BG
    pdf.set_font("DV", "B", 8.5)
    w = pdf.get_string_width(word) + 7
    pdf.set_fill_color(*bg)
    pdf.set_text_color(*fg)
    pdf.set_draw_color(*bg)
    pdf.cell(w, 6, word, border=0, align="C", fill=True)
    pdf.ln(8)


def _pdf_hypothesis(pdf, run, r, rank, W, para, label) -> None:
    from fpdf.enums import XPos, YPos
    pdf.set_font("DV", "B", 11.5)
    pdf.set_text_color(*_C_ACCENT)
    pdf.cell(9, 6, f"H{rank}")
    pdf.set_text_color(*_C_INK)
    pdf.multi_cell(W - 9, 6, _clean_report_text(r.get("statement", "")),
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1.5)
    stance = (r.get("stance") or {}).get("label")
    if stance and stance != "UNKNOWN":
        para(f"Stance toward the paper: {stance.replace('_', '-').title()}", size=8.5,
             color=_C_MUTED, gap=0.5)
    _verdict_chip(pdf, _verdict_word(r.get("status", "")))
    if r.get("rationale"):
        para(str(r["rationale"]), size=10, color=_C_INK)

    corr = r.get("corroboration") or {}
    if corr:
        label("Independent-literature audit — separate from data validation")
        if corr.get("query"):
            para(f"Query: {corr['query']}. {corr.get('independence_note', '')}",
                 size=8.2, color=_C_MUTED)
        records = _corroboration_records(corr)
        for record in records[:8]:
            title = f" — {record.get('title', '')}" if record.get("title") else ""
            basis = f" — {record.get('evidence', '')}" if record.get("evidence") else ""
            para(f"• [{_literature_tag(record.get('relation', 'unassessed'))}] "
                 f"{record.get('citation', '')}{title}{basis}", size=8.1, color=_C_INK, gap=.6)
        if not records:
            para("No records retained by the independent-literature screen.",
                 size=8.1, color=_C_MUTED)

    # result table (from the rendered table.tsv)
    art = r.get("analysis") or {}
    tsv = art.get("table")
    if tsv and Path(tsv).exists():
        _pdf_table(pdf, Path(tsv), W)
    fig = art.get("figure")
    if fig and Path(fig).exists():
        pdf.ln(2)
        try:
            iw = min(110, W)
            x = pdf.l_margin + (W - iw) / 2
            pdf.image(str(fig), x=x, w=iw)
            pdf.ln(1)
            para(str(art.get("caption") or "figure"), size=8, color=_C_FAINT, style="", lh=4)
        except Exception:
            pass

    how = []
    if r.get("agrees_with_rule") is False or "disagree" in str(r.get("rationale", "")).lower():
        how.append("⚑ judge/rule disagreed")
    how.append("✓ leakage-free")
    para("How validated: " + "   ".join(how), size=8, color=_C_MUTED)

    caveats = list(r.get("rejection_risks") or []) + list(r.get("assumptions") or [])
    if caveats:
        pdf.set_font("DV", "B", 7.5)
        pdf.set_text_color(*_C_FAINT)
        pdf.cell(0, 4, "CAVEATS")
        pdf.ln(4.5)
        pdf.set_font("DV", "", 8.5)
        pdf.set_text_color(*_C_MUTED)
        for c in caveats[:6]:
            pdf.multi_cell(W, 4.2, _clean_report_text(f"-  {c}"))
        pdf.ln(1)
    pdf.ln(3)


def _pdf_native_execution_bundle(pdf, run, r, W, para, label) -> None:
    bundle = r.get("execution_bundle") or {}
    if not bundle:
        return
    manifest, outputs = bundle.get("manifest") or {}, bundle.get("outputs") or {}
    label("Validated analysis bundle")
    if manifest.get("method"):
        para(f"Method: {manifest['method']}. {manifest.get('method_note', '')}", size=8.5,
             color=_C_MUTED)
    groups = bundle.get("group_counts") or {}
    if groups:
        para("Cohort and join: " + ", ".join(
            f"{k}={v}" for k, v in groups.items()
            if k in {"tumour", "normal", "joined", "matrix_columns", "unmatched_columns"}),
            size=8.5, color=_C_MUTED)
    table = outputs.get("DESeq2 results")
    if table and Path(table).exists():
        _pdf_table(pdf, Path(table), W)
    for title in ("PCA", "MA plot"):
        fig = outputs.get(title)
        if fig and Path(fig).exists():
            try:
                pdf.ln(1)
                iw = min(105, W)
                pdf.image(str(fig), x=pdf.l_margin + (W - iw) / 2, w=iw)
                para(title, size=8, color=_C_FAINT, gap=1)
            except Exception:
                pass


def _pdf_evidence_context(pdf, r, W, para, label) -> None:
    context = r.get("evidence_context") or {}
    prior, lake = context.get("optimuskg_prior") or {}, context.get("biomni_lake") or {}
    if not prior and not lake:
        return
    label("Biological context for interpretation — excluded from statistical evidence")
    if prior.get("available"):
        lines = []
        for gene in (prior.get("genes") or [])[:8]:
            text = f"{gene.get('symbol') or gene.get('proposed')} → {gene.get('ensembl_id') or 'unresolved'}"
            if gene.get("ensembl_matches_optimuskg"):
                text += " (OptimusKG ENSG match)"
            if gene.get("relationships"):
                text += "; " + "; ".join(map(str, gene["relationships"][:2]))
            lines.append(text)
        if lines:
            para("OptimusKG priors:\n• " + "\n• ".join(lines), size=8.2, color=_C_MUTED)
    resources = lake.get("selected_resources") or []
    if resources:
        para("Provider-selected lake/staged resources: " + "; ".join(
            f"{x.get('id')} ({x.get('status')})" for x in resources[:8]), size=8.2, color=_C_MUTED)


def _pdf_result_literature(pdf, r, W, para, label) -> None:
    context = r.get("result_literature") or {}
    if not context:
        return
    label("Europe PMC context — excluded from computed evidence")
    para(f"Query: {context.get('query', 'not available')}. {context.get('note', '')}", size=8.2, color=_C_MUTED)
    for record in (context.get("records") or [])[:4]:
        para(f"• [CONTEXT ONLY — NOT ASSESSED FOR SUPPORT] {record.get('citation', '')} — "
             f"{record.get('title', '')}", size=8.1, color=_C_INK, gap=.6)


def _pdf_followups(pdf, r, W, para, label) -> None:
    recs = ((r.get("followup_recommendations") or {}).get("recommendations") or [])
    if not recs:
        return
    label("Suggested next analyses — require scientist confirmation")
    for rec in recs[:3]:
        para(f"• {rec.get('skill', '')}: {rec.get('goal', '')} (network: {rec.get('network_access', 'none')})",
             size=8.2, color=_C_MUTED, gap=.5)


def _pdf_table(pdf, tsv_path: Path, W) -> None:
    """Render a table.tsv as a styled fpdf2 table."""
    try:
        with tsv_path.open() as fh:
            rows = [r for r in csv.reader(fh, delimiter="\t")]
    except OSError:
        return
    if not rows:
        return
    rows = rows[:_MAX_TABLE_ROWS + 1]
    pdf.ln(1)
    pdf.set_draw_color(*_C_RULE)
    with pdf.table(borders_layout="SINGLE_TOP_LINE", line_height=5.5,
                   text_align="LEFT", first_row_as_headings=True,
                   headings_style=_heading_style()) as table:
        for ri, row in enumerate(rows):
            trow = table.row()
            for cell in row:
                pdf.set_font("DV", "", 8.5)
                pdf.set_text_color(*_C_INK)
                trow.cell(str(cell))
    pdf.ln(2)


def _heading_style():
    from fpdf.fonts import FontFace
    return FontFace(emphasis="BOLD", color=_C_FAINT, size_pt=7.5)


def _collect_untested(results: list[dict]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for r in results:
        for ti in (r.get("untestable_items") or []):
            out.append((str(ti.get("text", "")), str(ti.get("reason", ""))))
        if r.get("triage") == "wet_lab_only":
            out.append((str(r.get("statement", "")), "requires bench work, not compute"))
    return out


# ── the ZIP bundle (HYP-29) ──────────────────────────────────────────────────────────
def build_zip(run: ART.RunDir, *, dest: Optional[Path] = None) -> Path:
    """Package the deliverable — report + figures + tables + timing — into one ZIP.

    A scientist can read the ZIP without opening a terminal. Paths inside are run-relative so
    the archive is self-describing. Assembled from what already exists in the run folder; it
    computes nothing.
    """
    dest = dest or (run.base / f"run_{run.stamp}.zip")
    dest.parent.mkdir(parents=True, exist_ok=True)
    include: list[Path] = []
    report_pdf = run.root / "report.pdf"
    for p in (report_pdf, run.report_md, run.root / "report_detailed.pdf",
              run.root / "report_detailed.md", run.root / "results.json",
              run.timing_log, run.config_log, run.chain_json):
        if p.exists():
            include.append(p)
    # Every rendered table and figure under analysis/.
    analysis_root = run.root / "analysis"
    if analysis_root.exists():
        include += [p for p in analysis_root.rglob("*")
                    if p.is_file() and p.suffix in (".tsv", ".csv", ".png", ".svg", ".xlsx")]
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in include:
            try:
                arc = p.relative_to(run.root)
            except ValueError:
                arc = Path(p.name)
            zf.write(p, arcname=str(arc))
    return dest
