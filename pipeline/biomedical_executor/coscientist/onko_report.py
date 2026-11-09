"""Combined "Biology Hypothesis Loop Report" — the generator's native report (P. Surana's format)
with OUR executor's results woven into each tested hypothesis.

The `onko_loop` generator already renders `hypotheses_report.{md,pdf}` — run metadata,
quantitative metrics, ranked hypotheses (mechanism / predictions / experiment plan / evidence
balance / critic / rejection risks), evidence snippets, and a validation protocol. It stops at
*generation*: it has no place for what THIS pipeline uniquely produces downstream — the
**data-validation verdict**, the **analysis**, and the **independent-literature corroboration** axis.

This module reproduces her exact layout from her canonical `hypotheses.json` and injects a compact
"Executor result (this system)" block into each hypothesis we actually tested (top-k). Her canonical
text bits (the validation-protocol prose, the run-metadata summary) are imported from her package so
they never drift; everything else mirrors the layout the user approved. Never raises — a missing
generator json or a failed import degrades to the parts it can render.
"""
from __future__ import annotations

import json
import html
import re
from pathlib import Path
from typing import Any, Optional


def _clean_report_text(value: Any, *, preserve_newlines: bool = False) -> str:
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


def _evidence_graph_markdown(run_meta: dict) -> list[str]:
    graph = run_meta.get("evidence_graph", {}) or {}
    nodes = graph.get("nodes", []) or []
    if not nodes:
        return []
    aliases = {node.get("id"): f"N{i}" for i, node in enumerate(nodes) if node.get("id")}
    lines = [
        "",
        "## Paper evidence map",
        "",
        "Source-claim excerpts are explicit paper anchors supplied to proposal agents. Retrieved "
        "passages are selected and classified after generation as evidence for each proposal, "
        "not as proof that they caused it. Evidence notes are concise model explanations, not "
        "private step-by-step reasoning; labels are not calibrated confidence or validation.",
        "",
        "```mermaid",
        "flowchart LR",
    ]
    for node in nodes:
        node_id = node.get("id")
        if node_id not in aliases:
            continue
        label = f"{str(node.get('type', 'node')).replace('_', ' ')}: {node.get('label', '')}"
        label = re.sub(r"\s+", " ", label).strip()[:95]
        label = (label.replace('"', "'").replace("[", "(").replace("]", ")")
                 .replace("|", "/").replace("`", "'").replace("<", "‹").replace(">", "›"))
        lines.append(f'  {aliases[node_id]}["{label}"]')
    for edge in graph.get("edges", []) or []:
        source, target = edge.get("source"), edge.get("target")
        if source not in aliases or target not in aliases:
            continue
        relation = re.sub(r"[^a-zA-Z0-9 _-]", "", str(edge.get("relation", "related")))[:28]
        lines.append(f"  {aliases[source]} -->|{relation}| {aliases[target]}")
    lines += ["```", ""]
    return lines


# ── OUR run metadata (run-specific — reflects THIS run, not the generator's canonical text) ──
def _our_metadata(run_meta: dict, meta: dict) -> list[tuple[str, str]]:
    """Run-specific metadata driven by OUR pipeline (models per role, git sha, the exact re-run
    command), plus the paper/mode from the generator run_meta. Changes every run by construction."""
    meta = meta or {}
    diag = run_meta.get("input_diagnostics", {}) or {}
    models = meta.get("models") or {}
    out = [("Created", run_meta.get("created_at", "") or ""),
           ("Mode", meta.get("mode", "") or run_meta.get("mode", "")),
           ("Paper", "; ".join(run_meta.get("papers", []) or [])),
           ("Backend", meta.get("backend", "") or run_meta.get("provider", "")),
           ("Paper characters", json.dumps(diag.get("paper_characters", {})))]
    if models:
        out.append(("Models (per role)", " · ".join(f"{r}: {t}" for r, t in models.items())))
    if meta.get("git_sha"):
        out.append(("Code (git)", str(meta["git_sha"])))
    if meta.get("command"):
        out.append(("Re-run", str(meta["command"])))
    return out


# ── OUR validation narrative (run-specific — what THIS run actually validated + found) ──
def _our_validation_narrative(hypotheses: list[dict], results: list[dict], meta: dict) -> str:
    """A per-run description of what this pipeline did and found — NOT static boilerplate. It
    changes every run because it is computed from this run's verdicts and corroboration."""
    meta = meta or {}
    model = ", ".join(sorted(set((meta.get("models") or {}).values()))) or "a local model"
    g, t = len(hypotheses), len(results)
    verd = _dist(_verdict_word(r.get("status", "")) for r in results)
    corr = _dist((r.get("corroboration") or {}).get("status", "none") for r in results)
    unmet = sorted({str(u) for r in results for u in (r.get("unmet") or [])})
    # The executor records these events directly. Do not reverse-engineer whether a stage ran
    # from a verdict label, producer name, or log path: those are outputs, not lifecycle state.
    attempted = [r for r in results
                 if (r.get("execution_trace") or {}).get("analysis_attempted") is True]
    completed = [r for r in results
                 if (r.get("execution_trace") or {}).get("verdict_completed") is True]
    lines = [
        f"This run generated **{g}** hypotheses from the paper and sent the top **{t}** into "
        f"computational validation on {model}. Entering validation does not mean the hypothesis "
        f"was actually assessable. Requirements triaged each selected hypothesis with **no "
        f"network access**, and the Provider staged or explicitly marked unavailable the named "
        f"resources. **{len(attempted)}** reached an executor attempt and **{len(completed)}** "
        f"completed an evidence verdict. Judges and "
        f"literature corroboration are reported only where those stages actually completed.",
        "",
        f"- **Data-validation verdicts:** " + (", ".join(f"{k} ({v})" for k, v in verd.items())
                                               or "none"),
        f"- **Independent literature corroboration:** " + (", ".join(f"{k} ({v})"
                                                          for k, v in corr.items()) or "none"),
    ]
    if unmet:
        lines.append(f"- **Data that could not be obtained** (reported honestly, never fabricated): "
                     + "; ".join(unmet[:6]) + (" …" if len(unmet) > 6 else ""))
    lines.append("")
    lines.append("Stance (agreement with the paper), data validation (our analysis), and literature "
                 "corroboration (independent papers) are kept as separate axes and never conflated. "
                 "A verdict comes from the data; a paper's own conclusion never crosses into it.")
    return "\n".join(lines)


def _dist(items) -> dict:
    out: dict[str, int] = {}
    for x in items:
        k = str(x)
        out[k] = out.get(k, 0) + 1
    return out


def _evidence_balance(h: dict) -> dict:
    out = {"support": 0, "contradict": 0, "neutral": 0}
    for e in (h.get("evidence") or []):
        lab = str(e.get("label", "")).upper()
        out["support" if lab == "SUPPORT" else "contradict" if lab == "CONTRADICT"
            else "neutral"] += 1
    return out


# ── OUR run statistics (computed from THIS run's results — not the generator's scores) ──
def _our_stats(hypotheses: list[dict], results: list[dict]) -> list[tuple[str, str]]:
    # Refinement revisions (closed loop) are follow-on executions of REVISED statements, not
    # additional first-generation hypotheses — counting them inline would inflate every
    # denominator. They get their own stat line; their verdicts live in results.json and
    # hypotheses_with_verdicts.json.
    revisions = [r for r in results if r.get("refined_from")]
    results = [r for r in results if not r.get("refined_from")]
    verd = _dist(_verdict_word(r.get("status", "")) for r in results)
    corr = _dist((r.get("corroboration") or {}).get("status", "none") for r in results)
    judged = [r for r in results if r.get("agrees_with_rule") is not None]
    agree = sum(1 for r in judged if r.get("agrees_with_rule"))
    staged_bytes = sum(int(r.get("bytes") or 0) for r in results)
    unmet = {str(u) for r in results for u in (r.get("unmet") or [])}
    clean = sum(1 for r in results if "BLOCKED" not in str(r.get("guard", "")))
    corr_direct = sum(len(r.get("corroboration", {}).get("supporting", []) or [])
                      + len(r.get("corroboration", {}).get("refuting", []) or []) for r in results)
    corr_consulted = sum(len((r.get("corroboration") or {}).get("records_assessed") or
                             (r.get("corroboration") or {}).get("supporting") or [])
                         + (0 if (r.get("corroboration") or {}).get("records_assessed") else
                            len((r.get("corroboration") or {}).get("refuting") or []))
                         for r in results)
    return [
        ("hypotheses_generated", str(len(hypotheses))),
        ("hypotheses_entered_validation", str(len(results))),
        ("hypotheses_with_directional_verdict", str(sum(
            _verdict_word(r.get("status", "")) in {"VALIDATED", "NOT VALIDATED"}
            for r in results))),
        ("data_validation_verdicts", ", ".join(f"{k}: {v}" for k, v in verd.items()) or "none"),
        ("literature_corroboration", ", ".join(f"{k}: {v}" for k, v in corr.items()) or "none"),
        ("independent_literature_records_consulted", str(corr_consulted)),
        ("independent_records_supporting_or_refuting", str(corr_direct)),
        ("judge_rule_agreement", f"{agree}/{len(judged)}" if judged else "n/a"),
        ("data_staged_bytes", f"{staged_bytes:,}"),
        ("data_unmet_items", str(len(unmet))),
        ("sovereignty_no_data_host_access", f"{clean}/{len(results)}"),
    ] + ([("refinement_revisions_executed",
           f"{len(revisions)} — " + ", ".join(
               f"{k}: {v}" for k, v in
               _dist(_verdict_word(r.get("status", "")) for r in revisions).items()))]
         if revisions else [])


# ── match our per-hypothesis results back to her ranked hypotheses ──────────────────
def _result_for(h: dict, results: list[dict]) -> Optional[dict]:
    """Our result `id` is the first 8 chars of the generator's hypothesis id (process_one:
    `hid = str(hyp['id'])[:8]`). Match on that prefix; fall back to a statement match."""
    hid = str(h.get("id", ""))
    # Refinement revisions carry fresh ids and revised statements; a generator hypothesis
    # must join to ITS OWN first execution, never to a downstream revision.
    originals = [r for r in (results or []) if not r.get("refined_from")]
    for r in originals:
        rid = str(r.get("id", ""))
        if rid and hid.startswith(rid):
            return r
    stmt = str(h.get("statement", "")).strip()
    for r in originals:
        if stmt and str(r.get("statement", "")).strip() == stmt:
            return r
    return None


_VERDICT = {"validated": "VALIDATED", "supported": "VALIDATED", "not_validated": "NOT VALIDATED",
            "refuted": "NOT VALIDATED", "uncertain": "UNCERTAIN",
            "not_testable": "NOT COMPUTATIONALLY TESTABLE",
            "requirements_failed": "REQUIREMENTS FAILED"}


def _verdict_word(status: str) -> str:
    return _VERDICT.get((status or "").lower(), (status or "not tested").upper())


# ── the executor block (our contribution), rendered as markdown lines ───────────────
def _executor_md(r: Optional[dict]) -> list[str]:
    if r is None:
        return ["- _Executor: not selected for testing in this run (top-k)._"]
    out = ["", "**— Executor result (this system) —**"]
    out.append(f"- **Data validation:** {_verdict_word(r.get('status', ''))}"
               + (f"  (judge: {r['judge']}"
                  + ("; deterministic rule "
                     + ("agreed" if r.get("agrees_with_rule") else "DISAGREED") + ")"
                     if r.get("agrees_with_rule") is not None else ")")
                  if r.get("judge") else ""))
    if r.get("rationale"):
        out.append(f"- **Rationale:** {r['rationale']}")
    m = r.get("metrics") or {}
    keys = [k for k in m if isinstance(m.get(k), (int, float, str, bool))][:8]
    if keys:
        out.append("- **Metrics:** " + ", ".join(f"{k}={m[k]}" for k in keys)
                   + (f"  _(produced by: {r.get('produced_by')})_" if r.get("produced_by") else ""))
    if r.get("unmet"):
        out.append(f"- **Unmet data:** {', '.join(r['unmet'])}")
    corr = r.get("corroboration") or {}
    if corr.get("status") and corr["status"] != "none":
        out.append(f"- **Independent literature corroboration:** {corr['status'].upper()} "
                   f"_({corr.get('independence_note', '')})_")
        for e in (corr.get("supporting") or []):
            out.append(f"    - ✔ {e.get('citation','')} — {e.get('evidence','')}  [{e.get('url','')}]")
        for e in (corr.get("refuting") or []):
            out.append(f"    - ✗ {e.get('citation','')} — {e.get('evidence','')}  [{e.get('url','')}]")
    elif corr:
        out.append("- **Independent literature corroboration:** none found "
                   f"_({corr.get('independence_note', '')})_")
    if corr:
        records = _corroboration_records(corr)
        if corr.get("query"):
            out.append(f"- **Literature query:** `{corr['query']}`")
        for record in records:
            tag = _literature_tag(record.get("relation", "unassessed"))
            title = f" — {record.get('title', '')}" if record.get("title") else ""
            basis = f" — {record.get('evidence', '')}" if record.get("evidence") else ""
            out.append(f"    - **{tag}** {record.get('citation', '')}{title}{basis}  "
                       f"[{record.get('url', '')}]")
    return out


# ── markdown ────────────────────────────────────────────────────────────────────────
def build_markdown(run_meta: dict, metrics: dict, hypotheses: list[dict],
                   results: list[dict], meta: Optional[dict] = None) -> str:
    meta = meta or {}
    L: list[str] = ["# Biology Hypothesis Loop Report", "",
                    "*This system's report — paper → hypotheses → data validation → independent "
                    "literature corroboration. Statistics and the validation summary below are "
                    "computed from THIS run.*", "",
                    "## Run metadata", ""]
    for k, v in _our_metadata(run_meta, meta):
        L.append(f"- **{k}:** {v}")
    L += ["", "## Statistics (this run)", "", "| Metric | Value |", "| --- | --- |"]
    for k, v in _our_stats(hypotheses, results):
        L.append(f"| {k} | {v} |")
    claims = run_meta.get("source_claim_ledger", []) or []
    portfolio = run_meta.get("claim_portfolio", {}) or {}
    if portfolio:
        L += ["", "## Source-claim portfolio", "",
              f"- **Coverage:** {portfolio.get('n_claims_with_hypotheses', 0)}/"
              f"{portfolio.get('n_source_claims', 0)} claims",
              f"- **Covered:** {', '.join(portfolio.get('covered_claim_ids', [])) or 'none'}",
              f"- **Uncovered:** {', '.join(portfolio.get('uncovered_claim_ids', [])) or 'none'}"]
    if claims:
        L += ["", "## Source claim ledger", ""]
        for claim in claims:
            L += [f"### {claim.get('id', '')} · {claim.get('claim_type', '')}",
                  f"- **Claim:** {claim.get('claim', '')}",
                  f"- **Scope/direction:** {claim.get('scope', '')} / {claim.get('direction', '')}",
                  f"- **Paper excerpt:** {claim.get('excerpt', '')}",
                  f"- **Caveat:** {claim.get('caveat', '')}",
                  f"- **Literature assessment:** {claim.get('literature_status', 'not requested')} · "
                  f"{claim.get('literature_assessment', 'not assessed')} · "
                  f"{claim.get('literature_caveat', '')}"]
    L += _evidence_graph_markdown(run_meta)
    L += ["", "## Ranked hypotheses"]
    for i, h in enumerate(hypotheses, 1):
        L += [
            f"\n### {i}. {h.get('statement', '')}",
            f"- **Agent/domain:** {h.get('agent', '')} / {h.get('domain', '')}",
            f"- **Overall score:** {h.get('overall_score', '')}",
            f"- **Paper claim(s):** {', '.join(h.get('source_claim_ids', []) or []) or 'not linked'} — "
            f"{h.get('source_claim_summary', '')}",
            f"- **Claim type / scope:** {h.get('claim_type', '')} / {h.get('scope', '')}",
            f"- **Alternative hypothesis:** {h.get('alternative', '')}",
            f"- **Shared observation:** {h.get('shared_observation', '')}",
            f"- **Null/confounder:** {h.get('null_confounder', '')}",
            f"- **Discriminating prediction:** {h.get('discriminating_prediction', '')}",
            f"- **Decisive test:** {h.get('decisive_test', '')}",
            f"- **Known vs speculative:** {h.get('known_vs_speculative', '')}",
            f"- **Comparison gate:** {h.get('comparison_validation', {})}",
            f"- **Open-data test route:** {h.get('public_data_test', {})}",
            f"- **Typed analysis contract:** {h.get('analysis_contract', {})}",
            f"- **Dataset suitability:** {h.get('dataset_suitability', {})}",
            f"- **Replication plan:** {h.get('replication_plan', {})}",
            f"- **Mechanism:** {h.get('mechanism', '')}",
            "- **Predictions:** " + "; ".join(h.get("predictions", []) or []),
            "- **Future directions:** " + "; ".join(h.get("future_directions", []) or []),
            "- **Experiment plan:** " + "; ".join(h.get("experiment_plan", []) or []),
            f"- **Evidence balance:** {_evidence_balance(h)}",
            f"- **Critic review:** {h.get('critic_review', '')}",
            "- **Rejection risks:** " + "; ".join(h.get("rejection_risks", []) or []),
        ]
        L += _grounding_md(h)
        L += _executor_md(_result_for(h, results))
        for e in _snippets_then_citations(h):
            rationale = str(e.get("rationale", "") or "")
            rationale_text = f" — Evidence note: {rationale}" if rationale else ""
            L.append(f"  - `{e.get('source_kind', e.get('axis', 'evidence'))} · "
                     f"{e.get('label','')}` {e.get('source','')}: "
                     f"{str(e.get('text',''))[:350]}...{rationale_text}")
    L += ["", "## Validation summary (this run)", "",
          _our_validation_narrative(hypotheses, results, meta)]
    L += ["", "## References and literature audit trail", "",
          "*Every citation below is a real record fetched from a public literature index during "
          "this run. Tags show whether it supported, refuted, was neutral, was excluded as "
          "non-independent, or was context only. This is an evidence audit—not model "
          "chain-of-thought and not statistical evidence.*", ""]
    refs = _combined_reference_rows(run_meta, hypotheses, results)
    if refs:
        for i, ref in enumerate(refs, 1):
            title = f" — {ref.get('title', '')}" if ref.get("title") else ""
            basis = f" — {ref.get('evidence', '')}" if ref.get("evidence") else ""
            L.append(f"{i}. **{_literature_tag(ref.get('relation', 'unassessed'))} · "
                     f"{ref.get('scope', '')}** — {ref.get('citation', '')}{title}{basis}  "
                     f"[{ref.get('url', '')}]")
    else:
        L.append("_No checkable literature records were retained in this run._")
    return _clean_report_text("\n".join(L), preserve_newlines=True)


def _literature_tag(relation: str) -> str:
    return {
        "supports": "SUPPORTS", "support": "SUPPORTS",
        "refutes": "REFUTES", "contradict": "REFUTES",
        "neutral": "NEUTRAL",
        "excluded_not_independent": "EXCLUDED — NOT INDEPENDENT",
        "unassessed": "UNASSESSED",
        "context_only": "CONTEXT ONLY — NOT ASSESSED FOR SUPPORT",
    }.get(str(relation or "").lower(), str(relation or "UNASSESSED").upper())


def _corroboration_records(corr: dict) -> list[dict]:
    records = list(corr.get("records_assessed") or [])
    if records:
        return records
    out = []
    for relation, key in (("supports", "supporting"), ("refutes", "refuting")):
        out.extend({**entry, "relation": relation} for entry in (corr.get(key) or []))
    return out


def _combined_reference_rows(run_meta: dict, hypotheses: list[dict],
                             results: list[dict]) -> list[dict]:
    """All checkable literature records from generator, claim ledger, and executor."""
    rows = []
    for rank, hyp in enumerate(hypotheses, 1):
        for item in hyp.get("evidence") or []:
            source, url = str(item.get("source", "")), str(item.get("url", ""))
            if not url and not source.startswith(("PMID:", "DOI:")):
                continue
            label = str(item.get("label", "NEUTRAL")).lower()
            relation = "supports" if label == "support" else "refutes" if label == "contradict" else "neutral"
            rows.append({"citation": source, "title": "", "url": url, "relation": relation,
                         "evidence": str(item.get("text", ""))[:200],
                         "scope": f"H{rank} · generator literature screen"})
        grounding = hyp.get("grounding") or {}
        for block in ("novelty", "support"):
            for item in (grounding.get(block) or {}).get("references", []) or []:
                rows.append({**item, "relation": "context_only",
                             "citation": item.get("citation") or item.get("title") or "",
                             "scope": f"H{rank} · score grounding ({block})"})
    for claim in run_meta.get("source_claim_ledger", []) or []:
        for item in claim.get("literature_records", []) or []:
            rows.append({**item, "relation": "context_only",
                         "citation": item.get("source") or item.get("citation") or "",
                         "scope": f"source claim {claim.get('id', '')}"})
        for item in claim.get("related_records", []) or []:
            rows.append({**item, "relation": "context_only",
                         "citation": item.get("source") or item.get("citation") or "",
                         "scope": f"source claim {claim.get('id', '')} · related paper (not independent)"})
    for rank, result in enumerate(results, 1):
        for item in _corroboration_records(result.get("corroboration") or {}):
            rows.append({**item, "scope": f"H{rank} · independent corroboration"})
        for item in ((result.get("result_literature") or {}).get("records") or []):
            rows.append({**item, "relation": "context_only",
                         "scope": f"H{rank} · post-analysis context"})
    deduped, seen = [], set()
    for item in rows:
        ident = item.get("pmid") or item.get("doi") or item.get("url") or item.get("citation")
        key = (item.get("scope"), ident, item.get("relation"))
        if not ident or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _snippets_then_citations(h: dict, *, n_snippets: int = 5) -> list[dict]:
    """Evidence to render: the first `n_snippets` items, PLUS every citable record.

    A flat `evidence[:5]` silently dropped every citation. `agents.EvidenceAgent.attach`
    appends the PubMed rows AFTER the paper's own chunks (`snippets = snippets + lit`), so
    the literature is always at the tail — exactly what the slice cut. The same bug was
    fixed in generator/onko_loop/report.py::_citations; this is its counterpart for
    the combined report, kept here rather than imported because this module renders the
    executor's view and must work when the generator package is absent.
    """
    evidence = list(h.get("evidence") or [])
    out = evidence[:n_snippets]
    seen = {id(e) for e in out}
    for e in evidence[n_snippets:]:
        src = str(e.get("source", ""))
        if (src.startswith("PMID:") or src.startswith("DOI:") or e.get("url")) \
                and id(e) not in seen:
            out.append(e)
            seen.add(id(e))
    return out


def _grounding_md(h: dict) -> list[str]:
    """Show where the measured evidence and the critic disagreed, and cite the basis.

    Reads `grounding`, written by `grounded_score`. Note this is a DIFFERENT key from `evidence`,
    which the generator fills with retrieval snippets and which this report iterates as a list —
    writing a dict there crashes `_evidence_balance`, so the two must never be merged.
    """
    g = h.get("grounding")
    if not isinstance(g, dict) or not g:
        return []
    out = ["- **Score grounding:**"]
    for name in ("feasibility", "novelty", "support"):
        blk = g.get(name)
        if not isinstance(blk, dict):
            continue
        if blk.get("measured") is None:
            out.append(f"  - `{name}`: not measured — {blk.get('basis', '')}")
            continue
        crit, delta = blk.get("critic"), blk.get("delta")
        drift = (f" (critic said {crit}; **{delta:+.2f}** against the evidence)"
                 if crit is not None and delta is not None else "")
        out.append(f"  - `{name}`: **{blk['measured']}**{drift} — {blk.get('basis', '')}")
        for ref in (blk.get("references") or [])[:3]:
            cite = ref.get("citation") or ref.get("title") or ref.get("pmid", "")
            if cite:
                out.append(f"    - {cite}")
    avail = g.get("data_availability") or {}
    if avail.get("workflows"):
        wf = avail["workflows"][0]
        out.append(f"  - validated workflow available: **{wf.get('title')}** "
                   f"(`{wf.get('iwc_id')}`)")
    hz = avail.get("harmonizome_hits") or []
    if hz:
        sample = "; ".join(f"{x.get('gene')} → {x.get('attribute')}" for x in hz[:4])
        out.append(f"  - Harmonizome priors consulted: {len(hz)} association(s) ({sample}) — "
                   "context only, not independent validation")
    elif "no Harmonizome index attached" in str(avail.get("note", "")):
        out.append("  - Harmonizome priors: no local index attached; concept-prior signal "
                   "not measured")
    elif "harmonizome query failed" in str(avail.get("note", "")):
        out.append(f"  - Harmonizome priors: query failed — see note: {avail.get('note')}")
    if q := g.get("query_sent"):
        out.append(f"  - literature query sent: `{q.get('query', '')}` "
                   f"({len(q.get('blocked') or [])} term(s) withheld as non-public)")
    return out


# ── PDF (reportlab — mirrors her to_pdf, with the executor block highlighted) ─────────
def build_pdf(run_meta: dict, metrics: dict, hypotheses: list[dict], results: list[dict],
              path: str, meta: Optional[dict] = None) -> bool:
    meta = meta or {}
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                        PageBreak)
        from reportlab.lib import colors
        try:
            from onko_loop.report import esc as _generator_esc
            def esc(s):
                return _generator_esc(_clean_report_text(s))
        except Exception:
            import unicodedata
            def esc(s):
                t = _clean_report_text(s)
                return (unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode("ascii")
                        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    except Exception:
        return False

    doc = SimpleDocTemplate(path, pagesize=letter, rightMargin=42, leftMargin=42,
                            topMargin=42, bottomMargin=42)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontName="Helvetica",
                              fontSize=8, leading=10))
    styles.add(ParagraphStyle(name="Exec", parent=styles["BodyText"], fontSize=9.5, leading=13,
                              leftIndent=8, borderPadding=4, backColor=colors.Color(0.90, 0.96, 0.94),
                              textColor=colors.Color(0.04, 0.30, 0.24)))
    story = [Paragraph("Biology Hypothesis Loop Report", styles["Title"]), Spacer(1, 6),
             Paragraph("Generator report with this system's executor results (data validation + "
                       "independent-literature corroboration) woven in.", styles["Small"]),
             Spacer(1, 12), Paragraph("Run metadata", styles["Heading2"])]
    for label, value in _our_metadata(run_meta, meta):
        story += [Paragraph(f"<b>{esc(label)}:</b> {esc(value)}", styles["Small"]), Spacer(1, 3)]
    story += [Spacer(1, 8), Paragraph("Statistics (this run)", styles["Heading2"])]
    data = [[Paragraph("<b>Metric</b>", styles["Small"]), Paragraph("<b>Value</b>", styles["Small"])]]
    for k, v in _our_stats(hypotheses, results):
        data.append([Paragraph(esc(k), styles["Small"]), Paragraph(esc(v), styles["Small"])])
    tbl = Table(data, colWidths=[220, 280])
    tbl.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey),
                             ("GRID", (0, 0), (-1, -1), 0.15, colors.lightgrey),
                             ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(tbl)
    portfolio = run_meta.get("claim_portfolio", {}) or {}
    if portfolio:
        story += [Spacer(1, 10), Paragraph("Source-claim portfolio", styles["Heading2"]),
                  Paragraph(esc(
                      f"Coverage: {portfolio.get('n_claims_with_hypotheses', 0)}/"
                      f"{portfolio.get('n_source_claims', 0)} claims. Covered: "
                      f"{', '.join(portfolio.get('covered_claim_ids', [])) or 'none'}. "
                      f"Uncovered: {', '.join(portfolio.get('uncovered_claim_ids', [])) or 'none'}."),
                      styles["BodyText"])]
    claims = run_meta.get("source_claim_ledger", []) or []
    if claims:
        story += [PageBreak(), Paragraph("Source claim ledger", styles["Heading2"])]
        for claim in claims:
            text = (f"<b>{esc(claim.get('id', ''))} · {esc(claim.get('claim_type', ''))}</b><br/>"
                    f"<b>Claim:</b> {esc(claim.get('claim', ''))}<br/>"
                    f"<b>Scope/direction:</b> {esc(claim.get('scope', ''))} / "
                    f"{esc(claim.get('direction', ''))}<br/>"
                    f"<b>Paper excerpt:</b> {esc(claim.get('excerpt', ''))}<br/>"
                    f"<b>Caveat:</b> {esc(claim.get('caveat', ''))}<br/>"
                    f"<b>Literature:</b> {esc(claim.get('literature_status', 'not requested'))} · "
                    f"{esc(claim.get('literature_assessment', 'not assessed'))} · "
                    f"{esc(claim.get('literature_caveat', ''))}")
            story += [Paragraph(text, styles["BodyText"]), Spacer(1, 7)]
    story.append(PageBreak())
    for i, h in enumerate(hypotheses, 1):
        story.append(Paragraph(f"{i}. {esc(h.get('statement', ''))}", styles["Heading2"]))
        for label, value in [
            ("Agent/domain", f"{h.get('agent','')} / {h.get('domain','')}"),
            ("Overall score", str(h.get("overall_score", ""))),
            ("Paper claim(s)", f"{', '.join(h.get('source_claim_ids', []) or []) or 'not linked'} — "
             f"{h.get('source_claim_summary', '')}"),
            ("Claim type / scope", f"{h.get('claim_type', '')} / {h.get('scope', '')}"),
            ("Alternative hypothesis", h.get("alternative", "")),
            ("Shared observation", h.get("shared_observation", "")),
            ("Null/confounder", h.get("null_confounder", "")),
            ("Discriminating prediction", h.get("discriminating_prediction", "")),
            ("Decisive test", h.get("decisive_test", "")),
            ("Known vs speculative", h.get("known_vs_speculative", "")),
            ("Comparison gate", str(h.get("comparison_validation", {}))),
            ("Open-data test route", str(h.get("public_data_test", {}))),
            ("Typed analysis contract", str(h.get("analysis_contract", {}))),
            ("Dataset suitability", str(h.get("dataset_suitability", {}))),
            ("Replication plan", str(h.get("replication_plan", {}))),
            ("Mechanism", h.get("mechanism", "")),
            ("Predictions", "; ".join(h.get("predictions", []) or [])),
            ("Future directions", "; ".join(h.get("future_directions", []) or [])),
            ("Experiment plan", "; ".join(h.get("experiment_plan", []) or [])),
            ("Evidence balance", str(_evidence_balance(h))),
            ("Critic review", h.get("critic_review", "")),
            ("Rejection risks", "; ".join(h.get("rejection_risks", []) or [])),
        ]:
            story += [Paragraph(f"<b>{label}:</b> {esc(value)}", styles["BodyText"]), Spacer(1, 4)]
        # our executor block — highlighted
        for line in _executor_md(_result_for(h, results)):
            t = line.strip()
            if not t:
                continue
            t = t.replace("**", "").replace("- ", "", 1) if t.startswith("- ") else t.replace("**", "")
            story.append(Paragraph(esc(t), styles["Exec"]))
        story += [Spacer(1, 6), Paragraph("Evidence snippets", styles["Heading3"])]
        for e in _snippets_then_citations(h):
            rationale = str(e.get("rationale", "") or "No concise evidence note was returned.")
            story += [Paragraph(f"<b>{esc(e.get('source_kind', e.get('axis', 'evidence')))} · "
                                f"{esc(e.get('label',''))}</b> {esc(e.get('source',''))}: "
                                f"{esc(str(e.get('text',''))[:700])}<br/><b>Evidence note:</b> "
                                f"{esc(rationale)}", styles["BodyText"]),
                      Spacer(1, 4)]
        story.append(Spacer(1, 10))
    story += [PageBreak(), Paragraph("Validation summary (this run)", styles["Heading2"])]
    for line in _our_validation_narrative(hypotheses, results, meta).split("\n"):
        if line.strip():
            story.append(Paragraph(esc(line.replace("**", "").lstrip("- ")), styles["BodyText"]))
            story.append(Spacer(1, 3))
    refs = _combined_reference_rows(run_meta, hypotheses, results)
    if refs:
        story += [PageBreak(), Paragraph("References and literature audit trail", styles["Heading2"]),
                  Paragraph("Tags record how each real literature-index record was used; this "
                            "audit is separate from the computed data verdict.", styles["Small"]),
                  Spacer(1, 6)]
        for i, ref in enumerate(refs, 1):
            title = f" — {ref.get('title', '')}" if ref.get("title") else ""
            basis = f" — {ref.get('evidence', '')}" if ref.get("evidence") else ""
            story += [Paragraph(esc(
                f"{i}. [{_literature_tag(ref.get('relation', 'unassessed'))}] "
                f"{ref.get('scope', '')} — {ref.get('citation', '')}{title}{basis} — "
                f"{ref.get('url', '')}"), styles["Small"]), Spacer(1, 3)]
    try:
        doc.build(story)
        return True
    except Exception:
        return False


# ── entry point ──────────────────────────────────────────────────────────────────────
def assemble(generator_json: str | Path, results: list[dict], out_md: str | Path,
             out_pdf: Optional[str | Path] = None, *, meta: Optional[dict] = None) -> dict:
    """Write the combined report from the generator's hypotheses.json + OUR results.
    The report's statistics + validation summary + metadata are computed from THIS run (via
    `results` and `meta`), not the generator's canonical text. Returns {"md","pdf"}. Never raises."""
    result = {"md": None, "pdf": None}
    try:
        d = json.loads(Path(generator_json).read_text())
    except Exception:
        return result
    run_meta = d.get("run_meta", {}) or {}
    metrics = d.get("metrics", {}) or {}
    hyps = d.get("hypotheses", []) or []
    try:
        Path(out_md).write_text(build_markdown(run_meta, metrics, hyps, results, meta),
                                encoding="utf-8")
        result["md"] = str(out_md)
    except Exception:
        pass
    if out_pdf and build_pdf(run_meta, metrics, hyps, results, str(out_pdf), meta):
        result["pdf"] = str(out_pdf)
    return result
