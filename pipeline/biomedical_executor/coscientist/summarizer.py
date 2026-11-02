"""Agent 5 — the cross-hypothesis summarizer.

Every other agent works on ONE hypothesis. This one reads the whole run and answers the
question a reader actually has: *across all of these, what did we learn, and what can we not
claim?*

Two rules carried from earlier phases:

**Structured input only.** It reads the `result` dicts and `chain.json`, never the `.log`
files. Re-parsing prose to summarise it is how `run_260709_1910` ended up reporting
"5P/4B/2U across 11 variants" when the structured result was 3P/5B/2U across 10.

**Deterministic core, optional prose.** The rollup is always computed and always printed. An
LLM summary — at most ONE call for the entire run — is appended beneath it, never in place of
it, so a reader can check the prose against the table directly above. If the model is absent
or fails, the note says so and the numbers stand alone.

Not built on `SynthesizerAgent`: that one is per-executor-run, summarises stdout prose, and
lives inside the Academy loop. Different scope, different input, different failure modes.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Callable, Optional

from . import artifacts as ART


_ANALYZER_PROMPT = """You are the Analyzer agent for a completed bioinformatics run.
Interpret ONLY the structured analysis result below. Never invent p-values, effect sizes, genes,
or sample counts. The `biological_context` field is local OptimusKG/lake context: use it only
to frame plausible follow-up mechanisms, never as evidence that validates the result. Distinguish
statistical significance from biological importance and state limitations. Return JSON only with keys: summary, statistical_interpretation,
biological_interpretation, caveats, hypotheses, follow_up_analyses.

STRUCTURED RESULT:
{result}
"""


def analyze_result(result: dict[str, Any], llm_fn: Optional[Callable[[str], str]] = None) -> dict[str, Any]:
    """Analyzer-agent boundary: structured numbers in, bounded interpretation out."""
    if llm_fn is None:
        return {"summary": "No Analyzer model configured; see structured statistics.",
                "statistical_interpretation": "", "biological_interpretation": "",
                "caveats": [], "hypotheses": [], "follow_up_analyses": []}
    try:
        raw = llm_fn(_ANALYZER_PROMPT.format(result=json.dumps(result, default=str)[:12000]))
        obj = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
        if not isinstance(obj, dict): raise ValueError("Analyzer response was not an object")
        return {k: obj.get(k, [] if k.endswith("s") else "") for k in
                ("summary", "statistical_interpretation", "biological_interpretation",
                 "caveats", "hypotheses", "follow_up_analyses")}
    except Exception as e:
        return {"summary": "Analyzer failed; structured statistics remain authoritative.",
                "statistical_interpretation": "", "biological_interpretation": "",
                "caveats": [f"Analyzer error: {type(e).__name__}"], "hypotheses": [],
                "follow_up_analyses": []}

_VERDICTS = ("supported", "refuted", "uncertain")
_NON_VERDICTS = ("not_testable", "not_assessable", "provision_failed", "analysis_failed", "execution_failed",
                 "requirements_failed", "not_tested")


def summarize_deterministic(results: list[dict], meta: Optional[dict] = None) -> dict[str, Any]:
    """The rollup. Always computed, never depends on a backend being reachable."""
    meta = meta or {}
    n = len(results)
    counts: dict[str, int] = {}
    for r in results:
        counts[r.get("status", "unknown")] = counts.get(r.get("status", "unknown"), 0) + 1
    tested = sum(counts.get(s, 0) for s in _VERDICTS)

    # Sovereignty ledger — from the guard reports the requirements agent already captured.
    guards = [r.get("guard", "") for r in results]
    # "Clean" means NOTHING WAS BLOCKED — i.e. no data host was reached for. An *allowed*
    # call is the LLM endpoint, which is inference and permitted by design; counting it as a
    # violation reported "0/2 reasoned with no data-host access" for a run where nothing was
    # blocked at all. The sovereignty line is about data access, not about silence.
    blocked = [g for g in guards if "BLOCKED" in g]
    clean = sum(1 for g in guards if "BLOCKED" not in g)

    # Gene funnel across the whole run: proposed -> resolved -> found in the data.
    proposed: list[str] = []
    resolved: list[str] = []
    rejected: list[str] = []
    found: list[str] = []
    for r in results:
        proposed += r.get("genes_requested", []) or []
        resolved += r.get("genes_resolved", []) or []
        rejected += r.get("genes_rejected", []) or []
        # "Found in the data" is read from whichever shape the analysis produced. The expression
        # path reports it per-gene under sources.gtex; a GENERAL analysis (survival, correlation,
        # …) has no such block, and reading only that one silently reported "0 genes found" for a
        # perfectly successful run. Fall back to the resolved symbols the analysis actually used.
        metrics = r.get("metrics") or {}
        src = (metrics.get("sources") or {}).get("gtex") or {}
        per_gene = src.get("per_gene") or {}
        if per_gene:
            found += [g for g, p in per_gene.items() if p.get("found")]
        elif metrics and r.get("status") in _VERDICTS:
            # a general analysis that reached a verdict used the genes it resolved
            found += list((metrics.get("genes_resolved") or {}) or r.get("genes_resolved", []) or [])

    # Provisioning ledger — union across hypotheses, so a shared mirror is counted once.
    staged: dict[str, dict] = {}
    unmet: set[str] = set()
    for r in results:
        for item in r.get("unmet", []) or []:
            unmet.add(str(item))
        for mid, info in (r.get("staged") or {}).items():
            staged.setdefault(mid, info)

    failures = [{"id": r.get("id"), "status": r.get("status"), "error": r.get("error", "")}
                for r in results if r.get("status") in _NON_VERDICTS and r.get("error")]

    judged = [r for r in results if r.get("agrees_with_rule") is not None]
    agree = sum(1 for r in judged if r.get("agrees_with_rule"))

    produced_by = sorted({r.get("produced_by", "") for r in results if r.get("produced_by")})

    # DISTINCT symbols throughout. Summing per-hypothesis lists double-counts every gene that
    # appears in more than one hypothesis, and then disagrees with the symbol list printed
    # beside it — a table that contradicts itself is worse than no table.
    uniq_proposed, uniq_resolved = sorted(set(proposed)), sorted(set(resolved))
    return {
        "n_hypotheses": n,
        "verdicts": {s: counts.get(s, 0) for s in _VERDICTS},
        "non_verdicts": {s: counts.get(s, 0) for s in _NON_VERDICTS if counts.get(s)},
        "n_tested": tested,
        "coverage": round(tested / n, 3) if n else None,
        "sovereignty": {"n_clean": clean, "n_hypotheses": n, "blocked": blocked},
        "gene_funnel": {
            "proposed": len(uniq_proposed), "resolved": len(uniq_resolved),
            "rejected": sorted(set(rejected)), "found_in_data": len(set(found)),
            "resolved_symbols": uniq_resolved,
            "submissions": len(proposed),   # total including repeats across hypotheses
        },
        "provisioning": {"unmet": sorted(unmet),
                         # Union by resource id — the mirror is shared across hypotheses.
                         "total_bytes": sum(v.get("bytes", 0) for v in staged.values()),
                         "n_datasets": len(staged)},
        "judge": {"n_judged": len(judged), "n_agree_with_rule": agree},
        "resolution_mismatch": sum(1 for r in results if r.get("resolution_mismatch")),
        "failures": failures,
        "produced_by": produced_by,
        "meta": meta,
    }


_PROMPT = """You are summarising a completed multi-hypothesis verification run.

Below is the STRUCTURED result. Do not restate it as a list — interpret it.

{rollup}

Write exactly three short paragraphs:
1. What the generator proposed, as a set — themes, not individual restatements.
2. What survived triage and provisioning, and what did not, and why that matters.
3. What the evidence says across hypotheses AND what it explicitly cannot say.

Be concrete about numbers. Do not claim biological truth the data does not support. If a
resolution mismatch is recorded, say plainly that those verdicts bind only the coarser
reading. Return prose only, no JSON, no headings.
"""


def summarize_llm(rollup: dict, llm_fn: Callable[[str], str]) -> tuple[str, str]:
    """One LLM call for the whole run. Returns (prose, note)."""
    slim = {k: rollup[k] for k in
            ("n_hypotheses", "verdicts", "non_verdicts", "n_tested", "coverage",
             "sovereignty", "gene_funnel", "provisioning", "judge", "resolution_mismatch",
             "failures", "produced_by") if k in rollup}
    try:
        prose = llm_fn(_PROMPT.format(rollup=json.dumps(slim, indent=2, default=str)[:6000]))
    except Exception as e:
        return "", f"LLM summariser failed ({type(e).__name__}); deterministic summary kept"
    text = (prose or "").strip()
    if not text:
        return "", "LLM summariser returned nothing; deterministic summary kept"
    bad = _unsupported_numbers(text, slim)
    if bad:
        return "", ("LLM summariser quoted numbers not in the rollup (" + ", ".join(bad[:6])
                    + "); narrative discarded, deterministic summary kept")
    return text, ""


_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}


def _unsupported_numbers(text: str, rollup: Any) -> list[str]:
    allowed: set[float] = set()

    def walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            allowed.add(float(x))
        elif isinstance(x, dict):
            for value in x.values():
                walk(value)
        elif isinstance(x, (list, tuple, set)):
            allowed.add(float(len(x)))
            for value in x:
                walk(value)

    walk(rollup)
    allowed.update({0.0, 1.0})
    found = [
        (m.group(0), float(m.group(0).replace(",", "")))
        for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])", text)
    ]
    found += [
        (word, float(value))
        for word, value in _NUM_WORDS.items()
        if re.search(r"\b" + word + r"\b", text, re.I)
    ]
    bad = {token for token, value in found if value not in allowed and value > 1}
    if isinstance(rollup, dict):
        hyp_counts = {
            float(rollup[key]) for key in ("n_hypotheses", "n_tested")
            if isinstance(rollup.get(key), (int, float))
        }
        for match in re.finditer(
            r"\b(\d+|" + "|".join(_NUM_WORDS) + r")\s+(?:distinct\s+|different\s+)?hypothes",
            text,
            re.I,
        ):
            token = match.group(1)
            value = float(token) if token.isdigit() else float(_NUM_WORDS[token.lower()])
            if value > 1 and value not in hyp_counts:
                bad.add(f"{token} hypotheses")
    return sorted(bad)


def write_summary(run: ART.RunDir, results: list[dict], *, meta: Optional[dict] = None,
                  llm_fn: Optional[Callable[[str], str]] = None) -> tuple[Any, dict]:
    """Write summary.log. Returns (path, rollup)."""
    rollup = summarize_deterministic(results, meta)
    t = ART.Trace(run.summary_log, echo=False)

    ART.header(t, "RUN SUMMARY — all hypotheses", {
        "run": run.stamp,
        "finished": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hypotheses": rollup["n_hypotheses"],
        "reached a verdict": f"{rollup['n_tested']}/{rollup['n_hypotheses']}",
        "produced by": ", ".join(rollup["produced_by"]) or "n/a",
    })

    t("")
    t("VERDICTS")
    for s, c in rollup["verdicts"].items():
        t(f"  {s:16s} {c:3d}")
    for s, c in rollup["non_verdicts"].items():
        t(f"  {s:16s} {c:3d}")
    if rollup["resolution_mismatch"]:
        t("")
        t(f"  {rollup['resolution_mismatch']} verdict(s) carry a RESOLUTION MISMATCH: the")
        t("  hypothesis makes an isoform-level claim and the staged references are")
        t("  gene-level. Those verdicts bind only the gene-level reading.")

    t("")
    t("SOVEREIGNTY LEDGER")
    sv = rollup["sovereignty"]
    t(f"  {sv['n_clean']}/{sv['n_hypotheses']} hypotheses reasoned with no data-host access")
    if sv["blocked"]:
        for b in sv["blocked"]:
            t(f"  BLOCKED: {b}")
    else:
        t("  no blocked access attempts recorded")

    t("")
    t("GENE FUNNEL (proposed offline -> adjudicated by Ensembl -> found in the data)")
    gf = rollup["gene_funnel"]
    t(f"  proposed      {gf['proposed']:3d} distinct  ({gf['submissions']} submissions "
      f"across {rollup['n_hypotheses']} hypotheses)")
    t(f"  resolved      {gf['resolved']:3d}   {', '.join(gf['resolved_symbols']) or '-'}")
    t(f"  rejected      {len(gf['rejected']):3d}   {', '.join(gf['rejected']) or '-'}")
    t(f"  found in data {gf['found_in_data']:3d}")

    t("")
    t("PROVISIONING")
    t(f"  datasets      {rollup['provisioning']['n_datasets']} distinct")
    t(f"  staged bytes  {rollup['provisioning']['total_bytes']:,}  "
      f"(mirror is shared across hypotheses — counted once, not per run)")
    if rollup["provisioning"]["unmet"]:
        t("  unmet (named by a hypothesis, no resolver exists):")
        for u in rollup["provisioning"]["unmet"]:
            t(f"    - {u}")
    else:
        t("  no unmet resources")

    if rollup["judge"]["n_judged"]:
        j = rollup["judge"]
        t("")
        t("JUDGE AGREEMENT")
        t(f"  {j['n_agree_with_rule']}/{j['n_judged']} LLM verdicts agreed with the "
          f"deterministic rule")

    if rollup["failures"]:
        t("")
        t("FAILURES (verbatim)")
        for f in rollup["failures"]:
            t(f"  {f['id']} [{f['status']}]: {f['error']}")

    if llm_fn is not None:
        prose, note = summarize_llm(rollup, llm_fn)
        t("")
        t(ART._SUB)
        t("NARRATIVE (judge: llm — check it against the numbers above)")
        t(ART._SUB)
        if prose:
            for line in prose.splitlines():
                t(f"  {line}")
        if note:
            t(f"  note: {note}")

    t.flush()
    run.write_chain(meta=meta)
    return t.path, rollup
