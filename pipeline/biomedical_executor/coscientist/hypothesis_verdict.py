"""Deterministic predicted-vs-observed check: the hypothesis's own genes and directions
against the actual differential-expression table.

This is the piece the loop was missing. A hypothesis that says "GENE X is upregulated in
tumour" produces an expectation (X, up). After the validated DE executor runs, this module
looks X up in the annotated result table and records whether the observation matched,
contradicted, or could not adjudicate the expectation. The output is (a) attached to the
per-hypothesis result, (b) injected into the judge's metrics so the LLM reasons over an
explicit predicted-vs-observed table instead of a raw gene list, and (c) used as the
deterministic verdict for DE-shaped analyses (analysis._deterministic_verdict), which
previously abstained on every DE run.

Design constraints:
- stdlib only (csv/re/json) — runs in offline tests without pandas/scipy.
- Cue-based direction extraction, never an LLM: the check must be reproducible and cheap.
  Every extracted direction records its textual basis so a reader can audit it.
- Directions are read as numerator-vs-denominator of the stated contrast (e.g. positive
  log2FC = higher in "Primary Tumor" for the default TCGA contrast). That assumption is
  recorded in the output rather than silently applied.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Optional

FDR_DEFAULT = 0.05

# Direction cues. Deliberately conservative: a cue list can miss a phrasing (outcome:
# no_expected_direction, adjudication falls to the LLM judge with the observed numbers in
# hand) but must not invert one.
_UP_CUES = ("upregulat", "up-regulat", "overexpress", "over-express", "increas", "higher",
            "elevat", "induc", "amplif", "gain of", "activat", "enrich")
_DOWN_CUES = ("downregulat", "down-regulat", "underexpress", "under-express", "decreas",
              "lower", "reduc", "suppress", "silenc", "deplet", "loss of", "repress",
              "downmodulat")

_SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+")

# Clause boundaries inside one sentence ("EGFR is up ..., while TP53 is down").
# A gene's cue is read from its own clause first, so contrastive sentences attribute
# each direction to the right gene instead of reading as ambiguous.
_CLAUSE_SPLIT = re.compile(r",|;|:|\bwhile\b|\bwhereas\b|\bbut\b|\balthough\b|\band\b",
                           flags=re.IGNORECASE)


def _sentences(texts: list[str]) -> list[str]:
    out: list[str] = []
    for t in texts:
        if not t:
            continue
        out.extend(s.strip() for s in _SENT_SPLIT.split(str(t)) if s.strip())
    return out


def _cue_polarity(sentence: str) -> Optional[str]:
    s = sentence.lower()
    up = any(c in s for c in _UP_CUES)
    down = any(c in s for c in _DOWN_CUES)
    if up and not down:
        return "up"
    if down and not up:
        return "down"
    return None  # neither, or ambiguous within one sentence


def _mentions(sentence: str, gene: str) -> bool:
    return re.search(rf"\b{re.escape(gene)}\b", sentence, flags=re.IGNORECASE) is not None


def _gene_polarity(sentence: str, gene: str) -> Optional[str]:
    """Cue polarity for this gene in this sentence, clause-level first.

    Contrastive sentences ("EGFR is upregulated ..., while TP53 is downregulated") carry
    both cue classes, so sentence-level reading is ambiguous. Reading the clause that
    mentions the gene attributes each direction correctly; if the gene's own clause has
    no cue (e.g. "EGFR and TP53 are upregulated" splits the genes apart), fall back to
    the whole-sentence polarity, which stays conservative (None when mixed).
    """
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c.strip()]
    if len(clauses) > 1:
        pols = {p for p in (_cue_polarity(c) for c in clauses if _mentions(c, gene)) if p}
        if len(pols) == 1:
            return next(iter(pols))
        if len(pols) > 1:
            return None  # gene tied to both directions within one sentence — ambiguous
    return _cue_polarity(sentence)


def extract_expectations(hyp: dict, genes: list[str]) -> list[dict[str, Any]]:
    """Per-gene expected direction from the hypothesis's own words.

    Scans (in priority order) discriminating_prediction, predictions, statement, mechanism.
    A gene's direction is taken from the first sentence that mentions it and carries an
    unambiguous cue; later conflicting sentences mark the expectation "conflicting" (which
    adjudicates as no direction — never guess between the hypothesis's own contradictions).
    If a gene is never paired with a cue in its own sentence but the combined text carries
    exactly one polarity overall, that global polarity is applied (basis="global_cue").
    """
    fields = [str(hyp.get("discriminating_prediction", "") or "")]
    fields += [str(p) for p in (hyp.get("predictions") or [])]
    fields += [str(hyp.get("statement", "") or ""), str(hyp.get("mechanism", "") or "")]
    sentences = _sentences(fields)

    expectations: list[dict[str, Any]] = []
    seen: set[str] = set()
    global_polarities = {p for p in (_cue_polarity(s) for s in sentences) if p}
    for gene in genes:
        g = str(gene).strip().upper()
        if not g or g in seen:
            continue
        seen.add(g)
        direction, basis = "", ""
        for s in sentences:
            if not _mentions(s, g):
                continue
            pol = _gene_polarity(s, g)
            if pol is None:
                continue
            if not direction:
                direction, basis = pol, s[:160]
            elif pol != direction:
                direction, basis = "conflicting", "hypothesis states both directions"
                break
        if not direction and len(global_polarities) == 1:
            direction, basis = next(iter(global_polarities)), "global_cue"
        if direction == "conflicting":
            direction = ""
            basis = "conflicting cues in hypothesis text"
        expectations.append({"gene": g, "expected": direction, "basis": basis})
    return expectations


def _fnum(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # NaN -> None


def rows_from_bundle(bundle: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """DE rows as [{gene, symbol, log2fc, padj}] from the executor bundle.

    Prefers the symbol-annotated table (pathway_analysis output) because req.genes are HGNC
    symbols while the raw DE table carries Ensembl IDs — the identifier mismatch that made
    the old judge unable to find the hypothesis's genes at all. Falls back to the raw DE
    table (Ensembl-only matching), then to the truncated in-memory top_table.
    """
    outputs = bundle.get("outputs") or {}

    def read_tsv(path_str: str) -> list[dict[str, Any]]:
        path = Path(path_str)
        if not path.exists():
            return []
        with path.open(errors="replace") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        out = []
        for r in rows:
            low = {k.lower(): v for k, v in r.items()}
            gene = str(low.get("gene") or low.get("gene_id") or low.get("id") or "")
            out.append({"gene": gene.split(".")[0].upper(),
                        "symbol": str(low.get("gene_symbol") or low.get("symbol") or "").upper(),
                        "log2fc": _fnum(low.get("log2foldchange") or low.get("log2fc") or low.get("logfc")),
                        "padj": _fnum(low.get("padj") or low.get("fdr") or low.get("adj.p.val"))})
        return out

    annotated = outputs.get("annotated DE results")
    if annotated:
        rows = read_tsv(str(annotated))
        if rows:
            return rows, "annotated_table"
    raw = next((p for name, p in outputs.items() if "result" in str(name).lower()), None)
    if raw:
        rows = read_tsv(str(raw))
        if rows:
            return rows, "de_table"
    top = bundle.get("top_table") or []
    rows = []
    for r in top:
        if not isinstance(r, dict):
            continue
        low = {str(k).lower(): v for k, v in r.items()}
        gene = str(low.get("gene") or low.get("gene_id") or low.get("id") or "")
        rows.append({"gene": gene.split(".")[0].upper(),
                     "symbol": str(low.get("gene_symbol") or low.get("symbol") or "").upper(),
                     "log2fc": _fnum(low.get("log2foldchange") or low.get("log2fc")),
                     "padj": _fnum(low.get("padj"))})
    return rows, ("top_table" if rows else "none")


def _orientation_confirmed(contrast: Optional[list], hypothesis_text: str) -> bool:
    """True only when the hypothesis's own text names the contrast numerator.

    "Up" in this module means "higher in contrast[0]". If the hypothesis never mentions the
    numerator group, that reading is an assumption — and an assumption must not license a
    DECISIVE verdict that can outvote the LLM judge (a model-authored reversed contrast
    would invert every expectation). Tumor/tumour are normalised; tokens shorter than 4
    characters are ignored to avoid accidental matches.
    """
    if not contrast or not hypothesis_text:
        return False
    def norm(text: str) -> str:
        return re.sub(r"[^a-z ]", " ", str(text).lower().replace("tumour", "tumor"))
    text = norm(hypothesis_text)
    tokens = [t for t in norm(str(contrast[0])).split() if len(t) >= 4]
    return bool(tokens) and any(re.search(rf"\b{re.escape(t)}\b", text) for t in tokens)


def check_directions(expectations: list[dict[str, Any]], rows: list[dict[str, Any]], *,
                     fdr: float = FDR_DEFAULT, contrast: Optional[list] = None,
                     factor: str = "", source: str = "",
                     hypothesis_text: str = "") -> dict[str, Any]:
    """Adjudicate expectations against DE rows. Pure function; deterministic."""
    index: dict[str, dict[str, Any]] = {}
    for r in rows:
        for key in (r.get("symbol"), r.get("gene")):
            if key and key not in index:
                index[key] = r

    per_gene: list[dict[str, Any]] = []
    n_measured = n_significant = n_match = n_contradict = 0
    for exp in expectations:
        g = exp["gene"]
        row = index.get(g)
        entry: dict[str, Any] = {"gene": g, "expected": exp["expected"], "basis": exp["basis"],
                                 "found": row is not None}
        if row is None:
            entry["outcome"] = "not_in_data"
        else:
            n_measured += 1
            lfc, padj = row.get("log2fc"), row.get("padj")
            entry.update({"log2fc": lfc, "padj": padj})
            significant = padj is not None and padj <= fdr and lfc is not None
            entry["significant"] = bool(significant)
            if significant:
                n_significant += 1
            if not exp["expected"]:
                entry["outcome"] = "observed_only"
            elif not significant:
                entry["outcome"] = "not_significant"
            else:
                observed = "up" if lfc > 0 else "down"
                entry["observed"] = observed
                if observed == exp["expected"]:
                    entry["outcome"] = "match"
                    n_match += 1
                else:
                    entry["outcome"] = "contradict"
                    n_contradict += 1
        per_gene.append(entry)

    directional = [e for e in expectations if e["expected"]]
    if not expectations or not directional or n_measured == 0:
        verdict = "untested"
    elif n_match and n_contradict:
        verdict = "mixed"
    elif n_match:
        verdict = "supported"
    elif n_contradict:
        verdict = "refuted"
    else:
        verdict = "inconclusive"   # expectations measured, nothing significant

    # "Decisive" = every directional expectation was measured AND significant AND unanimous,
    # AND every direction came from the gene's own sentence/clause (a guessed global_cue must
    # never license an override), AND the contrast orientation is confirmed by the
    # hypothesis's own text (see _orientation_confirmed). Only a decisive check may override
    # a contradicting LLM verdict (analysis.judge).
    measured_dir = [pg for pg in per_gene
                    if pg["expected"] and pg.get("found")]
    orientation_ok = _orientation_confirmed(contrast, hypothesis_text)
    decisive = (bool(directional)
                and len(measured_dir) == len(directional)
                and all(pg.get("significant") for pg in measured_dir)
                and all(pg.get("basis") != "global_cue" for pg in measured_dir)
                and orientation_ok
                and verdict in ("supported", "refuted"))

    note = ("predicted directions read as numerator-vs-denominator of the stated "
            "contrast; direction extraction is cue-based from the hypothesis's own "
            "text (see per-gene basis) — never an LLM paraphrase")
    if not orientation_ok:
        note += ("; contrast orientation NOT confirmed by the hypothesis text, so this "
                 "check is advisory only (never decisive)")

    return {"verdict": verdict, "decisive": decisive,
            "orientation_confirmed": orientation_ok,
            "n_expected": len(expectations), "n_directional": len(directional),
            "n_measured": n_measured, "n_significant": n_significant,
            "n_match": n_match, "n_contradict": n_contradict,
            "fdr_threshold": fdr, "contrast": list(contrast or []), "factor": factor,
            "source": source, "per_gene": per_gene,
            "note": note}


def check_from_bundle(hyp: dict, req, bundle: dict[str, Any], *,
                      fdr: float = FDR_DEFAULT) -> dict[str, Any]:
    """Convenience wiring for demo_pipeline: hypothesis + requirements + executor bundle."""
    genes = list(getattr(req, "genes", None) or [])
    if not genes:
        try:
            from .requirements import extract_genes
            genes = extract_genes(hyp)
        except Exception:
            genes = []
    expectations = extract_expectations(hyp, genes)
    rows, source = rows_from_bundle(bundle or {})
    manifest = (bundle or {}).get("manifest") or {}
    spec = getattr(req, "analysis_spec", None) or {}
    contrast = manifest.get("contrast") or spec.get("contrast") or []
    factor = str(manifest.get("factor") or spec.get("factor") or "")
    hypothesis_text = " ".join([
        str(hyp.get("statement", "") or ""),
        str(hyp.get("discriminating_prediction", "") or ""),
        " ".join(str(p) for p in (hyp.get("predictions") or [])),
    ])
    return check_directions(expectations, rows, fdr=fdr, contrast=contrast,
                            factor=factor, source=source,
                            hypothesis_text=hypothesis_text)


__all__ = ["extract_expectations", "rows_from_bundle", "check_directions",
           "check_from_bundle", "FDR_DEFAULT"]
