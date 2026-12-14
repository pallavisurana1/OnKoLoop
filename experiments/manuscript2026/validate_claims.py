#!/usr/bin/env python3
"""Biological validation of paper claims against databases and independent literature.

For every source claim in every finished hypothesis run, this checks the claim's genes/entities
against resources that are independent of the model:
  OptimusKG (local KG on Randi)   entity present; and a direct KG edge between two entities of the
                                  same claim (e.g. IDO1 -[ASSOCIATED_WITH]-> kynurenine pathway)
  Harmonizome (local store/API)   gene-attribute associations whose terms overlap the claim text
  Europe PMC                      the run's own literature check (supports / contradicts / mixed /
                                  insufficient) with PMIDs/URLs, recorded when the run had internet
  Semantic Scholar                related papers (context only; not counted as confirmation)

Each claim gets one status:
  confirmed     KG relation between claim entities, or independent literature 'supports'
  contradicted  independent literature 'contradicts'
  partial       entities found in KG/Harmonizome, or literature 'mixed'
  not_found     nothing found        (absence in a database is not evidence against a claim)

Database hits are priors about known biology; they do not validate a novel hypothesis.

  source experiments/hpc/paths.sh   # sets BIOEXEC_KG / BIOEXEC_HARMONIZOME
  python validate_claims.py [--results R] [--out T]       -> T/claim_validation.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import common

SYMBOL = re.compile(r"\b[A-Z][A-Z0-9-]{1,9}\b")
COMMON = {"THE", "AND", "FOR", "WITH", "FROM", "THIS", "THAT", "NOT", "WAS", "ARE", "PATIENTS", "CANCER",
          "MODEL", "PAPER", "DNA", "RNA", "USA", "OR", "CI", "HR", "OS", "PFS", "IHC", "FDR", "II", "III", "IV"}


def entities(claim: Dict[str, Any]) -> List[str]:
    found = [str(e).strip() for e in claim.get("entities") or [] if str(e).strip()]
    found += [t for t in SYMBOL.findall(str(claim.get("claim", ""))) if t not in COMMON]
    return [e for e in dict.fromkeys(found) if e.upper() not in COMMON][:12]


def load_backends():
    pipeline = common.REPO / "pipeline"
    if str(pipeline) not in sys.path:
        sys.path.insert(0, str(pipeline))
    kb = harm = None
    notes = []
    try:
        from biomedical_executor.coscientist.bioknowledge import load_kb
        kb = load_kb()
        if not kb.available():
            notes.append(f"OptimusKG unavailable ({getattr(kb, 'reason', 'BIOEXEC_KG not set?')})"); kb = None
    except Exception as exc:
        notes.append(f"OptimusKG import failed: {exc}")
    try:
        from biomedical_executor.coscientist.harmonizome import HarmonizomeStore
        harm = HarmonizomeStore()
        if not harm.available():
            notes.append("Harmonizome local store unavailable (set BIOEXEC_HARMONIZOME)"); harm = None
    except Exception as exc:
        notes.append(f"Harmonizome import failed: {exc}")
    return kb, harm, notes


def check_claim(claim: Dict[str, Any], kb, harm, cache: Dict[str, Any]) -> Dict[str, Any]:
    key = " ".join(str(claim.get("claim", "")).lower().split())
    if key in cache:
        return cache[key]
    ents = entities(claim)
    upper = {e.upper() for e in ents}
    kg_found, kg_edges = [], []
    if kb is not None:
        for e in ents:
            try:
                if kb.describe(e):
                    kg_found.append(e)
                for edge in kb.neighbors(e, limit=400):
                    other = edge.object if edge.subject.upper() == e.upper() else edge.subject
                    if other.upper() in upper and other.upper() != e.upper():
                        kg_edges.append(edge.render())
            except Exception:
                continue
    harm_rows = []
    if harm is not None and ents:
        try:
            rows = harm.query_genes(ents, limit_per_gene=4, concepts=str(claim.get("claim", "")), strict_concepts=True)
            harm_rows = [f"{r.get('gene', r.get('symbol', ''))}: {r.get('attribute', r.get('term', ''))} "
                         f"[{r.get('dataset', '')}]" for r in rows][:8]
        except Exception:
            pass
    lit = str(claim.get("literature_assessment") or "not assessed").lower()
    lit_records = claim.get("literature_records") or []
    lit_refs = [r.get("url") or r.get("source", "") for r in lit_records][:6]
    kg_edges = list(dict.fromkeys(kg_edges))[:8]
    if kg_edges or lit == "supports":
        status = "confirmed"
    elif lit == "contradicts":
        status = "contradicted"
    elif kg_found or harm_rows or lit == "mixed":
        status = "partial"
    else:
        status = "not_found"
    result = {"entities": ";".join(ents), "kg_entities_found": ";".join(kg_found), "n_kg_entities": len(kg_found),
              "kg_relations": " | ".join(kg_edges), "n_kg_relations": len(kg_edges),
              "harmonizome": " | ".join(harm_rows), "n_harmonizome": len(harm_rows),
              "literature_assessment": lit, "n_literature": len(lit_records), "literature_refs": " ".join(lit_refs),
              "literature_status": claim.get("literature_status", ""),
              "n_related_papers": len(claim.get("related_records") or []), "status": status}
    cache[key] = result
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results"); ap.add_argument("--out")
    args = ap.parse_args()
    results = common.results_root(args.results)
    out = Path(args.out) if args.out else results.parent / "tables"
    kb, harm, notes = load_backends()
    for n in notes:
        print(f"  note: {n}")
    rows, cache = [], {}
    for rec_path in sorted((results / "hypotheses").rglob("run_record.json")):
        rec = json.loads(rec_path.read_text())
        if rec.get("status") != "ok":
            continue
        ledger = json.loads((rec_path.parent / "hypotheses.json").read_text())["run_meta"].get("source_claim_ledger", [])
        for c in ledger:
            rows.append({"paper": rec["paper_stem"], "model": rec["model"]["key"], "rep": rec["rep"],
                         "claim_id": c.get("id"), "claim": c.get("claim"), "claim_type": c.get("claim_type"),
                         "excerpt_pages": ";".join(map(str, c.get("source_pages") or [])),
                         **check_claim(c, kb, harm, cache)})
    common.append_csv(out / "claim_validation.csv", rows)
    common.write_json(out / "claim_validation_meta.json", {
        "optimuskg": bool(kb), "harmonizome": bool(harm), "notes": notes,
        "BIOEXEC_KG": os.getenv("BIOEXEC_KG"), "BIOEXEC_HARMONIZOME": os.getenv("BIOEXEC_HARMONIZOME"),
        "n_claims": len(rows), "n_unique_claims": len(cache)})
    from collections import Counter
    print(f"claim_validation.csv: {len(rows)} claim rows ({len(cache)} unique) "
          f"status={dict(Counter(r['status'] for r in rows))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
