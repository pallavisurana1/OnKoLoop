#!/usr/bin/env python3
"""Chunked paper-analysis producer for OnKoLoop.

Extracts claims from every section chunk, deduplicates them, then generates hypotheses
from the merged ledger. The output is consumable by ``onkoloop run --paper-analysis``.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import requests

from onko_loop.paper_extractor import extract_paper


def call_ollama(prompt: str, model: str, endpoint: str) -> str:
    response = requests.post(endpoint, json={
        "model": model, "prompt": prompt, "stream": False, "format": "json",
        "options": {"temperature": 0.1, "num_ctx": 16384, "num_predict": 5000},
    }, timeout=3600)
    response.raise_for_status()
    value = response.json().get("response", "")
    if not value:
        raise RuntimeError("Ollama returned an empty response")
    return value


def parse_json(text: str) -> Dict[str, Any]:
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model response must be a JSON object")
    return value


def chunk_context(document: Any, chars: int) -> List[str]:
    chunks: List[str] = []
    for section in document.sections:
        for start in range(0, len(section.text), chars):
            part = section.text[start:start + chars].strip()
            if part:
                chunks.append(
                    f"SECTION: {section.name}\nPAGES: {section.pages}\n{part}"
                )
    return chunks


def extract_claim_chunk(chunk: str, model: str, endpoint: str) -> List[dict]:
    prompt = f"""Extract every substantive scientific claim from this paper chunk.
Return JSON only with this shape:
{{"claims":[{{"id":"local","claim":"...","claim_type":"association|mechanism|causal_effect|biomarker|therapeutic_response|methodological|limitation","status":"finding|interpretation|proposal|limitation","scope":"...","entities":["..."],"direction":"...","excerpt":"...","source_pages":[1],"source_section":"results","caveat":"...","confidence":"high|medium|low"}}]}}
Never invent claims, numbers, entities, or mechanisms. Include findings, interpretations,
discussion proposals, and limitations; exclude generic background.

PAPER CHUNK:
{chunk}"""
    value = parse_json(call_ollama(prompt, model, endpoint))
    return [row for row in value.get("claims", []) if isinstance(row, dict)]


def deduplicate_claims(claims: List[dict]) -> List[dict]:
    output: List[dict] = []
    seen: set[str] = set()
    for row in claims:
        text = re.sub(r"\W+", " ", str(row.get("claim", "")).lower()).strip()
        if len(text) < 20 or text in seen:
            continue
        seen.add(text)
        row["id"] = f"C{len(output) + 1}"
        output.append(row)
    return output


def generate_hypotheses(claims: List[dict], model: str, endpoint: str, paired: bool) -> List[dict]:
    comparison = "Compare, reconcile, or distinguish the two source papers." if paired else ""
    prompt = f"""Generate 8-12 testable alternate biology hypotheses from this complete claim ledger.
Return JSON only with this shape:
{{"hypotheses":[{{"id":"H1","source_claim_ids":["P1-C1"],"source_claim_summary":"...","statement":"...","alternative_or_null":"...","mechanism":"...","scope":"...","shared_observation":"...","discriminating_prediction":"...","decisive_test":"...","controls":["..."],"readouts":["..."],"falsifying_result":"...","known_vs_speculative":"...","required_data_or_materials":["..."],"analysis_type":"...","confidence":"high|medium|low"}}]}}
Every hypothesis must cite valid claim IDs, separate source evidence from speculation, and include a falsifiable test. {comparison}

CLAIM LEDGER:
{json.dumps(claims, indent=2)}"""
    value = parse_json(call_ollama(prompt, model, endpoint))
    return [row for row in value.get("hypotheses", []) if isinstance(row, dict)]


def analyse(path: str, model: str, endpoint: str, chunk_chars: int) -> Dict[str, Any]:
    document = extract_paper(path)
    chunks = chunk_context(document, chunk_chars)
    claims: List[dict] = []
    for index, chunk in enumerate(chunks, 1):
        print(f"Extracting chunk {index}/{len(chunks)}...", flush=True)
        claims.extend(extract_claim_chunk(chunk, model, endpoint))
    claims = deduplicate_claims(claims)
    return {
        "paper": {
            "source": path, "title": document.title, "page_count": len(document.pages),
            "section_count": len(document.sections), "extraction_method": document.extraction_method,
            "warnings": document.warnings,
        },
        "claims": claims, "hypotheses": [],
        "model": {"provider": "ollama", "model": model, "temperature": 0.1,
                  "chunk_chars": chunk_chars, "n_chunks": len(chunks)},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", action="append", required=True)
    parser.add_argument("--model", default="qwen3:32b")
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-chars", type=int, default=12000)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/api/generate")
    args = parser.parse_args()
    artifacts = [analyse(path, args.model, args.endpoint, args.chunk_chars) for path in args.paper]
    claims: List[dict] = []
    for paper_index, artifact in enumerate(artifacts, 1):
        for claim in artifact["claims"]:
            claim["id"] = f"P{paper_index}-{claim['id']}"
            claims.append(claim)
    hypotheses = generate_hypotheses(
        claims, args.model, args.endpoint, paired=len(artifacts) == 2
    )
    output = {
        "paper": artifacts[0]["paper"] if len(artifacts) == 1 else {
            "paired": True, "papers": [artifact["paper"] for artifact in artifacts],
        },
        "claims": claims, "hypotheses": hypotheses,
        "model": artifacts[0]["model"],
        "quality_notes": [
            "Claims were extracted per section chunk and deduplicated lexically.",
            "Claims and hypotheses are model outputs requiring expert review.",
        ],
    }
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {args.output}; claims={len(claims)} hypotheses={len(hypotheses)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
