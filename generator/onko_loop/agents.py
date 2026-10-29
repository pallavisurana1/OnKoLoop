from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from .llm import BaseLLM, LLMError, extract_json
from .schemas import AgentRole, EvidenceItem, Hypothesis
from .web_search import openalex_search

SYSTEM = """You are a careful biology research-lab mentor/PI and domain expert.
You generate mechanistic, testable hypotheses from manuscripts and optional data.
Stay biology-focused. Do not hallucinate citations. Separate paper evidence from speculation.
Return compact JSON only when requested.
"""

HYPOTHESIS_PROMPT = """
Input mode: {mode}
Agent name: {agent_name}
Domain: {domain}
Perspective: {perspective}

Paper/context summary:
{paper_context}

Data summary, if provided:
{data_context}

Retrieved passages:
{passages}

Structured source-claim ledger (these are the paper claims that may be challenged, qualified,
or extended; cite their IDs rather than silently rewriting them):
{claim_ledger}

External concept notes, if internet is enabled:
{web_notes}

Task:
Generate up to {n} hypotheses. Each hypothesis must include:
- source_claim_ids: one or more claim IDs from the ledger
- source_claim_summary: faithful short statement of the paper claim being compared
- statement: a concise competing mechanistic or translational hypothesis not fully explored in the work
- alternative: a plausible alternative/null/confounder hypothesis
- mechanism: mechanistic rationale using your domain expertise
- claim_type: mechanistic | translational | integrated (use integrated when mechanism has a patient/biomarker/therapy consequence)
- scope: disease, cohort/population, model, assay, or condition to which this claim is limited;
  do not assume the paper is cancer-focused
- shared_observation: the observation that both the paper and competing explanation can explain
- null_confounder: a non-causal or technical/biological confounder explanation
- discriminating_prediction: ONE measurable result that separates the paper claim from the competing claim
- decisive_test: comparator, controls, readout, and result that would falsify this competing claim
- known_vs_speculative: what is directly in the paper versus the proposed inference
- predictions: 2-4 measurable predictions
- future_directions: 2-4 unexplored directions
- experiment_plan: 2-4 validation steps, with controls when possible
- assumptions: what must be true for the hypothesis to hold
- analysis_contract: a typed computational plan with kind, question, required_modalities,
  required_metadata, primary_outcome, controls, minimum_requirements, admissible_methods,
  resolution_limit, status, and rationale. Use status "not_ready" and empty modalities and
  methods when no valid computational test can be specified; never select a method merely
  because a word appears in the hypothesis.

Quality requirements:
- Be paper-specific. Use named genes, proteins, cell types, diseases, pathways, assays, cohorts, perturbations, or phenotypes from the supplied manuscript whenever available.
- Do not write generic placeholders such as "an upstream regulator" unless the manuscript actually supports that exact class of mechanism.
- Prioritize hypotheses that are new, adjacent, or alternative to the paper's claims rather than restating the abstract.
- Tie each mechanism to concrete manuscript evidence and then clearly mark the leap/speculation.
- Generate both mechanistic understanding and translational implications across the panel when the source allows it; do not force a therapeutic angle into a purely mechanistic paper.
- A hypothesis without a discriminator is not a hypothesis: it is commentary. Do not emit it.
- Before returning JSON, check that scope names at least two concrete words (cohort/model and
  condition/assay), discriminating_prediction is at least eight words, and decisive_test is at
  least ten words and names a comparator/control, readout, and falsifying result.
- Include the assigned source-claim ID exactly. Do not invent a claim ID or broaden the claim's
  cohort, model, phenotype, or assay.
- Make the validation plan realistic for biology: include controls, perturbations, readouts, and a falsifying result.
- If the input lacks enough information, say that in assumptions and make the hypothesis narrower rather than broader.
- Treat the source-claim ledger as a portfolio of scientific concepts, not a bag of keywords.
  Do not let every hypothesis collapse onto the same variant, gene, or assay.
- A variant identifier is evidence context, not the scientific question. For genetic studies,
  distinguish locus association, histotype/population specificity, regulatory mechanism, gene
  prioritization, and clinical implication. Use exact-rsID recurrence only when it is genuinely
  the appropriate test; LD-aware locus evidence and concept-level evidence may be required.
- Do not request controlled-access individual-level genotype data as if it were openly
  downloadable. Prefer compatible public summary statistics or summary-QTL resources and mark
  stronger individual-level tests as access-dependent.

Return JSON exactly as:
{{"hypotheses": [{{"source_claim_ids":["C1"], "source_claim_summary":"...", "statement":"...", "alternative":"...", "mechanism":"...", "claim_type":"integrated", "scope":"...", "shared_observation":"...", "null_confounder":"...", "discriminating_prediction":"...", "decisive_test":"...", "known_vs_speculative":"...", "predictions":[...], "future_directions":[...], "experiment_plan":[...], "assumptions":[...], "analysis_contract":{{"kind":"...", "question":"...", "required_modalities":[...], "required_metadata":[...], "primary_outcome":"...", "controls":[...], "minimum_requirements":[...], "admissible_methods":[...], "resolution_limit":"...", "status":"needs_data|not_ready", "rationale":"..."}}}}]}}
"""

CRITIC_PROMPT = """
You are a strict peer reviewer. Score this hypothesis for a biology paper.
Use 0.0 to 1.0 for each metric. Be conservative.

Hypothesis JSON:
{hypothesis}

Evidence snippets:
{evidence}

Return JSON exactly as:
{{"novelty":0.0, "feasibility":0.0, "support":0.0, "falsifiability":0.0, "specificity":0.0, "risk":0.0, "brief_review":"...", "rejection_risks":["..."]}}
"""

EVIDENCE_PROMPT = """
Classify whether each snippet SUPPORTS, CONTRADICTS, or is NEUTRAL for the hypothesis.
Hypothesis: {hypothesis}
Snippets:
{snippets}
Return JSON exactly as:
{{"items":[{{"idx":0, "label":"SUPPORT", "score":0.0, "rationale":"..."}}]}}
"""

REPAIR_PROMPT = """
The previous response did not produce valid hypothesis JSON. Convert the content below into valid JSON.
Preserve the source-claim link and all comparison-card fields. Do not invent paper findings,
entities, or measurements. If the content is unusable, return an empty hypotheses list.

Agent: {agent_name}
Domain: {domain}
Paper/context summary:
{paper_context}

Structured source-claim ledger, including any claim assigned to this agent:
{claim_ledger}

Previous response:
{raw_response}

Return JSON exactly in the complete comparison-card shape:
{{"hypotheses": [{{"source_claim_ids":["..."], "source_claim_summary":"...", "statement":"...",
"alternative":"...", "mechanism":"...", "claim_type":"mechanistic|translational|integrated",
"scope":"...", "shared_observation":"...", "null_confounder":"...",
"discriminating_prediction":"...", "decisive_test":"...", "known_vs_speculative":"...",
"predictions":[...], "future_directions":[...], "experiment_plan":[...], "assumptions":[...],
"analysis_contract":{{"kind":"...", "question":"...", "required_modalities":[...],
"required_metadata":[...], "primary_outcome":"...", "controls":[...],
"minimum_requirements":[...], "admissible_methods":[...], "resolution_limit":"...",
"status":"needs_data|not_ready", "rationale":"..."}}}}]}}
"""

AGENT_SELECTION_PROMPT = """
Read the manuscript/corpus context and choose the most relevant expert agents for hypothesis generation.
Do not simply pick the default panel. Select experts whose domain knowledge is needed for this specific paper.

Input mode: {mode}
Available expert catalog:
{catalog}

Paper/context summary:
{paper_context}

Data summary, if provided:
{data_context}

Selection requirements:
- Choose {min_agents} to {max_agents} agents.
- Include these agents if available: {always_include}
- Prefer biology/cancer/omics/clinical experts that match the actual paper content.
- Include biophysics or biochemistry only if structure, energetics, binding, enzymes, metabolites, or physical mechanism is central.
- Include a one-sentence rationale for each selected agent.

Return JSON exactly as:
{{"agents":[{{"name":"...", "domain":"...", "perspective":"...", "selection_rationale":"..."}}]}}
"""


def summarize_context(text: str, max_chars: int = 12000) -> str:
    return (text or "")[:max_chars]


def normalize_hypothesis_items(obj: Any, depth: int = 0, seen: set[str] | None = None) -> List[Dict[str, Any]]:
    if depth > 2:
        return []
    seen = seen or set()
    if isinstance(obj, dict):
        items = obj.get("hypotheses")
        if isinstance(items, list):
            return [x for x in items if isinstance(x, dict)]
        if all(k in obj for k in ["statement", "mechanism"]):
            return [obj]
        raw = obj.get("raw_response")
        if isinstance(raw, str):
            key = raw[:1000]
            if key in seen:
                return []
            seen.add(key)
            repaired = extract_json(raw)
            if repaired != obj:
                return normalize_hypothesis_items(repaired, depth + 1, seen)
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    return []


def record_llm_event(cfg: Dict[str, Any], event: Dict[str, Any]) -> None:
    if cfg.get("runtime", {}).get("save_raw_llm", True):
        cfg.setdefault("_raw_llm_events", []).append(event)


def infer_agent_roles(cfg: Dict[str, Any], llm: BaseLLM, mode: str, paper_context: str, data_context: str) -> List[AgentRole]:
    selector_cfg = cfg.get("agent_selection", {})
    if selector_cfg.get("mode", "fixed") != "auto":
        return [AgentRole(name=a["name"], domain=a["domain"], perspective=a["perspective"], mode=mode) for a in cfg["agents"]]

    catalog = cfg.get("agent_catalog") or cfg.get("agents", [])
    min_agents = int(selector_cfg.get("min_agents", 4))
    max_agents = int(selector_cfg.get("max_agents", 6))
    always_include = selector_cfg.get("always_include", [])
    prompt = AGENT_SELECTION_PROMPT.format(
        mode=mode,
        catalog=json.dumps(catalog, indent=2),
        paper_context=summarize_context(paper_context, 12000),
        data_context=summarize_context(data_context, 4000),
        min_agents=min_agents,
        max_agents=max_agents,
        always_include=", ".join(always_include),
    )
    selected: List[Dict[str, Any]] = []
    try:
        raw = llm.generate(prompt, system=SYSTEM, model_role="fast", json_mode=True)
        obj = extract_json(raw)
        if isinstance(obj, dict) and isinstance(obj.get("agents"), list):
            selected = [x for x in obj["agents"] if isinstance(x, dict)]
        record_llm_event(cfg, {
            "agent": "Agent Selector",
            "stage": "select_agents",
            "model_role": "fast",
            "parsed_items": len(selected),
            "raw_preview": str(raw)[:2000],
        })
    except Exception as e:
        record_llm_event(cfg, {
            "agent": "Agent Selector",
            "stage": "select_agents_error",
            "model_role": "fast",
            "parsed_items": 0,
            "raw_preview": f"{type(e).__name__}: {e}",
        })

    by_name = {a["name"]: a for a in catalog if isinstance(a, dict) and a.get("name")}
    selected_by_name = {a.get("name"): a for a in selected if a.get("name")}
    for name in always_include:
        if name in by_name and name not in selected_by_name:
            selected.append(by_name[name])
    if len(selected) < min_agents:
        for item in catalog:
            if item.get("name") not in {x.get("name") for x in selected}:
                selected.append(item)
            if len(selected) >= min_agents:
                break
    selected = selected[:max_agents]
    return [
        AgentRole(
            name=str(a.get("name", "Domain Expert")),
            domain=str(a.get("domain", "biology")),
            perspective=str(a.get("perspective") or a.get("selection_rationale") or "paper-specific biological hypothesis generation"),
            mode=mode,
        )
        for a in selected
    ]


def as_text_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict):
                out.append("; ".join(f"{k}: {v}" for k, v in item.items()))
            else:
                out.append(str(item))
        return [x.strip() for x in out if x and x.strip()]
    if isinstance(value, dict):
        return [f"{k}: {v}" for k, v in value.items()]
    text = str(value).strip()
    if not text:
        return []
    return [text]


class DomainExpertAgent:
    def __init__(self, role: AgentRole, llm: BaseLLM, cfg: Dict[str, Any]):
        self.role = role
        self.llm = llm
        self.cfg = cfg

    def propose(self, paper_context: str, data_context: str, retriever, internet: bool,
                claim_ledger: str = "[]", retrieval_query: str = "") -> List[Hypothesis]:
        seed_query = retrieval_query or f"{self.role.domain} {paper_context[:1200]} {data_context[:800]}"
        passages = retriever.search(seed_query, k=self.cfg["retrieval"]["top_k"]) if retriever else []
        web_notes = []
        if internet:
            try:
                web_notes = openalex_search(seed_query[:300], self.cfg["limits"]["max_web_results"])
            except Exception as e:
                web_notes = [{"title": "web lookup failed", "text": str(e), "url": ""}]
        prompt = HYPOTHESIS_PROMPT.format(
            mode=self.role.mode,
            agent_name=self.role.name,
            domain=self.role.domain,
            perspective=self.role.perspective,
            paper_context=summarize_context(paper_context),
            data_context=summarize_context(data_context, 6000),
            passages=json.dumps(passages, indent=2)[:12000],
            claim_ledger=claim_ledger,
            web_notes=json.dumps(web_notes, indent=2)[:6000],
            n=self.cfg["limits"]["max_hypotheses_per_agent"],
        )
        raw = self.llm.generate(prompt, system=SYSTEM, model_role="bio", json_mode=True)
        obj = extract_json(raw)
        items = normalize_hypothesis_items(obj)
        record_llm_event(self.cfg, {
            "agent": self.role.name,
            "stage": "propose",
            "model_role": "bio",
            "parsed_items": len(items),
            "raw_preview": str(raw)[:2000],
        })
        if not items:
            repair = REPAIR_PROMPT.format(
                agent_name=self.role.name,
                domain=self.role.domain,
                paper_context=summarize_context(paper_context, 9000),
                claim_ledger=claim_ledger,
                raw_response=str(raw)[:6000],
            )
            raw = self.llm.generate(repair, system=SYSTEM, model_role="bio", json_mode=True)
            obj = extract_json(raw)
            items = normalize_hypothesis_items(obj)
            record_llm_event(self.cfg, {
                "agent": self.role.name,
                "stage": "repair",
                "model_role": "bio",
                "parsed_items": len(items),
                "raw_preview": str(raw)[:2000],
            })
        if not items and isinstance(obj, dict) and isinstance(obj.get("raw_response"), str):
            fallback = text_hypothesis_fallback(obj["raw_response"])
            if fallback:
                fallback["parse_fallback"] = True
                items = [fallback]
                record_llm_event(self.cfg, {
                    "agent": self.role.name,
                    "stage": "text_fallback",
                    "model_role": "bio",
                    "note": ("hypothesis reconstructed from unstructured prose; "
                             "excluded from ranked output"),
                })
        out: List[Hypothesis] = []
        for h in items:
            statement = str(h.get("statement", "") or "").strip()
            mechanism = str(h.get("mechanism", "") or "").strip()
            if len(statement) < 20 or len(mechanism) < 20:
                continue
            # The prompt demands a discriminating prediction and decisive test; enforce it.
            # A card without them is commentary, and small models emit those most often.
            if not bool(h.get("parse_fallback")):
                if not str(h.get("discriminating_prediction", "") or "").strip() or \
                        not str(h.get("decisive_test", "") or "").strip():
                    record_llm_event(self.cfg, {
                        "agent": self.role.name,
                        "stage": "propose_gate",
                        "dropped": statement[:200],
                        "reason": "missing discriminating_prediction or decisive_test",
                    })
                    continue
            out.append(Hypothesis(
                parse_fallback=bool(h.get("parse_fallback")),
                agent=self.role.name,
                domain=self.role.domain,
                statement=statement,
                alternative=h.get("alternative", ""),
                mechanism=mechanism,
                predictions=as_text_list(h.get("predictions")),
                future_directions=as_text_list(h.get("future_directions")),
                experiment_plan=as_text_list(h.get("experiment_plan")),
                source_claim_ids=as_text_list(h.get("source_claim_ids")),
                source_claim_summary=str(h.get("source_claim_summary", "") or ""),
                claim_type=str(h.get("claim_type", "mechanistic") or "mechanistic"),
                scope=str(h.get("scope", "") or ""),
                shared_observation=str(h.get("shared_observation", "") or ""),
                null_confounder=str(h.get("null_confounder", h.get("alternative", "")) or ""),
                discriminating_prediction=str(h.get("discriminating_prediction", "") or ""),
                decisive_test=str(h.get("decisive_test", "") or ""),
                known_vs_speculative=str(h.get("known_vs_speculative", "") or ""),
                analysis_contract=(h.get("analysis_contract")
                                   if isinstance(h.get("analysis_contract"), dict) else {}),
                assumptions=as_text_list(h.get("assumptions")),
            ))
        return out

    def revise_failed_proposal(self, hypothesis: Hypothesis, issues: List[str],
                               assigned_claim_id: str | None) -> bool:
        """Ask the model for one auditable correction without relaxing the comparison gate."""
        prompt = f"""Revise this hypothesis card only to address the deterministic validation issues.
Do not invent paper findings, entities, or measurements. Preserve the scientific direction only
if it can be made testable from the supplied source claim. Keep the assigned source claim ID
exactly as given. If the proposal cannot be repaired without inventing evidence, return an empty
hypotheses list.

Assigned source claim ID: {assigned_claim_id or "none"}
Current proposal:
{json.dumps(hypothesis.to_dict(), indent=2)}

Validation issues to address:
{json.dumps(issues, indent=2)}

Requirements: scope must specify a concrete cohort/model and condition/assay in at least two
words; the discriminating prediction must be at least eight words and distinguish the competing
explanations; the decisive test must be at least ten words and state comparator/control, readout,
and a falsifying result. Preserve all known-versus-speculative boundaries. Return exactly one
complete hypothesis object in the standard JSON shape, or {{"hypotheses":[]}} if it cannot be
repaired faithfully.

Return JSON exactly as:
{{"hypotheses":[{{"source_claim_ids":["..."],"source_claim_summary":"...","statement":"...",
"alternative":"...","mechanism":"...","claim_type":"mechanistic|translational|integrated",
"scope":"...","shared_observation":"...","null_confounder":"...",
"discriminating_prediction":"...","decisive_test":"...","known_vs_speculative":"...",
"predictions":[],"future_directions":[],"experiment_plan":[],"assumptions":[],
"analysis_contract":{{}}}}]}}"""
        raw = self.llm.generate(prompt, system=SYSTEM, model_role="bio", json_mode=True)
        items = normalize_hypothesis_items(extract_json(raw))
        record_llm_event(self.cfg, {
            "agent": self.role.name,
            "stage": "comparison_revision",
            "model_role": "bio",
            "parsed_items": len(items),
            "initial_issues": issues,
            "raw_preview": str(raw)[:2000],
        })
        if len(items) != 1:
            return False

        item = items[0]
        fields = {
            "statement": str,
            "alternative": str,
            "mechanism": str,
            "source_claim_summary": str,
            "claim_type": str,
            "scope": str,
            "shared_observation": str,
            "null_confounder": str,
            "discriminating_prediction": str,
            "decisive_test": str,
            "known_vs_speculative": str,
        }
        for name, convert in fields.items():
            if name in item:
                setattr(hypothesis, name, convert(item[name] or "").strip())
        for name in ("predictions", "future_directions", "experiment_plan", "assumptions"):
            if name in item:
                setattr(hypothesis, name, as_text_list(item[name]))
        if isinstance(item.get("analysis_contract"), dict):
            hypothesis.analysis_contract = item["analysis_contract"]
        if "source_claim_ids" in item:
            hypothesis.source_claim_ids = as_text_list(item["source_claim_ids"])
        return True


def text_hypothesis_fallback(raw: str) -> Dict[str, Any] | None:
    text = " ".join(str(raw).split())
    if len(text) < 80:
        return None
    sentences = re.split(r"(?<=[.!?])\s+", text)
    statement = next((s for s in sentences if "hypothes" in s.lower()), sentences[0])
    mechanism = next((s for s in sentences if any(k in s.lower() for k in ["mechanism", "pathway", "because", "through", "via"])), text[:600])
    return {
        "statement": statement[:500],
        "alternative": "The model returned prose rather than structured JSON; review this hypothesis manually.",
        "mechanism": mechanism[:900],
        "predictions": [s[:300] for s in sentences[1:3] if s][:2],
        "future_directions": ["Manually review raw_llm_events.json for the full unstructured model response."],
        "experiment_plan": ["Convert the prose hypothesis into explicit perturbation, readout, and control experiments."],
        "assumptions": ["Fallback parser used because model did not return valid JSON."],
    }


class EvidenceAgent:
    def __init__(self, llm: BaseLLM, cfg: Dict[str, Any] | None = None):
        self.llm = llm
        self.cfg = cfg or {}

    def attach(self, h: Hypothesis, retriever, top_k: int = 8) -> Hypothesis:
        if not retriever:
            return h
        snippets = retriever.search(h.statement + " " + h.mechanism, k=top_k)
        # INDEPENDENT literature axis. The retriever above searches the paper's own
        # chunks, so on its own the Critic scores support/novelty against the very
        # source the hypothesis came from. Real PMID-bearing records break that
        # circularity. Off unless cfg["pubmed"]["enabled"] — the query itself is an
        # outbound transmission (see pubmed.py).
        from . import pubmed as PM
        if PM.enabled(self.cfg):
            n = int((self.cfg.get("pubmed") or {}).get("max_results", 5))
            try:
                # search_best screens out terms with zero records (a paper's own coinage
                # cannot be searched for) and backs off 5->4->3->2 terms. A naive AND of
                # every term returned nothing whenever one token was novel.
                lit, q = PM.search_best(h.statement, h.mechanism, max_results=n)
                snippets = snippets + lit
                h.rejection_risks.append(
                    f"Literature axis: {len(lit)} Europe PMC record(s) consulted "
                    f"[query: {q}]."
                    if lit else
                    f"Literature axis: no records; every candidate term was absent from "
                    f"the literature or the query was too narrow [tried: {q}].")
            except PM.PubMedError as e:
                # Loud, not silent: scoring "supported" with no literature when
                # literature was requested is the failure mode being removed.
                h.rejection_risks.append(f"Literature axis UNAVAILABLE: {e}")
        prompt_chars = int(self.cfg.get("runtime", {}).get("evidence_prompt_chars", 4500))
        prompt = EVIDENCE_PROMPT.format(hypothesis=h.statement, snippets=json.dumps(snippets, indent=2)[:prompt_chars])
        try:
            obj = extract_json(self.llm.generate(prompt, system=SYSTEM, model_role="fast", json_mode=True))
        except Exception as e:
            obj = {"items": []}
            h.rejection_risks.append(f"Evidence classifier failed; using retrieval-only labels: {type(e).__name__}: {e}")
        by_idx = {int(x.get("idx", -1)): x for x in obj.get("items", [])} if isinstance(obj, dict) else {}
        ev = []
        for i, snip in enumerate(snippets):
            scored = by_idx.get(i, {})
            ev.append(EvidenceItem(
                source=snip.get("source", ""),
                text=snip.get("text", ""),
                label=scored.get("label", "NEUTRAL"),
                score=float(scored.get("score", snip.get("retrieval_score", 0.0)) or 0.0),
                url=snip.get("url", ""),          # empty for paper chunks; set for PubMed
                provenance={
                    key: snip[key] for key in
                    ("source", "document_type", "section", "page_start", "page_end",
                     "figure_table_refs", "id")
                    if key in snip
                },
            ))
        h.evidence = ev
        return h


class CriticAgent:
    def __init__(self, llm: BaseLLM, cfg: Dict[str, Any]):
        self.llm = llm
        self.cfg = cfg

    _SCORE_KEYS = ("novelty", "feasibility", "support", "falsifiability", "specificity", "risk")

    @classmethod
    def _valid_scores(cls, obj: Any) -> bool:
        """A usable critic reply is a dict (not the raw_response sentinel) carrying at
        least one numeric score key. Anything else must route through critic_fallback
        rather than silently becoming six 0.0 scores."""
        if not isinstance(obj, dict) or "raw_response" in obj:
            return False
        for key in cls._SCORE_KEYS:
            try:
                float(obj.get(key))
                return True
            except (TypeError, ValueError):
                continue
        return False

    @staticmethod
    def _normalize_score(value: Any) -> tuple[float, bool]:
        """Clamp to [0,1]; rescale obvious 0-10 / 0-100 replies from small models.
        Returns (score, was_rescaled_or_clamped)."""
        try:
            v = float(value or 0.0)
        except (TypeError, ValueError):
            return 0.0, True
        adjusted = False
        if v > 1.0:
            adjusted = True
            if v <= 1.5:
                v = 1.0          # near-miss above the bound: clamp, don't rescale
            elif v <= 10.0:
                v = v / 10.0     # model used a 0-10 scale
            else:
                v = v / 100.0    # model used a percent scale
        if v < 0.0 or v > 1.0:
            adjusted = True
        return min(1.0, max(0.0, v)), adjusted

    def score(self, h: Hypothesis) -> Hypothesis:
        prompt_chars = int(self.cfg.get("runtime", {}).get("critic_prompt_chars", 6000))
        prompt = CRITIC_PROMPT.format(
            hypothesis=json.dumps(h.to_dict(), indent=2)[:prompt_chars],
            evidence=json.dumps([e.__dict__ for e in h.evidence], indent=2)[:prompt_chars],
        )
        try:
            obj = extract_json(self.llm.generate(prompt, system=SYSTEM, model_role="reasoning", json_mode=True))
            if not self._valid_scores(obj):
                # One bounded retry with an explicit JSON-only nudge; small models often
                # comply on the second attempt. Unusable output is a FAILURE, not zeros.
                nudge = (prompt + "\n\nYour previous reply was not usable. Respond with ONLY "
                         "a single JSON object containing numeric fields "
                         + ", ".join(self._SCORE_KEYS)
                         + " (each between 0 and 1), brief_review, and rejection_risks. "
                           "No prose, no markdown, no thinking tags.")
                obj = extract_json(self.llm.generate(nudge, system=SYSTEM, model_role="reasoning", json_mode=True))
            if not self._valid_scores(obj):
                raise LLMError("critic returned unparseable or non-numeric output twice")
        except Exception as e:
            # The heuristic fallback hardcodes every sub-score, so EVERY hypothesis collapses
            # to one of two possible overall scores (0.418 / 0.364 with the default weights).
            # That is indistinguishable from real scoring in the report, and it is why a run
            # whose critic model 404s produces a ranked list where nothing is actually ranked.
            # Default is now to FAIL: a scored hypothesis must have been scored.
            mode = str(self.cfg.get("runtime", {}).get("critic_fallback", "fail")).lower()
            if mode != "heuristic":
                raise LLMError(
                    f"Critic scoring failed and runtime.critic_fallback='fail': "
                    f"{type(e).__name__}: {e}\n"
                    f"  The heuristic fallback would give EVERY hypothesis the same score, "
                    f"so the ranking would be meaningless. Fix the critic model (check the "
                    f"'{self.cfg.get('models', {}).get('nemotron_reasoning') or self.cfg.get('models', {}).get('local_reasoning')}' "
                    f"tag against `ollama list`), or set runtime.critic_fallback='heuristic' "
                    f"to accept unscored output knowingly."
                ) from e
            h.critic_review = f"Critic scoring failed; heuristic fallback used: {type(e).__name__}: {e}"
            h.rejection_risks.append("Review scores are heuristic because model critic timed out or failed.")
            h.scores_are_heuristic = True
            h.novelty_score = 0.5
            h.feasibility_score = 0.5
            h.support_score = 0.5
            h.falsifiability_score = 0.6 if h.predictions and h.experiment_plan else 0.3
            h.specificity_score = 0.5
            h.risk_score = 0.5
            return self._overall(h)
        rescaled = []
        for key in self._SCORE_KEYS:
            value, adjusted = self._normalize_score(obj.get(key, 0.0))
            setattr(h, f"{key}_score", value)
            if adjusted:
                rescaled.append(key)
        if rescaled:
            h.rejection_risks.append(
                "Critic returned out-of-range scores for "
                f"{', '.join(rescaled)}; values were rescaled/clamped to [0,1].")
        h.critic_review = str(obj.get("brief_review", "") or "")
        prior_risks = list(h.rejection_risks)
        critic_risks = [str(x) for x in obj.get("rejection_risks", [])] if isinstance(obj.get("rejection_risks", []), list) else []
        h.rejection_risks = prior_risks + critic_risks
        return self._overall(h)

    def _overall(self, h: Hypothesis) -> Hypothesis:
        w = self.cfg["scoring_weights"]
        h.overall_score = round(
            w["novelty"] * h.novelty_score
            + w["feasibility"] * h.feasibility_score
            + w["support"] * h.support_score
            + w["falsifiability"] * h.falsifiability_score
            + w["specificity"] * h.specificity_score
            + w["risk_inverse"] * (1.0 - h.risk_score),
            4,
        )
        return h
