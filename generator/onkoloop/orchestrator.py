from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .agents import CriticAgent, DomainExpertAgent, EvidenceAgent, infer_agent_roles
from . import semantic_scholar
from .claim_ledger import (extract_claims, fact_check_claims, ledger_context, match_related_papers,
                           validate_comparison)
from .analysis_contract import build_contract
from .dataset_suitability import assess as assess_dataset
from .replication import plan as replication_plan
from .evidence_graph import build as build_evidence_graph
from .config import apply_model_profile, deep_update, load_config, public_api_enabled
from .judge import make_judge
from .llm import make_llm
from .loaders import chunk_text, combine_named_texts, read_datasets, split_sections
from .paper_extractor import extract_paper
from .paper_analysis import analysis_claims, analysis_context, load_paper_analysis, seed_context
from .knowledge_context import build_context as build_knowledge_context
from .report import write_outputs
from .reproduce import ReproductionRunner
from .retrieval import HybridRetriever, SentenceTransformerEmbedder
from .schemas import AgentRole, Hypothesis


class OnKoLoopRunner:
    def __init__(
        self,
        config_path: Optional[str] = None,
        model_profile: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.cfg = load_config(config_path)
        if config:
            deep_update(self.cfg, config)
            configured_profile = config.get("model_profile")
            if configured_profile and not model_profile:
                apply_model_profile(self.cfg, configured_profile)
        if model_profile:
            apply_model_profile(self.cfg, model_profile)
        self.llm = make_llm(self.cfg)

    def run(
        self,
        paper: Optional[str | Sequence[str]],
        data: Optional[str | Sequence[str]],
        out_dir: str,
        mode: Optional[str] = None,
        internet: Optional[bool] = None,
        workflow: str = "hypothesis",
        context_note: Optional[str] = None,
        paper_analysis: Optional[str | Sequence[str]] = None,
    ) -> Dict[str, str]:
        """`context_note` is caller-supplied structured context about the dataset the
        hypotheses will be TESTED on (schema-only inventory, cohort/contrast description,
        anchor-test outcome). It is appended to the data context every agent sees, so a
        paper-only generation for a paper+data run is no longer blind to the data it is
        generating for. It must never contain raw data values — callers pass schema and
        status only (the pipeline's inventory is schema-only by construction)."""
        started = time.perf_counter()
        # One runner instance may be reused in a sweep. Usage must belong to this
        # run only, not accumulate across previous papers.
        self.cfg["_raw_llm_events"] = []
        self.cfg["_llm_usage"] = []
        self.cfg["_related_papers"] = []
        self.cfg["_public_api_events"] = []
        if workflow not in {"hypothesis", "reproduce", "full"}:
            raise ValueError("workflow must be hypothesis, reproduce, or full")
        mode = mode or self.cfg.get("mode", "paper_data")
        internet = self.cfg.get("internet", True) if internet is None else internet
        self.cfg["_internet_enabled"] = bool(internet)
        internet = public_api_enabled(self.cfg)
        if mode not in {"paper_only", "data_only", "paper_data"}:
            raise ValueError("mode must be paper_only, data_only, or paper_data")
        if mode in {"paper_only", "paper_data"} and not paper and not paper_analysis:
            raise ValueError("paper path required for paper_only/paper_data")
        if mode in {"data_only", "paper_data"} and not data:
            raise ValueError("data path required for data_only/paper_data")

        judge_llm, judge_metadata = make_judge(self.cfg, self.llm)
        self.cfg["_judge_metadata"] = judge_metadata
        if judge_metadata.get("provider") != "mock":
            print(f"[JUDGE] {judge_metadata['provider']}/{judge_metadata['model']} "
                  f"(distinct from generators: {judge_metadata['distinct_from_generators']})", flush=True)

        analysis_paths = []
        if paper_analysis:
            analysis_paths = [paper_analysis] if isinstance(paper_analysis, str) else list(paper_analysis)
            if len(analysis_paths) > 2:
                raise ValueError("paper_analysis accepts at most two pre-extracted paper JSON files")
        analysis_payloads = [
            load_paper_analysis(path, index)
            for index, path in enumerate(analysis_paths, start=1)
        ]
        paper_paths = []
        if paper and mode in {"paper_only", "paper_data"}:
            from .loaders import expand_inputs
            paper_paths = expand_inputs(paper, {".pdf", ".txt", ".md"})
        paper_documents = {str(path): extract_paper(str(path)) for path in paper_paths}
        paper_items = {path: document.text for path, document in paper_documents.items()}
        data_items = read_datasets(data) if data and mode in {"data_only", "paper_data"} else {}
        if mode in {"paper_only", "paper_data"} and not paper_items and not analysis_payloads:
            raise ValueError("no readable paper files found")
        if mode in {"data_only", "paper_data"} and not data_items:
            raise ValueError("no readable data files found")

        analysis_text = analysis_context(analysis_payloads) if analysis_payloads else ""
        paper_text = combine_named_texts(paper_items, max_chars_per_item=50000)
        if analysis_text:
            paper_text = f"{paper_text}\n\n{analysis_text}" if paper_text else analysis_text
        data_text = combine_named_texts(data_items, max_chars_per_item=20000)
        if context_note:
            note = ("=== TARGET DATASET CONTEXT (schema/status supplied by the caller; "
                    "hypotheses must be decidable on THIS dataset) ===\n"
                    + str(context_note).strip()[:12000])
            data_text = f"{data_text}\n\n{note}" if data_text else note
        structured_context = "\n\n".join(
            f"## SOURCE: {Path(path).name}\n{document.model_context(max_chars=50000)}"
            for path, document in paper_documents.items()
        )
        if analysis_text:
            structured_context = f"{structured_context}\n\n{analysis_text}".strip()
        sections = split_sections(structured_context) if structured_context else {}
        runtime_cfg = self.cfg.get("runtime", {})
        paper_context_chars = int(runtime_cfg.get("paper_context_chars", 16000))
        section_budget = max(2500, paper_context_chars // max(1, len(sections) or 1))
        paper_context = json.dumps({k: v[:section_budget] for k, v in sections.items()}, indent=2)[:paper_context_chars] if sections else ""

        chunks = []
        for path, text in paper_items.items():
            chunks.extend({**chunk, "source_kind": "paper"} for chunk in chunk_text(
                text, self.cfg["retrieval"]["chunk_words"], self.cfg["retrieval"]["overlap_words"],
                source=Path(path).name))
        for path, text in data_items.items():
            chunks.extend({**chunk, "source_kind": "data"} for chunk in chunk_text(
                text, self.cfg["retrieval"]["chunk_words"], self.cfg["retrieval"]["overlap_words"],
                source=Path(path).name))
        retrieval_cfg = self.cfg.get("retrieval", {})
        embedding_backend = SentenceTransformerEmbedder.from_config(retrieval_cfg)
        retriever = HybridRetriever(
            chunks,
            self.llm,
            embedding_backend=embedding_backend,
            fusion=str(retrieval_cfg.get("fusion", "rrf")),
            rrf_k=int(retrieval_cfg.get("rrf_k", 60)),
        )
        input_diagnostics = {
            "paper_characters": {path: len(text) for path, text in paper_items.items()},
            "data_characters": {path: len(text) for path, text in data_items.items()},
            "n_retrieval_chunks": len(chunks),
            "paper_context_characters": len(paper_context),
            "context_note_characters": len(str(context_note)) if context_note else 0,
            "paper_extractions": [
                {
                    "path": path,
                    "title": document.title,
                    "pages": len(document.pages),
                    "sections": [section.name for section in document.sections],
                    "extraction_method": document.extraction_method,
                    "warnings": document.warnings,
                }
                for path, document in paper_documents.items()
            ],
            "paper_analysis_inputs": [
                {
                    "path": payload.get("_analysis_path"),
                    "paper_index": payload.get("_paper_index"),
                    "title": (payload.get("paper") or {}).get("title", ""),
                    "page_count": (payload.get("paper") or {}).get("page_count"),
                    "n_claims": len(payload.get("claims", []) or []),
                    "n_hypothesis_seeds": len(payload.get("hypotheses", []) or []),
                    "model": payload.get("model", {}),
                }
                for payload in analysis_payloads
            ],
        }

        if workflow in {"reproduce", "full"}:
            if not data_items:
                raise ValueError("data path required for workflow=reproduce/full because scripts run on original data")
            repro_dir = str(Path(out_dir) / "reproduction") if workflow == "full" else out_dir
            repro_paths = ReproductionRunner(self.llm, self.cfg).run(
                paper_context=paper_context or paper_text,
                data_items={path: read_datasets([path])[path] for path in data_items},
                out_dir=repro_dir,
            )
            if workflow == "reproduce":
                return repro_paths

        # The source claim ledger is created once, then supplied to every domain agent.
        # It makes alternatives comparable with the paper rather than merely text-related.
        if analysis_payloads:
            source_claims = [claim for payload in analysis_payloads for claim in analysis_claims(payload)]
        else:
            source_claims = extract_claims(paper_context or paper_text, llm=self.llm, cfg=self.cfg) if paper_text else []
        self.cfg["_source_papers"] = [
            {"title": doc.title, "doi": next(iter(re.findall(r"\bdoi:\s*(10\.\d{4,9}/[^\s]+)", doc.pages[0].text, flags=re.I)), "").rstrip(".,;")}
            for doc in paper_documents.values() if doc.pages
        ]
        self.cfg["_source_papers"] += [p.get("paper", {}) for p in analysis_payloads]
        # Public lookups use the same effective configuration as the pipeline allowlist.
        source_claims = fact_check_claims(source_claims, self.cfg, llm=self.llm) if source_claims else source_claims
        # Related papers Semantic Scholar recommends next to the source paper. They are matched to
        # each claim here and to each competing card later (EvidenceAgent). Context only.
        related_info: Dict[str, Any] = {"status": "disabled_by_config_or_offline"}
        if semantic_scholar.enabled(self.cfg) and self.cfg.get("provider") != "mock":
            seeds = [source for source in self.cfg.get("_source_papers", []) if str(source.get("title", "")).strip()]
            related_papers, related_info = semantic_scholar.related_for_titles(
                self.cfg, [source["title"] for source in seeds],
                dois=[str(source.get("doi", "")) for source in seeds])
            self.cfg["_related_papers"] = related_papers
            if related_papers and source_claims:
                source_claims = match_related_papers(source_claims, related_papers, self.cfg, llm=self.llm)
        input_diagnostics["related_papers"] = related_info
        claim_context = ledger_context(source_claims)
        knowledge_context = build_knowledge_context(source_claims, allow_online=public_api_enabled(self.cfg, "harmonizome"))
        knowledge_prompt = knowledge_context.get("prompt", "")
        input_diagnostics["knowledge_context"] = {
            "available": knowledge_context.get("available", {}),
            "entities": knowledge_context.get("entities", []),
            "n_optimuskg_rows": len(knowledge_context.get("optimuskg", [])),
            "n_harmonizome_rows": len(knowledge_context.get("harmonizome", [])),
            "n_biomni_lake_hits": len(knowledge_context.get("biomni_lake", [])),
            "warnings": knowledge_context.get("warnings", []),
        }

        roles = infer_agent_roles(self.cfg, self.llm, mode, paper_context, data_text)
        evidence_agent = EvidenceAgent(self.llm, self.cfg)
        critic = CriticAgent(judge_llm, self.cfg)
        all_h: List[Hypothesis] = []
        covered_claim_ids: set[str] = set()
        # Assign claims deterministically instead of merely asking the model to diversify.
        # Findings with concrete entities are prioritised; each agent is independently checked
        # against its assignment.  We never rewrite a model's claim IDs after generation.
        status_rank = {"finding": 0, "interpretation": 1, "proposal": 2,
                       "limitation": 3, "fallback_excerpt": 4}
        assigned_claims = sorted(
            source_claims,
            key=lambda c: (status_rank.get(c.status.lower(), 5), -len(c.entities), -len(c.claim)),
        )
        for role_index, role in enumerate(roles):
            expert = DomainExpertAgent(role, self.llm, self.cfg)
            role_claim_context = claim_context
            if knowledge_prompt:
                role_claim_context += "\n\n" + knowledge_prompt
            if analysis_payloads:
                role_claim_context += (
                    "\n\nPRE-EXTRACTED HYPOTHESIS SEEDS (use as proposals to critique, "
                    "not as established facts):\n" + seed_context(analysis_payloads)
                )
                if len(analysis_payloads) == 2:
                    role_claim_context += (
                        "\n\nPAIRED-PAPER REQUIREMENT: compare the two source papers. "
                        "Prefer hypotheses that explain a shared observation, reconcile "
                        "a disagreement, or identify a decisive experiment separating "
                        "the papers' claims. Every proposal must remain linked to valid "
                        "P1-* or P2-* claim IDs."
                    )
            assigned_claim = (assigned_claims[role_index % len(assigned_claims)]
                              if assigned_claims else None)
            if assigned_claim is not None:
                role_claim_context += (
                    "\n\nASSIGNED SOURCE CLAIM FOR THIS AGENT: "
                    f"{assigned_claim.id}: {assigned_claim.claim}\n"
                    "Your proposal must directly compare an alternative explanation for this "
                    f"claim and must include {assigned_claim.id} in source_claim_ids."
                )
            if covered_claim_ids:
                role_claim_context += ("\n\nCLAIMS ALREADY COVERED BY EARLIER AGENTS: "
                                       + ", ".join(sorted(covered_claim_ids))
                                       + ". Prefer a different substantive source claim when "
                                         "your expertise can address one faithfully.")
            proposals = expert.propose(paper_context=paper_context, data_context=data_text, retriever=retriever,
                                       internet=internet, claim_ledger=role_claim_context)
            for h in proposals:
                # Models trained on the standalone artifact may return local IDs such as
                # ``C1`` instead of the paired namespace. Resolve only against the claim
                # assigned to this agent; never guess across two papers.
                if assigned_claim is not None:
                    local_id = assigned_claim.id.split("-", 1)[-1]
                    h.source_claim_ids = [
                        assigned_claim.id if str(claim_id) == local_id else str(claim_id)
                        for claim_id in h.source_claim_ids
                    ]
                covered_claim_ids.update(str(cid) for cid in h.source_claim_ids if str(cid))
                h.comparison_validation = validate_comparison(h, source_claims)
                if (assigned_claim is not None
                        and assigned_claim.id not in h.comparison_validation["valid_source_claim_ids"]):
                    issue = ("[FATAL] Proposal did not address its assigned source claim "
                             f"{assigned_claim.id}; model returned "
                             f"{h.comparison_validation['valid_source_claim_ids'] or 'no valid claim IDs'}.")
                    h.comparison_validation["issues"].append(issue)
                    h.comparison_validation["issue_count"] += 1
                    h.comparison_validation["fatal"] = True
                    h.comparison_validation["passed"] = False
                if assigned_claim is not None:
                    h.comparison_validation["assigned_source_claim_id"] = assigned_claim.id
                if not h.comparison_validation["passed"]:
                    h.rejection_risks.extend(h.comparison_validation["issues"])
                h.analysis_contract = build_contract(h).to_dict()
                h.dataset_suitability = assess_dataset(h.analysis_contract, data_text, llm=self.llm)
                h.replication_plan = replication_plan(h.analysis_contract, h.dataset_suitability)
                evidence_agent.attach(h, retriever, top_k=self.cfg["retrieval"]["top_k"])
                critic.score(h)
                all_h.append(h)
        from .report import is_rejected
        n_rejected = sum(1 for h in all_h if is_rejected(h))
        if n_rejected:
            print(f"[GATE] {n_rejected}/{len(all_h)} proposals failed the comparison gate "
                  f"fatally or came from the parse fallback; they will appear only in the "
                  f"audit section, never the ranked list.", flush=True)
        if not all_h or n_rejected == len(all_h):
            hyp_out_dir = str(Path(out_dir) / "hypothesis") if workflow == "full" else out_dir
            failure_dir = Path(hyp_out_dir)
            failure_dir.mkdir(parents=True, exist_ok=True)
            (failure_dir / "run_failure.json").write_text(json.dumps({
                "error": ("No valid hypotheses were generated."
                          if not all_h else
                          "Every generated hypothesis failed the comparison gate fatally or "
                          "was reconstructed from unparseable model output."),
                "n_generated": len(all_h),
                "n_rejected_fatal_or_fallback": n_rejected,
                "input_diagnostics": input_diagnostics,
                "paper_analysis_inputs": input_diagnostics["paper_analysis_inputs"],
                "raw_llm_events": self.cfg.get("_raw_llm_events", []),
                "hint": "Check whether the PDF extracted meaningful text and whether model responses contain valid hypothesis content.",
            }, indent=2))
            raise RuntimeError(
                "No rankable hypotheses were generated (the model returned malformed JSON or "
                "every card failed the comparison gate). "
                f"Diagnostics written to {failure_dir / 'run_failure.json'}."
            )

        usage = self.cfg.get("_llm_usage", [])
        prompt_tokens = sum(int(x.get("prompt_tokens") or 0) for x in usage)
        completion_tokens = sum(int(x.get("completion_tokens") or 0) for x in usage)
        source_claim_ids = {c.id for c in source_claims}
        linked_claim_ids = {str(cid) for h in all_h for cid in h.source_claim_ids
                            if str(cid) in source_claim_ids}
        meta = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "provider": self.cfg.get("provider"),
            "internet": internet,
            "public_api_status": {
                "europe_pmc": {
                    "enabled": public_api_enabled(self.cfg, "pubmed"),
                    "claims_checked": sum(c.literature_status not in {"not_requested", "not requested", "disabled_by_config_or_offline"} for c in source_claims),
                    "claim_statuses": {c.id: c.literature_status for c in source_claims},
                    "hypothesis_lookups": [event for event in self.cfg.get("_public_api_events", []) if event.get("service") == "europe_pmc"],
                },
                "semantic_scholar": {"enabled": semantic_scholar.enabled(self.cfg), "status": related_info.get("status")},
                "harmonizome": {
                    "enabled": public_api_enabled(self.cfg, "harmonizome"),
                    "n_records": len(knowledge_context.get("harmonizome", [])),
                    "warnings": [warning for warning in knowledge_context.get("warnings", []) if "Harmonizome" in warning],
                },
                "openalex": {"enabled": internet, "lookups": [event for event in self.cfg.get("_public_api_events", []) if event.get("service") == "openalex"]},
            },
            "mode": mode,
            "papers": list(paper_items.keys()),
            "data": list(data_items.keys()),
            "input_diagnostics": input_diagnostics,
            "paper_analysis_inputs": input_diagnostics["paper_analysis_inputs"],
            "models": self.cfg.get("models", {}),
            "model_profile": self.cfg.get("model_profile"),
            "judge": judge_metadata,
            "agents": [r.__dict__ for r in roles],
            "source_claim_ledger": [c.to_dict() for c in source_claims],
            "claim_portfolio": {
                "n_source_claims": len(source_claim_ids),
                "n_claims_with_hypotheses": len(linked_claim_ids),
                "coverage_rate": (round(len(linked_claim_ids) / len(source_claim_ids), 4)
                                  if source_claim_ids else 0.0),
                "covered_claim_ids": sorted(linked_claim_ids),
                "uncovered_claim_ids": sorted(source_claim_ids - linked_claim_ids),
                "interpretation": ("coverage of paper concepts by generated hypotheses; "
                                   "not evidence that the claims were validated"),
            },
            "related_papers": {
                **related_info,
                "records": [{"source": r.get("source", ""), "url": r.get("url", ""), "year": r.get("year", ""),
                             "has_abstract": r.get("has_abstract", False)}
                            for r in self.cfg.get("_related_papers", [])],
            },
            "evidence_graph": build_evidence_graph(source_claims, all_h),
            "raw_llm_events": self.cfg.get("_raw_llm_events", []),
            "execution_metrics": {
                "wall_seconds": round(time.perf_counter() - started, 3),
                "llm_calls": len(usage),
                "generation_calls": sum(x.get("kind") == "generate" for x in usage),
                "embedding_calls": sum(x.get("kind") == "embed" for x in usage),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_reported_tokens": (
                    prompt_tokens + completion_tokens
                    if any(x.get("prompt_tokens") is not None or
                           x.get("completion_tokens") is not None for x in usage) else None),
                "usage_scope": "generator only; excludes downstream executor and judge",
                "generation_usage_complete": all(
                    x.get("prompt_tokens") is not None and x.get("completion_tokens") is not None
                    for x in usage if x.get("kind") == "generate"),
                "llm_usage": usage,
            },
        }
        hyp_out_dir = str(Path(out_dir) / "hypothesis") if workflow == "full" else out_dir
        hyp_paths = write_outputs(hyp_out_dir, all_h, meta)
        if workflow == "full":
            return {f"reproduction_{k}": v for k, v in repro_paths.items()} | {f"hypothesis_{k}": v for k, v in hyp_paths.items()}
        return hyp_paths
