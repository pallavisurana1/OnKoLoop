from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .agents import CriticAgent, DomainExpertAgent, EvidenceAgent, infer_agent_roles
from .claim_ledger import (
    extract_claims, fact_check_claims, ledger_context, locate_claim_evidence,
    validate_comparison,
)
from .analysis_contract import build_contract
from .dataset_suitability import assess as assess_dataset
from .replication import plan as replication_plan
from .evidence_graph import build as build_evidence_graph
from .config import apply_model_profile, load_config
from .llm import make_llm
from .loaders import (
    chunk_text, combine_named_texts, expand_inputs, read_datasets, read_papers,
    read_paper_pages, read_supplement_table_chunks, split_sections,
)
from .report import write_outputs
from .reproduce import ReproductionRunner
from .retrieval import HybridRetriever
from .schemas import AgentRole, Hypothesis


def _validate_assigned_claim(hypothesis: Hypothesis, assigned_claim: Any) -> None:
    if assigned_claim is None:
        return
    validation = hypothesis.comparison_validation
    if assigned_claim.id in validation["valid_source_claim_ids"]:
        return
    returned = validation["valid_source_claim_ids"] or "no valid claim IDs"
    issue = (
        "[FATAL] Proposal did not address its assigned source claim "
        f"{assigned_claim.id}; model returned {returned}."
    )
    validation["issues"].append(issue)
    validation["issue_count"] += 1
    validation["fatal"] = True
    validation["passed"] = False


class OnKoLoopRunner:
    def __init__(self, config_path: Optional[str] = None, model_profile: Optional[str] = None):
        self.cfg = load_config(config_path)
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
        supplement: Optional[str | Sequence[str]] = None,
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
        if workflow not in {"hypothesis", "reproduce", "full"}:
            raise ValueError("workflow must be hypothesis, reproduce, or full")
        mode = mode or self.cfg.get("mode", "paper_data")
        internet = self.cfg.get("internet", False) if internet is None else internet
        if mode not in {"paper_only", "data_only", "paper_data"}:
            raise ValueError("mode must be paper_only, data_only, or paper_data")
        if mode in {"paper_only", "paper_data"} and not paper:
            raise ValueError("paper path required for paper_only/paper_data")
        if mode in {"data_only", "paper_data"} and not data:
            raise ValueError("data path required for data_only/paper_data")

        paper_items = read_papers(paper) if paper and mode in {"paper_only", "paper_data"} else {}
        supplement_items = read_papers(supplement) if supplement and mode in {"paper_only", "paper_data"} else {}
        supplement_paths = (
            expand_inputs(supplement, {".pdf", ".txt", ".md", ".xlsx", ".xlsm", ".csv", ".tsv"})
            if supplement and mode in {"paper_only", "paper_data"} else []
        )
        unsupported_supplements = [
            str(path) for path in supplement_paths
            if path.suffix.lower() not in {".pdf", ".txt", ".md", ".xlsx", ".xlsm", ".csv", ".tsv"}
        ]
        if unsupported_supplements:
            raise ValueError("Unsupported supplementary file type: " + ", ".join(unsupported_supplements))
        supplement_table_chunks, supplement_tables = read_supplement_table_chunks(supplement_paths)
        data_items = read_datasets(data) if data and mode in {"data_only", "paper_data"} else {}
        if mode in {"paper_only", "paper_data"} and not paper_items:
            raise ValueError("no readable paper files found")
        if mode in {"data_only", "paper_data"} and not data_items:
            raise ValueError("no readable data files found")

        paper_text = combine_named_texts(paper_items, max_chars_per_item=50000)
        supplement_text = combine_named_texts(supplement_items, max_chars_per_item=50000)
        all_paper_text = "\n\n".join(x for x in (paper_text, supplement_text) if x)
        data_text = combine_named_texts(data_items, max_chars_per_item=20000)
        if context_note:
            note = ("=== TARGET DATASET CONTEXT (schema/status supplied by the caller; "
                    "hypotheses must be decidable on THIS dataset) ===\n"
                    + str(context_note).strip()[:12000])
            data_text = f"{data_text}\n\n{note}" if data_text else note
        sections = split_sections(all_paper_text) if all_paper_text else {}
        runtime_cfg = self.cfg.get("runtime", {})
        paper_context_chars = int(runtime_cfg.get("paper_context_chars", 16000))
        section_budget = max(300, paper_context_chars // max(1, len(sections) or 1))
        section_context = {}
        for name, body in sections.items():
            if len(body) <= section_budget:
                section_context[name] = body
            else:
                head = int(section_budget * 0.65)
                tail = max(0, section_budget - head)
                section_context[name] = (
                    body[:head] + "\n[... middle omitted; retrieve source passages for detail ...]\n"
                    + (body[-tail:] if tail else "")
                )
        paper_context = json.dumps(section_context, indent=2)[:paper_context_chars] if sections else ""

        chunks = []
        strategy = str(self.cfg.get("retrieval", {}).get("chunking_strategy", "section"))
        for path, text in paper_items.items():
            pages = read_paper_pages(path)
            chunks.extend(chunk_text(text, self.cfg["retrieval"]["chunk_words"],
                                     self.cfg["retrieval"]["overlap_words"], source=Path(path).name,
                                     strategy=strategy, pages=pages, document_type="paper"))
        for path, text in supplement_items.items():
            pages = read_paper_pages(path)
            chunks.extend(chunk_text(text, self.cfg["retrieval"]["chunk_words"],
                                     self.cfg["retrieval"]["overlap_words"], source=Path(path).name,
                                     strategy=strategy, pages=pages, document_type="supplement"))
        chunks.extend(supplement_table_chunks)
        for path, text in data_items.items():
            chunks.extend(chunk_text(text, self.cfg["retrieval"]["chunk_words"], self.cfg["retrieval"]["overlap_words"], source=Path(path).name))
        retriever = HybridRetriever(chunks, self.llm)
        supplementary_reference_terms = ("supplementary", "supplemental", "additional file",
                                         "table s", "figure s")
        input_diagnostics = {
            "paper_characters": {path: len(text) for path, text in paper_items.items()},
            "supplement_characters": {path: len(text) for path, text in supplement_items.items()},
            "supplement_supplied": bool(supplement_paths),
            "supplement_referenced_but_missing": (
                not bool(supplement_paths)
                and any(term in paper_text.lower() for term in supplementary_reference_terms)
            ),
            "supplement_tables": supplement_tables,
            "supplement_table_chunks": len(supplement_table_chunks),
            "data_characters": {path: len(text) for path, text in data_items.items()},
            "n_retrieval_chunks": len(chunks),
            "paper_context_characters": len(paper_context),
            "context_note_characters": len(str(context_note)) if context_note else 0,
            "chunking_strategy": strategy,
            "n_paper_chunks": sum(c.get("document_type") == "paper" for c in chunks),
            "n_supplement_chunks": sum(
                c.get("document_type") in {"supplement", "supplement_table"} for c in chunks
            ),
            "n_supplement_table_chunks": len(supplement_table_chunks),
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
        source_claims = extract_claims(
            paper_context or all_paper_text, llm=self.llm, cfg=self.cfg,
            fallback_text="\n\n".join(paper_items.values()),
        ) if all_paper_text else []
        locate_claim_evidence(source_claims, chunks)
        # Europe PMC is separately opt-in through ``pubmed.enabled``.  Unlike the general
        # ``internet`` switch (OpenAlex concept notes), this setting is explicit in audited
        # configs and is handled by the generator network allowlist in the pipeline bridge.
        source_claims = fact_check_claims(source_claims, self.cfg, llm=self.llm) if source_claims else source_claims
        claim_context = ledger_context(source_claims)

        roles = infer_agent_roles(self.cfg, self.llm, mode, paper_context, data_text)
        evidence_agent = EvidenceAgent(self.llm, self.cfg)
        critic = CriticAgent(self.llm, self.cfg)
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
            assigned_claim = (assigned_claims[role_index % len(assigned_claims)]
                              if assigned_claims else None)
            if assigned_claim is not None:
                role_claim_context += (
                    "\n\nASSIGNED SOURCE CLAIM FOR THIS AGENT: "
                    f"{assigned_claim.id}: {assigned_claim.claim}\n"
                    "Your proposal must directly compare an alternative explanation for this "
                    f"claim and must include {assigned_claim.id} in source_claim_ids."
                )
            retrieval_query = ""
            if assigned_claim is not None:
                retrieval_query = " ".join([
                    role.domain, assigned_claim.claim, assigned_claim.scope,
                    " ".join(assigned_claim.entities), assigned_claim.excerpt,
                ])
            if covered_claim_ids:
                role_claim_context += ("\n\nCLAIMS ALREADY COVERED BY EARLIER AGENTS: "
                                       + ", ".join(sorted(covered_claim_ids))
                                       + ". Prefer a different substantive source claim when "
                                         "your expertise can address one faithfully.")
            proposals = expert.propose(paper_context=paper_context, data_context=data_text, retriever=retriever,
                                       internet=internet, claim_ledger=role_claim_context,
                                       retrieval_query=retrieval_query)
            for h in proposals:
                h.comparison_validation = validate_comparison(h, source_claims)
                _validate_assigned_claim(h, assigned_claim)
                if not h.comparison_validation["passed"]:
                    initial_issues = list(h.comparison_validation["issues"])
                    if expert.revise_failed_proposal(
                            h, initial_issues, assigned_claim.id if assigned_claim else None):
                        h.comparison_validation = validate_comparison(h, source_claims)
                        _validate_assigned_claim(h, assigned_claim)
                if assigned_claim is not None:
                    h.comparison_validation["assigned_source_claim_id"] = assigned_claim.id
                covered_claim_ids.update(str(cid) for cid in h.source_claim_ids if str(cid))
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
                "rejected_hypotheses": [h.to_dict() for h in all_h if is_rejected(h)],
                "input_diagnostics": input_diagnostics,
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
            "mode": mode,
            "papers": list(paper_items.keys()),
            "supplements": [str(path) for path in supplement_paths],
            "data": list(data_items.keys()),
            "input_diagnostics": input_diagnostics,
            "models": self.cfg.get("models", {}),
            "model_profile": self.cfg.get("model_profile"),
            "paperclip_evidence_api": {
                "enabled": bool((self.cfg.get("evidence_api") or {}).get("enabled", False)),
                "base_url": (self.cfg.get("evidence_api") or {}).get("base_url"),
                "api_key_env": (self.cfg.get("evidence_api") or {}).get("api_key_env"),
            },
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
