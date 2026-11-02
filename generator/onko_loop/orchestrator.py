from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .agents import CriticAgent, DomainExpertAgent, EvidenceAgent, infer_agent_roles
from .claim_ledger import extract_claims, fact_check_claims, ledger_context, validate_comparison
from .analysis_contract import build_contract
from .dataset_suitability import assess as assess_dataset
from .replication import plan as replication_plan
from .evidence_graph import build as build_evidence_graph
from .config import apply_model_profile, load_config
from .llm import make_llm
from .loaders import chunk_text, combine_named_texts, read_datasets, read_papers, split_sections
from .report import write_outputs
from .reproduce import ReproductionRunner
from .retrieval import HybridRetriever, SentenceTransformerEmbedder
from .schemas import AgentRole, Hypothesis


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
        data_items = read_datasets(data) if data and mode in {"data_only", "paper_data"} else {}
        if mode in {"paper_only", "paper_data"} and not paper_items:
            raise ValueError("no readable paper files found")
        if mode in {"data_only", "paper_data"} and not data_items:
            raise ValueError("no readable data files found")

        paper_text = combine_named_texts(paper_items, max_chars_per_item=50000)
        data_text = combine_named_texts(data_items, max_chars_per_item=20000)
        if context_note:
            note = ("=== TARGET DATASET CONTEXT (schema/status supplied by the caller; "
                    "hypotheses must be decidable on THIS dataset) ===\n"
                    + str(context_note).strip()[:12000])
            data_text = f"{data_text}\n\n{note}" if data_text else note
        sections = split_sections(paper_text) if paper_text else {}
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
        source_claims = extract_claims(paper_context or paper_text, llm=self.llm, cfg=self.cfg) if paper_text else []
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
            if covered_claim_ids:
                role_claim_context += ("\n\nCLAIMS ALREADY COVERED BY EARLIER AGENTS: "
                                       + ", ".join(sorted(covered_claim_ids))
                                       + ". Prefer a different substantive source claim when "
                                         "your expertise can address one faithfully.")
            proposals = expert.propose(paper_context=paper_context, data_context=data_text, retriever=retriever,
                                       internet=internet, claim_ledger=role_claim_context)
            for h in proposals:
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
            "data": list(data_items.keys()),
            "input_diagnostics": input_diagnostics,
            "models": self.cfg.get("models", {}),
            "model_profile": self.cfg.get("model_profile"),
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
