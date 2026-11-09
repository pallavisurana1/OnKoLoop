"""RequirementsAgent — "what would it take to test this?" — with NO data access.

This is the agent that replaces the old variant-keyword `testability_gate`. That gate asked
"does this hypothesis mention variants?", which is a question about OUR tools, not about the
hypothesis. It answered no for every real hypothesis from a non-variant paper, which is the
correct answer to the wrong question.

This agent asks the general question instead: *what resources would decide this claim?* and
triages into three outcomes:

  computational      — decidable with what is already staged
  needs_provisioning — decidable once the listed resources are fetched
  wet_lab_only       — requires a bench; no amount of compute settles it

The third outcome is a real answer, not a failure. A hypothesis proposing lentiviral
re-expression followed by a sphere-formation assay is *good science that a cluster cannot
test*, and saying so is more useful than forcing a number out of it.

LLM-mandatory and general: the model reasons about what a claim needs (survival, correlation,
enrichment, variant effect, structure, expression, anything). The local catalog in `resources.py`
and the knowledge graph are OPTIONAL assistance, not a whitelist — data not in the catalog is
named in `unmet` for the Provider to fetch. There is no rule-based fallback; a missing or failed
LLM raises. It runs under `netguard.no_data_network`, so "it did not browse" is enforced.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from .resources import (CATALOG_BY_ID, ResourceItem, ResourceRequest, TriagedItem,
                        catalog_block, plan_filenames, ITEM_COMPUTATIONAL, ITEM_NEEDS_PROVISIONING,
                        ITEM_NOT_TESTABLE, ITEM_TRIAGE_VALUES, SUFF_NEEDS_MORE,
                        SUFF_NOT_TESTABLE, SUFF_PROVIDED, SUFFICIENCY_VALUES,
                        TRIAGE_COMPUTATIONAL, TRIAGE_NEEDS_PROVISIONING, TRIAGE_WET_LAB,
                        TRIAGE_VALUES)


@dataclass
class RequirementsContext:
    """The surrounding context Requirements needs to reason well (§5 of the build plan).

    Requirements currently sees one hypothesis in isolation. To make the Paper+Data routing
    decision — and to plan sharply in every mode — it needs the parent claim it descends from,
    what the other hypotheses already asked for (so it does not re-request the same data), and
    an inventory of what the user provided.

    **The sovereignty line runs through this object.** `data_inventory` is SCHEMA ONLY — column
    names, dtypes, row counts, ids — and never a sampled value, so Requirements can run on a
    stronger or cloud model while the user's data stays in Galaxy. It is built by
    `inventory.schema_only_block`, which has no code path from a cell to its output; the
    contract test asserts a known fixture value never reaches the rendered prompt.
    """
    central_claim: str = ""
    user_instructions: str = ""              # scientist's requested scope/method constraints
    step1_result: str = ""                 # mode 2: did the paper's own claim hold? (HYP-25)
    sibling_statements: list[str] = field(default_factory=list)
    data_inventory: str = ""               # schema-only block; empty in paper-only mode
    paper_datasets: str = ""               # open datasets the source paper deposited (metadata only)
    staged_datasets: list[str] = field(default_factory=list)

    @property
    def has_provided_data(self) -> bool:
        return bool(self.data_inventory.strip())

    def block(self) -> str:
        """Render the context for the prompt. Only non-empty sections appear."""
        parts: list[str] = []
        if self.central_claim:
            parts.append(f"PAPER'S CENTRAL CLAIM (the parent thesis this hypothesis descends "
                         f"from):\n  {self.central_claim}")
        if self.user_instructions:
            parts.append("SCIENTIST'S RUN INSTRUCTIONS (honour these scope and modality "
                         f"constraints):\n  {self.user_instructions}")
        if self.step1_result:
            parts.append(f"STEP-1 ANCHOR (did the paper's own claim hold on the user's data?):"
                         f"\n  {self.step1_result}")
        if self.sibling_statements:
            sibs = "\n".join(f"  - {s[:200]}" for s in self.sibling_statements)
            parts.append("OTHER HYPOTHESES UNDER TEST (reuse their data rather than "
                         f"re-requesting it):\n{sibs}")
        if self.paper_datasets:
            parts.append("OPEN DATA THE SOURCE PAPER DEPOSITED (metadata and file names, checked "
                         "online; the Provider can fetch these):\n" + self.paper_datasets)
        if self.has_provided_data:
            parts.append("PROVIDED DATA — SCHEMA ONLY (never the values; judge sufficiency "
                         f"from this):\n{self.data_inventory}")
        if self.staged_datasets:
            parts.append("ALREADY STAGED (reusable without re-fetching):\n  "
                         + ", ".join(self.staged_datasets))
        return "\n\n".join(parts)

# Uppercase tokens that look like gene symbols but are not. These are only a first pass —
# the Provisioner resolves every surviving candidate against Ensembl, so a false positive
# here costs one API call, not a wrong result. Kept broad enough to avoid obvious waste.
_NOT_GENES = {
    # assays, techniques, units
    "RNA", "DNA", "PCR", "QPCR", "RT", "MSP", "IHC", "FACS", "FISH", "MTT", "RACE", "TPM",
    "FPKM", "TSS", "UTR", "ORF", "ATAC", "CHIP", "SEQ", "WB", "IP", "MS", "NGS", "CDNA",
    # consortia, cohorts, resources
    "TCGA", "GTEX", "HPA", "GLASS", "GEO", "SRA", "ENA", "ICGC", "CCLE", "GDC", "ENCODE",
    "LUAD", "UCSC", "FDR", "PCA", "DESEQ2", "EDGER", "LIMMA", "GALAXY", "STAR",
    # tumour classes / clinical
    "GBM", "LGG", "WHO", "CNS", "MRI", "IDH", "MGMT", "OS", "PFS", "TNM",
    # cell lines
    "U87", "U251", "LN229", "T98G", "A172", "HEK", "HELA", "THP", "K562", "MCF", "SHSY5Y",
    # reagents / lab
    "PBS", "FBS", "DMSO", "EDTA", "BSA", "SIRNA", "SHRNA", "CRISPR", "CAS", "CAS9", "GFP",
    # broad families / pathways (not specific genes)
    "HLA", "MHC", "CAR", "CART", "TCR", "WNT", "RAB", "ROCK", "PI3K", "MAPK", "JAK", "STAT",
    "TGF", "KRAB", "CT", "ABC",
    # paper-specific coinages and generic
    "STPCAT", "NORHIGH", "CANHIGH", "CTA", "CTAS", "EMT", "SNP", "SNV", "VUS", "ACMG",
    "GO", "KEGG", "WT", "KO", "OE", "SD", "SE", "CI", "AI", "ML", "ID", "US", "UK",
    "II", "III", "IV", "FDA", "NIH", "EMT", "MOI", "IC",
}
_GENE_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,9}(?:-[A-Z0-9]{1,4})?)\b")


def extract_genes(hyp: dict, limit: int = 8) -> list[str]:
    """Pull plausible gene symbols out of a hypothesis. Conservative by design."""
    text = " ".join([str(hyp.get("statement", "")), str(hyp.get("mechanism", "")),
                     " ".join(map(str, hyp.get("predictions", []) or [])),
                     " ".join(map(str, hyp.get("experiment_plan", []) or []))])
    seen: list[str] = []
    for tok in _GENE_RE.findall(text):
        if tok in _NOT_GENES or len(tok) < 2 or tok.isdigit():
            continue
        if not any(c.isdigit() for c in tok) and len(tok) < 3:
            continue
        if tok not in seen:
            seen.append(tok)
    return seen[:limit]


# ── LLM path (catalog/KG are optional assistance, not a whitelist) ───────────────
_PROMPT = """You are a research-infrastructure analyst deciding how to test a hypothesis \
COMPUTATIONALLY. Reason from the science first, then decide what data and methods the test needs.

You are a GENERAL analyst — not limited to any one kind of claim. A computable sub-claim may be \
about survival association, differential expression, correlation, enrichment, mutation/variant \
effect, structure, sequence, network topology, tissue specificity, or anything else decidable by \
downloading data and running code. Do NOT force the claim into an expression/tissue-specificity \
shape; name the analysis the hypothesis actually calls for.

The catalog and knowledge graph below are OPTIONAL ASSISTANCE, not a menu you must choose from. \
Prefer a catalog id when one genuinely fits (it is pre-staged and fast), but if the right data is \
NOT in the catalog, name it in "unmet" with enough detail for the Provider to attempt it \
(source + what to pull, e.g. "TCGA-GBM isoform-level expression + clinical survival from GDC" or \
"GLASS cohort RNA-seq"). The Provider can fetch only open, machine-resolvable resources; an unmet \
item may remain unavailable. Never describe controlled-access human genotype or clinical data as \
openly downloadable. Prefer public summary statistics when they can answer the claim, and label \
individual-level analyses as access-dependent. Never abandon a computable claim merely because \
its data is not pre-listed.

{catalog}
{kb_context}
{context}

HYPOTHESIS
statement: {statement}
alternative (what a negative result would mean): {alternative}
discriminating_prediction (the observation that favours this hypothesis over the alternative — \
the testable_claim should decide THIS if it is computable): {discriminating_prediction}
decisive_test (the experiment the hypothesis itself proposes as decisive): {decisive_test}
public_data_test (the generator's proposed test on OPEN data; when its route is "open_data", build \
testable_claim, unmet and analysis_plan around it): {public_data_test}
mechanism: {mechanism}
assumptions: {assumptions}
predictions (cite by [n] in item_triage):
{predictions}
experiment_plan (cite by [n] in item_triage):
{plan}
future_directions (cite by [n] in item_triage):
{future}
rejection_risks (confounds to control for): {rejection_risks}
domain: {domain}

Return ONLY a JSON object:
{{
  "triage": "computational" | "needs_provisioning" | "wet_lab_only",
  "testable_claim": "the computationally decidable sub-claim (any analysis type), or '' if none",
  "genes": ["gene symbols named in the hypothesis"],
  "resource_ids": ["catalog ids you CHOOSE to reuse (optional; [] is fine)"],
  "unmet": ["data/resources to FETCH that are not pre-staged — source + what to pull; the Provider downloads these"],
  "analysis_plan": ["at most 6 concise ordered steps using the data you named (catalog + unmet)"],
  "analysis_spec": {{
    "kind": "differential_expression|gwas_association|survival|clustering|enrichment|correlation|other",
    "capability_terms": ["semantic terms describing the operation, not tool names"],
    "modalities": ["semantic data types, e.g. gene_expression, count_matrix, sample_metadata"],
    "input_roles": {{"expression": "what file/schema is required", "clinical": "what file/schema is required"}},
    "factor": "sample metadata column, or ''",
    "levels": ["ordered factor levels, or []"],
    "contrast": ["numerator level", "denominator level"],
    "value_transform": "raw_counts|log2_count_plus_one|tpm|fpkm|unknown",
    "outputs": ["tables, figures, and QC artifacts required"]
  }},
  "item_triage": [
    {{"field": "predictions|experiment_plan|future_directions", "idx": <the [n] number of the item>,
      "triage": "computational|needs_provisioning|not_computationally_testable",
      "reason": "why (one short phrase)"}}
  ],
  "data_sufficiency": "provided_data_sufficient|needs_more_data|not_computationally_testable",
  "data_gap": "what specifically must be fetched when needs_more_data, else ''",
  "reuses": ["already-staged dataset ids you intend to reuse"],
  "rationale": "one or two sentences"
}}

Rules:
- If public_data_test.route is "open_data", the paper's own restricted or on-request patient data \
is NEVER a prerequisite: choose "needs_provisioning" (or "computational" if the data is already \
staged) and name the open resource, cohort and variables in "unmet". Test the proxy it describes; \
do not report the claim as untestable because the paper's cohort is unavailable.
- Choose "wet_lab_only" when the claim genuinely needs a bench (knockdown, assays, animal \
models). That is a legitimate answer, not a failure.
- Many hypotheses mix bench work with one or more computable sub-claims. If any sub-claim is \
decidable by downloading data and running code, choose "needs_provisioning" and put that \
sub-claim in testable_claim.
- resource_ids is OPTIONAL — only catalog ids you choose to reuse. Everything else the claim \
needs, INCLUDING data not in the catalog, goes in "unmet" with fetch detail; the Provider \
attempts retrieval and records success or failure. Do not limit the claim to what the catalog \
happens to contain, and do not assume controlled-access resources will be available.
- If an OPEN DATA section appears above, first ask what those datasets CAN decide and prefer a \
testable_claim they can answer (name the dataset and file in "unmet"). When the ideal data for \
the hypothesis is not among them, design the strongest test the available data can still decide \
(for example cell-type deconvolution of bulk RNA-seq instead of single-cell counts) and start \
"rationale" with "INDIRECT TEST:"; mention the ideal data in "data_gap". Do not ask for data \
the paper did not deposit when a deposited dataset can answer a weaker form of the claim.
- item_triage: judge EACH prediction / experiment_plan / future_direction item ON ITS OWN. \
Reference each item by its "field" and its "idx" — the [n] number shown next to it above. Do NOT \
copy the item's text; just cite the number. A single hypothesis can have a runnable prediction \
and a bench-only experiment. Do NOT label by which field an item came from — a genomics \
experiment_plan is often full of runnable analysis (align reads, call variants, run differential \
expression).
- data_sufficiency: only if a PROVIDED DATA section appears above. Answer \
"provided_data_sufficient" if the user's data can decide the claim, "needs_more_data" (with a \
specific data_gap for the Provider) if not, "not_computationally_testable" if no data could. \
If no provided data section appears, use "".
"""


# Why the last LLM triage attempt failed, if it did. Module-level so `analyze` can surface it
# in the artifact rather than letting a fallback look like a choice. `_LAST_LLM_RAW` keeps a
# truncated copy of the model's raw reply on failure, so a blank/malformed draw is diagnosable
# from the artifact instead of inferred.
_LAST_LLM_ERROR: str = ""
_LAST_LLM_RAW: str = ""

# Appended to the prompt on a retry after an unparseable reply. Local reasoning models sometimes
# spend their whole budget in a <think> block and truncate before the JSON; a terse "JSON only"
# nudge on the second attempt recovers most of these without re-adding any rule-based fallback.
_RETRY_NUDGE = ("\n\nIMPORTANT: your previous reply could not be parsed. Output ONLY the JSON "
                "object specified above — no reasoning, no prose, no markdown fences. Begin the "
                "reply with '{' and end with '}'.")


def _fmt_list(hyp: dict, key: str) -> str:
    return "; ".join(map(str, hyp.get(key, []) or [])) or "(none stated)"


def _fmt_numbered(hyp: dict, key: str) -> str:
    """Render an action-item list with stable [n] indices so item_triage can cite by number
    instead of echoing each item verbatim (which bloats the reply and truncates on big lists)."""
    items = [str(x) for x in (hyp.get(key, []) or [])]
    if not items:
        return "(none stated)"
    return "\n".join(f"    [{i}] {t}" for i, t in enumerate(items))


def triage_llm(hyp: dict, llm_fn: Callable[[str], str],
               kb=None, context: Optional[RequirementsContext] = None) -> Optional[ResourceRequest]:
    """LLM requirements analysis grounded in the catalog. None if it fails or is unusable.

    `context` (§5) supplies the parent claim, sibling hypotheses and a SCHEMA-ONLY data
    inventory. It is rendered by `RequirementsContext.block`, which carries no raw values, so
    the sovereignty line holds structurally rather than by the model behaving well.
    """
    kb_context = ""
    genes = extract_genes(hyp)
    if kb is not None and kb.available():
        kb_context = kb.context_block(genes)
    # Harmonizome is an optional local, read-only concept prior. It never changes triage by
    # itself and is explicitly labelled so the model cannot mistake processed associations for
    # independent statistical validation.
    try:
        from .harmonizome import HarmonizomeStore
        store = HarmonizomeStore()
        harmonizome_context = store.context_block(
            genes, allow_online=False, concepts=" ".join(str(hyp.get(k, "") or "")
                                     for k in ("statement", "mechanism", "alternative")))
        hyp["harmonizome_status"] = dict(store.last_status)
        if harmonizome_context:
            kb_context = (kb_context + "\n\n" + harmonizome_context).strip()
        else:
            print(f"[HARMONIZOME] no context for requirements triage "
                  f"(genes={genes[:8] or 'none extracted'}; status={store.last_status})",
                  flush=True)
    except Exception as exc:
        # Never silent: a broken index and an empty result must be distinguishable in logs
        # and artifacts. Harmonizome stays optional, so triage continues either way.
        hyp["harmonizome_status"] = {"path": "error",
                                     "error": f"{type(exc).__name__}: {exc}"}
        print(f"[HARMONIZOME] context lookup failed: {type(exc).__name__}: {exc}", flush=True)
    prompt = _PROMPT.format(
        kb_context=kb_context,
        context=(context.block() if context else ""),
        catalog=catalog_block(),
        statement=hyp.get("statement", ""),
        alternative=hyp.get("alternative", "") or "(none stated)",
        discriminating_prediction=hyp.get("discriminating_prediction", "") or "(none stated)",
        decisive_test=hyp.get("decisive_test", "") or "(none stated)",
        public_data_test=json.dumps(hyp.get("public_data_test") or "(none stated)", ensure_ascii=False)[:1500],
        mechanism=hyp.get("mechanism", "") or "(none stated)",
        assumptions=_fmt_list(hyp, "assumptions"),
        predictions=_fmt_numbered(hyp, "predictions"),
        plan=_fmt_numbered(hyp, "experiment_plan"),
        future=_fmt_numbered(hyp, "future_directions"),
        rejection_risks=_fmt_list(hyp, "rejection_risks"),
        domain=hyp.get("domain", "") or "(unspecified)",
    )
    global _LAST_LLM_ERROR, _LAST_LLM_RAW
    _LAST_LLM_ERROR, _LAST_LLM_RAW = "", ""
    raw, obj, triage = "", {}, ""
    # A reply is USABLE only if it parses to a dict carrying a valid `triage` value — anything
    # short of that (blank, prose, a <think> block that truncated before the JSON, a bad triage
    # token, or the parser's `{"raw_response": ""}` sentinel) gets one retry with a "JSON only"
    # nudge. A transient draw shouldn't sink the hypothesis. A RAISED call is different: the guard
    # refused or the endpoint is down — surface it, don't retry into the same wall. Exhausting the
    # retries still returns None, so `analyze` raises REQUIREMENTS_FAILED rather than fabricate a
    # rule-based triage (the no-fallback guarantee).
    for attempt in range(2):
        try:
            raw = llm_fn(prompt if attempt == 0 else prompt + _RETRY_NUDGE) or ""
        except Exception as e:
            _LAST_LLM_ERROR = f"{type(e).__name__}: {e}"
            return None
        obj = _parse_json(raw)
        triage = str(obj.get("triage", "")).strip().lower() if isinstance(obj, dict) else ""
        if triage in TRIAGE_VALUES:
            break
        _LAST_LLM_ERROR = ("LLM returned an empty or non-dict payload"
                           if not isinstance(obj, dict) or not obj
                           else f"triage value {triage!r} not one of {TRIAGE_VALUES}")
        _LAST_LLM_RAW = (raw or "")[:2000]
    else:
        return None

    req = ResourceRequest(hypothesis_id=str(hyp.get("id", "")),
                          statement=str(hyp.get("statement", "")),
                          triage=triage, decided_by="llm")
    req.testable_claim = str(obj.get("testable_claim", ""))[:400]
    # Carry the generator's falsification contract onto the request so the judge and the
    # deterministic direction check can adjudicate the prediction the hypothesis actually made.
    req.discriminating_prediction = str(hyp.get("discriminating_prediction", "") or "")[:400]
    req.decisive_test = str(hyp.get("decisive_test", "") or "")[:400]
    req.rationale = str(obj.get("rationale", ""))[:400]
    # An LLM may mistakenly return cohort, file-format, or method labels in its ``genes``
    # field.  They are useful prose, but must not reach the Ensembl adjudication ledger as
    # alleged genes (e.g. TCGA-LUAD or STAR).  This is a conservative hygiene filter; actual
    # symbols still go through the normal Ensembl authority check.
    req.genes = [g for g in (str(g).strip().upper() for g in (obj.get("genes") or []))
                 if g and g not in _NOT_GENES and not g.startswith("TCGA-")][:8]
    req.analysis_plan = [str(s) for s in (obj.get("analysis_plan") or [])][:8]
    spec = obj.get("analysis_spec")
    req.analysis_spec = spec if isinstance(spec, dict) else {}

    for rid in (obj.get("resource_ids") or []):
        src = CATALOG_BY_ID.get(str(rid).strip())
        if src is None:                     # hallucinated id -> record as unmet, do not fetch
            req.items.append(ResourceItem(str(rid), "dataset",
                                          why="requested but not in catalog", in_catalog=False))
        else:
            req.items.append(ResourceItem(src.id, src.kind, why="requested by requirements agent"))
    for u in (obj.get("unmet") or []):
        req.items.append(ResourceItem(str(u)[:120], "dataset", why="named as unmet",
                                      in_catalog=False))

    # Deterministic grounding check (observed live failure: the plan named metadata.csv /
    # bisulfite_coverage.tsv that were never staged, the model declared nothing unmet, so the
    # Provider never browsed and the executor died on FileNotFoundError). Any filename the plan
    # references that is neither in the provided-data inventory nor already an item becomes an
    # unmet item — exactly the shape the Provider's browse loop chases. Unmet items are never
    # blocking (required=False), so a false positive costs a logged browse miss, nothing more.
    known = " ".join([
        (context.data_inventory if context is not None else ""),
        " ".join(context.staged_datasets) if context is not None else "",
        " ".join(i.id for i in req.items),
    ]).lower()
    for fn in plan_filenames(" ".join(req.analysis_plan)):
        if fn.lower() not in known:
            req.items.append(ResourceItem(
                fn[:120], "dataset", in_catalog=False,
                why="named in analysis_plan but not staged (deterministic check)"))

    # HYP-18 per-item triage — the LLM's own per-item labels (it judges each item on its own).
    req.triaged_items = _parse_item_triage(obj.get("item_triage"), hyp)

    # HYP-19 data-sufficiency routing (only meaningful when provided data was in the prompt).
    if context is not None and context.has_provided_data:
        suff = str(obj.get("data_sufficiency", "")).strip()
        req.data_sufficiency = suff if suff in SUFFICIENCY_VALUES and suff else (
            SUFF_PROVIDED if req.testable else SUFF_NOT_TESTABLE)
        req.data_gap = str(obj.get("data_gap", ""))[:300]
        req.reuses = [str(r).strip() for r in (obj.get("reuses") or []) if str(r).strip()][:8]
    return req


def _parse_item_triage(raw, hyp: dict) -> list[TriagedItem]:
    """Validate the LLM's per-item labels and carry the text/reason.

    The model cites each item by "field" + "idx" (the [n] index shown in the prompt) rather than
    echoing the text — we rejoin the verbatim text locally from the hypothesis we already hold, so
    the reply stays small and does not truncate on long lists. An inline "text" is still honoured
    for backward compatibility with any caller/model that supplies it.
    """
    if not isinstance(raw, list) or not raw:
        return []
    pools = {f: [str(x) for x in (hyp.get(f, []) or [])]
             for f in ("predictions", "experiment_plan", "future_directions")}
    out: list[TriagedItem] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        fld = str(entry.get("field", "") or "?")
        label = str(entry.get("triage", "")).strip()
        if label not in ITEM_TRIAGE_VALUES:
            label = ITEM_COMPUTATIONAL          # unknown label -> assume runnable, don't drop
        text = str(entry.get("text", ""))[:300]  # honour an inline text if the model sent one
        if not text:                             # otherwise rejoin by index from the hypothesis
            items = pools.get(fld)
            try:
                idx = int(entry.get("idx"))
            except (TypeError, ValueError):
                idx = -1
            if items and 0 <= idx < len(items):
                text = items[idx][:300]
        out.append(TriagedItem(field=fld, text=text, triage=label,
                               reason=str(entry.get("reason", ""))[:200]))
    return out


def _parse_json(raw: str):
    """Reuse onko_loop's extract_json when available (same posture as bridge.py)."""
    try:
        from onko_loop.llm import extract_json
        return extract_json(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        return json.loads(m.group(0)) if m else {}


# ── Public entry point ──────────────────────────────────────────────────────────
def analyze(hyp: dict, llm_fn: Optional[Callable[[str], str]] = None,
            *, guard: bool = True, kb=None,
            context: Optional[RequirementsContext] = None) -> tuple[ResourceRequest, str]:
    """Analyse one hypothesis with the LLM (mandatory). Returns (request, guard_summary).

    The Requirements agent reasons with a model — there is NO rule-based fallback. `kb` is the
    OptimusKG subset (bioknowledge.py): always connected (loaded from $BIOEXEC_KG when the caller
    does not supply one) and rendered into the prompt as optional prior context. `context` (§5)
    supplies the paper's central claim, siblings and a schema-only data inventory. Runs under the
    data-access guard so the "no internet" property is enforced, not claimed.
    """
    from .netguard import no_data_network
    from .resources import SUFF_PROVIDED, SUFF_NOT_TESTABLE

    if llm_fn is None:
        raise ValueError(
            "Requirements agent is LLM-mandatory — pass llm_fn. There is no rule-based fallback.")
    if kb is None:
        from .bioknowledge import load_kb
        kb = load_kb()                              # always-on: attempt the KG regardless

    def _run() -> ResourceRequest:
        global _LAST_LLM_ERROR
        _LAST_LLM_ERROR = ""
        req = triage_llm(hyp, llm_fn, kb=kb, context=context)
        if req is None:
            excerpt = (f"\n--- last raw reply (truncated) ---\n{_LAST_LLM_RAW[:600]}"
                       if _LAST_LLM_RAW else "")
            raise RuntimeError(
                f"Requirements LLM produced no usable triage: "
                f"{_LAST_LLM_ERROR or 'unknown reason'}{excerpt}")
        if req.testable and not req.genes:
            req.genes = extract_genes(hyp)
        if context is not None and context.has_provided_data and not req.data_sufficiency:
            req.data_sufficiency = SUFF_PROVIDED if req.testable else SUFF_NOT_TESTABLE
        kb.annotate(req)                            # KG grounding; never changes the triage
        return req

    if not guard:
        return _run(), "guard disabled"
    with no_data_network(strict=True) as report:
        req = _run()
    return req, report.summary()
