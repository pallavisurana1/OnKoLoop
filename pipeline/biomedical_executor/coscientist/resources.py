"""Shared contracts + the offline resource catalog for the provisioning chain.

The demo chain is:

    paper -> hypotheses (the hypothesis generator, NO internet)
          -> RequirementsAgent   (NO internet)  -> ResourceRequest
          -> Provisioner         (HAS internet) -> ProvisionManifest
          -> executor                            -> Evidence

The two agents are split on exactly the sovereignty line from
`docs/Offline_Tools_And_Data_Storage.md`: *reasoning* happens with no network, *data
access* is a separate, explicit, auditable step. The RequirementsAgent therefore never
browses — it reasons over the LOCAL catalog below, so it cannot invent a source that does
not exist. Everything it asks for is a real, resolvable id.

That grounding is the point: an ungrounded "what do you need?" agent hallucinates plausible
URLs. This one can only ask for things the provisioner knows how to fetch, and when it wants
something outside the catalog it must say so explicitly as an `unmet` item — which is a
first-class, honest outcome recorded in the trace, not a failure to hide.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any


# ── Catalog ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CatalogSource:
    """One provisionable resource the RequirementsAgent is allowed to ask for."""
    id: str
    kind: str                    # dataset | api | library
    title: str
    description: str             # what CLAIM SHAPES this can test (the agent reads this)
    host: str = ""
    tier: str = "T3"             # Data_Access_Tiering: T0 frozen .. T3 live
    url: str = ""
    size_hint: str = ""
    auth: bool = False
    supports: tuple[str, ...] = ()

    def catalog_entry(self) -> str:
        """Rendered form injected into the RequirementsAgent prompt."""
        bits = [f"- id: {self.id} [{self.kind}, tier {self.tier}]",
                f"  {self.title} — {self.description}"]
        if self.size_hint:
            bits.append(f"  size: {self.size_hint}")
        if self.supports:
            bits.append(f"  answers: {'; '.join(self.supports)}")
        return "\n".join(bits)


# Real, open, no-auth sources. URLs verified reachable 2026-07-19.
CATALOG: tuple[CatalogSource, ...] = (
    CatalogSource(
        id="gtex_median_tpm",
        kind="dataset",
        title="GTEx v8 median gene TPM by tissue",
        description=("Median RNA expression (TPM) for every gene across 54 normal human "
                     "tissues. The reference for whether a gene is tissue-restricted, "
                     "testis-specific, or broadly expressed in normal tissue."),
        host="storage.googleapis.com",
        tier="T1",
        url=("https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/"
             "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"),
        size_hint="~6.9 MB gzipped GCT",
        supports=("tissue-restricted expression", "testis-specific expression",
                  "normal-tissue baseline for a gene", "cancer/testis antigen screening"),
    ),
    CatalogSource(
        id="hpa_rna_consensus",
        kind="dataset",
        title="Human Protein Atlas consensus RNA tissue expression",
        description=("HPA consensus normalised RNA expression per gene per tissue. An "
                     "INDEPENDENT second source for normal-tissue expression — use it to "
                     "cross-check a GTEx-derived claim rather than trusting one source."),
        host="www.proteinatlas.org",
        tier="T1",
        url="https://www.proteinatlas.org/download/tsv/rna_tissue_consensus.tsv.zip",
        size_hint="~5.3 MB zipped TSV",
        supports=("tissue-restricted expression", "cross-source expression concordance"),
    ),
    CatalogSource(
        id="hpa_rna_gtex",
        kind="dataset",
        title="Human Protein Atlas GTEx-derived RNA tissue expression",
        description=("HPA's own reprocessing of GTEx per gene per tissue. Useful when you "
                     "want HPA gene identifiers alongside GTEx-derived values."),
        host="www.proteinatlas.org",
        tier="T1",
        url="https://www.proteinatlas.org/download/tsv/rna_tissue_gtex.tsv.zip",
        size_hint="~5.9 MB zipped TSV",
        supports=("tissue-restricted expression", "normal-tissue baseline for a gene"),
    ),
    CatalogSource(
        id="ensembl_rest",
        kind="api",
        title="Ensembl REST API",
        description=("Gene and transcript annotation: symbol -> stable id, biotype, "
                     "coordinates, isoform structure. Resolves gene symbols named in a "
                     "hypothesis to stable identifiers before any expression lookup."),
        host="rest.ensembl.org",
        tier="T2",
        url="https://rest.ensembl.org",
        supports=("gene symbol resolution", "isoform/transcript annotation"),
    ),
    CatalogSource(
        id="mygene_info",
        kind="api",
        title="MyGene.info query API",
        description=("Lightweight gene symbol/alias resolution and cross-references. "
                     "Fallback when a symbol in a hypothesis is an alias Ensembl misses."),
        host="mygene.info",
        tier="T2",
        url="https://mygene.info/v3",
        supports=("gene symbol resolution",),
    ),
    # Libraries the generated analysis code is likely to need.
    CatalogSource(id="pandas", kind="library", title="pandas",
                  description="Dataframe handling for TSV/GCT expression matrices.",
                  host="pypi.org", tier="T1", supports=("tabular analysis",)),
    CatalogSource(id="numpy", kind="library", title="numpy",
                  description="Numerical arrays; underpins pandas and scipy.",
                  host="pypi.org", tier="T1", supports=("numerical analysis",)),
    CatalogSource(id="scipy", kind="library", title="scipy",
                  description="Statistical tests (Mann-Whitney, t-test, correlation).",
                  host="pypi.org", tier="T1", supports=("statistical testing",)),
    CatalogSource(id="pyarrow", kind="library", title="pyarrow",
                  description=("Apache Parquet reader. Needed for columnar biomedical "
                               "datasets such as knowledge-graph node/edge tables."),
                  host="pypi.org", tier="T1", supports=("parquet", "columnar data")),
    CatalogSource(id="polars", kind="library", title="polars",
                  description=("Fast dataframe engine with lazy evaluation; the reference "
                               "reader for large Parquet graph tables."),
                  host="pypi.org", tier="T1", supports=("parquet", "large tabular joins")),
)

CATALOG_BY_ID: dict[str, CatalogSource] = {s.id: s for s in CATALOG}


def catalog_block(kinds: tuple[str, ...] = ("dataset", "api", "library")) -> str:
    """The catalog rendered for an LLM prompt — the agent's whole world."""
    out = []
    for kind in kinds:
        rows = [s for s in CATALOG if s.kind == kind]
        if not rows:
            continue
        out.append(f"## {kind}s")
        out.extend(s.catalog_entry() for s in rows)
    return "\n".join(out)


# Filenames an LLM-written analysis plan refers to. Shared by the deterministic grounding
# checks in requirements.py (declare unstaged files as unmet so the Provider chases them)
# and demo_pipeline.derive_executor_task (warn the Coder a plan step names a missing file).
_FILENAME_RE = re.compile(
    r"\b[\w./-]{1,80}\.(?:csv|tsv|txt|json|vcf|bed|gz|xlsx|h5|h5ad|parquet|gct|mtx)\b",
    re.IGNORECASE)


def plan_filenames(text: str) -> list[str]:
    """Every filename-looking token in `text` (basenames, deduped, order preserved)."""
    seen: dict[str, None] = {}
    for m in _FILENAME_RE.finditer(text or ""):
        seen.setdefault(m.group(0).rsplit("/", 1)[-1], None)
    return list(seen)


# ── Requirements contract ───────────────────────────────────────────────────────
TRIAGE_COMPUTATIONAL = "computational"        # testable now with what is already staged
TRIAGE_NEEDS_PROVISIONING = "needs_provisioning"   # testable once we fetch listed resources
TRIAGE_WET_LAB = "wet_lab_only"               # requires a bench; no compute can settle it
TRIAGE_VALUES = (TRIAGE_COMPUTATIONAL, TRIAGE_NEEDS_PROVISIONING, TRIAGE_WET_LAB)

# Data sufficiency (HYP-19) — Requirements' judgment on the PROVIDED data (modes 2/3). Distinct
# from `triage`: triage asks "is this computable at all?"; sufficiency asks "with the data the
# user gave us, or must the Provider fetch a gap?".
SUFF_PROVIDED = "provided_data_sufficient"
SUFF_NEEDS_MORE = "needs_more_data"
SUFF_NOT_TESTABLE = "not_computationally_testable"
SUFFICIENCY_VALUES = (SUFF_PROVIDED, SUFF_NEEDS_MORE, SUFF_NOT_TESTABLE, "")

# Per-item triage (HYP-18) — executability is a property of the ITEM, not the field. A single
# genomics `experiment_plan` mixes runnable analysis with bench work; labelling the field once
# would either force bench items through or drop runnable ones.
ITEM_COMPUTATIONAL = "computational"
ITEM_NEEDS_PROVISIONING = "needs_provisioning"
ITEM_NOT_TESTABLE = "not_computationally_testable"
ITEM_TRIAGE_VALUES = (ITEM_COMPUTATIONAL, ITEM_NEEDS_PROVISIONING, ITEM_NOT_TESTABLE)


@dataclass
class TriagedItem:
    """One action item from predictions/experiment_plan/future_directions, triaged on its own.

    `field` records which pool it came from (for the report), `text` is the item verbatim, and
    `triage` is judged per item — a `future_directions` entry can be `computational` and an
    `experiment_plan` entry `not_computationally_testable` in the same hypothesis.
    """
    field: str                    # predictions | experiment_plan | future_directions
    text: str
    triage: str = ITEM_NOT_TESTABLE
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceItem:
    """One thing the hypothesis needs in order to be tested."""
    id: str                       # catalog id, or a free-text name when unmet
    kind: str                     # dataset | api | library
    why: str = ""                 # which prediction/claim this serves
    in_catalog: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceRequest:
    """RequirementsAgent output for ONE hypothesis. Produced with no network access."""
    hypothesis_id: str
    statement: str
    triage: str = TRIAGE_WET_LAB
    items: list[ResourceItem] = field(default_factory=list)
    genes: list[str] = field(default_factory=list)
    analysis_plan: list[str] = field(default_factory=list)
    # Agent-generated, backend-neutral execution contract.  It is intentionally a JSON-like
    # dict so new analysis adapters can add fields without breaking old request artifacts.
    analysis_spec: dict[str, Any] = field(default_factory=dict)
    testable_claim: str = ""      # the ONE computationally decidable sub-claim
    # The generator's own falsification contract, carried through to the judge. These were
    # previously gated at generation time and then dropped at exactly the boundary where
    # falsification happens — the judge never saw the discriminating prediction it was
    # supposed to adjudicate.
    discriminating_prediction: str = ""
    decisive_test: str = ""
    rationale: str = ""
    decided_by: str = "deterministic"   # deterministic | llm
    # BioKnowledge Base output. `genes_kb_confirmed` is a HINT — Ensembl remains the
    # adjudicator in the Provisioner, because the staged KG subset is partial by design and a
    # KG miss must never drop a real gene. `kb_notes` carry a [PRIOR] stamp; nothing here may
    # reach the verdict, or the pipeline would be grading its own prior.
    genes_kb_confirmed: list[str] = field(default_factory=list)
    kb_notes: list[str] = field(default_factory=list)
    # Per-item triage (HYP-18): each predictions/experiment_plan/future_directions item, judged
    # on its own. The not-computationally-testable ones are what the report lists under "what we
    # could not test, and why".
    triaged_items: list[TriagedItem] = field(default_factory=list)
    # Data-sufficiency routing (HYP-19), for Paper+Data / Data+Prompt. Empty in paper-only mode,
    # where there is no provided data to judge.
    data_sufficiency: str = ""
    data_gap: str = ""            # what the Provider must fetch when needs_more_data
    reuses: list[str] = field(default_factory=list)   # already-staged datasets to reuse

    @property
    def testable(self) -> bool:
        return self.triage in (TRIAGE_COMPUTATIONAL, TRIAGE_NEEDS_PROVISIONING)

    def untestable_items(self) -> list[TriagedItem]:
        """Action items that genuinely need a bench — the report's 'could not test' section."""
        return [t for t in self.triaged_items if t.triage == ITEM_NOT_TESTABLE]

    def computational_items(self) -> list[TriagedItem]:
        return [t for t in self.triaged_items
                if t.triage in (ITEM_COMPUTATIONAL, ITEM_NEEDS_PROVISIONING)]

    def datasets(self) -> list[ResourceItem]:
        return [i for i in self.items if i.kind == "dataset"]

    def libraries(self) -> list[ResourceItem]:
        return [i for i in self.items if i.kind == "library"]

    def apis(self) -> list[ResourceItem]:
        return [i for i in self.items if i.kind == "api"]

    def unmet(self) -> list[ResourceItem]:
        return [i for i in self.items if not i.in_catalog]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["testable"] = self.testable
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ResourceRequest":
        """Rebuild from a written artifact, so agents can be run separately off files.

        This is what makes `req/hN.json` a resumable checkpoint rather than just a log:
        agent 3 can be re-run against a stored request without re-running agents 1 and 2.
        """
        items = [ResourceItem(**{k: v for k, v in it.items()
                                 if k in ("id", "kind", "why", "in_catalog")})
                 for it in (d.get("items") or [])]
        triaged = [TriagedItem(**{k: v for k, v in ti.items()
                                  if k in ("field", "text", "triage", "reason")})
                   for ti in (d.get("triaged_items") or [])]
        known = {"hypothesis_id", "statement", "triage", "genes", "analysis_plan", "analysis_spec",
                 "testable_claim", "discriminating_prediction", "decisive_test",
                 "rationale", "decided_by", "genes_kb_confirmed",
                 "kb_notes", "data_sufficiency", "data_gap", "reuses"}
        return cls(items=items, triaged_items=triaged,
                   **{k: v for k, v in d.items() if k in known})


# ── Provisioning contract ───────────────────────────────────────────────────────
@dataclass
class ProvisionedItem:
    """Provenance record for one provisioning attempt. This is the audit trail."""
    id: str
    kind: str
    status: str                   # staged | cached | present | unmet | error
    url: str = ""
    path: str = ""
    bytes: int = 0
    sha256: str = ""
    tier: str = ""
    elapsed_s: float = 0.0
    detail: str = ""
    # False for resources the hypothesis *mentioned* but that have no resolver. Those are
    # reported, not fetched, and must not block the analysis: "we could not get TCGA
    # methylation" is context for the verdict, not a reason to refuse to run.
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProvisionManifest:
    """Everything the Provisioner did for one hypothesis, with provenance."""
    hypothesis_id: str
    items: list[ProvisionedItem] = field(default_factory=list)
    stage_dir: str = ""
    lib_dir: str = ""
    started_at: str = ""
    finished_at: str = ""
    # Gene-symbol resolution. The RequirementsAgent proposes candidates offline; the
    # Provisioner is the one with network access, so it adjudicates which are real genes.
    genes_resolved: dict[str, str] = field(default_factory=dict)    # symbol -> ensembl id
    genes_rejected: list[str] = field(default_factory=list)         # not a human gene symbol
    genes_unresolved: list[str] = field(default_factory=list)       # could not be verified
    # Browsing trails for anything the PROVIDER had to go and find. One entry per requirement
    # that was not in the catalog: every URL visited, in order, with the reasoning that chose
    # it. This is how a fetched-from-the-open-web file stays auditable.
    discovery: list[dict] = field(default_factory=list)
    # Per-symbol resolution detail: what was proposed, what it maps to, and why anything was
    # rejected. "not a human gene symbol" was a false label that reached a verdict; the trace
    # now has to say whether a name was a non-gene, an alias we mapped, or simply unresolved.
    gene_resolution: list[dict] = field(default_factory=list)
    # How many items were served from the pre-staged lake (HYP-31) with zero network. A run
    # with all data from the lake ran fully offline — the number that proves it.
    lake_hits: int = 0

    @property
    def ok(self) -> bool:
        """True when every REQUIRED dataset/library is available.

        Unmet items with no resolver are informational and excluded — otherwise a hypothesis
        that merely name-drops TCGA methylation could never run, even though its expression
        sub-claim is perfectly decidable from what we did stage.
        """
        blocking = [i for i in self.items
                    if i.required and i.kind in ("dataset", "library")]
        return bool(blocking) and all(i.status in ("staged", "cached", "present")
                                      for i in blocking)

    def unmet_items(self) -> list[ProvisionedItem]:
        return [i for i in self.items if i.status == "unmet"]

    def staged_files(self) -> list[str]:
        return [i.path for i in self.items
                if i.kind == "dataset" and i.status in ("staged", "cached") and i.path]

    def total_bytes(self) -> int:
        return sum(i.bytes for i in self.items)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ok"] = self.ok
        d["total_bytes"] = self.total_bytes()
        return d
