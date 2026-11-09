export type Hypothesis = {
  id: string
  statement: string
  domain: string
  agent: string
  alternative: string
  source_claim_summary: string
  shared_observation: string
  null_confounder: string
  discriminating_prediction: string
  decisive_test: string
  known_vs_speculative: string
  critic_review?: string
  analysis_contract: Record<string, unknown>
  dataset_suitability: Record<string, unknown>
  evidence: { source: string; text: string; axis: string }[]
}

export type Study = {
  title: string
  source: string
  example: boolean
  synthetic?: boolean
  hypotheses: Hypothesis[]
  rejected: number
  meta: Record<string, unknown>
}

export type Draft = {
  title: string
  mode: "paper_only" | "paper_data" | "data_only"
  paper: string
  data: string
  question: string
  internet: boolean
}
export const emptyDraft: Draft = { title: "", mode: "paper_data", paper: "", data: "", question: "", internet: true }
const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
const string = (value: unknown) => (typeof value === "string" ? value : "")

export function parseStudy(text: string, source: string): Study {
  const input = record(JSON.parse(text))
  if (!Array.isArray(input.hypotheses))
    throw new Error("Choose an OnKoLoop hypotheses.json file containing a hypotheses array.")
  const hypotheses = input.hypotheses.map((value, index): Hypothesis => {
    const item = record(value)
    if (!string(item.statement).trim()) throw new Error(`Hypothesis ${index + 1} is missing its statement.`)
    return {
      id: `${index}:${string(item.id) || index + 1}`,
      statement: string(item.statement),
      domain: string(item.domain) || "Unspecified",
      agent: string(item.agent),
      alternative: string(item.alternative),
      source_claim_summary: string(item.source_claim_summary),
      shared_observation: string(item.shared_observation),
      null_confounder: string(item.null_confounder),
      discriminating_prediction: string(item.discriminating_prediction),
      decisive_test: string(item.decisive_test),
      known_vs_speculative: string(item.known_vs_speculative),
      critic_review: string(item.critic_review),
      analysis_contract: record(item.analysis_contract),
      dataset_suitability: record(item.dataset_suitability),
      evidence: Array.isArray(item.evidence)
        ? item.evidence.map((value) => {
            const evidence = record(value)
            return {
              source: string(evidence.source),
              text: string(evidence.text),
              axis: string(evidence.axis) || "Unspecified",
            }
          })
        : [],
    }
  })
  const meta = record(input.run_meta)
  return {
    title: string(meta.title) || source.split(/[\\/]/).slice(-2, -1)[0] || "Imported study",
    source,
    example: false,
    synthetic: meta.provider === "mock" || meta.model_profile === "dry_run",
    hypotheses,
    rejected: Array.isArray(input.rejected_hypotheses) ? input.rejected_hypotheses.length : 0,
    meta,
  }
}

export function draftError(draft: Draft): string | undefined {
  if (!draft.title.trim()) return "Give this study a name."
  if (draft.title.length > 200) return "Keep the study name to 200 characters."
  if (draft.paper.length > 4096 || draft.data.length > 4096) return "Keep input paths to 4096 characters."
  if (draft.question.length > 8000) return "Keep the scientific question to 8000 characters."
  if (draft.mode !== "data_only" && !draft.paper.trim()) return "Add the path to your source paper."
  if (draft.mode !== "paper_only" && !draft.data.trim()) return "Add the path to your dataset."
  if (draft.mode === "data_only" && !draft.question.trim())
    return "Add the scientific question you want to investigate."
}

export const exampleStudy: Study = {
  title: "What drives the lung tumor signal?",
  source: "Illustrative study · no analysis executed",
  example: true,
  rejected: 0,
  meta: {
    entry_mode: "paper_data",
    cohort: "TCGA-LUAD (illustrative)",
    evidence_boundary: "Example hypotheses, not computed findings",
  },
  hypotheses: [
    {
      id: "example-1",
      domain: "Mechanistic",
      agent: "Mechanistic perspective",
      statement: "Cell composition may explain part of the apparent tumor expression signal.",
      alternative:
        "The bulk expression difference reflects a shift in cell populations, alongside any change within tumor cells.",
      source_claim_summary: "An expression signature distinguishes lung adenocarcinoma from adjacent normal tissue.",
      shared_observation: "Tumor and normal samples show different expression patterns in bulk RNA-seq.",
      null_confounder:
        "Tumor purity, immune infiltration, and sample composition may account for the observed association.",
      discriminating_prediction:
        "If composition drives the signal, its magnitude should decrease after adjusting for independently estimated cell fractions.",
      decisive_test:
        "Compare the unadjusted tumor–normal contrast with a prespecified composition-adjusted model, accounting for paired samples where available.",
      known_vs_speculative:
        "Bulk expression is the shared observation. The cell-composition explanation is a hypothesis awaiting a suitable dataset and test.",
      analysis_contract: {
        modality: "Bulk RNA-seq",
        comparison: "Primary tumor vs. solid tissue normal",
        inputs: ["Raw integer counts", "Sample metadata", "Independent cell-fraction estimates"],
        controls: ["Patient pairing", "Batch", "Tumor purity"],
        outputs: ["QC and PCA", "Differential expression table", "Adjusted effect estimates"],
        inconclusive: "Missing covariates or insufficient matched samples",
      },
      dataset_suitability: {
        status: "Needs verification",
        required: "Confirm raw counts, sample labels, pairing, and covariate availability.",
      },
      evidence: [],
    },
    {
      id: "example-2",
      domain: "Translational",
      agent: "Translational perspective",
      statement: "A tumor-associated signature may not generalize across clinical subgroups.",
      alternative: "The signature reflects a subgroup-specific association rather than a cohort-wide marker.",
      source_claim_summary: "A tumor-associated signature may be useful as a biomarker.",
      shared_observation: "The signature separates samples in the discovery cohort.",
      null_confounder: "Smoking history, stage, and batch may track the signature.",
      discriminating_prediction: "A transferable signature retains its direction in held-out clinical subgroups.",
      decisive_test: "Prespecify subgroup contrasts and evaluate the fixed signature in an independent cohort.",
      known_vs_speculative: "Clinical utility is untested. Discovery-cohort separation is not validation.",
      analysis_contract: {
        modality: "Independent validation",
        inputs: ["Discovery signature", "Independent expression cohort", "Clinical covariates"],
        outputs: ["Subgroup effect sizes", "Uncertainty estimates"],
      },
      dataset_suitability: { status: "Independent cohort required" },
      evidence: [],
    },
    {
      id: "example-3",
      domain: "Computational",
      agent: "Computational perspective",
      statement: "Preprocessing choices may change which pathways appear most prominent.",
      alternative: "Pathway rankings depend on filtering and identifier mapping choices.",
      source_claim_summary: "Enriched pathways summarize the observed tumor biology.",
      shared_observation: "A gene-level contrast produces a set of enriched pathways.",
      null_confounder: "Gene-set overlap and the tested gene universe can influence enrichment.",
      discriminating_prediction:
        "Robust pathways remain directionally consistent across prespecified sensitivity analyses.",
      decisive_test: "Repeat enrichment with a fixed tested-gene universe and audited identifier mapping.",
      known_vs_speculative: "Enrichment provides a statistical summary; it does not establish a causal mechanism.",
      analysis_contract: {
        modality: "Pathway sensitivity analysis",
        inputs: ["Differential expression table", "Versioned gene sets", "Tested-gene universe"],
        outputs: ["Separate up/down enrichment", "Sensitivity comparison"],
      },
      dataset_suitability: { status: "Requires completed differential expression" },
      evidence: [],
    },
  ],
}
