import type { Study } from "./model"

export type ActivityStep = { title: string; status: "Recorded" | "Not recorded" | "Proposed"; detail: string }
const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {}

export function runActivity(study: Study): ActivityStep[] {
  const claims = Array.isArray(study.meta.source_claim_ledger) ? study.meta.source_claim_ledger.length : 0
  const cards = study.hypotheses.length
  const evidence = study.hypotheses.reduce((count, item) => count + item.evidence.length, 0)
  const contracts = study.hypotheses.filter((item) => Object.keys(item.analysis_contract).length).length
  const judge = record(study.meta.judge)
  return [
    {
      title: "Read source claims",
      status: claims ? "Recorded" : "Not recorded",
      detail: claims ? `${claims} source claims extracted.` : "No extracted claim ledger in this file.",
    },
    {
      title: "Compare explanations",
      status: cards ? "Recorded" : "Not recorded",
      detail: `${cards} hypotheses available; ${study.rejected} proposals excluded from ranking.`,
    },
    {
      title: "Check evidence",
      status: evidence ? "Recorded" : "Not recorded",
      detail: evidence
        ? `${evidence} attached excerpts across all hypotheses. Read the sources before accepting a label.`
        : "No evidence excerpts attached.",
    },
    {
      title: "Review with the judge",
      status: typeof judge.model === "string" ? "Recorded" : "Not recorded",
      detail:
        typeof judge.model === "string"
          ? `Judge: ${judge.model}. Review scores are not biological verdicts.`
          : "Judge identity is absent from this file.",
    },
    {
      title: "Plan the test",
      status: contracts ? "Proposed" : "Not recorded",
      detail: contracts
        ? `${contracts} analysis contracts proposed. This file does not establish that those tests ran.`
        : "No analysis contracts recorded.",
    },
  ]
}
