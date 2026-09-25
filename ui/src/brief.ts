import { draftError, type Draft } from "./model"

export type Brief = { id: string; created: string; updated: string; draft: Draft }
export const libraryKey = "onkoloop.studies.v1"
const modes = ["paper_only", "paper_data", "data_only"]
export const modeLabel = (mode: Draft["mode"]) =>
  ({ paper_only: "Paper", paper_data: "Paper + data", data_only: "Data + question" })[mode]

export function validateDraft(value: unknown): Draft {
  if (!value || typeof value !== "object") throw new Error("The study configuration is missing.")
  const row = value as Record<string, unknown>
  for (const key of ["title", "mode", "paper", "data", "question"]) {
    if (typeof row[key] !== "string" || (row[key] as string).length > 8000)
      throw new Error(`Invalid study field: ${key}.`)
  }
  if (!modes.includes(row.mode as string) || typeof row.internet !== "boolean")
    throw new Error("Invalid entry mode or literature setting.")
  const draft: Draft = {
    title: (row.title as string).trim(),
    mode: row.mode as Draft["mode"],
    paper: row.mode === "data_only" ? "" : (row.paper as string).trim(),
    data: row.mode === "paper_only" ? "" : (row.data as string).trim(),
    question: (row.question as string).trim(),
    internet: row.internet,
  }
  const error = draftError(draft)
  if (error) throw new Error(error)
  return draft
}

export function parseBrief(text: string): Draft {
  const file: unknown = JSON.parse(text)
  if (
    !file ||
    typeof file !== "object" ||
    !("format" in file) ||
    file.format !== "onkoloop-study" ||
    !("version" in file) ||
    file.version !== 1 ||
    !("draft" in file)
  )
    throw new Error("Choose an OnKoLoop study brief exported from this app (version 1).")
  return validateDraft(file.draft)
}

export function serializeBrief(brief: Brief): string {
  return JSON.stringify(
    { format: "onkoloop-study", version: 1, created: brief.created, updated: brief.updated, draft: brief.draft },
    null,
    2,
  )
}

export function restoreLibrary(text: string | null): Brief[] {
  if (!text) return []
  const rows: unknown = JSON.parse(text)
  if (!Array.isArray(rows)) throw new Error("Saved studies could not be read.")
  const ids = new Set<string>()
  return rows.map((row: unknown) => {
    if (!row || typeof row !== "object") throw new Error("A saved study is invalid.")
    const item = row as Record<string, unknown>
    if (
      typeof item.id !== "string" ||
      !item.id ||
      ids.has(item.id) ||
      typeof item.created !== "string" ||
      typeof item.updated !== "string" ||
      !Number.isFinite(Date.parse(item.created)) ||
      !Number.isFinite(Date.parse(item.updated))
    )
      throw new Error("A saved study has invalid metadata.")
    ids.add(item.id)
    return { id: item.id, created: item.created, updated: item.updated, draft: validateDraft(item.draft) }
  })
}

export function filename(brief: Brief) {
  return `${
    brief.draft.title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "")
      .slice(0, 60) || "study"
  }.onkoloop.json`
}

export function researchBrief(brief: Brief): string {
  const draft = brief.draft
  return `# ${draft.title}\n\nStatus: planned; no analysis executed.\n\n- Entry point: ${modeLabel(draft.mode)}\n- Paper: ${draft.paper || "Not applicable"}\n- Dataset: ${draft.data || "Not applicable"}\n- Public literature: ${draft.internet ? "Enabled" : "Disabled"}\n\n## Scientific question\n\n${draft.question || "Develop paper-grounded competing explanations."}\n\n## Before execution\n\n1. Check paper and dataset paths in the OnKoLoop environment.\n2. Review the model configuration and local resources.\n3. Verify modality, sample labels, controls, and the analysis contract.\n\n## Review loop\n\nExport the JSON brief and run it with ui/run_study.py from the OnKoLoop repository. Load the resulting hypotheses.json into the UI. Generation proposes hypotheses; it does not establish computed verdicts. Keep literature context separate from statistical evidence.\n`
}
