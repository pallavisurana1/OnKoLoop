import { describe, expect, test } from "bun:test"
import { filename, parseBrief, researchBrief, restoreLibrary, serializeBrief, validateDraft, type Brief } from "./brief"
import { emptyDraft, exampleStudy, parseStudy } from "./model"

const brief: Brief = {
  id: "study-1",
  created: "2026-09-23T12:00:00Z",
  updated: "2026-09-23T12:00:00Z",
  draft: {
    ...emptyDraft,
    title: "Lung / tumor study",
    paper: "paper.pdf",
    data: "counts.csv",
    question: "What explains the signal?",
  },
}

describe("portable study briefs", () => {
  test("exports a versioned brief that can be reimported without losing the question or network choice", () => {
    expect(parseBrief(serializeBrief(brief))).toEqual(brief.draft)
    expect(parseBrief(serializeBrief({ ...brief, draft: { ...brief.draft, internet: true } })).internet).toBe(true)
    expect(filename(brief)).toBe("lung-tumor-study.onkoloop.json")
    expect(researchBrief(brief)).toContain("What explains the signal?")
    expect(researchBrief(brief)).toContain("no analysis executed")
  })
  test("restores a study library and refuses malformed or ambiguous metadata", () => {
    expect(restoreLibrary(JSON.stringify([brief]))).toEqual([brief])
    expect(restoreLibrary(null)).toEqual([])
    for (const value of [
      "{}",
      "null",
      "[{}]",
      JSON.stringify([brief, brief]),
      JSON.stringify([{ ...brief, updated: "invalid" }]),
    ])
      expect(() => restoreLibrary(value)).toThrow()
  })
  test("validates entry modes and strips inputs from a previous mode", () => {
    expect(validateDraft({ ...brief.draft, mode: "paper_only" }).data).toBe("")
    expect(validateDraft({ ...brief.draft, mode: "data_only" }).paper).toBe("")
    for (const draft of [
      { ...brief.draft, mode: "unexpected" },
      { ...brief.draft, internet: "false" },
      { ...brief.draft, title: " " },
      { ...brief.draft, mode: "data_only", question: "" },
      { ...brief.draft, paper: 7 },
      { ...brief.draft, data: "" },
    ])
      expect(() => validateDraft(draft)).toThrow()
  })
  test("does not mistake arbitrary JSON or generator output for a study brief", () => {
    for (const input of ["[]", "null", "{}", '{"hypotheses":[]}', '{"format":"onkoloop-study","version":2}'])
      expect(() => parseBrief(input)).toThrow()
  })
})

describe("generator output", () => {
  test("imports actual comparison fields, context axes, and rejection counts without inventing verdicts", () => {
    const study = parseStudy(
      JSON.stringify({
        run_meta: { provider: "ollama" },
        hypotheses: [
          {
            statement: "Alternative explanation",
            analysis_contract: { modality: "survival" },
            evidence: [{ source: "paper", text: "Observation", axis: "paper_retrieval" }],
          },
        ],
        rejected_hypotheses: [{}],
      }),
      "hypotheses.json",
    )
    expect(study.example).toBe(false)
    expect(study.synthetic).toBe(false)
    expect(study.rejected).toBe(1)
    expect(study.hypotheses[0].analysis_contract).toEqual({ modality: "survival" })
    expect(study.hypotheses[0].decisive_test).toBe("")
    expect(study.hypotheses[0].evidence[0].axis).toBe("paper_retrieval")
  })
  test("handles empty results, rejects malformed cards, and keeps duplicate IDs selectable", () => {
    expect(parseStudy('{"hypotheses":[]}', "file.json").hypotheses).toEqual([])
    for (const text of ["{}", "null", '{"hypotheses":[null]}', '{"hypotheses":[{"statement":" "}]}'])
      expect(() => parseStudy(text, "file.json")).toThrow()
    const study = parseStudy(
      '{"hypotheses":[{"id":"same","statement":"A"},{"id":"same","statement":"B"}]}',
      "file.json",
    )
    expect(new Set(study.hypotheses.map((h) => h.id)).size).toBe(2)
  })
  test("marks imported mock and dry-run output as synthetic", () => {
    for (const run_meta of [{ provider: "mock" }, { model_profile: "dry_run" }]) {
      expect(parseStudy(JSON.stringify({ run_meta, hypotheses: [] }), "hypotheses.json").synthetic).toBe(true)
    }
  })

  test("keeps illustrative hypotheses visibly separate from executed results", () => {
    expect(exampleStudy.example).toBe(true)
    expect(exampleStudy.hypotheses.every((item) => item.evidence.length === 0)).toBe(true)
  })
})
