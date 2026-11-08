import { describe, expect, test } from "bun:test"
import { runActivity } from "./activity"
import { exampleStudy, parseStudy } from "./model"

describe("recorded run activity", () => {
  test("does not invent evidence, judging, or execution for the example", () => {
    const steps = runActivity(exampleStudy)
    expect(steps[0].status).toBe("Not recorded")
    expect(steps[2].status).toBe("Not recorded")
    expect(steps[3].status).toBe("Not recorded")
    expect(steps[4].status).toBe("Proposed")
  })
  test("uses recorded claims and judge identity and preserves the reviewer summary", () => {
    const study = parseStudy(
      JSON.stringify({
        run_meta: { source_claim_ledger: [{ id: "C1" }], judge: { model: "fixed-judge" } },
        hypotheses: [
          {
            statement: "A testable alternative",
            critic_review: "The control is missing.",
            evidence: [{ source: "paper", text: "An observation" }],
          },
        ],
      }),
      "hypotheses.json",
    )
    const steps = runActivity(study)
    expect(steps[0].detail).toContain("1 source claims")
    expect(steps[2].status).toBe("Recorded")
    expect(steps[3].detail).toContain("fixed-judge")
    expect(steps[4].status).toBe("Not recorded")
    expect(study.hypotheses[0].critic_review).toBe("The control is missing.")
  })
})
