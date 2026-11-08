import { expect, test } from "@playwright/test"

const sample = {
  format: "onkoloop-study",
  version: 1,
  draft: {
    title: "Imported brief",
    mode: "paper_only",
    paper: "paper.pdf",
    data: "",
    question: "Does the signal persist?",
    internet: false,
  },
}
const result = {
  run_meta: { title: "Actual generator output", provider: "mock" },
  hypotheses: [
    {
      statement: "An imported alternative explanation",
      domain: "Mechanistic",
      null_confounder: "Batch effects",
      decisive_test: "A controlled comparison",
      analysis_contract: { kind: "rna_seq" },
      evidence: [{ source: "source paper", axis: "paper_retrieval", text: "A reported observation" }],
    },
  ],
}

test.beforeEach(async ({ page }) => {
  await page.goto("/")
})

test("creates, edits, persists, exports, and deletes a study without contacting a model", async ({ page }) => {
  const unexpected: string[] = []
  page.on("request", (request) => {
    if (new URL(request.url()).origin !== new URL(page.url()).origin) unexpected.push(request.url())
  })
  await page.getByRole("button", { name: "New study", exact: true }).click()
  await page.getByLabel("Study name", { exact: true }).fill("My data question")
  await page.getByLabel("Data + question", { exact: true }).check()
  await page.getByLabel("Dataset path", { exact: true }).fill("inputs/counts.csv")
  await page.getByLabel("Scientific question", { exact: true }).fill("What explains this association?")
  await page.getByRole("button", { name: "Save study", exact: true }).click()
  await expect(page.getByRole("heading", { name: "My data question", exact: true })).toBeVisible()
  await expect(page.locator("code").first()).toContainText("python ui/run_study.py")
  await page.getByRole("button", { name: "Edit study", exact: true }).click()
  await page.getByLabel("Study name", { exact: true }).fill("Edited data question")
  await page.getByRole("button", { name: "Save study", exact: true }).click()
  const downloaded = page.waitForEvent("download")
  await page.getByRole("button", { name: "Export JSON", exact: false }).click()
  const download = await downloaded
  expect(download.suggestedFilename()).toBe("edited-data-question.onkoloop.json")
  const stream = await download.createReadStream()
  const chunks: Buffer[] = []
  for await (const chunk of stream!) chunks.push(Buffer.from(chunk))
  const brief = JSON.parse(Buffer.concat(chunks).toString())
  expect(brief.draft.question).toBe("What explains this association?")
  expect(brief.draft.paper).toBe("")
  expect(brief.draft.internet).toBe(true)
  await page.reload()
  await page.getByRole("button", { name: "My studies", exact: true }).click()
  await page.getByRole("button", { name: /Edited data question/ }).click()
  await expect(page.getByRole("heading", { name: "What explains this association?", exact: true })).toBeVisible()
  await page.getByRole("button", { name: "Delete study", exact: true }).click()
  await page.getByRole("button", { name: "Keep study", exact: true }).click()
  await expect(page.getByRole("heading", { name: "Edited data question", exact: true })).toBeVisible()
  await page.getByRole("button", { name: "Delete study", exact: true }).click()
  await page.getByRole("button", { name: "Confirm delete", exact: true }).click()
  await expect(page.getByRole("heading", { name: "A good study starts with a question." })).toBeVisible()
  expect(unexpected).toEqual([])
})

test("imports portable briefs and rejects malformed files", async ({ page }) => {
  await page.getByRole("button", { name: "My studies", exact: true }).click()
  const picker = page.locator('input[type="file"]').last()
  await picker.setInputFiles({ name: "bad.json", mimeType: "application/json", buffer: Buffer.from("{}") })
  await expect(page.getByRole("alert")).toContainText("Choose an OnKoLoop study brief")
  await picker.setInputFiles({
    name: "imported.onkoloop.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(sample)),
  })
  await expect(page.getByRole("heading", { name: "Imported brief", exact: true })).toBeVisible()
  await expect(page.getByRole("heading", { name: "Does the signal persist?", exact: true })).toBeVisible()
  await expect(page.getByRole("alert")).toHaveCount(0)
})

test("imports real result schema, filters cards, and keeps results when visiting studies", async ({ page }) => {
  await page.getByRole("button", { name: "Load results", exact: true }).click()
  const picker = page.locator('.onko-import input[type="file"]')
  await picker.setInputFiles({
    name: "hypotheses.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(result)),
  })
  await expect(page.getByRole("heading", { name: "Actual generator output", exact: true })).toBeVisible()
  await expect(page.getByText("Dry-run output uses synthetic model responses.", { exact: false })).toBeVisible()
  await page.getByRole("button", { name: "View all", exact: true }).click()
  await expect(page.getByText("Batch effects", { exact: true })).toBeVisible()
  await page.getByRole("textbox", { name: "Search hypotheses" }).fill("missing")
  await expect(page.getByText("No hypotheses match this search.")).toBeVisible()
  await page.getByRole("button", { name: "Analysis contract", exact: true }).click()
  await expect(page.getByText("rna_seq", { exact: true })).toBeVisible()
  await page.getByRole("button", { name: "Provenance", exact: true }).click()
  await expect(page.getByText("A reported observation", { exact: true })).toBeVisible()
  await page.getByRole("button", { name: "My studies", exact: true }).click()
  await page.getByRole("button", { name: "Results workspace", exact: true }).click()
  await expect(page.getByRole("heading", { name: "Actual generator output", exact: true })).toBeVisible()
  await page.getByRole("button", { name: "Load results", exact: true }).click()
  await picker.setInputFiles({ name: "bad.json", mimeType: "application/json", buffer: Buffer.from("{}") })
  await expect(page.getByRole("alert")).toContainText("hypotheses array")
  await expect(page.getByRole("heading", { name: "Actual generator output", exact: true })).toBeVisible()
})

test("supports narrow screens, keyboard dismissal, and a persistent theme", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByRole("heading", { name: "OnKoLoop Preview" }).waitFor()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.getByRole("button", { name: "New study", exact: true }).click()
  await expect(page.getByLabel("Study name", { exact: true })).toBeFocused()
  await page.keyboard.press("Escape")
  await expect(page.getByRole("dialog")).toHaveCount(0)
  await page.getByRole("button", { name: "Switch to dark theme", exact: true }).click()
  await page.reload()
  await expect(page.locator("html")).toHaveAttribute("data-color-scheme", "dark")
  await page.getByRole("button", { name: "My studies", exact: true }).click()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test("shows recorded activity and reviewer explanations", async ({ page }) => {
  await page.getByRole("button", { name: "Activity", exact: true }).click()
  await expect(page.getByText("Illustrative example. No model or analysis has run.")).toBeVisible()
  await expect(page.locator(".activity-status").filter({ hasText: "Not recorded" })).toHaveCount(3)
  await page.getByRole("button", { name: "Load results", exact: true }).click()
  await page.locator('.onko-import input[type="file"]').setInputFiles({
    name: "hypotheses.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify({
        ...result,
        run_meta: {
          ...result.run_meta,
          source_claim_ledger: [{ id: "C1" }],
          judge: { model: "fixed-judge" },
          public_api_status: {
            europe_pmc: { enabled: true, claim_statuses: { C1: "unavailable: HTTP 503" } },
            semantic_scholar: { enabled: true, status: "no_recommendations_found" },
          },
        },
        hypotheses: [{ ...result.hypotheses[0], critic_review: "The proposed control does not account for batch." }],
      }),
    ),
  })
  await expect(page.getByRole("heading", { name: "Actual generator output", exact: true })).toBeVisible()
  await page.getByRole("button", { name: "Activity", exact: true }).click()
  await expect(page.getByText("Judge: fixed-judge.", { exact: false })).toBeVisible()
  await expect(page.getByText("Some lookups unavailable — inspect provenance")).toBeVisible()
  await expect(page.getByText("No recommendations found")).toBeVisible()
  await expect(page.getByText("1 source claims extracted.")).toBeVisible()
  await page.screenshot({ path: "/tmp/onkoloop-activity-desktop.png", fullPage: true })
  await page.setViewportSize({ width: 390, height: 844 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.screenshot({ path: "/tmp/onkoloop-activity-mobile.png", fullPage: true })
  await expect(page.getByText("This is a saved run, not a live connection.", { exact: false })).toBeVisible()
  await page.getByRole("button", { name: "Review hypotheses", exact: true }).click()
  await expect(page.getByText("The proposed control does not account for batch.")).toBeVisible()
})

test("keeps large result lists bounded and searches across all pages", async ({ page }) => {
  await page.getByRole("button", { name: "Load results", exact: true }).click()
  await page.locator('.onko-import input[type="file"]').setInputFiles({
    name: "large.json",
    mimeType: "application/json",
    buffer: Buffer.from(
      JSON.stringify({
        run_meta: { title: "Large run" },
        hypotheses: Array.from({ length: 1500 }, (_, index) => ({
          ...result.hypotheses[0],
          id: `h-${index}`,
          statement: `Hypothesis number ${index}`,
        })),
      }),
    ),
  })
  await expect(page.getByRole("heading", { name: "Large run", exact: true })).toBeVisible()
  await page.getByRole("button", { name: "View all", exact: true }).click()
  await expect(page.locator(".onko-list > button")).toHaveCount(50)
  await page.getByRole("button", { name: "Next", exact: true }).click()
  await expect(page.getByText("Page 2 of 30")).toBeVisible()
  await page.getByRole("textbox", { name: "Search hypotheses" }).fill("number 1499")
  await expect(page.locator(".onko-list > button")).toHaveCount(1)
  await page.locator(".onko-list > button").click()
  await expect(page.locator(".onko-detail h3")).toHaveText("Hypothesis number 1499")
})
