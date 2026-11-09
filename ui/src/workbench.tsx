import { createMemo, createSignal, For, onCleanup, onMount, Show, type JSX } from "solid-js"
import { createStore } from "solid-js/store"
import {
  IconArrowRight,
  IconBookOpen,
  IconCheckCircle,
  IconChevronLeft,
  IconFile,
  IconFlask,
  IconPlus,
  IconSearch,
  IconShield,
  IconX,
} from "./icons"
import { emptyDraft, exampleStudy, draftError, type Draft, type Study } from "./model"
import { RunActivity } from "./run-activity"
import "./workbench.css"

const tabs = ["Overview", "Hypotheses", "Analysis contract", "Activity", "Provenance"] as const
type Tab = (typeof tabs)[number]
const readable = (value: unknown): string =>
  typeof value === "string" ? value : (JSON.stringify(value, null, 2) ?? "Not recorded")

export function OnKoLoopWorkbench(props: {
  project: string
  onBack: () => void
  onPlan: (draft: Draft) => void
  accessory?: JSX.Element
}): JSX.Element {
  const [state, set] = createStore({
    tab: "Overview" as Tab,
    selected: "example-1",
    query: "",
    domain: "All perspectives",
    modal: false,
    importing: false,
    loading: false,
    error: "",
  })
  const [study, setStudy] = createSignal<Study>(exampleStudy)
  const [page, setPage] = createSignal(1)
  const pageSize = 50
  const searchIndex = createMemo(() =>
    study().hypotheses.map((item) => ({
      item,
      text: `${item.statement} ${item.domain} ${item.source_claim_summary}`.toLowerCase(),
    })),
  )
  const selected = createMemo(() => study().hypotheses.find((item) => item.id === state.selected))
  const domains = createMemo(() => [...new Set(study().hypotheses.map((item) => item.domain))])
  const filtered = createMemo(() => {
    const query = state.query.trim().toLowerCase()
    return searchIndex()
      .filter(
        ({ item, text }) =>
          (state.domain === "All perspectives" || item.domain === state.domain) && text.includes(query),
      )
      .map(({ item }) => item)
  })
  const visible = createMemo(() => filtered().slice((page() - 1) * pageSize, page() * pageSize))
  let input: HTMLInputElement | undefined
  let worker: Worker | undefined
  let live = true
  onCleanup(() => {
    live = false
    worker?.terminate()
  })
  const receive = (next: Study) => {
    if (!live) return
    setStudy(next)
    setPage(1)
    set({
      selected: next.hypotheses[0]?.id ?? "",
      tab: "Overview",
      query: "",
      domain: "All perspectives",
      error: "",
      importing: false,
    })
  }
  const fail = (error: unknown) => {
    if (live) set("error", error instanceof Error ? error.message : "Unable to load study.")
  }
  const upload = async (file?: File) => {
    if (!file || state.loading) return
    if (file.size > 10 * 1024 * 1024) return fail(new Error("Choose a hypotheses.json file smaller than 10 MB."))
    set({ loading: true, error: "" })
    // Parsing and schema normalization run off the main thread, keeping input responsive.
    worker?.terminate()
    try {
      worker = new Worker(new URL("./study.worker.ts", import.meta.url), { type: "module" })
      worker.onmessage = (event: MessageEvent<{ study?: Study; error?: string }>) => {
        if (!live) return
        if (event.data.study) receive(event.data.study)
        else fail(new Error(event.data.error || "Unable to read results."))
        set("loading", false)
        worker?.terminate()
        worker = undefined
      }
      worker.onerror = () => {
        fail(new Error("Could not read this file. Please try loading it again."))
        if (live) set("loading", false)
        worker?.terminate()
        worker = undefined
      }
      worker.postMessage(file)
    } catch (error) {
      fail(error)
      set("loading", false)
    }
  }
  const select = (id: string) => set({ selected: id, tab: "Hypotheses" })

  return (
    <div class="onko" aria-busy={state.loading}>
      <header class="onko-topbar">
        <button class="onko-back" onClick={props.onBack}>
          <IconChevronLeft size={16} /> My studies
        </button>
        <span class="onko-breadcrumb">/</span>
        <span class="onko-project" title={props.project}>
          {props.project}
        </span>
        <span class="onko-local">
          <span /> Files stay in your browser
        </span>
        {props.accessory}
      </header>
      <main class="onko-scroll" id="results-main" tabIndex={-1}>
        <div class="onko-content">
          <div class="onko-heading">
            <div class="onko-brand">
              <span class="onko-mark">
                <IconFlask size={20} />
              </span>
              <div>
                <div class="onko-eyebrow">LOCAL-FIRST CANCER RESEARCH</div>
                <h1>
                  OnKoLoop<span class="onko-beta">Preview</span>
                </h1>
              </div>
            </div>
            <div class="onko-actions">
              <button class="onko-button" disabled={state.loading} onClick={() => set("importing", !state.importing)}>
                <IconFile size={16} /> Load results
              </button>
              <button class="onko-button onko-primary" onClick={() => set("modal", true)}>
                <IconPlus size={16} /> New study
              </button>
            </div>
          </div>
          <p class="onko-intro">Load a run. Review the evidence. Choose the next test.</p>
          <Show when={state.loading}>
            <div class="onko-notice" role="status" aria-live="polite">
              Reading results… You can keep using the workspace.
            </div>
          </Show>
          <Show when={state.importing}>
            <div class="onko-import">
              <div>
                <strong>Open a completed generator run</strong>
                <p>Choose a hypotheses.json file produced by OnKoLoop. It is read locally and never uploaded.</p>
              </div>
              <button class="onko-button" type="button" disabled={state.loading} onClick={() => input?.click()}>
                Choose JSON file
              </button>
              <input
                ref={input}
                hidden
                type="file"
                accept=".json,application/json"
                onChange={(event) => {
                  void upload(event.currentTarget.files?.[0])
                  event.currentTarget.value = ""
                }}
              />
            </div>
          </Show>
          <Show when={state.error}>
            <div class="onko-error" role="alert">
              {state.error}
            </div>
          </Show>
          <section class="onko-study" aria-labelledby="onko-study-title">
            <div class="onko-study-copy">
              <div class="onko-eyebrow">
                <span class="onko-dot" />{" "}
                {study().example
                  ? "EXAMPLE STUDY"
                  : study().synthetic
                    ? "SYNTHETIC TEST OUTPUT"
                    : "IMPORTED GENERATOR OUTPUT"}
              </div>
              <h2 id="onko-study-title">{study().title}</h2>
              <p>
                {study().example
                  ? "Explore competing explanations for a bulk RNA-seq signal in lung adenocarcinoma."
                  : study().source}
              </p>
              <div class="onko-tags">
                <span>
                  <IconBookOpen size={12} /> {study().example ? "Paper + data" : "Hypothesis review"}
                </span>
                <span>
                  {study().example ? "TCGA-LUAD · illustrative" : `${study().hypotheses.length} comparison cards`}
                </span>
                <span>Local-first research</span>
              </div>
            </div>
          </section>
          <div class="onko-notice">
            <IconShield size={16} />
            <span>
              {study().example
                ? "Illustrative hypotheses, not scientific findings. No analysis has been executed."
                : study().synthetic
                  ? "Dry-run output uses synthetic model responses. It is a software test, not scientific evidence."
                  : "Generator output contains proposed explanations. Ranking and literature context are not computed verdicts."}
            </span>
          </div>
          <nav class="onko-tabs" aria-label="Study sections">
            <For each={tabs}>
              {(tab) => (
                <button aria-current={state.tab === tab ? "page" : undefined} onClick={() => set("tab", tab)}>
                  {tab}
                  <Show when={tab === "Hypotheses"}>
                    <span>{study().hypotheses.length}</span>
                  </Show>
                </button>
              )}
            </For>
          </nav>

          <Show when={state.tab === "Overview"}>
            <section class="onko-flow" aria-label="Research workflow">
              <For each={["Source & question", "Competing hypotheses", "Analysis contract", "Evidence & report"]}>
                {(step, index) => (
                  <div class="workflow-stage">
                    <span class="onko-step">0{index() + 1}</span>
                    <div>
                      <strong>{step}</strong>
                      <small>
                        {
                          [
                            "Define the observation",
                            "Compare explanations",
                            "Specify a decisive test",
                            "Review computed results",
                          ][index()]
                        }
                      </small>
                    </div>
                    <Show when={index() < 3}>
                      <IconArrowRight size={16} />
                    </Show>
                  </div>
                )}
              </For>
            </section>
            <div class="onko-grid">
              <section>
                <div class="onko-section-title">
                  <h3>Competing explanations</h3>
                  <button onClick={() => set("tab", "Hypotheses")}>
                    View all <IconArrowRight size={14} />
                  </button>
                </div>
                <p class="onko-muted">One observation. Multiple explanations worth testing.</p>
                <div class="onko-cards">
                  <For each={study().hypotheses.slice(0, 3)}>
                    {(item, index) => (
                      <button class="onko-card" onClick={() => select(item.id)}>
                        <div class="onko-card-top">
                          <span class="onko-card-number">H{String(index() + 1).padStart(2, "0")}</span>
                          <span class="onko-perspective">{item.domain}</span>
                          <IconArrowRight size={16} />
                        </div>
                        <h4>{item.statement}</h4>
                        <p>{item.discriminating_prediction || "Open the comparison card to review this hypothesis."}</p>
                        <span class="onko-card-footer">
                          Review comparison card <IconArrowRight size={14} />
                        </span>
                      </button>
                    )}
                  </For>
                  <Show when={!study().hypotheses.length}>
                    <div class="onko-empty">
                      This run contains no ranked hypotheses. Review the original output for rejected proposals.
                    </div>
                  </Show>
                </div>
              </section>
              <aside class="onko-aside">
                <div class="onko-aside-icon">
                  <IconCheckCircle size={20} />
                </div>
                <h3>Make the next test count.</h3>
                <p>Check what would distinguish the alternative from the source claim before running an analysis.</p>
                <ul>
                  <li>Identify the shared observation</li>
                  <li>Name the null and confounders</li>
                  <li>Verify the data contract</li>
                </ul>
                <button class="onko-button" disabled={!selected()} onClick={() => set("tab", "Analysis contract")}>
                  Review analysis contract <IconArrowRight size={14} />
                </button>
                <div class="onko-aside-note">Execution requires a compatible, validated capability.</div>
              </aside>
            </div>
          </Show>

          <Show when={state.tab === "Hypotheses"}>
            <div class="onko-filter">
              <label>
                <IconSearch size={16} />
                <input
                  aria-label="Search hypotheses"
                  placeholder="Search hypotheses or source claims…"
                  value={state.query}
                  onInput={(event) => {
                    setPage(1)
                    set("query", event.currentTarget.value)
                  }}
                />
              </label>
              <select
                aria-label="Filter by perspective"
                value={state.domain}
                onChange={(event) => {
                  setPage(1)
                  set("domain", event.currentTarget.value)
                }}
              >
                <option>All perspectives</option>
                <For each={domains()}>{(domain) => <option>{domain}</option>}</For>
              </select>
              <span>{filtered().length} cards</span>
            </div>
            <div class="onko-review">
              <div class="onko-list">
                <For each={visible()}>
                  {(item) => (
                    <button
                      classList={{ selected: state.selected === item.id }}
                      onClick={() => set("selected", item.id)}
                    >
                      <span class="onko-eyebrow">{item.domain}</span>
                      <strong>{item.statement}</strong>
                      <span>
                        Open comparison <IconArrowRight size={14} />
                      </span>
                    </button>
                  )}
                </For>
                <Show when={!filtered().length}>
                  <div class="onko-empty">No hypotheses match this search.</div>
                </Show>
                <Show when={filtered().length > pageSize}>
                  <div class="onko-pagination" aria-label="Hypothesis pages">
                    <button class="onko-button" disabled={page() === 1} onClick={() => setPage(page() - 1)}>
                      Previous
                    </button>
                    <span>
                      Page {page()} of {Math.ceil(filtered().length / pageSize)}
                    </span>
                    <button
                      class="onko-button"
                      disabled={page() * pageSize >= filtered().length}
                      onClick={() => setPage(page() + 1)}
                    >
                      Next
                    </button>
                  </div>
                </Show>
              </div>
              <Show
                when={selected()}
                fallback={<div class="onko-empty">Select a hypothesis to review its comparison card.</div>}
              >
                {(item) => (
                  <article class="onko-detail">
                    <div class="onko-eyebrow">COMPARISON CARD · {item().domain}</div>
                    <h3>{item().statement}</h3>
                    <For
                      each={[
                        ["Source claim", item().source_claim_summary],
                        ["Competing explanation", item().alternative],
                        ["Shared observation", item().shared_observation],
                        ["Null / confounder", item().null_confounder],
                        ["Discriminating prediction", item().discriminating_prediction],
                        ["Decisive test", item().decisive_test],
                        ["Known vs. speculative", item().known_vs_speculative],
                      ]}
                    >
                      {([label, value]) => (
                        <div class="onko-detail-row">
                          <h4>{label}</h4>
                          <p>{value || "Not recorded in this output."}</p>
                        </div>
                      )}
                    </For>
                    <Show when={item().critic_review}>
                      <div class="onko-detail-row">
                        <h4>Reviewer explanation</h4>
                        <p>{item().critic_review}</p>
                      </div>
                    </Show>
                    <button class="onko-button" onClick={() => set("tab", "Analysis contract")}>
                      Inspect this analysis contract <IconArrowRight size={14} />
                    </button>
                  </article>
                )}
              </Show>
            </div>
          </Show>

          <Show when={state.tab === "Analysis contract"}>
            <Show when={selected()} fallback={<div class="onko-empty">No hypothesis is available to inspect.</div>}>
              {(item) => (
                <>
                  <div class="onko-section-title">
                    <h3>What would test this explanation?</h3>
                    <button onClick={() => set("tab", "Hypotheses")}>Change hypothesis</button>
                  </div>
                  <p class="onko-muted">{item().statement}</p>
                  <div class="onko-contract-grid">
                    <section class="onko-panel">
                      <div class="onko-eyebrow">ANALYSIS CONTRACT</div>
                      <RecordFields value={item().analysis_contract} />
                    </section>
                    <section class="onko-panel">
                      <div class="onko-eyebrow">DATASET SUITABILITY</div>
                      <RecordFields value={item().dataset_suitability} />
                      <div class="onko-notice">
                        <IconShield size={16} />
                        <span>A proposed contract does not establish that the data or an executor is ready.</span>
                      </div>
                    </section>
                  </div>
                </>
              )}
            </Show>
          </Show>

          <Show when={state.tab === "Activity"}>
            <RunActivity study={study()} onReview={() => set("tab", "Hypotheses")} />
          </Show>
          <Show when={state.tab === "Provenance"}>
            <div class="onko-section-title">
              <h3>Keep the evidence traceable.</h3>
            </div>
            <p class="onko-muted">Source context and statistical evidence play different roles.</p>
            <div class="onko-contract-grid">
              <section class="onko-panel">
                <div class="onko-eyebrow">RUN RECORD</div>
                <div class="onko-detail-row">
                  <h4>Source</h4>
                  <p>{study().source}</p>
                </div>
                <div class="onko-detail-row">
                  <h4>Excluded from ranking</h4>
                  <p>{study().rejected} rejected proposals retained in the original file for audit.</p>
                </div>
                <RecordFields
                  value={Object.fromEntries(
                    Object.entries(study().meta).filter(
                      ([key]) =>
                        ![
                          "raw_llm_events",
                          "source_claim_ledger",
                          "evidence_graph",
                          "execution_metrics",
                          "related_papers",
                        ].includes(key),
                    ),
                  )}
                />
              </section>
              <section class="onko-panel">
                <div class="onko-eyebrow">CONTEXT FOR SELECTED HYPOTHESIS</div>
                <p class="onko-muted">{selected()?.statement || "No hypothesis selected."}</p>
                <For each={selected()?.evidence ?? []}>
                  {(item) => (
                    <div class="onko-detail-row">
                      <h4>{item.source || "Source not recorded"}</h4>
                      <span class="onko-perspective">{item.axis}</span>
                      <p>{item.text}</p>
                    </div>
                  )}
                </For>
                <Show when={!selected()?.evidence.length}>
                  <div class="onko-empty">
                    <IconBookOpen size={20} />
                    <p>
                      No source evidence recorded
                      {study().example ? " in this illustrative study" : " for this hypothesis"}.
                    </p>
                  </div>
                </Show>
                <div class="onko-notice">
                  <IconShield size={16} />
                  <span>
                    Literature and biological context do not change a p-value, FDR, method, or computed verdict.
                  </span>
                </div>
              </section>
            </div>
          </Show>
          <footer class="onko-footer">
            <span>
              OnKoLoop <span>·</span> A workspace for testable cancer research
            </span>
            <span>Hypothesize. Test. Refine.</span>
          </footer>
        </div>
      </main>
      <Show when={state.modal}>
        <StudyDialog
          onClose={() => set("modal", false)}
          onPlan={(draft) => {
            set("modal", false)
            props.onPlan(draft)
          }}
        />
      </Show>
    </div>
  )
}

function RecordFields(props: { value: Record<string, unknown> }) {
  return (
    <Show when={Object.keys(props.value).length} fallback={<p class="onko-muted">Not recorded in this output.</p>}>
      <dl class="onko-record">
        <For each={Object.entries(props.value)}>
          {([key, value]) => (
            <div>
              <dt>{key.replaceAll("_", " ")}</dt>
              <dd>
                <FieldValue value={value} />
              </dd>
            </div>
          )}
        </For>
      </dl>
    </Show>
  )
}

function FieldValue(props: { value: unknown }) {
  const [expanded, setExpanded] = createSignal(false)
  const complex = () => typeof props.value === "object" && props.value !== null
  return (
    <Show when={complex()} fallback={<>{readable(props.value)}</>}>
      <details onToggle={(event) => setExpanded(event.currentTarget.open)}>
        <summary>View details</summary>
        <Show when={expanded()}>
          <pre class="record-value">{readable(props.value)}</pre>
        </Show>
      </details>
    </Show>
  )
}

export function StudyDialog(props: { initial?: Draft; onClose: () => void; onPlan: (draft: Draft) => void }) {
  const [state, set] = createStore({ draft: { ...(props.initial ?? emptyDraft) }, error: "" })
  let dialog!: HTMLDialogElement
  onMount(() => dialog.showModal())
  return (
    <dialog
      ref={dialog}
      class="onko-dialog"
      aria-labelledby="onko-dialog-title"
      onClose={props.onClose}
      onClick={(event) => {
        if (event.target === dialog) {
          const rect = dialog.getBoundingClientRect()
          if (
            event.clientX < rect.left ||
            event.clientX > rect.right ||
            event.clientY < rect.top ||
            event.clientY > rect.bottom
          )
            dialog.close()
        }
      }}
    >
      <form
        onSubmit={(event) => {
          event.preventDefault()
          const error = draftError(state.draft)
          set("error", error ?? "")
          if (!error) props.onPlan({ ...state.draft })
        }}
      >
        <div class="onko-section-title">
          <div>
            <div class="onko-eyebrow">START A RESEARCH LOOP</div>
            <h2 id="onko-dialog-title">{props.initial ? "Edit study" : "New study"}</h2>
          </div>
          <button type="button" aria-label="Close new study" onClick={() => dialog.close()}>
            <IconX size={18} />
          </button>
        </div>
        <p class="onko-muted">
          Define your starting point. Save a study brief, then use your local OnKoLoop environment to run it.
        </p>
        <label class="onko-field">
          Study name
          <input
            autofocus
            required
            maxLength={200}
            placeholder="e.g. Lung tumor expression study"
            value={state.draft.title}
            onInput={(e) => set("draft", "title", e.currentTarget.value)}
          />
        </label>
        <fieldset class="onko-modes">
          <legend>Start with</legend>
          <For
            each={
              [
                ["paper_only", "Paper"],
                ["paper_data", "Paper + data"],
                ["data_only", "Data + question"],
              ] as const
            }
          >
            {([mode, label]) => (
              <label classList={{ selected: state.draft.mode === mode }}>
                <input
                  type="radio"
                  name="entry-mode"
                  checked={state.draft.mode === mode}
                  onChange={() => set("draft", "mode", mode)}
                />
                {label}
              </label>
            )}
          </For>
        </fieldset>
        <Show when={state.draft.mode !== "data_only"}>
          <label class="onko-field">
            Paper path
            <input
              required
              maxLength={4096}
              placeholder="inputs/papers/study.pdf"
              value={state.draft.paper}
              onInput={(e) => set("draft", "paper", e.currentTarget.value)}
            />
          </label>
        </Show>
        <Show when={state.draft.mode !== "paper_only"}>
          <label class="onko-field">
            Dataset path
            <input
              required
              maxLength={4096}
              placeholder="inputs/data/counts.csv"
              value={state.draft.data}
              onInput={(e) => set("draft", "data", e.currentTarget.value)}
            />
          </label>
        </Show>
        <label class="onko-field">
          Scientific question {state.draft.mode !== "data_only" ? "(optional)" : ""}
          <textarea
            required={state.draft.mode === "data_only"}
            rows={3}
            maxLength={8000}
            placeholder="What observation would you like to explain or test?"
            value={state.draft.question}
            onInput={(e) => set("draft", "question", e.currentTarget.value)}
          />
        </label>
        <label class="onko-checkbox">
          <input
            type="checkbox"
            checked={state.draft.internet}
            onChange={(e) => set("draft", "internet", e.currentTarget.checked)}
          />
          <span>
            Allow public literature context
            <small>On by default. Turn off for offline generation; sources retain their provenance.</small>
          </span>
        </label>
        <Show when={state.error}>
          <p class="onko-error" role="alert">
            {state.error}
          </p>
        </Show>
        <div class="onko-dialog-actions">
          <button class="onko-button" type="button" onClick={() => dialog.close()}>
            Cancel
          </button>
          <button class="onko-button onko-primary" type="submit">
            Save study <IconArrowRight size={16} />
          </button>
        </div>
      </form>
    </dialog>
  )
}
