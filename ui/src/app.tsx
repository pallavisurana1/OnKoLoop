import { createMemo, For, Show, type JSX } from "solid-js"
import { createStore } from "solid-js/store"
import { OnKoLoopWorkbench, StudyDialog } from "./workbench"
import { IconArrowRight, IconBookOpen, IconChevronLeft, IconFile, IconFlask, IconPlus } from "./icons"
import {
  filename,
  libraryKey,
  modeLabel,
  parseBrief,
  researchBrief,
  restoreLibrary,
  serializeBrief,
  validateDraft,
  type Brief,
} from "./brief"
import { type Draft } from "./model"
import "./library.css"

function initial() {
  try {
    return {
      briefs: restoreLibrary(localStorage.getItem(libraryKey)),
      error: "",
      theme: localStorage.getItem("onkoloop.theme") === "dark" ? ("dark" as const) : ("light" as const),
    }
  } catch {
    return {
      briefs: [] as Brief[],
      error:
        "Saved studies could not be read. You can import an exported brief. New studies will replace unreadable browser storage.",
      theme: "light" as const,
    }
  }
}

function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const link = document.createElement("a")
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function App(): JSX.Element {
  const [state, set] = createStore({
    ...initial(),
    screen: "results",
    selected: "",
    modal: false,
    editing: false,
    query: "",
    deleting: false,
  })
  document.documentElement.dataset.colorScheme = state.theme
  const active = createMemo(() => state.briefs.find((brief) => brief.id === state.selected))
  const filtered = createMemo(() =>
    state.briefs.filter((brief) =>
      `${brief.draft.title} ${brief.draft.question}`.toLowerCase().includes(state.query.toLowerCase()),
    ),
  )
  let input: HTMLInputElement | undefined
  const persist = (briefs: Brief[]) => {
    set({ briefs, error: "" })
    try {
      localStorage.setItem(libraryKey, JSON.stringify(briefs))
    } catch {
      set(
        "error",
        "Browser storage is unavailable or full. Your changes are kept in this tab only; export a JSON brief to keep them.",
      )
    }
  }
  const save = (draft: Draft) => {
    const normalized = validateDraft(draft)
    const existing = state.editing ? active() : undefined
    const brief: Brief = {
      id: existing?.id ?? crypto.randomUUID(),
      created: existing?.created ?? new Date().toISOString(),
      updated: new Date().toISOString(),
      draft: normalized,
    }
    persist([brief, ...state.briefs.filter((item) => item.id !== brief.id)])
    set({ selected: brief.id, modal: false, editing: false, screen: "brief", deleting: false })
  }
  const importBrief = async (file?: File) => {
    if (!file) return
    if (file.size > 1024 * 1024) {
      set("error", "Choose a study brief smaller than 1 MB.")
      return
    }
    await file
      .text()
      .then((text) => {
        set("editing", false)
        save(parseBrief(text))
      })
      .catch((error: unknown) => set("error", error instanceof Error ? error.message : "Could not import this brief."))
  }
  const theme = () => (
    <button
      class="theme-button"
      onClick={() => {
        const next = state.theme === "light" ? "dark" : "light"
        set("theme", next)
        document.documentElement.dataset.colorScheme = next
        try {
          localStorage.setItem("onkoloop.theme", next)
        } catch {
          /* Theme remains usable without browser storage. */
        }
      }}
      aria-label={`Switch to ${state.theme === "light" ? "dark" : "light"} theme`}
    >
      {state.theme === "light" ? "Dark theme" : "Light theme"}
    </button>
  )
  const results = () => set({ screen: "results", deleting: false })
  const library = () => set({ screen: "studies", deleting: false })
  const create = () => set({ editing: false, modal: true })
  const shell = (children: JSX.Element) => (
    <div class="onko">
      <header class="onko-topbar">
        <button class="onko-back" onClick={state.screen === "brief" ? library : results}>
          <IconChevronLeft size={16} />
          {state.screen === "brief" ? "My studies" : "Results workspace"}
        </button>
        <span class="onko-breadcrumb">/</span>
        <span class="onko-project">OnKoLoop</span>
        <span class="onko-local">
          <span /> Local workspace
        </span>
        {theme()}
      </header>
      <main class="onko-scroll" id="studies-main" tabIndex={-1}>
        <div class="onko-content">{children}</div>
      </main>
    </div>
  )

  return (
    <>
      <a class="skip-link" href={state.screen === "results" ? "#results-main" : "#studies-main"}>
        Skip to content
      </a>
      <Show when={state.error}>
        <div class="app-error" role="alert">
          {state.error}
          <button aria-label="Dismiss notification" onClick={() => set("error", "")}>
            ×
          </button>
        </div>
      </Show>
      <div class="app-panel" hidden={state.screen !== "results"}>
        <OnKoLoopWorkbench
          project="Research workspace"
          onBack={library}
          onPlan={(draft) => {
            set("editing", false)
            save(draft)
          }}
          accessory={theme()}
        />
      </div>
      <Show when={state.screen === "studies"}>
        <div class="app-panel">
          {shell(
            <>
              <div class="onko-heading">
                <div class="onko-brand">
                  <span class="onko-mark">
                    <IconFlask size={20} />
                  </span>
                  <div>
                    <div class="onko-eyebrow">YOUR RESEARCH NOTEBOOK</div>
                    <h1>
                      My studies <span class="onko-beta">{state.briefs.length}</span>
                    </h1>
                  </div>
                </div>
                <div class="onko-actions">
                  <button class="onko-button" onClick={() => input?.click()}>
                    <IconFile /> Import brief
                  </button>
                  <button class="onko-button onko-primary" onClick={create}>
                    <IconPlus /> New study
                  </button>
                </div>
              </div>
              <p class="onko-intro">Keep the question, inputs, and next test together.</p>
              <div class="library-note">
                <IconBookOpen size={18} />
                <p>
                  Study briefs are saved in this browser. Export a brief to share it with a collaborator or run it in
                  your OnKoLoop environment. Result files stay in memory and are never uploaded.
                </p>
              </div>
              <Show when={state.briefs.length}>
                <div class="onko-filter">
                  <label>
                    <input
                      aria-label="Search studies"
                      placeholder="Search study names or questions…"
                      value={state.query}
                      onInput={(event) => set("query", event.currentTarget.value)}
                    />
                  </label>
                </div>
              </Show>
              <div class="brief-list">
                <For each={filtered()}>
                  {(brief) => (
                    <button
                      class="brief-card"
                      onClick={() => set({ selected: brief.id, screen: "brief", deleting: false })}
                    >
                      <div>
                        <span class="onko-perspective">{modeLabel(brief.draft.mode)}</span>
                        <span class="brief-status">Planned</span>
                      </div>
                      <h2>{brief.draft.title}</h2>
                      <p>{brief.draft.question || "Paper-grounded hypothesis generation"}</p>
                      <footer>
                        <span>Updated {new Date(brief.updated).toLocaleDateString()}</span>
                        <IconArrowRight size={16} />
                      </footer>
                    </button>
                  )}
                </For>
              </div>
              <Show when={!state.briefs.length}>
                <section class="library-empty">
                  <IconFlask size={30} />
                  <h2>A good study starts with a question.</h2>
                  <p>Create a study brief, or explore an example to see how OnKoLoop compares explanations.</p>
                  <div class="onko-actions">
                    <button class="onko-button onko-primary" onClick={create}>
                      Create your first study <IconPlus />
                    </button>
                    <button class="onko-button" onClick={results}>
                      Explore results workspace
                    </button>
                  </div>
                </section>
              </Show>
              <Show when={state.briefs.length && !filtered().length}>
                <div class="onko-empty">No studies match this search.</div>
              </Show>
              <footer class="onko-footer">
                <span>OnKoLoop · Independent research workspace</span>
                <span>Hypothesize. Test. Refine.</span>
              </footer>
            </>,
          )}
        </div>
      </Show>
      <Show when={state.screen === "brief" && active()}>
        {(brief) => (
          <div class="app-panel">
            {shell(
              <>
                <div class="onko-heading">
                  <div>
                    <div class="onko-eyebrow">STUDY BRIEF · PLANNED</div>
                    <h1>{brief().draft.title}</h1>
                  </div>
                  <div class="onko-actions">
                    <button class="onko-button" onClick={() => set({ editing: true, modal: true })}>
                      Edit study
                    </button>
                    <button
                      class="onko-button onko-primary"
                      onClick={() => download(filename(brief()), serializeBrief(brief()), "application/json")}
                    >
                      Export JSON <IconArrowRight />
                    </button>
                  </div>
                </div>
                <p class="onko-intro">Your research plan is saved locally. No analysis has been executed.</p>
                <div class="brief-layout">
                  <section class="onko-panel">
                    <div class="onko-eyebrow">RESEARCH QUESTION</div>
                    <h2 class="brief-question">
                      {brief().draft.question ||
                        "What competing explanations could account for the paper’s observations?"}
                    </h2>
                    <dl class="onko-record">
                      <For
                        each={[
                          ["Entry point", modeLabel(brief().draft.mode)],
                          ["Paper", brief().draft.paper || "Not applicable"],
                          ["Dataset", brief().draft.data || "Not applicable"],
                          [
                            "Public literature context",
                            brief().draft.internet ? "Enabled" : "Disabled — local resources only",
                          ],
                        ]}
                      >
                        {([label, value]) => (
                          <div>
                            <dt>{label}</dt>
                            <dd>{value}</dd>
                          </div>
                        )}
                      </For>
                    </dl>
                    <div class="onko-notice">
                      Paths refer to the machine where you run OnKoLoop; saving a brief does not upload or validate
                      those files.
                    </div>
                  </section>
                  <section class="onko-panel brief-next">
                    <div class="onko-eyebrow">NEXT: GENERATE HYPOTHESES</div>
                    <h2>Take the plan into your local environment.</h2>
                    <ol>
                      <li>Export the JSON brief and save it in your OnKoLoop checkout.</li>
                      <li>
                        Activate the Python environment with OnKoLoop installed. Review the model configuration and
                        input paths.
                      </li>
                      <li>
                        From the repository root, run the brief with the command below. Replace the brief path with your
                        downloaded file.
                      </li>
                    </ol>
                    <pre>
                      <code>{`python ui/run_study.py 'path/to/${filename(brief())}' \\\n  --config generator/configs/default.json \\\n  --out-dir outputs/my-new-study`}</code>
                    </pre>
                    <p class="onko-muted">
                      Choose a new output directory for each run. This generates hypotheses; it does not launch the
                      downstream capability executor.
                    </p>
                    <p class="onko-muted">
                      For a setup check without model calls, add <code>--model-profile dry_run</code>. Dry-run output is
                      synthetic.
                    </p>
                    <button class="onko-button" onClick={results}>
                      Load completed results <IconArrowRight />
                    </button>
                  </section>
                </div>
                <div class="brief-actions">
                  <button
                    class="onko-button"
                    onClick={() =>
                      download(
                        filename(brief()).replace(".onkoloop.json", ".md"),
                        researchBrief(brief()),
                        "text/markdown",
                      )
                    }
                  >
                    Export readable brief
                  </button>
                  <button class="onko-button" onClick={() => set("deleting", true)}>
                    Delete study
                  </button>
                  <Show when={state.deleting}>
                    <span>Delete this saved brief?</span>
                    <button
                      class="onko-button"
                      onClick={() => {
                        persist(state.briefs.filter((item) => item.id !== brief().id))
                        library()
                      }}
                    >
                      Confirm delete
                    </button>
                    <button class="onko-button" onClick={() => set("deleting", false)}>
                      Keep study
                    </button>
                  </Show>
                </div>
              </>,
            )}
          </div>
        )}
      </Show>
      <input
        hidden
        ref={input}
        type="file"
        accept=".json,application/json"
        onChange={(event) => {
          void importBrief(event.currentTarget.files?.[0])
          event.currentTarget.value = ""
        }}
      />
      <Show when={state.modal}>
        <StudyDialog
          initial={state.editing ? active()?.draft : undefined}
          onClose={() => set("modal", false)}
          onPlan={save}
        />
      </Show>
    </>
  )
}
