import { createMemo, For } from "solid-js"
import type { Study } from "./model"
import { runActivity } from "./activity"

export function RunActivity(props: { study: Study; onReview: () => void }) {
  const steps = createMemo(() => runActivity(props.study))
  const lookups = createMemo(() => {
    const value = props.study.meta.public_api_status
    if (!value || typeof value !== "object" || Array.isArray(value)) return []
    return Object.entries(value).map(([name, value]) => {
      const details = value && typeof value === "object" ? (value as Record<string, unknown>) : {}
      const events = Array.isArray(details.hypothesis_lookups)
        ? details.hypothesis_lookups
        : Array.isArray(details.lookups)
          ? details.lookups
          : []
      const statuses =
        details.claim_statuses && typeof details.claim_statuses === "object"
          ? Object.values(details.claim_statuses)
          : []
      const failed =
        (Array.isArray(details.warnings) && details.warnings.length > 0) ||
        statuses.some((status) => String(status).includes("unavailable")) ||
        String(details.status || "").includes("unavailable") ||
        events.some((event) => event && typeof event === "object" && event.status === "unavailable")
      return {
        name: name.replaceAll("_", " "),
        status:
          details.enabled === false
            ? "Disabled for this run"
            : failed
              ? "Some lookups unavailable — inspect provenance"
              : details.status === "no_recommendations_found"
                ? "No recommendations found"
                : details.enabled === true
                  ? "Enabled"
                  : "Not recorded",
      }
    })
  })
  return (
    <section class="run-activity" aria-labelledby="activity-title">
      <div class="onko-section-title">
        <h3 id="activity-title">How this run reached its proposals</h3>
      </div>
      <p class="onko-muted">
        {props.study.example
          ? "Illustrative example. No model or analysis has run."
          : "Recorded activity from the loaded file. This is a saved run, not a live connection."}
      </p>
      <For each={lookups()}>
        {(lookup) => (
          <div class="lookup-status">
            <strong>{lookup.name}</strong>
            <span>{lookup.status}</span>
          </div>
        )}
      </For>
      <ol class="activity-list">
        <For each={steps()}>
          {(step, index) => (
            <li>
              <span class="activity-number">{index() + 1}</span>
              <div>
                <div class="activity-heading">
                  <h4>{step.title}</h4>
                  <span class="activity-status" data-status={step.status}>
                    {step.status}
                  </span>
                </div>
                <p>{step.detail}</p>
              </div>
            </li>
          )}
        </For>
      </ol>
      <div class="onko-panel">
        <h3>Understand a decision</h3>
        <p class="onko-muted">
          Review the source claim, alternative explanation, confounder, and decisive test side by side. Missing details
          stay marked as unrecorded.
        </p>
        <button class="onko-button onko-primary" onClick={props.onReview}>
          Review hypotheses
        </button>
      </div>
    </section>
  )
}
