"""The analysis a scientist reads — a result table and a figure — from structured metrics.

The product's deliverable is "a report with the data analysis embedded", not just a verdict
(§4). This module renders that analysis: given the structured metrics an Executor emitted for
one hypothesis, it writes a `table.tsv` (always) and a `figure.png`/`.svg` (where the metrics
support one) into `analysis/hN/`. The Summarizer later embeds whatever lands here.

**Two sovereignty guarantees, and they are the reason this is a separate deterministic step:**

  1. Rendering is CODE, not a model — no raw data reaches any LLM. The Executor produces the
     metrics where the data lives; this turns them into openable files; the Summarizer's
     optional narrative sees only the same structured metrics, never a cell.
  2. It reads only the `METRICS_JSON` dict — a summary — never the source dataset. There is no
     code path here from a raw value to an artifact, because nothing here opens the data.

**General by construction (`[[feedback-no-hardcoded-capability]]`).** It does not know about
variants or expression. It inspects the SHAPE of the metrics dict — scalars, a per-item
mapping, a category→rate mapping, a numeric list — and renders whatever shape it finds. A new
domain's metrics render without a line of new code, which is the same discipline the Verifier
socket follows.

**Graceful degradation (§4 "if possible").** An uncertain or not-computationally-testable
hypothesis has no result to draw; `render` returns an empty manifest and the report says so
plainly. matplotlib is optional — with it, a figure; without it, the table alone. The table is
never skipped, because a table of numbers is the irreducible minimum a scientist needs.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

#: Keys that are structure, not measurements — skipped when flattening scalar metrics so the
#: table shows results, not bookkeeping.
_META_KEYS = {"per_gene", "per_item", "per_variant", "by_consequence", "by_category",
              "distribution", "provenance", "source", "sources", "note", "notes",
              "produced_by", "leakage_guard"}


@dataclass
class ArtifactManifest:
    """What was written for one hypothesis — the Summarizer's index into the analysis."""
    table: Optional[str] = None          # path to table.tsv
    figure: Optional[str] = None         # path to figure.png / .svg
    caption: str = ""
    note: str = ""                       # why nothing was drawn, when applicable
    extra: list[str] = field(default_factory=list)

    @property
    def has_analysis(self) -> bool:
        return bool(self.table or self.figure)

    def to_dict(self) -> dict[str, Any]:
        return {"table": self.table, "figure": self.figure, "caption": self.caption,
                "note": self.note, "extra": self.extra}


# ── shape detection ────────────────────────────────────────────────────────────────────
def _scalar_rows(metrics: dict) -> list[tuple[str, Any]]:
    """The top-level scalar metrics, in order — (name, value) pairs for the summary table."""
    rows: list[tuple[str, Any]] = []
    for k, v in metrics.items():
        if k in _META_KEYS:
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            rows.append((k, v))
    return rows


def _per_item(metrics: dict) -> tuple[str, dict]:
    """The first per-item mapping found ({item: {field: value}}), with the key it came from."""
    for key in ("per_gene", "per_item", "per_variant", "by_consequence", "by_category"):
        val = metrics.get(key)
        if isinstance(val, dict) and val and all(isinstance(v, dict) for v in val.values()):
            return key, val
    return "", {}


def _category_rates(metrics: dict) -> tuple[str, dict]:
    """A category→number mapping suitable for a bar chart (e.g. pathogenic-rate-by-consequence)."""
    for key in ("by_consequence", "by_category", "rates", "distribution"):
        val = metrics.get(key)
        if isinstance(val, dict) and val and all(
                isinstance(v, (int, float)) for v in val.values()):
            return key, {str(k): float(v) for k, v in val.items()}
    # A per-item mapping whose inner dicts carry a single obvious rate can also be reduced.
    key, per = _per_item(metrics)
    if per:
        rate_field = _common_numeric_field(per)
        if rate_field:
            return f"{key}.{rate_field}", {str(k): float(v[rate_field])
                                           for k, v in per.items()
                                           if isinstance(v.get(rate_field), (int, float))}
    return "", {}


def _common_numeric_field(per: dict) -> str:
    """A numeric field present across the per-item rows, preferring rate-like names."""
    fields: dict[str, int] = {}
    for row in per.values():
        for f, v in row.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fields[f] = fields.get(f, 0) + 1
    if not fields:
        return ""
    preferred = [f for f in fields if any(t in f.lower()
                 for t in ("rate", "score", "tau", "af", "freq", "count", "n_"))]
    pool = preferred or list(fields)
    return max(pool, key=lambda f: fields[f])


# ── table ──────────────────────────────────────────────────────────────────────────────
def _write_table(dest: Path, metrics: dict) -> Optional[str]:
    """Write the result table. A per-item mapping becomes a real table; else scalar rows."""
    key, per = _per_item(metrics)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if per:
        columns: list[str] = []
        for row in per.values():
            for f in row:
                if f not in columns:
                    columns.append(f)
        with dest.open("w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow([key] + columns)
            for item, row in per.items():
                w.writerow([item] + [row.get(c, "") for c in columns])
        return str(dest)
    rows = _scalar_rows(metrics)
    # A category→rate mapping is the meaningful result when there is no per-item table (the
    # figure charts it), so it belongs in the table too — otherwise the table and the figure
    # would disagree about what the analysis found.
    label, rates = _category_rates(metrics)
    if rates and "." not in label:      # a real top-level mapping, not a reduced per-item field
        rows += [(f"{label}: {cat}", val) for cat, val in rates.items()]
    if not rows:
        return None
    with dest.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["metric", "value"])
        for name, value in rows:
            w.writerow([name, "" if value is None else value])
    return str(dest)


# ── figure ─────────────────────────────────────────────────────────────────────────────
def _write_figure(dest: Path, metrics: dict, title: str) -> tuple[Optional[str], str]:
    """Draw a figure where the metrics support one. Returns (path or None, caption)."""
    label, rates = _category_rates(metrics)
    if not rates:
        return None, ""
    try:
        import matplotlib
        matplotlib.use("Agg")            # headless: no display, safe in a PBS job
        import matplotlib.pyplot as plt
    except Exception:
        return None, ""                  # no matplotlib -> the table stands alone

    dest.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(rates.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    values = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(max(4, len(names) * 0.9), 4))
    ax.bar(range(len(names)), values, color="#4C72B0")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(label.split(".")[-1])
    ax.set_title(title[:70])
    fig.tight_layout()
    try:
        fig.savefig(dest, dpi=120)
    finally:
        plt.close(fig)
    caption = f"{label.replace('_', ' ')} across {len(names)} categories."
    return str(dest), caption


# ── entry point ────────────────────────────────────────────────────────────────────────
def render(metrics: Optional[dict], out_dir: str | Path, *, title: str = "",
           status: str = "") -> ArtifactManifest:
    """Render the analysis for one hypothesis into `out_dir`. Never raises.

    `status` lets the caller say WHY there is nothing to draw (an `uncertain` verdict, a
    `not_computationally_testable` triage), which the report shows in place of a figure.
    """
    out = Path(out_dir)
    if not isinstance(metrics, dict) or not metrics:
        note = (f"no analysis to show — {status}" if status
                else "no structured metrics were produced for this hypothesis")
        return ArtifactManifest(note=note)

    man = ArtifactManifest()
    try:
        man.table = _write_table(out / "table.tsv", metrics)
    except Exception as e:
        man.note = f"table render failed: {type(e).__name__}: {e}"
    try:
        fig, caption = _write_figure(out / "figure.png", metrics, title or "result")
        man.figure, man.caption = fig, caption
    except Exception as e:
        man.note = (man.note + f" | figure render failed: {type(e).__name__}: {e}").strip(" |")

    if not man.has_analysis and not man.note:
        man.note = "metrics had no tabular or plottable shape to render"
    return man
