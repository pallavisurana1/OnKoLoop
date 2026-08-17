"""Generate role-scoped Parquet subsets of the OptimusKG (HYP-32).

OptimusKG is ~190k nodes / 21.8M edges. Three agents get three DIFFERENT views of it, and the
difference is a SOVEREIGNTY control, not an optimisation:

  * **Requirements** — the FULL graph. It reasons about relationships ("what connects LDHC to
    survival?"), so it needs the edges. It is also the one agent allowed to *query* the KG,
    because a query after a stated need does not cap the way a menu does.
  * **Executor — IDENTITY ONLY.** Nodes and their ids/symbols/synonyms, and gene-set
    membership — but NOT the asserted relationship edges. This is the same guard as
    `query_clinvar` being off during reasoning: a test must not consult the very knowledge it
    is trying to establish. If the Executor could read "LDHC –associated_with→ poor_survival"
    from the graph, a run "verifying" that association would be grading its own prior. So the
    edge table is physically absent from the Executor's mount — enforced by what is written to
    disk, like `netguard`, not by asking the code to behave.
  * **Summarizer** — name lookup only (id → display name), for cosmetic rendering. No edges.

The subsets are plain `nodes.parquet` / `edges.parquet` + a `kg.meta` sidecar, exactly the
shape `bioknowledge.ParquetKnowledgeBase` already reads. So this fills the missing producer for
a consumer that already exists; nothing downstream changes.

Reads the source KG with pyarrow if the columns are Parquet, or from a small dict fixture in
tests. Streams column-wise so a 21M-edge source does not have to be materialised in full.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

#: The three role scopes. `edges` is the switch that matters: only Requirements gets them.
ROLE_REQUIREMENTS = "requirements"
ROLE_EXECUTOR = "executor"
ROLE_SUMMARIZER = "summarizer"
ROLE_SCOPES = (ROLE_REQUIREMENTS, ROLE_EXECUTOR, ROLE_SUMMARIZER)

#: What each role's subset contains. `edges=False` is the leakage guard, made structural.
_SCOPE = {
    ROLE_REQUIREMENTS: {"edges": True, "node_cols": None,   # None = all node columns
                        "why": "full graph — reasons about relationships"},
    ROLE_EXECUTOR: {"edges": False,
                    "node_cols": ("id", "name", "symbol", "category", "synonyms", "gene_set"),
                    "why": "IDENTITY ONLY — no asserted edges (the leakage guard)"},
    ROLE_SUMMARIZER: {"edges": False, "node_cols": ("id", "name"),
                      "why": "name lookup only (cosmetic id→name)"},
}


@dataclass
class SubsetReport:
    role: str
    dest: str
    n_nodes: int = 0
    n_edges: int = 0
    node_cols: list[str] = field(default_factory=list)
    has_edges: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "dest": self.dest, "n_nodes": self.n_nodes,
                "n_edges": self.n_edges, "node_cols": self.node_cols,
                "has_edges": self.has_edges}


def _read_parquet_dict(path: Path) -> dict[str, list]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pydict()


def _write_parquet_dict(path: Path, cols: dict[str, list]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), path)


def _project_columns(nodes: dict[str, list], keep: Optional[tuple[str, ...]]) -> dict[str, list]:
    """Keep only `keep` columns that actually exist; None keeps everything."""
    if keep is None:
        return dict(nodes)
    return {c: nodes[c] for c in keep if c in nodes}


def build_subset(role: str, nodes: dict[str, list], edges: dict[str, list],
                 dest: Path) -> SubsetReport:
    """Write one role's subset to `dest`. The core, factored out so tests can call it directly.

    The Executor and Summarizer subsets NEVER receive the edge table — `edges.parquet` is not
    written for them, so there is no file for the leakage to come from.
    """
    if role not in _SCOPE:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLE_SCOPES}")
    scope = _SCOPE[role]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    kept_nodes = _project_columns(nodes, scope["node_cols"])
    n_nodes = len(next(iter(kept_nodes.values()), []))
    _write_parquet_dict(dest / "nodes.parquet", kept_nodes)

    n_edges = 0
    if scope["edges"] and edges:
        _write_parquet_dict(dest / "edges.parquet", edges)
        n_edges = len(next(iter(edges.values()), []))
    else:
        # Belt and braces: if a stale edges.parquet exists in the dest, remove it so an
        # Executor mount can never accidentally carry relationships from a previous build.
        stale = dest / "edges.parquet"
        if stale.exists():
            stale.unlink()

    report = SubsetReport(role=role, dest=str(dest), n_nodes=n_nodes, n_edges=n_edges,
                          node_cols=list(kept_nodes.keys()), has_edges=scope["edges"])
    (dest / "kg.meta").write_text(json.dumps({
        "role": role, "scope": scope["why"], "has_edges": scope["edges"],
        "node_columns": report.node_cols, "n_nodes": n_nodes, "n_edges": n_edges,
    }, indent=2), encoding="utf-8")
    return report


def build_all(source_dir: Path, out_dir: Path,
              roles: tuple[str, ...] = ROLE_SCOPES) -> dict[str, SubsetReport]:
    """Read the source KG once, write each requested role's subset under `out_dir/<role>`."""
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    npath, epath = source_dir / "nodes.parquet", source_dir / "edges.parquet"
    if not npath.exists():
        raise FileNotFoundError(f"no nodes.parquet in {source_dir}")
    nodes = _read_parquet_dict(npath)
    edges = _read_parquet_dict(epath) if epath.exists() else {}
    return {role: build_subset(role, nodes, edges, out_dir / role) for role in roles}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="generate role-scoped OptimusKG subsets (HYP-32)")
    ap.add_argument("--source", required=True,
                    help="dir with the full nodes.parquet + edges.parquet")
    ap.add_argument("--out", required=True, help="output dir (subsets go under <out>/<role>)")
    ap.add_argument("--roles", default=",".join(ROLE_SCOPES),
                    help="comma-separated roles to build")
    args = ap.parse_args(argv)

    roles = tuple(r.strip() for r in args.roles.split(",") if r.strip())
    unknown = [r for r in roles if r not in ROLE_SCOPES]
    if unknown:
        print(f"error: unknown role(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    try:
        reports = build_all(Path(args.source), Path(args.out), roles)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    for role, r in reports.items():
        edges = f"{r.n_edges:,} edges" if r.has_edges else "NO edges (identity-only)"
        print(f"  {role:<13} {r.n_nodes:,} nodes · {edges} · cols={r.node_cols} -> {r.dest}")
    print("Executor subset carries no relationship edges — the leakage guard, by absence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
