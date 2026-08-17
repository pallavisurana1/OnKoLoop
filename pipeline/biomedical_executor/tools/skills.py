"""Human gate for graduated skills (Phase 2.2) — the [HUMAN GATE] in the conveyor.

A candidate that passes the held-out gold gate lands STAGED, never trusted (Voyager
§3b/§7: we do not auto-commit). A human runs `promote` to move it staged -> active; only
active skills are register_into the live ToolRegistry so retrieval offers them. `demote`
re-hides a staged/active skill and (by convention) re-opens verdicts that used it.

Commands (default DB: $BIOEXEC_SKILLS or outputs/skills.sqlite):
    python -m biomedical_executor.tools.skills list
    python -m biomedical_executor.tools.skills graduate-demo      # run candidates through the gate -> staged
    python -m biomedical_executor.tools.skills promote NAME
    python -m biomedical_executor.tools.skills demote  NAME REASON

Set BIOEXEC_SKILLS=<db> before a `runner`/bridge run and any ACTIVE (promoted) skills are
auto-loaded into the live registry so the retriever can select them.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .contract import IOField
from .graduation import SkillLibrary
from .skill_candidates import CANDIDATE_FNS, CANDIDATE_GOLD, CANDIDATE_META

_OUT = Path(__file__).resolve().parents[1].parent / "outputs"


def default_db() -> str:
    return os.environ.get("BIOEXEC_SKILLS") or str(_OUT / "skills.sqlite")


def register_active_skills(registry, db_path: str | None = None) -> int:
    """Re-attach known candidate fns for ACTIVE graduated skills and register them.

    Safe/sovereign: promotion re-attaches a code-reviewed fn by name; it never execs stored
    text. No-op (returns 0) if the DB does not exist. Returns the number registered."""
    db_path = db_path or default_db()
    if not Path(db_path).exists():
        return 0
    lib = SkillLibrary(db_path)
    for prov in lib.active():
        fn = CANDIDATE_FNS.get(prov["name"])
        if fn is not None:
            lib._fns[prov["name"]] = fn
    return lib.register_into(registry)


def _graduate_demo(lib: SkillLibrary) -> int:
    staged = 0
    for name, fn in CANDIDATE_FNS.items():
        meta = CANDIDATE_META[name]
        r = lib.graduate(name, fn, CANDIDATE_GOLD[name], source="graduate-demo",
                         description=meta["description"], inputs=meta["inputs"],
                         outputs=meta["outputs"], tags=meta["tags"])
        staged += r.promoted
        verdict = "STAGED (awaiting human promote)" if r.promoted else "REJECTED"
        print(f"  {name}: {verdict}  "
              f"[held-out {r.held_out_pass_rate:.2f} vs threshold {r.threshold:.2f}, "
              f"{r.n_held_out} cases]")
        if not r.promoted and r.failures:
            for f in r.failures[:3]:
                print(f"      fail: {f}")
    return staged


def _fmt(row: dict) -> str:
    return (f"  [{row['status']:7s}] {row['name']:28s} "
            f"held-out={row['held_out_pass_rate']}  on={row['validated_on']}  "
            f"src={row['source'] or '-'}"
            + (f"  demoted:{row['demoted_reason']}" if row["status"] == "demoted" else ""))


def _list(lib: SkillLibrary) -> None:
    rows = lib.all_skills()
    if not rows:
        print("  (no graduated skills yet — run `graduate-demo`)")
        return
    for r in rows:
        print(_fmt(r))
    print(f"\n  staged={len(lib.staged())}  active={len(lib.active())}  total={len(rows)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="skills", description="Human gate for graduated skills")
    ap.add_argument("cmd", choices=["list", "graduate-demo", "promote", "demote"])
    ap.add_argument("name", nargs="?", help="skill name (promote/demote)")
    ap.add_argument("reason", nargs="?", help="demotion reason (demote)")
    ap.add_argument("--db", default=None, help="skills SQLite path (default $BIOEXEC_SKILLS or outputs/skills.sqlite)")
    args = ap.parse_args(argv)

    db = args.db or default_db()
    lib = SkillLibrary(db)
    print(f"skills DB: {db}\n")

    if args.cmd == "list":
        _list(lib)
    elif args.cmd == "graduate-demo":
        n = _graduate_demo(lib)
        print(f"\n  {n} skill(s) staged. Review with `list`, then `promote <name>` to trust.")
    elif args.cmd == "promote":
        if not args.name:
            ap.error("promote requires a skill name")
        ok = lib.promote(args.name)
        print(f"  {'PROMOTED (staged -> active)' if ok else 'no staged skill named ' + args.name}: {args.name}")
    elif args.cmd == "demote":
        if not args.name or not args.reason:
            ap.error("demote requires: NAME REASON")
        ok = lib.demote(args.name, args.reason)
        print(f"  {'DEMOTED' if ok else 'no staged/active skill named ' + args.name}: {args.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
