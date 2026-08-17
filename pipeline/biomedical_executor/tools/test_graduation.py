"""Wired-path contract for the graduation gate (Phase 2.2) — the tier-2 -> tier-1 conveyor.

Proves the full path with a REAL domain candidate (acmg_binary_from_criteria, validated
against ACMG/AMP 2015 Table 5): gate discriminates, passing lands STAGED not trusted, the
HUMAN GATE (promote) is required before retrieval sees the skill, the graduated skill is a
callable Tool, and demotion re-hides it. Also exercises register_active_skills against a
real build_variant_registry() so we know the live seam works.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.tools.test_graduation
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("BIOEXEC_OFFLINE", "1")

from .graduation import GraduationGate, SkillLibrary  # noqa: E402
from .variant import build_variant_registry  # noqa: E402
from .skill_candidates import (  # noqa: E402
    acmg_binary_from_criteria, _buggy_acmg_binary, ACMG_BINARY_GOLD, CANDIDATE_META,
)
from .skills import register_active_skills  # noqa: E402


def _run() -> int:
    failures = 0

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = tempfile.mkdtemp()
    meta = CANDIDATE_META["acmg_binary_from_criteria"]

    def _graduate(lib, name, fn):
        return lib.graduate(name, fn, ACMG_BINARY_GOLD, source="test",
                            description=meta["description"], inputs=meta["inputs"],
                            outputs=meta["outputs"], tags=meta["tags"])

    # ── Gate discrimination on a REAL candidate (ACMG Table 5) ──
    print("== gate discrimination (ACMG-binary candidate vs held-out Table-5 gold) ==")
    gate = GraduationGate(threshold=1.0, seed=1)
    check("correct candidate passes the gate", gate.evaluate(acmg_binary_from_criteria, ACMG_BINARY_GOLD).promoted)
    check("buggy candidate (LP->Uncertain) REJECTED", not gate.evaluate(_buggy_acmg_binary, ACMG_BINARY_GOLD).promoted)
    check("no gold cases -> cannot graduate", not gate.evaluate(acmg_binary_from_criteria, []).promoted)

    # ── Staging: passing lands STAGED, not trusted (no auto-commit) ──
    print("\n== staging (Voyager §3b: pass the gate -> STAGED, not active) ==")
    lib = SkillLibrary(os.path.join(tmp, "skills.sqlite"), gate=GraduationGate(threshold=1.0, seed=1))
    r = _graduate(lib, "acmg_binary_from_criteria", acmg_binary_from_criteria)
    check("gate result promoted (eligible)", r.promoted)
    check("  status is STAGED after graduate", (lib.provenance("acmg_binary_from_criteria") or {}).get("status") == "staged")
    check("  active() is still empty (not trusted yet)", lib.active() == [])
    check("  provenance records held-out validation", lib.provenance("acmg_binary_from_criteria")["validated_on"] >= 1)

    reg = build_variant_registry()
    base_n = len(reg)
    check("register_into adds NOTHING while only staged", lib.register_into(reg) == 0 and len(reg) == base_n)

    # ── Human gate: promote staged -> active, then retrieval sees it ──
    print("\n== human gate (promote staged -> active) ==")
    check("promote flips staged -> active", lib.promote("acmg_binary_from_criteria"))
    check("  status now active", lib.provenance("acmg_binary_from_criteria")["status"] == "active")
    check("  re-promote is a no-op (already active)", not lib.promote("acmg_binary_from_criteria"))

    reg2 = build_variant_registry()
    added = lib.register_into(reg2)
    check("register_into adds the promoted skill", added == 1 and len(reg2) == base_n + 1)
    check("  skill is in the retrieval catalog", "acmg_binary_from_criteria" in reg2.catalog())
    tool = reg2.get("acmg_binary_from_criteria")
    check("  graduated skill is a callable Tool -> correct result",
          tool(criteria=["PVS1", "PS1"]) == {"binary": "Pathogenic"})
    check("  Tool declares inputs so kwargs survive validation",
          tool(criteria=["BA1"]) == {"binary": "Benign"})
    check("  Tool tagged 'graduated'", "graduated" in tool.tags)

    # ── Demotion (trust chain) re-hides it ──
    print("\n== demotion (trust chain) ==")
    check("demote flips active -> demoted", lib.demote("acmg_binary_from_criteria", "counterexample in prod"))
    check("  no longer active", lib.active() == [])
    check("  provenance keeps demotion reason",
          (lib.provenance("acmg_binary_from_criteria") or {}).get("demoted_reason", "").startswith("counter"))
    reg3 = build_variant_registry()
    check("  register_into adds nothing after demotion", lib.register_into(reg3) == 0)

    # ── Live seam: register_active_skills over a persisted DB ──
    print("\n== live seam (register_active_skills re-attaches promoted fns by name) ==")
    db2 = os.path.join(tmp, "skills2.sqlite")
    lib2 = SkillLibrary(db2, gate=GraduationGate(threshold=1.0, seed=1))
    _graduate(lib2, "acmg_binary_from_criteria", acmg_binary_from_criteria)  # staged only
    reg4 = build_variant_registry()
    check("staged skill NOT auto-loaded into live registry", register_active_skills(reg4, db2) == 0)
    lib2.promote("acmg_binary_from_criteria")
    reg5 = build_variant_registry()
    check("promoted skill IS auto-loaded into live registry",
          register_active_skills(reg5, db2) == 1 and "acmg_binary_from_criteria" in reg5.names())
    check("register_active_skills no-op on missing DB", register_active_skills(build_variant_registry(), os.path.join(tmp, "nope.sqlite")) == 0)

    total = 22
    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
