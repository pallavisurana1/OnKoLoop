"""Candidate skills for the graduation gate (Phase 2.2 demonstration).

A candidate is generated/authored glue that PROVED useful and now seeks promotion into
the trusted registry. Per P3 ("generate the disposable, freeze the trusted"), its code
lives here as a real, reviewable function; the SkillLibrary persists only the *decision*
that it passed the held-out gold gate and a human promoted it. Promotion re-attaches a
known, code-reviewed fn by name — it never execs stored text — which keeps the loop
sovereign and safe. Harvesting arbitrary Coder glue and storing its code for
cross-process reconstitution is the deferred next step (needs an exec sandbox).

The demonstrator `acmg_binary_from_criteria` composes the FROZEN `acmg_combine`
(ACMG/AMP 2015 Table 5, tier-1) with the binary reduction the executor repeatedly needs
downstream — a genuine skill-on-skill (Voyager), not a duplicate of any existing tool.
Its gold set is drawn from ACMG/AMP 2015 Table 5, so "no gold, no graduation" holds and
the held-out split can actually discriminate a buggy variant.
"""
from __future__ import annotations

from .biomedical_tools import acmg_combine
from .contract import IOField

# 5-tier (ACMG/AMP 2015) -> binary reduction used across the executor.
_BINARY = {
    "Pathogenic": "Pathogenic", "Likely pathogenic": "Pathogenic",
    "Benign": "Benign", "Likely benign": "Benign",
    "Uncertain significance": "Uncertain",
}


def acmg_binary_from_criteria(criteria):
    """Reduce a set of ACMG criteria to a binary Pathogenic/Benign/Uncertain call.

    Composes the frozen `acmg_combine` (5-tier, ACMG/AMP 2015 Table 5) with the binary
    collapse a downstream step wants when it needs a yes/no/unsure signal rather than the
    full 5-tier label. Reusable and generic by design (Voyager description instruction)."""
    tier = acmg_combine(list(criteria))["classification"]
    return {"binary": _BINARY.get(tier, "Uncertain")}


def _buggy_acmg_binary(criteria):
    """A plausibly-wrong variant: forgets that 'Likely pathogenic' collapses to Pathogenic.

    Wrong on a whole input CLASS (all Likely-pathogenic criteria sets) -> any held-out split
    that contains an LP case rejects it. Used only to prove the gate discriminates."""
    tier = acmg_combine(list(criteria))["classification"]
    m = dict(_BINARY, **{"Likely pathogenic": "Uncertain"})
    return {"binary": m.get(tier, "Uncertain")}


# Gold cases (kwargs, expected) drawn from ACMG/AMP 2015 Table 5, mapped to binary. Spans
# all three classes with several Likely-pathogenic / Likely-benign cases so the held-out
# split has real discriminating power.
ACMG_BINARY_GOLD: list[tuple[dict, dict]] = [
    ({"criteria": ["PVS1", "PS1"]}, {"binary": "Pathogenic"}),
    ({"criteria": ["PS1", "PS2"]}, {"binary": "Pathogenic"}),
    ({"criteria": ["PVS1", "PM1", "PM2"]}, {"binary": "Pathogenic"}),
    ({"criteria": ["PVS1", "PM1"]}, {"binary": "Pathogenic"}),          # Likely pathogenic
    ({"criteria": ["PS1", "PM1"]}, {"binary": "Pathogenic"}),           # Likely pathogenic
    ({"criteria": ["PM1", "PM2", "PM3"]}, {"binary": "Pathogenic"}),    # Likely pathogenic
    ({"criteria": ["BA1"]}, {"binary": "Benign"}),
    ({"criteria": ["BS1", "BS2"]}, {"binary": "Benign"}),
    ({"criteria": ["BS1", "BP1"]}, {"binary": "Benign"}),               # Likely benign
    ({"criteria": ["BP1", "BP2"]}, {"binary": "Benign"}),               # Likely benign
    ({"criteria": []}, {"binary": "Uncertain"}),
    ({"criteria": ["PM1"]}, {"binary": "Uncertain"}),
    ({"criteria": ["PP1", "PP2"]}, {"binary": "Uncertain"}),
    ({"criteria": ["PVS1"]}, {"binary": "Uncertain"}),                  # PVS1 alone (pure table)
    ({"criteria": ["PVS1", "PS1", "BA1"]}, {"binary": "Uncertain"}),    # contradictory P + B
]

_INPUTS = [IOField("criteria", "list", "List of ACMG criteria codes, e.g. ['PVS1','PM2'].")]
_OUTPUTS = [IOField("binary", "str", "Pathogenic | Benign | Uncertain.")]

# The curated candidate table the runner/CLI graduate from. Only code-reviewed fns live here;
# promotion re-attaches by name (no arbitrary-code-exec).
CANDIDATE_FNS = {"acmg_binary_from_criteria": acmg_binary_from_criteria}
CANDIDATE_GOLD = {"acmg_binary_from_criteria": ACMG_BINARY_GOLD}
CANDIDATE_META = {
    "acmg_binary_from_criteria": {
        "description": "Reduce ACMG criteria to a binary Pathogenic/Benign/Uncertain call "
                       "(composes the frozen acmg_combine, ACMG/AMP 2015 Table 5).",
        "inputs": [f.to_dict() for f in _INPUTS],
        "outputs": [f.to_dict() for f in _OUTPUTS],
        "tags": ["variant", "acmg", "classification"],
    }
}

__all__ = ["acmg_binary_from_criteria", "ACMG_BINARY_GOLD",
           "CANDIDATE_FNS", "CANDIDATE_GOLD", "CANDIDATE_META"]
