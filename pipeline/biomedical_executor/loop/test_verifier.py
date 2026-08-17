"""Contract for the deterministic process verifier + env-feedback channel (Voyager §4/§5).

The load-bearing assertion is the anti-regression that made us delete the LLM Critic:
a legitimate None (an unscored stop_gained variant) must NEVER be flagged. The rest proves
the verifier catches what returncode==0 is blind to (silent skips, swallowed exceptions) and
that §5 surfaces semantic runtime signals.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.loop.test_verifier
"""
from __future__ import annotations

import sys

from .verifier import verify, extract_observations, observations_feedback


def _run() -> int:
    failures = 0

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    # ── §4 completeness / integrity ──
    print("== process verifier (§4) ==")
    clean_code = "for v in variants:\n    print(v, classify(v))\n"
    full_out = "\n".join(f"var{i} Pathogenic" for i in range(10))
    check("clean code + full output -> complete", verify(clean_code, full_out).complete)

    check("empty stdout -> incomplete", not verify(clean_code, "   \n").complete)

    swallow = "for v in variants:\n    try:\n        r = query(v)\n    except Exception:\n        pass\n"
    v = verify(swallow, full_out)
    check("silently-swallowed exception -> incomplete", not v.complete)
    check("  issue names the swallow", any("swallow" in i for i in v.issues))

    swallow1 = "try:\n    x = go()\nexcept: continue\n"
    check("one-line 'except: continue' also caught", not verify(swallow1, full_out).complete)

    handled = ("for v in variants:\n    try:\n        r = query(v)\n    except Exception as e:\n"
               "        print(v, 'ERROR', e)\n")
    check("handled exception (prints) -> complete", verify(handled, full_out).complete)

    # THE anti-regression: legitimate None must never be flagged.
    none_out = "\n".join(["SCN1A None (stop_gained)", "PHIP None (stop_gained)"]
                         + [f"var{i} Benign" for i in range(8)])
    check("legitimate None output -> complete (NOT flagged)", verify(clean_code, none_out).complete)

    # N-in / N-out
    six_rows = "\n".join(f"var{i} Benign" for i in range(6))
    check("6 rows for 10 expected -> incomplete", not verify(clean_code, six_rows, expected_items=10).complete)
    check("10 rows for 10 expected -> complete", verify(clean_code, full_out, expected_items=10).complete)
    check("header + 10 rows for 10 expected -> complete (conservative)",
          verify(clean_code, "VARIANT CALLS\n" + full_out, expected_items=10).complete)
    check("expected_items=None -> count check skipped", verify(clean_code, six_rows).complete)

    # ── §5 environment feedback ──
    print("\n== environment-feedback channel (§5) ==")
    check("rate-limit signal extracted",
          any("rate-limit" in o for o in extract_observations("HTTP 429 Too Many Requests")))
    check("zero-records signal extracted",
          any("no records" in o for o in extract_observations("ClinVar: 0 records for variant X")))
    check("timeout signal extracted",
          any("timeouts" in o for o in extract_observations("", "requests.exceptions.ConnectionError: connection refused")))
    check("clean output -> no observations", extract_observations(full_out) == [])
    check("observations_feedback empty when clean", observations_feedback(full_out) == "")
    check("observations ride along on the verdict",
          any("rate-limit" in o for o in verify(clean_code, "429 rate limit hit").observations))

    # ── feedback string ──
    print("\n== advisory feedback string ==")
    fb = verify(swallow, "429 too many requests").feedback()
    check("feedback carries PROCESS CHECK", "PROCESS CHECK" in fb)
    check("feedback carries OBSERVATIONS", "OBSERVATIONS" in fb)

    # ── diagnose_failure: routes the recovery loop (library / data / logic) ──
    from biomedical_executor.loop.verifier import diagnose_failure as diag
    check("ImportError -> library, names the module",
          diag("ModuleNotFoundError: No module named 'lifelines'") ==
          {"kind": "library", "detail": "lifelines", "by": "deterministic"})
    check("sklearn import maps to the pip name scikit-learn",
          diag("No module named 'sklearn'")["detail"] == "scikit-learn")
    check("a dotted module is reduced to the top-level package",
          diag("No module named 'statsmodels.api'")["detail"] == "statsmodels")
    check("FileNotFoundError -> data, names the file (the DATA-GAP signal)",
          diag("FileNotFoundError: [Errno 2] No such file or directory: 'clinical.tsv'") ==
          {"kind": "data", "detail": "clinical.tsv", "by": "deterministic"})
    check("an unrecognised crash -> logic (retry with feedback), no LLM needed",
          diag("KeyError: 'survival_days'")["kind"] == "logic")
    check("empty stderr -> logic, never raises", diag("")["kind"] == "logic")
    # deterministic wins even when an llm_fn is supplied (unambiguous cases never call the model)
    _boom = lambda p: (_ for _ in ()).throw(AssertionError("LLM must not be called"))  # noqa: E731
    check("deterministic import case does NOT invoke the llm",
          diag("No module named 'lifelines'", llm_fn=_boom)["detail"] == "lifelines")
    # llm escalation only for the ambiguous residue
    check("ambiguous stderr escalates to the llm when provided",
          diag("Segmentation fault (core dumped)",
               llm_fn=lambda p: '{"kind":"data","detail":"reference genome"}') ==
          {"kind": "data", "detail": "reference genome", "by": "llm"})

    total = 28
    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
