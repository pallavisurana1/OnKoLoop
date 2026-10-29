"""Entry-time validation of BIOEXEC_METHOD_POLICY (and that validate() still passes cleanly).

Regression: a bad policy value used to raise inside hypothesis 1's analysis stage — after
Requirements and Provisioning had already been paid for. It must fail in `run.validate()`,
before anything is spent.

Run: python3 -m biomedical_executor.coscientist.test_run_validate
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from . import run as R

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


def _run() -> int:
    saved = os.environ.get("BIOEXEC_METHOD_POLICY")
    with tempfile.TemporaryDirectory() as td:
        paper = Path(td) / "paper.pdf"
        paper.write_bytes(b"%PDF-1.4 stub")
        try:
            for value in (None, "hybrid", "validated", "agentic", " Hybrid "):
                if value is None:
                    os.environ.pop("BIOEXEC_METHOD_POLICY", None)
                else:
                    os.environ["BIOEXEC_METHOD_POLICY"] = value
                try:
                    req = R.validate("paper", paper=[str(paper)])
                    check(f"policy {value!r} validates", req.mode == "paper")
                except Exception as e:
                    check(f"policy {value!r} validates", False, f"{type(e).__name__}: {e}")

            os.environ["BIOEXEC_METHOD_POLICY"] = "bogus"
            try:
                R.validate("paper", paper=[str(paper)])
                check("a bad policy fails at validate()", False, "no exception")
            except R.InvalidRequest as e:
                check("a bad policy fails at validate()", True)
                check("…naming the env var", e.flag == "BIOEXEC_METHOD_POLICY", e.flag)
                check("…listing the valid values", "hybrid" in str(e), str(e))

            # The same typo must also stop demo_pipeline.main at argument-parse time.
            from . import demo_pipeline as dp
            try:
                dp._method_policy()
                check("demo_pipeline._method_policy rejects the typo", False, "no exception")
            except ValueError:
                check("demo_pipeline._method_policy rejects the typo", True)

            # The benchmark passes the policy explicitly on the CLI as well as exporting it.
            # This catches parser drift before a Slurm array spends GPU time under the wrong
            # scientific condition.
            from . import cli
            supplement = Path(td) / "supplement.pdf"
            supplement.write_bytes(b"%PDF-1.4 stub")
            parsed = cli.build_parser().parse_args(
                ["--mode", "paper", "--paper", str(paper),
                 "--supplement", str(supplement),
                 "--method-policy", "validated"])
            check("CLI accepts explicit validated method policy",
                  parsed.method_policy == "validated", str(parsed.method_policy))
            os.environ["BIOEXEC_METHOD_POLICY"] = "hybrid"
            req = R.validate("paper", paper=[str(paper)], supplement=[str(supplement)])
            check("supplement is kept as a separate input",
                  req.supplement == [str(supplement)], str(req.supplement))
            check("supplement appears in reproducible CLI command",
                  "--supplement" in req.command(), req.command())
            try:
                cli.build_parser().parse_args(
                    ["--mode", "paper", "--paper", str(paper),
                     "--method-policy", "bogus"])
                check("CLI rejects an unknown method policy", False, "no parser error")
            except SystemExit as e:
                check("CLI rejects an unknown method policy", e.code == 2, str(e.code))

            os.environ["BIOEXEC_METHOD_POLICY"] = "hybrid"
            try:
                R.validate("paper+data", paper=[str(paper)], data=[""])
                check("an empty --data path is rejected (not interpreted as cwd)", False,
                      "no exception")
            except R.InvalidRequest as e:
                check("an empty --data path is rejected (not interpreted as cwd)",
                      e.flag == "--data" and "empty" in str(e).lower(), str(e))
        finally:
            if saved is None:
                os.environ.pop("BIOEXEC_METHOD_POLICY", None)
            else:
                os.environ["BIOEXEC_METHOD_POLICY"] = saved

    print(f"\n{_total - _failures}/{_total} passed")
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(_run())
