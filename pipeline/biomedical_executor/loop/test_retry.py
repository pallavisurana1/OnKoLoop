"""Test the retry path with a real error — no mocking, no fake failures.

The task asks the LLM to read a file that doesn't exist. Attempt 1 will
genuinely fail with FileNotFoundError. The model sees the real traceback and
must revise its approach (use sample data, StringIO, try/except, etc.).

Run from sovereign_biomedical_executor/:
    python -m biomedical_executor.loop.test_retry
    python -m biomedical_executor.loop.test_retry --backend stub
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from academy.exchange.local import LocalExchangeFactory
from academy.manager import Manager

_REPO_ROOT = Path(__file__).resolve().parents[4]
for _line in (_REPO_ROOT / ".env").read_text().splitlines() if (_REPO_ROOT / ".env").exists() else []:
    _line = _line.strip()
    if not _line or _line.startswith("#") or "=" not in _line:
        continue
    _k, _, _v = _line.partition("=")
    os.environ.setdefault(_k.strip(), _v.strip())

from .agents import CoderAgent, ExecutorAgent  # noqa: E402
from . import llm  # noqa: E402

# This file does not exist — the first attempt will get a real FileNotFoundError.
TASK = (
    "Read the CSV file at '/tmp/variants.csv' and print the number of rows. "
    "The file has columns: chrom, pos, ref, alt."
)


async def run() -> None:
    print(f"Backend : {llm.backend()}")
    print(f"Model   : {llm.default_model()}")
    print(f"Task    : {TASK}\n")

    manager = await Manager.from_exchange_factory(LocalExchangeFactory())
    async with manager:
        coder    = await manager.launch(CoderAgent, kwargs={"model": None})
        executor = await manager.launch(ExecutorAgent)

        feedback: str | None = None

        for attempt in range(1, 4):
            print(f"[loop] attempt {attempt}/3 — generating code...")
            code = await coder.action("write_code", TASK, feedback)
            print(f"[loop] generated ({len(code)} chars):\n---\n{code}\n---")

            result = await executor.action("run_code", code, 15.0)

            if result["success"]:
                print(f"\n[loop] ✓ succeeded on attempt {attempt}")
                print(f"[loop] stdout: {result['stdout'].strip()}")
                break

            feedback = (
                f"returncode={result['returncode']}\n"
                f"stderr:\n{result['stderr'].strip()}\n"
                f"stdout:\n{result['stdout'].strip()}"
            )
            print(f"[loop] ✗ real error on attempt {attempt}:\n{result['stderr'].strip()}\n")
            print(f"[loop] sending feedback to coder for revision...\n")
        else:
            print("[loop] gave up after 3 attempts")

        await coder.shutdown()
        await executor.shutdown()


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["stub", "openrouter", "argo"])
    args = parser.parse_args()
    if args.backend:
        os.environ["EXECUTOR_LLM_BACKEND"] = args.backend
    asyncio.run(run())


if __name__ == "__main__":
    main()
