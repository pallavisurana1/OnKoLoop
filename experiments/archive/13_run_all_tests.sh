#!/usr/bin/env bash
# The whole offline test board in one command — NO GPU, NO network, NO Ollama required.
#
# Discovers every test_*.py module under pipeline/ and generator/, runs each as
# `python3 -m <module>`, and prints a PASS/FAIL/SKIP table. Exits non-zero if anything FAILS.
#
# Skips, and why:
#   * coscientist.test_discovery      — does live GETs against api.gdc.cancer.gov
#                                       (loop behaviour is covered offline by
#                                       coscientist.test_discovery_offline)
#   * four suites importing `academy` — auto-skipped only when the package is absent
#                                       (pip install academy-py to include them)
# Extend with: ONKOLOOP_TEST_SKIP="mod.one mod.two" bash experiments/13_run_all_tests.sh
#
#   bash experiments/13_run_all_tests.sh
set -uo pipefail

export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d "${TMPDIR:-/tmp}/onkoloop_mpl.XXXXXX")}"
# Deterministic, $0, no-network posture for every suite.
export BIOEXEC_OFFLINE=1
export EXECUTOR_LLM_BACKEND=stub

SKIP="biomedical_executor.coscientist.test_discovery ${ONKOLOOP_TEST_SKIP:-}"
if ! python3 -c "import academy" >/dev/null 2>&1; then
  echo "note: 'academy' not installed — skipping the four suites that import the agent loop"
  echo "      (pip install academy-py to include them)"
  SKIP="$SKIP biomedical_executor.loop.test_retry biomedical_executor.loop.test_runner_e2e"
  SKIP="$SKIP biomedical_executor.coscientist.test_acquisition"
  SKIP="$SKIP biomedical_executor.coscientist.test_demo_pipeline"
  SKIP="$SKIP biomedical_executor.coscientist.test_five_agent"
fi

MODULES=$( (cd "$ONKOLOOP/pipeline" && find biomedical_executor -name 'test_*.py';
            cd "$ONKOLOOP/generator" && find onko_loop -name 'test_*.py') \
           | sed 's|/|.|g; s|\.py$||' | sort)

OUT="$(mktemp -d "${TMPDIR:-/tmp}/onkoloop_tests.XXXXXX")" || exit 1
pass=0; fail=0; skip=0; failed_mods=""
echo
echo "== running $(echo "$MODULES" | wc -l | tr -d ' ') test modules (logs: $OUT) =="
for m in $MODULES; do
  case " $SKIP " in *" $m "*)
    printf '  %-60s SKIP\n' "$m"; skip=$((skip+1)); continue;;
  esac
  if python3 -m "$m" >"$OUT/$m.log" 2>&1; then
    printf '  %-60s PASS\n' "$m"; pass=$((pass+1))
  else
    printf '  %-60s FAIL\n' "$m"; fail=$((fail+1)); failed_mods="$failed_mods $m"
  fi
done

echo
echo "== summary: $pass passed, $fail failed, $skip skipped =="
if [ "$fail" -gt 0 ]; then
  echo "failing suites (full logs in $OUT):"
  for m in $failed_mods; do
    echo; echo "---- $m (last 15 lines) ----"
    tail -15 "$OUT/$m.log"
  done
  exit 1
fi
echo "ONKOLOOP_ALL_TESTS: passed"
