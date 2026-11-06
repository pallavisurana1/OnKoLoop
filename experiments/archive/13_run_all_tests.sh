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
#   * five suites importing `academy` — auto-skipped only when the package is absent
#                                       (pip install academy-py to include them)
# Extend with: ONKOLOOP_TEST_SKIP="mod.one mod.two" bash experiments/archive/13_run_all_tests.sh
#
#   bash experiments/archive/13_run_all_tests.sh
set -uo pipefail

export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# Never append the caller's PYTHONPATH here. On the cluster it can retain site-packages from
# an older activated environment, producing mixed Python 3.11/3.12 imports that look like
# project failures (yaml without safe_load, requests without structures, pandas/dateutil ABI
# errors). Use the active environment's exact interpreter and only this checkout's source roots.
if [ -n "${ONKOLOOP_PYTHON:-}" ]; then
  PYTHON_BIN="$ONKOLOOP_PYTHON"
elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
  PYTHON_BIN="$CONDA_PREFIX/bin/python"
else
  PYTHON_BIN="$(command -v python3 || true)"
fi
if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
  echo "ERROR: no usable Python interpreter. Activate the onkoloop environment first." >&2
  exit 2
fi
unset PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator"

if ! PYTHON_DESC="$($PYTHON_BIN -c 'import sys; print(sys.executable); print(sys.prefix); print(sys.version.split()[0])' 2>&1)"; then
  echo "ERROR: selected Python cannot start: $PYTHON_BIN" >&2
  echo "$PYTHON_DESC" >&2
  echo "Activate /ess/scratch/scratch1/suranap/conda/envs/onkoloop and retry." >&2
  exit 2
fi
echo "test interpreter: $(echo "$PYTHON_DESC" | sed -n '1p')"
echo "test prefix     : $(echo "$PYTHON_DESC" | sed -n '2p')"
echo "python version  : $(echo "$PYTHON_DESC" | sed -n '3p')"
# The RCC /tmp mount can reject execution. Several contract tests create a tiny
# executable Nextflow stub, so give all tests a private temporary directory on
# the same executable filesystem as the project. It is removed after a clean run
# and retained with the logs when a test fails.
TEST_TMP_ROOT="$(mktemp -d "$ONKOLOOP/.onkoloop_test_tmp.XXXXXX")" || exit 1
export TMPDIR="$TEST_TMP_ROOT"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d "${TMPDIR:-/tmp}/onkoloop_mpl.XXXXXX")}"
# No-network posture for every suite. Tests that exercise an LLM call select or mock the stub
# themselves. Setting EXECUTOR_LLM_BACKEND globally hides the registry default and makes tests
# of effective model provenance and the inference-host allowlist fail for the wrong reason.
export BIOEXEC_OFFLINE=1
unset EXECUTOR_LLM_BACKEND

# Nextflow requires Java 17 through 25. Prefer the Java installed in the active
# Conda environment over an older cluster-wide /usr/bin/java.
if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/java" ]; then
  export JAVA_HOME="$CONDA_PREFIX"
  export JAVA_CMD="$CONDA_PREFIX/bin/java"
fi

SKIP="biomedical_executor.coscientist.test_discovery ${ONKOLOOP_TEST_SKIP:-}"
if ! "$PYTHON_BIN" -c "import academy" >/dev/null 2>&1; then
  echo "note: 'academy' not installed — skipping the five suites that import the agent loop"
  echo "      (pip install academy-py to include them)"
  SKIP="$SKIP biomedical_executor.loop.test_retry biomedical_executor.loop.test_runner_e2e"
  SKIP="$SKIP biomedical_executor.coscientist.test_acquisition"
  SKIP="$SKIP biomedical_executor.coscientist.test_demo_pipeline"
  SKIP="$SKIP biomedical_executor.coscientist.test_five_agent"
  SKIP="$SKIP biomedical_executor.coscientist.test_cli_wizard"
fi

MODULES=$( (cd "$ONKOLOOP/pipeline" && find biomedical_executor -type d -name '.*' -prune -o -type f -name 'test_*.py' -print;
            cd "$ONKOLOOP/generator" && find onko_loop -type d -name '.*' -prune -o -type f -name 'test_*.py' -print) \
           | sed 's|/|.|g; s|\.py$||' | sort)

OUT="$(mktemp -d "${TMPDIR:-/tmp}/onkoloop_tests.XXXXXX")" || exit 1
pass=0; fail=0; skip=0; failed_mods=""
echo
echo "== running $(echo "$MODULES" | wc -l | tr -d ' ') test modules (logs: $OUT) =="
for m in $MODULES; do
  case " $SKIP " in *" $m "*)
    printf '  %-60s SKIP\n' "$m"; skip=$((skip+1)); continue;;
  esac
  if "$PYTHON_BIN" -m "$m" >"$OUT/$m.log" 2>&1; then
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
    # Assertion failures may occur well before a suite's final progress output. Show every
    # failed check before the tail so the summary never hides the actionable lines.
    grep -n 'FAIL:' "$OUT/$m.log" || true
    tail -15 "$OUT/$m.log"
  done
  exit 1
fi
echo "ONKOLOOP_ALL_TESTS: passed"
rm -rf -- "$TEST_TMP_ROOT"
