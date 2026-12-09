#!/usr/bin/env bash
# =============================================================================
# tools/run_selftests.sh -- Linux counterpart to tools/run_selftests.bat.
# =============================================================================
# Runs every scripts/selftests/*_selftest.phorm across the config matrix
# (interpreter / JIT  x  -O0 / -O2) and reports pass/fail. A self-test's main()
# returns its failure count (0 = pass); output is ALSO scanned for [FAIL]/error:
# so a stale exit-0 test is still caught. These std-module RUNTIME behaviours are
# NOT covered by the conphorm C++ suite. Keep them in the gate.
#
# The matrix matters: a test keeps its interpreter/JIT + opt-on/off coverage
# instead of collapsing to one config.
#
# Usage:  tools/run_selftests.sh [--only <name-substr>]
# Env (script config uses the GATE_ prefix, NOT PHORM_: the phorm binary validates
# every PHORM_* env var against its flag registry and errors on unknown ones, so a
# non-flag PHORM_* config var would make every selftest bail):
#   GATE_PHORM_BIN  : explicit phorm binary path (default $GATE_BUILD_DIR/phorm, else the
#                     worktree's own compiler, tools/phorm_exe.sh).
#   GATE_BUILD_DIR  : CMake build tree holding the phorm binary.
#   GATE_SELFTEST_TIMEOUT : per-(test,config) wall cap in seconds (default 90) so a
#                     wedged test aborts itself instead of hanging the gate.
#   PHORM_MODULES_PATH is honored if pre-set (a real phorm flag); else repo modules.
# Exit code: 0 iff every (test, config) run passed.
# =============================================================================
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
# THE WORKTREE'S OWN COMPILER by default (tools/phorm_exe.sh, the convention every shell tool
# follows), not ~/phorm-build: that tree is not rebuilt with this checkout, and a stale binary
# there failed closures_selftest for a fix it predated. GATE_PHORM_BIN, then GATE_BUILD_DIR, still
# override.
. "$SCRIPT_DIR/phorm_exe.sh"
if [[ -n "${GATE_PHORM_BIN:-}" ]]; then PHORM="$GATE_PHORM_BIN"
elif [[ -n "${GATE_BUILD_DIR:-}" ]]; then PHORM="$GATE_BUILD_DIR/phorm"
else PHORM=$(phorm_exe_of "$ROOT"); fi
TRACE="$ROOT/trace"
mkdir -p "$TRACE"
# Honor a pre-set PHORM_MODULES_PATH (the gate points this at its ext4 module
# stage to keep pmod I/O off /mnt/c); default to the repo modules for standalone use.
export PHORM_MODULES_PATH="${PHORM_MODULES_PATH:-$ROOT/scripts/modules}"
PERTEST_TIMEOUT=${GATE_SELFTEST_TIMEOUT:-90}
# PHORM_WATCHDOG_MS, as tools/run_selftests.phorm publishes it: a deadline just UNDER the per-test
# timeout, so a hung test prints its threads' stacks before `timeout` kills it, and the one a test
# that spawns phorm (test_env.run_phorm) bounds its child by. Without it those tests refused to run
# (actor_charging_lookup, actor_charging_served_glue). The margin is half, at most 10 s: the dump
# needs time to finish. Set per child, never in this driver.
WATCHDOG_MARGIN_MS=$(( PERTEST_TIMEOUT * 1000 / 2 ))
if (( WATCHDOG_MARGIN_MS > 10000 )); then WATCHDOG_MARGIN_MS=10000; fi
WATCHDOG_MS=$(( PERTEST_TIMEOUT * 1000 - WATCHDOG_MARGIN_MS ))

ONLY=""
if [[ "${1:-}" == "--only" ]]; then ONLY="${2:-}"; fi

if [[ ! -x "$PHORM" ]]; then
    echo "run_selftests: phorm binary not found/executable at '$PHORM'" >&2
    echo "               set GATE_PHORM_BIN or GATE_BUILD_DIR (built via CMake)." >&2
    exit 2
fi

# EXPORTED, resolved, so a test that SPAWNS a phorm binary runs the one under
# test rather than guessing a path. It is an input above and may well be unset
# (the default came from GATE_BUILD_DIR), so this is not redundant -- without it
# a child sees nothing on exactly the runs that took the default. The Windows
# runner publishes the same name for the same reason.
export GATE_PHORM_BIN="$PHORM"

# Accumulated trace in the repo trace dir; reset once, appended per (test,config).
# Tagged with the binary's build-tree name (the counterpart of CFGTAG in
# run_selftests.bat) so two build trees -- a plain one and a sanitizer one, or
# two worktrees' -- do not overwrite each other's evidence. When one sweep fails
# the first question is which binary produced it, and an untagged file cannot say.
# readlink -f first: GATE_PHORM_BIN may be relative ("./phorm"), which would
# otherwise tag every run "." -- the one value that distinguishes nothing.
CFGTAG=$(basename "$(dirname "$(readlink -f "$PHORM")")")
TMPOUT="$TRACE/phorm_selftest_$CFGTAG.txt"
: > "$TMPOUT"
total=0
failed=0

# run one (test, config): label jitflag optflag script name
run_cfg() {
    local label="$1" jit="$2" opt="$3" script="$4" name="$5"
    total=$((total + 1))
    local out rc
    out=$(PHORM_JIT="$jit" PHORM_WATCHDOG_MS="$WATCHDOG_MS" timeout "$PERTEST_TIMEOUT" "$PHORM" "$opt" "$script" 2>&1)
    rc=$?
    { echo "=== $name ($label) exit $rc ==="; echo "$out"; } >> "$TMPOUT"
    # Capture the self-test's own report line (testkit's #on_exit prints
    # "[ok]/[FAIL] ...") from the representative config, to show in place of the
    # file name on success.
    if [[ "$label" == "interp -O2" ]]; then
        TK_REPORT=$(echo "$out" | grep -E '^[[:space:]]*\[(ok|FAIL)\]' | tail -1)
    fi
    # main() returns the failure count, but scan output too so a stale exit-0
    # test (or a compile error that still exits 0) is still caught.
    if echo "$out" | grep -qE '\[FAIL\]|error:'; then
        echo "  [FAIL] $name ($label)"; echo "$out" | head -20 | sed 's/^/        /'
        failed=$((failed + 1)); NAME_STATUS=fail
    elif [[ "$rc" -eq 124 ]]; then
        echo "  [FAIL] $name ($label TIMEOUT ${PERTEST_TIMEOUT}s)"
        failed=$((failed + 1)); NAME_STATUS=fail
    elif [[ "$rc" -ne 0 ]]; then
        echo "  [FAIL] $name ($label exit $rc)"; echo "$out" | head -20 | sed 's/^/        /'
        failed=$((failed + 1)); NAME_STATUS=fail
    fi
}

echo "=== Phorm module self-tests (interp/JIT x -O0/-O2) ==="
shopt -s nullglob
for script in "$ROOT"/scripts/selftests/*_selftest.phorm; do
    name=$(basename "$script")
    [[ -n "$ONLY" && "$name" != *"$ONLY"* ]] && continue
    NAME_STATUS=ok
    TK_REPORT=""
    run_cfg "interp -O0" "0" "-O0" "$script" "$name"
    run_cfg "interp -O2" "0" "-O2" "$script" "$name"
    run_cfg "jit -O0"    "1" "-O0" "$script" "$name"
    run_cfg "jit -O2"    "1" "-O2" "$script" "$name"
    # On success show the self-test's OWN report line (with timing + check count);
    # fall back to the file name for the few tests that don't self-report.
    if [[ "$NAME_STATUS" == "ok" ]]; then
        if [[ -n "$TK_REPORT" ]]; then echo "$TK_REPORT"; else echo "  [ok]   $name"; fi
    fi
done

echo ""
echo "Self-tests: $failed failed of $total runs  (full trace: $TMPOUT)"
[[ "$failed" -gt 0 ]] && exit 1
exit 0
