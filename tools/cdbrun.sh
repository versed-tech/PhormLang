#!/usr/bin/env bash
# Catch a crash on the EXACT existing binary under cdb and dump the faulting stack (no recompile ->
# good for layout-sensitive Heisenbugs). PROVEN invocation -- see the gotchas below, each fixed a
# real failure while getting this to work.
#
# Usage (from the repo root):
#   tools/cdbrun.sh '[modules]'          # filter -> conphorm test(s)
#   tools/cdbrun.sh 'Module Import - cross-module function call'
#   tools/cdbrun.sh '[tag]' 'sxe av; g; .lastevent; kp 60; q'   # custom cdb command string
#   EXE='C:\...\phorm.exe' tools/cdbrun.sh 'scripts\repro\x.phorm'
# Set PHORM_* (PHORM_JIT=1, PHORM_PARALLEL_THREADS=1, ...) before calling; they inherit.
#
# Gotchas (do not "simplify" away):
#   - ABSOLUTE Windows exe path. cdb resolves the debuggee against ITS cwd, not the shell's, so a
#     relative 'x64/Release/conphorm.exe' dies with "system cannot find the file specified".
#   - MSYS_NO_PATHCONV=1 + MSYS2_ARG_CONV_EXCL='*'. Stops Git-Bash rewriting the '\' paths and the
#     '-c "sxe av; ..."' command string, and stops it globbing a '[tag]' filter.
#   - 'sxe av' ONLY (plus optional heap 'sxe ch'). Do NOT add 'sxe eh': Catch2 throws a C++ exception
#     on every REQUIRE, so 'sxe eh' first-chance-breaks immediately and 'q' quits before the real AV.
#   - Single 'g'. sxe sets a first-chance break, so the AV stops execution once; then run kp and quit.
#   - tr -d '\000': cdb output carries NULs; strip before grepping. Full log stays in trace/cdb.log.
set -u

# cdb is Windows' console debugger (the SDK's Debugging Tools), so this is a Windows tool; on
# Linux debug the same binary with gdb.
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ;;
    *) echo "cdbrun: Windows only (cdb); on Linux use gdb on the build's conphorm" >&2; exit 2 ;;
esac
CDB="$(cygpath -u "$(printenv 'ProgramFiles(x86)')")/Windows Kits/10/Debuggers/x64/cdb.exe"
# DERIVED from this script's own location, never hardcoded: a hardcoded root
# outlives the checkout it named. This one said `PhormLang-alternate`
# after that worktree had been merged, so the script still resolved -- and would
# have debugged the OLD binary while reporting stacks as if they were the
# current one, which is worse than failing.
ROOT_UNIX="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT_WIN="$(cygpath -w "$ROOT_UNIX")"
EXE="${EXE:-$ROOT_WIN\\x64\\Release\\conphorm.exe}"
: "${PHORM_MODULES_PATH:=$ROOT_WIN\\scripts\\modules}"
export PHORM_MODULES_PATH

FILTER="${1:-}"
CMDS="${2:-sxe av; sxe ch; g; .echo ===FAULT===; .lastevent; r; kp 60; q}"

mkdir -p "$ROOT_UNIX/trace"
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' "$CDB" -c "$CMDS" "$EXE" "$FILTER" \
    > "$ROOT_UNIX/trace/cdb.log" 2>&1

# Echo just the fault + stack; full log in trace/cdb.log. Drop the Catch2 / [pc2] runtime noise.
tr -d '\000' < "$ROOT_UNIX/trace/cdb.log" \
  | sed -n '/===FAULT===/,$p' \
  | grep -vE '^\[pc2\]|C\+\+ EH exception|walked the DAG|NatVis script'
echo "--- full log: trace/cdb.log ---"
