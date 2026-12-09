#!/usr/bin/env bash
# =============================================================================
# compile_probe.sh -- Linux compile-probe for the PhormLang port.
#
# The project builds via MSBuild/VS on Windows; there is no full Linux build yet.
# This probe compiles every .cpp in a source directory with clang++ on Linux
# (WSL2 works) and reports which files build, plus a deduped sample of the first
# failure's errors. It's how we SIZE and TRACK the Linux porting surface and
# validate the POSIX runtime paths (signal-based fiber overflow, mmap guard
# pages, epoll I/O) that the Windows build can never exercise.
#
# Usage (from anywhere; it locates the repo root itself):
#   tools/linux_harness/compile_probe.sh platphorm
#   tools/linux_harness/compile_probe.sh inphorm '-Iinphorm -I.'
#   tools/linux_harness/compile_probe.sh transphorm    # (uses the default -I set)
#
# Exit status is nonzero if any file failed, so it can gate CI later.
# =============================================================================
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || { echo "cannot cd to repo root"; exit 2; }

DIR="${1:?usage: compile_probe.sh <srcdir> [extra clang flags]}"
shift || true
# Default include set + SSE/AVX (MSVC enables SSSE3 intrinsics unconditionally;
# clang gates them behind -m flags). Override by passing flags as $2+.
FLAGS="${*:--Iinphorm -Iplatphorm -Itransphorm -I. -mssse3 -mavx2}"

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
ok=0; fail=0; firstfail=""

for f in "$DIR"/*.cpp; do
  [ -e "$f" ] || { echo "no .cpp in $DIR"; exit 2; }
  b=$(basename "$f")
  if clang++ -std=c++20 -fPIC -c $FLAGS "$f" -o "$OUT/$b.o" 2> "$OUT/$b.err"; then
    echo "OK   $f"
    ok=$((ok + 1))
  else
    echo "FAIL $f  ($(grep -c 'error:' "$OUT/$b.err") errors)"
    fail=$((fail + 1))
    [ -z "$firstfail" ] && firstfail="$OUT/$b.err"
  fi
done

echo "=== $DIR: $ok ok, $fail fail ==="
if [ -n "$firstfail" ]; then
  echo "--- first failure's errors (deduped) ---"
  grep -hE 'error:|fatal error:' "$firstfail" | sed -E 's#^.*(error:.*)$#\1#' | sort -u | head -15
fi

[ "$fail" -eq 0 ]
