#!/usr/bin/env bash
# Asm-identity corpus dump: the byte-identical check for a pure-refactor commit.
#
# Dumps the final asm of every self-test and every cpp_std runner, WITH imported module
# functions, at -O0 and -O2, one file per program, into <outdir>. Run it on the binary
# before the change and after it, then `diff -r` the two directories: any difference is
# either a conversion mistake or a latent bug just found -- never noise.
#
# BOTH SIDES MUST START FROM A COLD .pmod CACHE. The dump includes module code served
# from the cache, and which copy of a shared generic specialization the cache holds
# depends on the history that filled it (see the warm pass below). This script makes its
# own cold start with force-recompile: every pmod older than a stamp taken when it starts
# is recompiled from source (never delete the pmods by hand). Run it with an absolute
# <outdir> and diff against the dump the previous step left (each step's dump is the next
# one's baseline, so a step costs one dump, not a second build tree). Measured: a
# cold-vs-cold comparison of an unchanged conversion differs in 0 files;
# cold-vs-reused-cache in 6.
#
# Usage:  tools/asm_identity.sh <outdir> [jobs] [asm|bytes]
#   outdir : created; must not exist (a stale dump must not be mistaken for a fresh one)
#   jobs   : parallel dumps (default 7)
#   mode   : `asm` (default) diffs the LISTING (`--flag dump-code=asm`); `bytes` diffs the
#            emitted MACHINE CODE (`--flag dump-code=bytes`). A change to the listing itself
#            can only be proved byte-identical in `bytes`.
set -u
out="${1:?usage: tools/asm_identity.sh <outdir> [jobs] [asm|bytes]}"
jobs="${2:-7}"
mode="${3:-asm}"
case "$mode" in asm|bytes) ;; *) echo "asm_identity: mode must be asm or bytes, got '$mode'" >&2; exit 2 ;; esac
root="$(cd "$(dirname "$0")/.." && pwd)"
# phorm.exe is a Windows program: hand it Windows paths, or PHORM_MODULES_PATH's POSIX
# `/c/...` entries find nothing and every dump fails to compile.
command -v cygpath >/dev/null 2>&1 && root="$(cygpath -m "$root")"
. "$(dirname "$0")/phorm_exe.sh"
phorm="$(phorm_exe_of "$root")"
if [ -e "$out" ]; then echo "asm_identity: $out exists; pick a fresh directory" >&2; exit 2; fi
mkdir -p "$out/O0" "$out/O2"
export PHORM_MODULES_PATH="$root/scripts/modules;$root/scripts/selftests;$root/bench/cpp_std"
# The cold start: pmods older than this stamp are stale, so the serial warm pass
# recompiles every module once and the measure pass reuses what it built.
stamp="$out/recompile.stamp"
touch "$stamp"
command -v cygpath >/dev/null 2>&1 && stamp="$(cygpath -m "$stamp")"
export PHORM_FORCE_RECOMPILE=1 PHORM_RECOMPILE_SINCE="$stamp"
list="$out/programs.txt"
{ ls "$root"/scripts/selftests/*_selftest.phorm
  # The runners, not the exercise_*.phorm they import: those are generic module bodies
  # with nothing to emit until a runner instantiates them.
  ls "$root"/bench/cpp_std/run_*.phorm; } > "$list"
# Canonical form. Two runs of ONE binary differ in function ORDER, in `funcId=N`
# annotations, in dispatch-table slots (`&table[N ...]`, the slot follows the funcId), and
# in a label counter shared across functions -- parallel compile registers functions in a
# varying order -- so each dump is rewritten with its functions sorted by header and those
# masked. `&globals+N` / `&rodata+N` are NOT masked: their offsets are layout, not
# registration order. What still differs is the code.
normalize() {
    gawk '
        /^[ \t]*$/ { next }   # the separator blank line belongs to whichever function precedes it
        /^; ===== / { key = $0; seen[key]++; key = key " #" seen[key] }
        { gsub(/funcId=[0-9]+/, "funcId=#")
          gsub(/ovl=[0-9]+/, "ovl=#")   # overload count at the time: cold vs warm registry
          # a label counter shared across functions (`phi.split.18.b143`); the block
          # id after it is the function-local identity and stays
          $0 = gensub(/\.[0-9]+\.b([0-9]+)/, ".#.b\\1", "g")
          gsub(/&table\[[0-9]+ /, "\\&table[# ")
          rec[key] = rec[key] $0 "\n" }
        END { PROCINFO["sorted_in"] = "@ind_str_asc"; for (k in rec) printf "%s", rec[k] }'
}
# The same canonical form for a BYTES dump. Functions are sorted as above; the bytes that
# differ between two runs of one binary are the fields the dump's own `; reloc` lines name
# (an absolute address, a rel32 to a placed callee), so exactly those are masked. The reloc
# lines are kept (table slot masked, as in the listing): a different target IS a difference.
normalize_bytes() {
    gawk '
        function flush(   i, j, r, row) {
            if (key == "") return
            for (r = 0; r < nr; r++)
                for (j = moff[r]; j < moff[r] + mlen[r] && j < n; j++) b[j] = "##"
            for (i = 0; i < n; i += 16) {
                row = sprintf("%04X ", i)
                for (j = i; j < i + 16 && j < n; j++) row = row " " b[j]
                rec[key] = rec[key] row "\n"
            }
            rec[key] = rec[key] rl
            n = 0; nr = 0; rl = ""; delete b; delete moff; delete mlen
        }
        /^[ \t]*$/ { next }
        /^; ===== / { flush(); key = $0; seen[key]++; key = key " #" seen[key]; rec[key] = $0 "\n"; next }
        /^; bytes=/ { rec[key] = rec[key] $0 "\n"; next }
        /^; reloc \+0x/ { moff[nr] = strtonum(substr($3, 2)); mlen[nr] = ($4 == "abs64") ? 8 : 4; nr++
                          line = $0; gsub(/&table\[[0-9]+ /, "\\&table[# ", line); rl = rl line "\n"; next }
        /^[0-9A-F][0-9A-F][0-9A-F][0-9A-F]  / { for (i = 2; i <= NF; i++) b[n++] = $i; next }
        { if (key != "") rec[key] = rec[key] $0 "\n" }
        END { flush(); PROCINFO["sorted_in"] = "@ind_str_asc"; for (k in rec) printf "%s", rec[k] }'
}
# ONE compile thread per program (the programs still run `jobs` at a time). With the
# parallel compile, which already-compiled copy of a generic specialization a program is
# served depends on thread timing, and two copies built in different modules can differ
# (measured: `_grow@Array<string>` with and without `_grow_uninit` inlined).
# That is a parallel-compile finding of its own; this check asks whether a CHANGE moved a
# function's code, which a race must not answer for it.
dump_one() {
    local o="$1" src="$2" name
    name="$(basename "$src" .phorm)"
    if [ "$mode" = bytes ]; then
        PHORM_PARALLEL_THREADS=1 "$phorm" "-O$o" --flag dump-code=bytes \
            --flag dump-code-imports=1 "$src" 2>&1 | normalize_bytes > "$out/O$o/$name.asm"
    else
        PHORM_PARALLEL_THREADS=1 "$phorm" "-O$o" --flag dump-code=asm \
            --flag dump-code-imports=1 "$src" 2>&1 | normalize > "$out/O$o/$name.asm"
    fi
}
export -f normalize normalize_bytes
export -f dump_one
export root out mode phorm
# Two passes. The WARM pass compiles every module's .pmod ONE PROGRAM AT A TIME: with
# several processes compiling the same modules cold, they race to publish the same .pmod
# ("Access is denied" lands in a dump), and which module's copy of a shared generic
# specialization ends up cached depends on who won -- two such copies can differ
# (`_grow@Array<string>` with and without `_grow_uninit` inlined). Sequential makes the
# cache a function of the binary alone. The MEASURE pass then runs `jobs` wide.
for o in 0 2; do
    xargs -P 1 -I{} bash -c "dump_one $o {}" < "$list"
done
for o in 0 2; do
    xargs -P "$jobs" -I{} bash -c "dump_one $o {}" < "$list"
done
n=$(wc -l < "$list")
# A good dump has at least one function header; anything else (a compile error in the
# program) is a FAILED dump, and a failed dump compares equal to
# another failed dump -- so they are counted and named, never silently diffed.
bad=$(grep -L "^; ===== " "$out"/O0/*.asm "$out"/O2/*.asm 2>/dev/null)
nbad=$(printf '%s' "$bad" | grep -c . || true)
echo "asm_identity: $n programs x 2 opt levels -> $out ($nbad FAILED dumps)"
[ -n "$bad" ] && printf '  failed: %s\n' $bad
[ "$nbad" -eq 0 ]
