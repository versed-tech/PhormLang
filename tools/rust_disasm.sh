#!/usr/bin/env bash
# rust_disasm.sh -- disassemble / list symbols in the rust regex bench exe via cdb.
#
# The release build (tools/regex_bench_rs/target/release/regex_bench_rs.exe) is
# optimized but ships regex_bench_rs.pdb alongside it, so cdb resolves the
# statically-linked crate symbols (memchr::memmem, regex_automata, ...). Use this
# to see what rust ACTUALLY does instead of theorizing: disassemble the
# reference, do not guess at it.
#
# Usage:
#   tools/rust_disasm.sh x   '<sympat>'   # list symbols matching the glob
#   tools/rust_disasm.sh uf  '<sympat>'   # disassemble EVERY function matching the glob
#   tools/rust_disasm.sh addr <hexaddr>   # disassemble the function at an address
#
# Examples:
#   tools/rust_disasm.sh x  '*packedpair*'
#   tools/rust_disasm.sh uf '*packedpair*find*'      | grep -iE 'vpcmpeqb|vpmovmskb|vpand|vpor|add|sub|cmp'
#   tools/rust_disasm.sh addr 00007ff67801a370
#
# Output goes to stdout (disasm is large -- pipe through grep). cdb emits UTF-16
# with NULs; they are stripped here. Symbol addresses print as `HH..HH` with a
# backtick separator; this script strips it so `uf` never sees a shell metachar.
set -u

# cdb is Windows' console debugger, so this is a Windows tool; on Linux, objdump -d the binary.
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ;;
    *) echo "rust_disasm: Windows only (cdb); on Linux use objdump -d on the binary" >&2; exit 2 ;;
esac
CDB="$(printenv 'ProgramFiles(x86)')\\Windows Kits\\10\\Debuggers\\x64\\cdb.exe"
EXE="$(cd "$(dirname "$0")" && { pwd -W 2>/dev/null || pwd; })/regex_bench_rs/target/release/regex_bench_rs.exe"
MOD='regex_bench_rs'

mode="${1:-}"
pat="${2:-}"
if [ -z "$mode" ] || [ -z "$pat" ]; then
    sed -n '2,20p' "$0"
    exit 2
fi

# Run one cdb command string against the exe (no run; breaks at the initial
# loader breakpoint with the main module already mapped), stripping the UTF-16
# NULs cdb emits.
_cdb() { MSYS_NO_PATHCONV=1 "$CDB" -c "$1" "$EXE" 2>&1 | tr -d '\000'; }

# Output goes to a file (the disasm is large); grep the file afterwards. Override
# the path with RUST_DISASM_OUT=... .
OUT="${RUST_DISASM_OUT:-trace/rust_disasm.txt}"
mkdir -p "$(dirname "$OUT")"

case "$mode" in
  x)
    _cdb "x ${MOD}!${pat}; q" | grep -F "${MOD}!" > "$OUT"
    ;;
  uf)
    # Resolve every matching symbol to a flat hex address (drop the backtick,
    # octal \140, so no literal metachar reaches the shell or cdb), then uf each.
    addrs=$(_cdb "x ${MOD}!${pat}; q" | grep -F "${MOD}!" \
              | awk '{print $1}' | tr -d '\140' | sort -u)
    if [ -z "$addrs" ]; then
        echo "rust_disasm: no ${MOD} symbol matches '${pat}'" >&2
        exit 1
    fi
    cmds=""
    for a in $addrs; do cmds="${cmds}uf 0x${a}; "; done
    _cdb "${cmds}q" > "$OUT"
    ;;
  addr)
    a=$(printf '%s' "$pat" | tr -d '\140')
    _cdb "uf 0x${a}; q" > "$OUT"
    ;;
  *)
    echo "rust_disasm: mode must be x | uf | addr" >&2
    exit 2
    ;;
esac

echo "rust_disasm: $(wc -l < "$OUT") lines -> $OUT" >&2
