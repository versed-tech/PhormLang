#!/usr/bin/env python3
"""Compare SHA-1 _block codegen: Phorm JIT (FASM) against saved godbolt
reference assemblies. No network call — the reference asm files are
checked in next to this script:

  sha1_block_ref_gcc_O2_scalar.asm   gcc 13.2 -O2 -fno-tree-vectorize
  sha1_block_ref_gcc_O2.asm          gcc 13.2 -O2 (auto-vectorized)
  sha1_block_ref_msvc_O2.asm         msvc 19.50 /O2 /GS-

Refresh them by re-running the godbolt API fetch in this folder when
you bump the reference compiler / flags. Default comparison covers the
scalar GCC and MSVC references side-by-side (both Phorm JIT and MSVC
target Windows x64, GCC gives an alternate codegen viewpoint).

Usage:
  python tools/compare_sha1_jit.py [ref_asm ...]

Outputs (under trace/):
  sha1_jit_full.log         phorm.exe with PHORM_JIT_DEBUG=1
  sha1_jit_block.asm        extracted _block FASM
  sha1_compare.txt          side-by-side instruction-mix summary

Also runs the benchmark twice to capture wall-clock µs alongside the
codegen analysis so the static instruction-mix gap can be related to
the dynamic perf gap.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
TRACE = ROOT / "trace"
PHORM_EXE = ROOT / "x64" / "Release" / "phorm.exe"
BENCH = ROOT / "scripts" / "sha1_bench.phorm"
DEFAULT_REFS = [
    TOOLS / "sha1_block_ref_gcc_O2_scalar.asm",
    TOOLS / "sha1_block_ref_msvc_O2.asm",
]

JIT_LOG    = TRACE / "sha1_jit_full.log"
JIT_ASM    = TRACE / "sha1_jit_block.asm"
PERF_LOG   = TRACE / "sha1_compare_perf.log"
REPORT     = TRACE / "sha1_compare.txt"

# Per-pattern compiled regex. `(?im)` = case-insensitive + multiline.
PATTERNS: dict[str, str] = {
    # Rotates — the ROL/ROR idiom-recognition gap is the most direct
    # SHA-1 quality signal. Phorm's IRGen has tryEmitRotate for the
    # (x<<n)|(x>>(W-n)) pattern; each missed match shows up as
    # shl/shr/or triplets instead.
    "rol":      r"(?im)^\s*rol\b",
    "ror":      r"(?im)^\s*ror\b",
    # Plain shifts. SHA-1 has byte-extraction shifts (load loop) +
    # rotates. Any shl/shr that's NOT a rotate is a candidate for
    # idiom recognition.
    # NB: shl + sal are the same x86 opcode with different
    # mnemonics — GCC emits sal, MSVC + Phorm/FASM emit shl. Count
    # them together so the comparison is meaningful (otherwise GCC
    # reads as "shl=0" while it actually has 3 shifts).
    "shl":      r"(?im)^\s*(shl|sal)\b",
    "shr":      r"(?im)^\s*shr\b",
    "sar":      r"(?im)^\s*sar\b",
    # MOV / MOVZX / LEA — register traffic. Excess here = values not
    # staying in registers across the round body (the allocator did
    # fine — check whether bias coloring or scheduling is the loss).
    # `mov`'s \b prevents it from matching `movzx`; movzx is its own
    # bucket (zero-extending byte/word loads — SHA-1's byte-load
    # primitive).
    "mov":      r"(?im)^\s*mov\b",
    "movzx":    r"(?im)^\s*movzx\b",
    "lea":      r"(?im)^\s*lea\b",
    # ALU. Sum of these = the actual round arithmetic Phorm should
    # match clang/gcc on within a small constant factor.
    "add":      r"(?im)^\s*add\b",
    "sub":      r"(?im)^\s*sub\b",
    "and":      r"(?im)^\s*and\b",
    "or":       r"(?im)^\s*\bor\b",
    "xor":      r"(?im)^\s*xor\b",
    "not":      r"(?im)^\s*not\b",
    # Control flow.
    "cmp/test": r"(?im)^\s*(cmp|test)\b",
    "jcc":      r"(?im)^\s*j[a-z]+\b",
    "call":     r"(?im)^\s*call\b",
    # Stack discipline. push/pop = callee-saved preservation; mov-to-
    # mem / mov-from-mem = spill/reload / parameter-area traffic.
    "push":     r"(?im)^\s*push\b",
    "pop":      r"(?im)^\s*pop\b",
    "load":     r"(?im)\bmov\b\s+\w+,\s*(qword|dword|word|byte)\s*(ptr\s*)?\[",
    "store":    r"(?im)\bmov\b\s+(qword|dword|word|byte)\s*(ptr\s*)?\[",
}


def stats(text: str, label: str) -> dict[str, object]:
    out: dict[str, object] = {"label": label, "lines": text.count("\n")}
    for k, p in PATTERNS.items():
        out[k] = len(re.findall(p, text))
    # Derived: total ALU = add+sub+and+or+xor+not (the round arithmetic).
    out["alu"] = (out["add"] + out["sub"] + out["and"] +
                  out["or"]  + out["xor"] + out["not"])
    return out


def detect_memset_call(text: str) -> int:
    """Count CALLs that look like memset / memclr / zero-init runtime
    routines. Heuristic: a `call <reg>` where the preceding ~5 lines
    set up the standard memset signature (rcx=dst, rdx=val, r8=size)
    OR a direct CALL to a symbol containing 'memset'.

    For Phorm JIT this is the implicit zero-init of stack arrays
    (universal-init model). Each call costs ~12 instructions of
    register marshalling + the call itself; dead-store elimination
    on arrays that are fully written before being read would let
    the compiler skip these.
    """
    count = 0
    # Direct name match.
    count += len(re.findall(r"(?im)\bcall\s+.*\bmemset\b", text))
    # Indirect pattern: `mov rdx, 320` (or similar) close to a `call`.
    # Phorm's indirect memset shape: load fn ptr to r10, then call r10.
    # We detect the 320 (= 80 * sizeof(u32)) constant — SHA-1-specific.
    if re.search(r"(?im)\bmov\s+r..?,\s*320\b", text) and \
       re.search(r"(?im)^\s*call\s+r10\b", text):
        count += 1
    return count


def callee_saved_saves(text: str) -> int:
    """Count `mov qword [rbp-N], R` instructions where R is a Win64
    callee-saved GPR (rbx, rsi, rdi, r12-r15). Each save costs a
    matching restore at function exit. Phorm uses mov-to-stack for
    callee-saved preservation; GCC uses `push reg` (smaller + faster).
    """
    pat = (r"(?im)\bmov\s+qword\s*(ptr\s*)?\[\s*rbp\s*[+-][^\]]+\],\s*"
           r"(rbx|rsi|rdi|r12|r13|r14|r15)\b")
    return len(re.findall(pat, text))


def loop_body_size(text: str) -> int:
    """Estimate cumulative inner-loop body size by counting instructions
    between backward-branch targets and their branches. Matches both
    Phorm-style `.L_N:` and gcc-style `.LN:` / `.L7:` labels.

    Rough — SHA-1 functions have multiple loops; we sum body lines
    across all pairs of (backward-branch, target-label). Per-iteration
    cost is roughly total_body_lines / total_loop_iterations across
    those loops. SHA-1 _block runs 16 + 64 + 80 = 160 inner iterations,
    so per-iter is loop_body_size / 160.

    A heavily-unrolled implementation has a LARGE body (the whole
    unrolled sequence) divided by FEW iterations; a non-unrolled one
    has a small body × many iterations. Same total work; different
    distribution. The body-size number alone doesn't distinguish
    them — needs combining with the bench's iteration count.
    """
    lines = text.splitlines()
    # Match any label of the form `.L<anything>:` (Phorm `.L_5`, gcc
    # `.L7`, etc.). Reject labels that look like instructions (rare).
    label_re = re.compile(r"^\s*(\.L\w*):")
    branch_re = re.compile(r"\b(jmp|j[a-z]+)\s+(\.L\w*)\b")
    label_lines: dict[str, int] = {}
    for i, l in enumerate(lines):
        m = label_re.match(l)
        if m:
            label_lines[m.group(1)] = i
    body = 0
    for i, l in enumerate(lines):
        m = branch_re.search(l)
        if not m:
            continue
        target = m.group(2)
        if target in label_lines and label_lines[target] < i:
            body += i - label_lines[target]
    return body


def label_for(path: Path) -> str:
    # sha1_block_ref_gcc_O2_scalar.asm -> gcc-O2-scalar
    # sha1_block_ref_msvc_O2.asm       -> msvc-O2
    name = path.stem
    if name.startswith("sha1_block_ref_"):
        name = name[len("sha1_block_ref_"):]
    return name.replace("_", "-")


def run_phorm(log: Path) -> None:
    """Compile + dump JIT FASM under PHORM_JIT_DEBUG=1.

    Discards stdout (the bench result); we only need the JIT trace,
    which goes to stderr along with stdout under the redirect.
    """
    print(f"[run] phorm.exe -O2 with PHORM_JIT_DEBUG=1...", flush=True)
    env = os.environ.copy()
    env["PHORM_MODULES_PATH"] = str(ROOT / "scripts")
    env["PHORM_JIT"] = "1"
    env["PHORM_JIT_DEBUG"] = "1"
    TRACE.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as f:
        rc = subprocess.call([str(PHORM_EXE), "-O2", str(BENCH)],
                             env=env, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        print(f"phorm.exe failed (rc={rc}); see {log}", file=sys.stderr)
        sys.exit(rc)


def run_perf(reps: int = 3) -> list[int]:
    """Run the bench a few times WITHOUT JIT_DEBUG to capture
    representative wall-clock µs. Returns the list of measurements.
    JIT_DEBUG significantly slows the JIT path; turn it off for perf
    measurement.
    """
    print(f"[perf] {reps} bench runs (no JIT_DEBUG)...", flush=True)
    env = os.environ.copy()
    env["PHORM_MODULES_PATH"] = str(ROOT / "scripts")
    env["PHORM_JIT"] = "1"
    if "PHORM_JIT_DEBUG" in env:
        del env["PHORM_JIT_DEBUG"]
    pattern = re.compile(r"BENCHRESULT\s+sha1_bench\s+(\d+(?:\.\d+)?)\s+us")
    measurements: list[int] = []
    with PERF_LOG.open("w", encoding="utf-8") as f:
        for i in range(reps):
            print(f"  run {i + 1}/{reps}...", flush=True)
            r = subprocess.run([str(PHORM_EXE), "-O2", str(BENCH)],
                               env=env, capture_output=True, text=True)
            f.write(f"--- run {i + 1} ---\n{r.stdout}\n{r.stderr}\n")
            m = pattern.search(r.stdout)
            if m:
                measurements.append(int(float(m.group(1))))
            else:
                print(f"    no BENCHRESULT in run {i + 1} output",
                      file=sys.stderr)
    return measurements


def extract_block(log: Path, asm_out: Path) -> str:
    print(f"[extract] _block FASM from JIT log...", flush=True)
    text = log.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = end = -1
    for i, line in enumerate(lines):
        if start < 0 and "Function: _block@" in line:
            start = i
        elif start >= 0 and "end source" in line:
            end = i
            break
    if start < 0 or end < 0:
        print(f"could not find _block FASM section in {log}",
              file=sys.stderr)
        sys.exit(1)
    block = "\n".join(lines[start:end + 1]) + "\n"
    asm_out.write_text(block, encoding="utf-8")
    print(f"  extracted {end - start + 1} lines to {asm_out}")
    return block


def fmt_ratio(n: int, ref: int) -> str:
    """Render a ratio cell. '1.0x' for parity, '1.5x' / '0.7x' otherwise.
    For zero references, show 'INF' if n > 0, '-' if both zero.
    ASCII-only — PowerShell stdout on Windows defaults to cp1252 and
    chokes on unicode."""
    if ref == 0:
        return "-" if n == 0 else "INF"
    r = n / ref
    return f"{r:.1f}x"


def report(jit_block: str, ref_paths: list[Path],
           perf: list[int]) -> None:
    print("[report] Building summary...", flush=True)
    phorm = stats(jit_block, "phorm-jit")
    refs = [stats(p.read_text(encoding="utf-8"), label_for(p))
            for p in ref_paths]

    # Layout: metric | phorm | each ref | (vs each ref: ratio)
    columns = [phorm] + refs

    col_w = max(13, *(len(c["label"]) + 2 for c in columns))
    rows: list[str] = []
    rows.append("SHA-1 _block: phorm JIT vs godbolt reference(s)")
    for p in ref_paths:
        rows.append(f"  ref: {p}")
    rows.append("")

    # Header.
    header = f"  {'metric':<12}"
    header += "".join(f"  {c['label']:>{col_w}}" for c in columns)
    for r in refs:
        header += f"  {'phorm/' + r['label']:>{col_w}}"
    rows.append(header)
    rows.append("  " + "-" * (len(header) - 2))

    keys = ["lines",
            "rol", "ror", "shl", "shr", "sar",
            "mov", "lea",
            "add", "sub", "and", "or", "xor", "not", "alu",
            "cmp/test", "jcc", "call",
            "push", "pop", "load", "store"]
    for k in keys:
        ph = phorm[k]
        line = f"  {k:<12}" + "".join(f"  {c[k]:>{col_w}}" for c in columns)
        for r in refs:
            line += f"  {fmt_ratio(ph, r[k]):>{col_w}}"
        rows.append(line)

    # Phorm-specific overhead diagnostics — things the reference
    # compilers don't pay because of dead-store elimination, push
    # instead of mov-to-stack, or inlining of small leaf functions.
    rows.append("")
    rows.append("Phorm-specific overhead:")
    rows.append(f"  implicit zero-init memsets:        {detect_memset_call(jit_block)}")
    rows.append(f"  callee-saved mov-to-stack saves:   "
                f"{callee_saved_saves(jit_block)}  (gcc/msvc use push reg)")
    rows.append(f"  inner-loop body lines (rough):     "
                f"{loop_body_size(jit_block)}")
    for r, p in zip(refs, ref_paths):
        ref_text = p.read_text(encoding='utf-8')
        rows.append(f"  inner-loop body lines ({r['label']:<14}): "
                    f"{loop_body_size(ref_text)}")

    # Perf section.
    rows.append("")
    rows.append("Perf (PHORM_JIT=1 -O2, NO JIT_DEBUG):")
    if perf:
        med = sorted(perf)[len(perf) // 2]
        rows.append(f"  measurements (us): {perf}")
        rows.append(f"  median:            {med} us")
    else:
        rows.append("  (no perf measurements captured)")

    # Key takeaways: identify the largest absolute gaps vs scalar refs
    # (vectorized refs warp totals; comparison is most meaningful
    # against scalar GCC).
    rows.append("")
    rows.append("Key takeaways (Phorm - reference, by absolute gap):")
    scalar_refs = [r for r in refs if "scalar" in r["label"]
                                  or len(refs) == 1]
    if scalar_refs:
        # Default to first scalar ref if available; else first ref.
        ref = scalar_refs[0]
        gaps: list[tuple[str, int]] = []
        for k in keys:
            if k == "lines":
                continue  # report separately
            d = phorm[k] - ref[k]
            if d > 0:
                gaps.append((k, d))
        gaps.sort(key=lambda x: -x[1])
        if not gaps:
            rows.append(f"  (no positive gaps vs {ref['label']})")
        else:
            for name, d in gaps[:8]:
                ph = phorm[name]
                rf = ref[name]
                rows.append(f"  +{d:3d}  {name:<12}  "
                            f"({ph} vs {rf}, {fmt_ratio(ph, rf)})")
        # Headline: line-count delta.
        ld = phorm["lines"] - ref["lines"]
        rows.append(f"  ----")
        rows.append(f"  total line delta vs {ref['label']}: +{ld} "
                    f"({phorm['lines']} vs {ref['lines']}, "
                    f"{fmt_ratio(phorm['lines'], ref['lines'])})")

    rows.append("")
    rows.append(f"  jit asm: {JIT_ASM}")
    rows.append(f"  jit log: {JIT_LOG}")
    rows.append(f"  perf log: {PERF_LOG}")

    out = "\n".join(rows) + "\n"
    REPORT.write_text(out, encoding="utf-8")
    print(out, end="")


def main() -> None:
    if len(sys.argv) > 1:
        ref_paths = [Path(a) for a in sys.argv[1:]]
    else:
        ref_paths = list(DEFAULT_REFS)
    for p in ref_paths:
        if not p.exists():
            print(f"reference asm not found: {p}", file=sys.stderr)
            sys.exit(1)
    run_phorm(JIT_LOG)
    jit_block = extract_block(JIT_LOG, JIT_ASM)
    perf = run_perf(reps=3)
    report(jit_block, ref_paths, perf)


if __name__ == "__main__":
    main()
