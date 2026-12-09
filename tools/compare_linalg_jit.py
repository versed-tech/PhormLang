#!/usr/bin/env python3
"""Compare the linalg accumulator microkernels' codegen: Phorm JIT
(FASM, legacy linear-scan vs SSA+graceful-spill) against the
scalar-forced godbolt references (fetch_godbolt_linalg.py).

The kernels are FP-accumulator loops, so the register-allocation
signal is:
  addsd      = the actual work (~N per loop iter; ~equal everywhere)
  stack-ref  = any `[rsp|rbp|esp|ebp ...]` operand — every spill-slot
               touch (load, store, OR a reload folded into a
               memory-operand op like `addsd xmm,[rsp+..]`).
               Fold-immune ⇒ the toolchain-agnostic spill-intensity
               metric. Fewer ⇒ accumulators stay in registers ⇒
               better allocation; a good allocator emits ZERO stack
               refs in the <=12-acc loop.
  movsd-rr   = `movsd xmm, xmm`    — shuffle/coalesce slack

No network. Phorm side runs phorm.exe with PHORM_JIT_DEBUG=1; the
godbolt refs are the checked-in tools/linalg_ref_*.asm.

Usage: python tools/compare_linalg_jit.py
Outputs under trace/: linalg_jit_{legacy,ssa}.log, linalg_compare.txt
"""
from __future__ import annotations
import os, re, subprocess, sys
from pathlib import Path

ROOT  = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
TRACE = ROOT / "trace"
PHORM = ROOT / "x64" / "Release" / "phorm.exe"
BENCH = ROOT / "scripts" / "bench_linalg_microkernels.phorm"
KERNS = ["kern4", "kern8", "kern12", "kern16", "kern24", "kern32"]
# Win64-ABI refs (clang-win, msvc) are the apples-to-apples set vs
# Phorm's Win64 JIT. gcc/clang are SysV/Linux (no callee-saved XMM)
# — kept as an alternate-ABI viewpoint. Metrics are LOOP-BODY-ONLY
# (see loop_body) so prologue/epilogue callee-save is excluded for
# every column uniformly and ABI prologue size is NOT counted as
# spill.
REFS  = [("clang-win", TOOLS / "linalg_ref_clang_win_O2_scalar.asm"),
         ("msvc",      TOOLS / "linalg_ref_msvc_O2.asm"),
         ("gcc-sysv",  TOOLS / "linalg_ref_gcc_O2_scalar.asm"),
         ("clang-sysv", TOOLS / "linalg_ref_clang_O2_scalar.asm")]


def loop_body(sec: str) -> str:
    """Slice the hot loop = from a loop-header label to its back-edge
    (a jump whose target label is defined EARLIER). Uniform across
    Phorm FASM (.L_1:), gcc/clang (.L2:/.LBB0_1:) and msvc
    ($LL4@kern:). Excludes prologue/epilogue ⇒ ABI callee-save
    (movsd [rbp-N],xmm6 …) is NOT mis-counted as spill. Falls back
    to the whole section if no back-edge is found."""
    lines = sec.splitlines()
    labeldef: dict[str, int] = {}
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*([.\$\w@]+):", ln)
        if m:
            labeldef.setdefault(m.group(1), i)
    best = None
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*j\w+\s+([.\$\w@]+)", ln)
        if not m:
            continue
        tgt = m.group(1)
        j = labeldef.get(tgt, -1)
        if 0 <= j < i and (best is None or (i - j) > best[2]):
            best = (j, i, i - j)
    if best is None:
        return sec
    return "\n".join(lines[best[0]:best[1] + 1])

PAT = {
    "addsd":    re.compile(r"(?im)^\s*addsd\b"),
    # fold-immune spill-intensity: any frame-relative memory operand
    # (rsp/rbp/esp/ebp + disp) — a spill load/store OR a reload folded
    # into a memory-operand op. Excludes frame-management lines
    # (lea/push/pop/sub|add rsp) so the prologue isn't counted.
    # `[-+]+` (not `[-+]`) so Phorm's FASM double-sign form
    # `[rbp+-736]` is counted, plus gcc/clang/msvc `[rsp+8]` /
    # `[rsp - 8]`; require a numeric displacement.
    "stack-ref": re.compile(
        r"(?im)^(?!\s*(lea|push|pop)\b)(?!\s*(sub|add)\s+e?sp\b)"
        r".*\[\s*(rsp|rbp|esp|ebp)\s*[-+]+\s*\d"),
    "movsd-rr": re.compile(r"(?im)\bmovsd\b\s+xmm\d+\s*,\s*xmm\d+\s*$"),
}


def metrics(text: str) -> dict:
    m = {"lines": text.count("\n")}
    for k, p in PAT.items():
        m[k] = len(p.findall(text))
    return m


def phorm_section(log_text: str, kern: str) -> str:
    """Phorm FASM dump: 'Function: kernN@...' .. 'end source'."""
    lines = log_text.splitlines()
    s = e = -1
    for i, ln in enumerate(lines):
        if s < 0 and f"Function: {kern}@" in ln:
            s = i
        elif s >= 0 and "end source" in ln:
            e = i
            break
    return "\n".join(lines[s:e + 1]) if s >= 0 and e >= 0 else ""


def ref_section(asm: str, kern: str) -> str:
    """godbolt asm: slice from this kernel's label to the next
    kernel's label (gcc/clang `kernN(int):`, msvc `kernN` PROC /
    mangled). Robust: first line that both names the kernel AND
    looks like a label/PROC starts it; the next such for ANY kernel
    ends it."""
    lines = asm.splitlines()
    def is_label(ln: str, k: str) -> bool:
        if k not in ln:
            return False
        t = ln.strip()
        return (t.endswith(":") or " PROC" in t or t.endswith("PROC")
                or t.startswith(k + "(") or ("(int)" in t and k in t))
    s = -1
    for i, ln in enumerate(lines):
        if is_label(ln, kern):
            s = i
            break
    if s < 0:
        return ""
    for j in range(s + 1, len(lines)):
        if any(is_label(lines[j], k) for k in KERNS if k != kern):
            return "\n".join(lines[s:j])
        if lines[j].strip() in ("kern" + kern[4:] + " ENDP",):
            return "\n".join(lines[s:j + 1])
    return "\n".join(lines[s:])


def run_phorm(log: Path, ssa: bool) -> str:
    env = os.environ.copy()
    env["PHORM_MODULES_PATH"] = str(ROOT / "scripts")
    env["PHORM_JIT"] = "1"
    env["PHORM_JIT_DEBUG"] = "1"
    if ssa:
        env["PHORM_SSA_REGALLOC"] = "1"
    TRACE.mkdir(parents=True, exist_ok=True)
    # NOT --norun: the JIT compiles lazily on first call, so the
    # FASM dump only appears when the kernels actually execute
    # (verified empirically). At ITERS the whole bench is ~150 ms
    # under JIT, so executing to get codegen is cheap.
    with log.open("wb") as f:
        subprocess.call([str(PHORM), str(BENCH)],
                        env=env, stdout=f, stderr=subprocess.STDOUT)
    return log.read_text(encoding="utf-8", errors="replace")


def main() -> None:
    for _, p in REFS:
        if not p.exists():
            sys.exit(f"missing ref {p}; run fetch_godbolt_linalg.py")
    leg = run_phorm(TRACE / "linalg_jit_legacy.log", ssa=False)
    ssa = run_phorm(TRACE / "linalg_jit_ssa.log",    ssa=True)
    refsrc = {name: p.read_text(encoding="utf-8", errors="replace")
              for name, p in REFS}

    ref_names = [n for n, _ in REFS]
    cols = ["phorm-legacy", "phorm-ssa"] + ref_names
    rows = ["linalg microkernels — LOOP-BODY codegen vs scalar refs",
            "  (addsd=work  stack-ref=in-loop spill  "
            "movsd-rr=shuffle; prologue/epilogue callee-save "
            "EXCLUDED)",
            "  Win64-ABI comparable: phorm-* / clang-win / msvc.  "
            "gcc-sysv/clang-sysv = alt ABI (no callee-saved XMM)\n"]
    for kern in KERNS:
        whole = {"phorm-legacy": phorm_section(leg, kern),
                 "phorm-ssa":    phorm_section(ssa, kern)}
        for n in ref_names:
            whole[n] = ref_section(refsrc[n], kern)
        secs = {c: (loop_body(whole[c]) if whole[c] else "")
                for c in cols}
        rows.append(f"== {kern} ==")
        rows.append(f"  {'metric':<10}" +
                    "".join(f"{c:>13}" for c in cols))
        for mk in ("lines", "addsd", "stack-ref", "movsd-rr"):
            cells = [str(metrics(secs[c])[mk]) if secs[c] else "n/a"
                     for c in cols]
            rows.append(f"  {mk:<10}" +
                        "".join(f"{v:>13}" for v in cells))
        rows.append("")
    out = "\n".join(rows) + "\n"
    (TRACE / "linalg_compare.txt").write_text(out, encoding="utf-8")
    print(out, end="")


if __name__ == "__main__":
    main()
