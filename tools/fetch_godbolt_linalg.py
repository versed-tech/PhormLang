#!/usr/bin/env python3
"""Fetch scalar-forced reference asm for the linalg microkernels from
the godbolt API and save it next to this script (the same offline-
reference pattern as compare_sha1_jit.py). Re-run to refresh when the
reference compilers / flags change.

SCALAR-forced on purpose: the kernels auto-vectorize, and
vectorization is an axis orthogonal to register allocation (the thing
the SSA allocator changes). Forcing scalar makes the godbolt asm an
apples-to-apples register-allocation yardstick for Phorm's scalar JIT.

  gcc-O2-scalar   g132                -O2 -fno-tree-vectorize
                                      -fno-tree-slp-vectorize
                                      -ffp-contract=off
  clang-O2-scalar clang1701           -O2 -fno-vectorize -fno-slp-vectorize
                                      -ffp-contract=off
  msvc-O2         vcpp_v19_latest_x64 /O2 /fp:strict

Note: at plain -O2 gcc/clang do NOT vectorize an FP reduction (needs
-ffast-math); MSVC /fp:strict likewise forbids the reassociation a
reduction-vectorizer needs. So these are genuinely scalar; the
explicit -fno-*vectorize flags are belt-and-suspenders.
"""
from __future__ import annotations
import json, sys, urllib.request
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SRC = (TOOLS / "linalg_microkernels_ref.c").read_text(encoding="utf-8")

TARGETS = [
    # Win64 ABI (xmm6-15 callee-saved, like Phorm's JIT / msvc) —
    # the apples-to-apples references.
    ("clang_win_O2_scalar", "clang1701",
     "--target=x86_64-pc-windows-msvc -O2 -fno-vectorize "
     "-fno-slp-vectorize -ffp-contract=off"),
    ("msvc_O2", "vcpp_v19_latest_x64",
     "/O2 /fp:strict"),
    # SysV/Linux (no callee-saved XMM) — alternate-ABI viewpoint.
    ("gcc_O2_scalar", "g132",
     "-O2 -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off"),
    ("clang_O2_scalar", "clang1701",
     "-O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off"),
]


def fetch(compiler_id: str, args: str) -> str:
    body = json.dumps({
        "source": SRC,
        "options": {
            "userArguments": args,
            "filters": {"labels": True, "directives": True,
                        "comments": False, "intel": True,
                        "execute": False, "binary": False,
                        "demangle": True},
        },
        "lang": "c++",
    }).encode("utf-8")
    req = urllib.request.Request(
        f"https://godbolt.org/api/compiler/{compiler_id}/compile",
        data=body,
        headers={"Content-Type": "application/json",
                 "Accept": "text/plain"},
        method="POST")
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read().decode("utf-8", "replace")


def main() -> None:
    for label, cid, args in TARGETS:
        print(f"[fetch] {label} ({cid}) {args}", flush=True)
        try:
            asm = fetch(cid, args)
        except Exception as e:               # noqa: BLE001
            print(f"  FAILED: {e}", file=sys.stderr)
            sys.exit(1)
        out = TOOLS / f"linalg_ref_{label}.asm"
        out.write_text(asm, encoding="utf-8")
        nlines = asm.count("\n")
        ok = "kern32" in asm
        print(f"  -> {out}  ({nlines} lines, kern32 present={ok})")
        if not ok:
            print(f"  WARNING: kern32 not found in {label} output "
                  f"(compiler error?)", file=sys.stderr)


if __name__ == "__main__":
    main()
