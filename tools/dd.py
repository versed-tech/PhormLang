#!/usr/bin/env python3
# dd.py -- delta-debugger (ddmin) for Phorm module repros.
#
# Greedily removes top-level declarations from a copy of a known-good
# reproducer module until only the ones NEEDED to trigger the repro remain.
# `import` lines are locked (kept). The oracle purges pmods and cold-compiles
# the consumer N times, calling a trial "reproducing" iff a --marker string
# appears in >=1 of the N runs -- this tolerates INTERMITTENT (ASLR/hash-order
# gated) repros, where a single run gives false negatives.
#
# It never removes a genuinely-needed declaration: if the repro still fires
# with X gone, X was not needed for that firing (sound). The only cost of a low
# --runs on an intermittent repro is a less-minimal result, never a wrong one.
#
# Example -- reduce fs.phorm to the minimum that still triggers an
# `Undefined variable '__fs'` front-end failure under the parallel compile:
#
#   python tools/dd.py \
#     --src scripts/modules/fs.phorm \
#     --marker "Undefined variable '__fs'" --marker "front-end failed for 'fsmin'" \
#     --runs 10 --norun \
#     --env PHORM_PARALLEL_THREADS=1
#
# The pared module is written to scripts/modules/<stem>min.phorm and a consumer
# to scripts/repro/<stem>min_main.phorm (override the consumer with --consumer).

import argparse, os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def rel(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)

# Default strings that mark an UNRELATED compile failure (a removal that broke
# the module rather than a clean shrink). Distinguishes "reproduces" from
# "compiles clean" from "broke".
DEFAULT_ANTI = ["out of range", "UNINIT", "no callTarget",
                "errors generated", "Exception", "Unimplemented"]

def find_items(lines):
    """Top-level declaration blocks, imports and blank/comment lines skipped.
    An item starts at a col-0 non-comment code line; if it opens a {/[ block it
    runs to the matching col-0 close (opt trailing ;), else to the first line
    with a ; (single-statement decl like a const/using/global)."""
    out = []
    i, n = 0, len(lines)
    def code(s):
        return bool(s) and not s[0].isspace() and not s.lstrip().startswith("//")
    while i < n:
        s = lines[i]
        if not code(s) or s.startswith("import"):
            i += 1
            continue
        opens = s.count("{") + s.count("[") - s.count("}") - s.count("]")
        if opens > 0:
            depth, j = opens, i + 1
            while j < n and depth > 0:
                depth += lines[j].count("{") + lines[j].count("[") \
                       - lines[j].count("}") - lines[j].count("]")
                j += 1
            end = j - 1
        else:
            end = i
            while end < n and ";" not in lines[end]:
                end += 1
        out.append((i, end))
        i = end + 1
    return out

def tree_phorm():
    """This tree's compiler (run from the repo root), as phorm_build.phorm says: Windows its
    Release build; elsewhere its Linux build, ~/phorm-build-<the tree's name> (--phorm for
    another)."""
    if os.name == "nt":
        return "x64/Release/phorm.exe"
    return os.path.join(os.path.expanduser(
        "~/phorm-build-" + os.path.basename(os.path.realpath("."))), "phorm")

def main():
    ap = argparse.ArgumentParser(description="ddmin delta-debugger for Phorm module repros")
    ap.add_argument("--src", required=True, help="known-good reproducer module (.phorm)")
    ap.add_argument("--min", help="output pared module path (default scripts/modules/<stem>min.phorm)")
    ap.add_argument("--consumer", help="consumer .phorm that imports the min module (default auto-generated)")
    ap.add_argument("--marker", action="append", required=True, help="repro signature (repeatable; any match = reproduces)")
    ap.add_argument("--anti", action="append", default=None, help="unrelated-error markers (repeatable; overrides defaults)")
    ap.add_argument("--allow", action="append", default=[], help="error text permitted alongside a reproduction (the marker's own cascade); a trial with any OTHER error diagnostic is rejected even if it reproduces")
    ap.add_argument("--runs", type=int, default=1, help="cold runs per oracle (raise for intermittent repros)")
    ap.add_argument("--norun", action="store_true", help="pass --norun to phorm (compile only)")
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL env var (repeatable)")
    ap.add_argument("--phorm", default=tree_phorm(), help="phorm path (default this tree's)")
    ap.add_argument("--mods", default="scripts/modules", help="PHORM_MODULES_PATH")
    ap.add_argument("--timeout", type=int, default=120, help="per-run timeout seconds")
    args = ap.parse_args()

    src = rel(args.src)
    stem = os.path.splitext(os.path.basename(src))[0]
    mod = rel(args.min) if args.min else rel(f"scripts/modules/{stem}min.phorm")
    modstem = os.path.splitext(os.path.basename(mod))[0]
    consumer = rel(args.consumer) if args.consumer else rel(f"scripts/repro/{modstem}_main.phorm")
    phorm = rel(args.phorm)
    mods = rel(args.mods)
    anti = args.anti if args.anti is not None else DEFAULT_ANTI

    env = dict(os.environ, PHORM_MODULES_PATH=mods)
    for kv in args.env:
        k, _, v = kv.partition("=")
        env[k] = v

    if not args.consumer:
        os.makedirs(os.path.dirname(consumer), exist_ok=True)
        open(consumer, "w").write(f"import {modstem};\nfunction main() -> int {{ return 0; }}\n")

    cmd = [phorm] + (["--norun"] if args.norun else []) + [consumer]

    def purge():
        for r, _, fs in os.walk(mods):
            for f in fs:
                if f.endswith(".pmod"):
                    try: os.remove(os.path.join(r, f))
                    except OSError: pass

    ansi = re.compile(r"\x1b\[[0-9;]*m")
    def contaminating_errors(out):
        """Error diagnostics NOT explained by the marker or an --allow pattern.
        A removal that leaves a dangling caller (e.g. a survivor still calls a
        removed function) surfaces here as `error: Undefined variable 'X'` and
        must reject the trial even if the marker also fired -- that keeps ddmin
        from minimizing toward a DIFFERENTLY-broken module."""
        bad = []
        for raw in out.splitlines():
            line = ansi.sub("", raw).strip()
            if not line.startswith("error:"):
                continue                        # skip trace/summary ("N errors generated")
            if any(m in line for m in args.marker):
                continue
            if any(a in line for a in args.allow):
                continue
            bad.append(line)
        return bad

    def oracle():
        """(clean, reproduces): reproduces iff a marker fires in >=1 of N cold
        runs; clean iff NO run produced an error diagnostic outside the marker +
        its --allow cascade. Accept a removal only when reproduces AND clean."""
        any_repro = False
        contam = None
        for _ in range(args.runs):
            purge()
            try:
                r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                contam = contam or ["<timeout>"]
                continue
            out = r.stdout + r.stderr
            if any(m in out for m in args.marker):
                any_repro = True
            bad = contaminating_errors(out)
            if bad:
                contam = bad
        return (contam is None, any_repro, contam)

    shutil.copy(src, mod)
    lines = open(mod, encoding="utf-8").read().split("\n")
    clean, rep, contam = oracle()
    print(f"START: {len(lines)} lines, {len(find_items(lines))} items, reproduces={rep} clean={clean}", flush=True)
    if contam:
        print(f"  NOTE start has unexplained errors (add --allow?): {contam[:3]}", flush=True)
    if not rep:
        print(f"full copy does not reproduce in {args.runs} runs -- raise --runs or check markers")
        sys.exit(1)

    locked = set()
    while True:
        items = find_items(lines)
        cand = next(((s, e) for (s, e) in reversed(items) if lines[s] not in locked), None)
        if cand is None:
            break
        s, e = cand
        sig = lines[s]
        trial = lines[:s] + lines[e + 1:]
        open(mod, "w", encoding="utf-8").write("\n".join(trial))
        clean, rep, contam = oracle()
        if rep and clean:
            lines = trial
            print(f"REMOVE [{sig[:66]}] -> {len(find_items(lines))} items", flush=True)
        else:
            locked.add(sig)
            why = "no-repro" if not rep else f"contam:{contam[0][:40]}"
            print(f"KEEP   [{sig[:66]}] ({why})", flush=True)

    open(mod, "w", encoding="utf-8").write("\n".join(lines))
    print(f"\nFINAL: {len(lines)} lines, {len(find_items(lines))} items -> {mod}", flush=True)
    for (s, e) in find_items(lines):
        print("  " + lines[s][:80])

if __name__ == "__main__":
    main()
