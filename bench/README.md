# bench/ -- measuring Phorm's code

Everything benchmark-related lives here as Phorm scripts driven by `phorm`: run
a kernel, compare Phorm against gcc, clang and MSVC, A/B two compiler flags,
record codegen baselines, and compare the BLAS, regex, HTTP and actor runtimes
against their usual opponents.

Run every command from the repository root. The drivers spawn
`x64/Release/phorm.exe` from the checkout they live in, so build Release first
(see the main README, "Building"). On Windows the drivers pin the clock with `powercfg` (a
failure to do so is reported, not fatal) and the MSVC column uses `cl.exe`. `native.phorm`
also runs on Linux, with clang and gcc as its reference columns (there is no MSVC there) and the
affinity mask applied with `sched_setaffinity`.

## Read this before quoting a number

* **Read per kernel, never aggregated.** Each kernel is labelled by what it
  stresses and how much non-codegen noise it carries. A geometric mean over
  kernels, or over the compile-throughput test suite, hides exactly the signal a
  codegen change moves. Judge a change on the kernel built to stress it.
* **A single run is noise.** The drivers run interleaved rounds and report the
  trimmed mean with its CoV. Believe a delta only if it is larger than the
  column's CoV, and look at the per-round values when a CoV trips.
* **Pin a core.** `--affinity HEX` is a CPU mask (default `4`, the third logical
  CPU). Pick a core that is not shared with your terminal or a browser, and use the
  same one for every arm of a comparison. Two core types differ as hardware, so a
  verdict about code needs both sides on one core.
* **Instruction counts do not predict runtime.** They can be anti-correlated: fewer
  jumps ran slower, two more instructions ran faster. A dead-value spill costs
  about nothing; a hot-path one costs a lot. Judge codegen in time, and use counts
  only to locate a difference.
* **Run drivers under `configs/bench.conf`** (`PHORM_CONFIG=configs/bench.conf phorm
  bench/...`). Children inherit it. It turns off the Release leak tracker
  (`track-allocs=0`), a per-allocation cost the C++ twins do not pay, and names
  `jit=1` so a perf run never silently measures the interpreter (a stray `PHORM_JIT=0`).
* **Compare scalar to scalar.** Phorm has loop and SLP vectorizers, but the
  default reference columns are built scalar so a difference is codegen quality and
  not "the other compiler used SIMD". `--vectorize` switches the references to
  their real-world `-O2`.
* **Set `PHORM_MODULES_PATH` with the same drive-letter case everywhere.** On
  Windows the module loader compares paths case-sensitively while the filesystem
  does not, so a module reached once as `C:\...` and once as `c:\...` is rejected
  as already registered to a different module. Use relative paths
  (`bench/kernels;bench;scripts/modules`) or always an uppercase drive letter.

## Quick start

```sh
# Phorm vs clang vs gcc vs MSVC, 10 interleaved rounds, trimmed mean + CoV
phorm bench/native.phorm --rounds 10 --affinity 4

# One kernel only: the fast way to check a codegen change
phorm bench/native.phorm --rounds 10 --kernels strfind

# A/B two settings of a compiler flag on the same kernels
phorm bench/ab.phorm --kernels strfind off: on:PHORM_JUMP_THREAD=1

# Phorm's asm for one kernel, with instruction counts
phorm bench/bench.phorm matmul_interchange

# Phorm's asm against clang's, side by side
phorm bench/disasm.phorm matmul clang
```

## Kernels

`bench/kernels/<name>.phorm` are pure modules (no imports): exported hot
functions whose signatures mirror a C++ port 1:1 in
`bench/kernels/cpp/<name>.cpp`. `bench/harness.phorm` is the Phorm run harness
(its code is the module `bench/kernel_harness.phorm`: setup, per-rep prep, the hot
function timed N reps, checksum; it reports the minimum within the process as a
`BENCHRESULT <tag> <us>` line), and
`bench/kernels/cpp/harness.cpp` is its C++ counterpart. `bench/micro/` holds
single-subject microbenchmarks (array, fib, sha1, sort, hash map, string, ...) that
run as ordinary programs: `phorm bench/micro/fib_bench.phorm`.

To dump what a kernel compiles to, without running anything:

```sh
phorm -O2 --flag dump-code=asm bench/kernels/matmul.phorm
phorm -O2 --flag dump-code=bytes bench/kernels/matmul.phorm
phorm -O2 --flag dump-code=ir bench/kernels/matmul.phorm
```

`dump-code` prints the code the run would execute, from the compile `phorm` itself
does. Add `--flag dump-code-imports=1` to include imported module functions.
`bytes` also lists the relocated fields, so two processes' dumps can be compared
after masking exactly those. `ir` takes `--flag dump-phase=N` (0..8) to replace the
pipeline with the progressive pass ladder.

### Adding a kernel

1. Add `bench/kernels/<name>.phorm`: a pure module exporting a hot function whose
   signature mirrors the C++ port.
2. Add `bench/kernels/cpp/<name>.cpp`.
3. Import it in `bench/kernel_harness.phorm`, add a `@kernel` runner for it (see
   `bench/kernel_macro.phorm`, which generates the adapter), and its two lines in
   `harness_main` there (the run and the report).
4. Add its prototype and a `bench_scalar` line to `bench/kernels/cpp/harness.cpp`,
   and its `.cpp` to the source list in `bench/native.phorm`.
5. Run `phorm bench/native.phorm --rounds 5 --kernels <name>` and check it shows up.
6. Verify it measures what its name says. Dump the code (above) and check the shape
   you meant is really there. A kernel meant to measure call overhead whose callees
   all inline measures inlining and not calls.

## Phorm against gcc, clang and MSVC

### Runtime: `native.phorm`

```sh
phorm bench/native.phorm --rounds N [--affinity HEX] [--kernels a,b] [--vectorize] [--rebuild] [--no-db] [--db PATH]
```

Compiles the C++ kernels with `clang++`, `g++` (MinGW-w64 UCRT) and `cl.exe`,
builds the Phorm harness ahead of time with `phorm -O2 --aot`, runs every
executable and prints one table: per-kernel trimmed means, CoV, and a
win/regress verdict against each reference. The C++ twins are rebuilt only when
they changed (the stamp keys on twin content, compiler version and vectorize
mode); `--rebuild` forces it. Without `--rounds` it builds and does one
unhardened run as a checksum sanity check.

* All three C++ columns must build or the hardened run aborts, rather than print a
  table with a column silently missing.
* `--kernels` restricts both sides, so it is also the way to ask "how reproducible
  is clang on kernel X". The two harnesses spell a few kernels differently (C++
  `fib` / `matmul` against Phorm `fib_rec` / `matmul_naive`); pass both names to get
  all three columns, for example `--kernels fib,fib_rec`.
* The Phorm harness is a MODULE, `bench/kernel_harness.phorm`: every kernel's state,
  setup, checksum, its generated adapter, and the dispatch. `bench/harness.phorm` is
  eleven lines whose `main` calls it. A module is compiled once per flag set and
  cached; a program is compiled by every process that runs it, and `ab.phorm` starts
  one process per arm, layout and round. As one program the harness cost each of
  those 6.5 to 8.7 s of compile for a kernel that runs about 5 ms; now a child is
  about 0.3 s (11 lines to compile, cached code to load and emit), and only an arm's
  first child, in the warm-up, pays for the module. What is measured is unchanged:
  the same functions inlined the same way, and every kernel's checksum is the same.
* The MSVC scalar mode is a claim, not an enforced flag, and the driver verifies it:
  it disassembles the objects after a scalar run and marks a cell `v` (verdict
  withheld) if packed arithmetic appeared. MSVC can vectorize a loop it built
  itself, such as one from tail-recursion elimination, which no source pragma
  reaches.
* The reference compilers' flags live in one place, `bench/native_cc.phorm`
  (`cc_flags`), imported by `native.phorm`, `disasm.phorm`, `codegen_compare.phorm`
  and `cpp_std_compile.phorm`, so a disassembly is always of the code the timing
  table measured. Every flag is a fairness decision (`-fwrapv` matches Phorm's
  defined signed-overflow wrap), not tuning.
* Each run is also appended to `bench/results.db` (SQLite) with the per-round
  values, the commit, a dirty-tree flag and the clock-pin state. `--no-db` skips it
  for a throwaway run; `--db PATH` moves it.

### Codegen: `disasm.phorm`

```sh
phorm bench/disasm.phorm <kernel> <clang|gcc|msvc> [--fn=NAME] [--noregs] [--vectorize] [--width=N] [--raw]
phorm bench/disasm.phorm            # with no arguments: the kernels and their functions
```

Phorm's side is `dump-code=asm`; the native side compiles
`bench/kernels/cpp/<kernel>.cpp` with `native_cc.phorm`'s exact flags (no LTO, so
the object bytes are what the bench executable runs) and disassembles it
(`llvm-objdump` for clang and gcc objects, `dumpbin` for MSVC). Both listings are
normalized to bare `mnemonic operands` (addresses and labels stripped, immediates
in lowercase hex, branches reduced to the mnemonic) and line-diffed: `<` is
Phorm-only, `>` native-only, `~` changed. `--fn=NAME` diffs one function and is
required where the kernel file holds several; `--noregs` abstracts allocatable
registers so code differing only in register choice aligns and the shapes diff;
`--raw` also dumps the un-normalized listings. Output is kept under
`bench/disasm/`. Use this, not a remote disassembler: a remote toolchain has a
different compiler build and flags, so its assembly is not what your bench
executable runs.

### Counting: `codegen_compare.phorm`

```sh
phorm -O2 bench/codegen_compare.phorm --kernel <k> --cpp-fn <fn> [--phorm-fn <fn>] [options]
```

Measures Phorm, gcc and clang identically: per-function and per-loop
instructions, stack references and calls, a spill-idiom histogram, and a summary of
each engine's hot loop. Blocks and loops are reconstructed from the emitted
assembly for every engine, because an IR instruction count is not commensurable
with an assembly count.

**The counts locate a difference; they are not the comparison.** Equal counts
routinely hide the real gap, so once the table points at a function, read both
engines' listings. Options: `--passes` (per-pass Phorm IR table with loop
structure and peak register pressure, the number that says whether a spill
difference is allocator quality or a harder input), `--pass-filter S`,
`--all-phases`, `--gcc-passes` (gcc's RTL phases and the decisions its tree dumps
narrate), `--mir` (clang's machine passes), `--dump-ir` (the listings),
`--ab PHORM_FLAG` (Phorm column with the flag at 0 against 1, set explicitly),
`--phorm-env KEY=VALUE` (repeatable), `--no-clang`, `--vectorize`. Output goes to
`trace/codegen_compare/`. It forces `PHORM_PARALLEL_THREADS=1` so per-pass output
from several threads cannot interleave and fabricate pass activity.

### Clang's pass evolution: `dump_clang_ir.phorm`

```sh
phorm bench/dump_clang_ir.phorm <kernel> [--func a,b] [--asm] [--mir] [--vec] [-O<N>] [--cxx] [--list]
```

Writes clang's final optimized IR and a per-pass IR evolution for a kernel under
`trace/clang_ir/<kernel>/`, scalar by default to match the bench. `--mir` also
dumps the machine passes (register allocation, spilling, scheduling), which any
question about where a spill or reload lands needs.

## A/B between two flags: `ab.phorm`

```sh
phorm bench/ab.phorm [options] LABEL[:KEY=VAL[,KEY=VAL...]] ...
```

Each positional argument is a configuration: a label, then environment overrides
for that arm. An empty list is the baseline.

```sh
phorm bench/ab.phorm off: on:PHORM_INVHOIST=1,PHORM_IDXBASE_NOGATE=1
phorm bench/ab.phorm --kernels strfind off: on:PHORM_JUMP_THREAD=1

# several target programs under the same A/B
phorm bench/ab.phorm --rounds 3 \
    --target bench/micro/fib_bench.phorm \
    --target bench/micro/sha1_bench.phorm \
    legacy: ssa:PHORM_SSA_REGALLOC=1

# the same A/B on two cores in one run
phorm bench/ab.phorm --kernels tree_sum_ptr old@4:PHORM_COPYPROP_LIVE_SOURCE=0 new@4: \n    old_e@100:PHORM_COPYPROP_LIVE_SOURCE=0 new_e@100:
```

Options: `--rounds N` (default 2, per layout), `--salts K` (default 4),
`--affinity HEX`, `--kernels a,b`, `--target PATH` (repeatable), `--db PATH`,
`--mode timings|bytes|asm|instructions|memclass`. An arm written `LABEL@HEX:`
runs on its own CPU mask and is judged against the first arm on the same mask.

* **It is layout-aware by default.** The JIT places functions in compile order, so
  changing code size moves every later function across cache and page boundaries,
  and byte-identical code can measure several percent apart. Each arm runs under K
  code layouts (`func-base-salt` 0..K-1, a seeded gap in front of each function) and
  each delta is judged paired by layout against its 95% interval, called a win or
  regression only outside it. Spend the budget on salts rather than rounds:
  `--salts 8 --rounds 2`. `--salts 0` restores one fixed layout.
* **Do not pass `--clear-pmods`** for a registered flag. A registered flag is part
  of the module-cache fingerprint, so each arm already gets its own cache file;
  clearing forces a recompile every round and the resulting code-placement churn
  lands in the timing spread. It exists only for a switch outside the fingerprint
  (a raw `getenv`), and the better fix there is to register the flag.
* **`--mode bytes|asm|instructions`** compare the emitted code deterministically
  instead of timing it. `asm` strips alignment padding to separate real codegen
  change from an alignment shift. Use them first: they need no quiet machine.
* `ab.phorm` records to a database only when `--db` is given.
* **Each child run's wall time is logged** (`[bench/ab]   run LABEL salt=S target: T s`).
  A slow A/B says which runs were slow: an arm, a salt, a cold module cache.

### Between two compilers: `exe=` and `root=`

An arm can run another build instead of setting environment variables, which an env
override cannot do:

```sh
# another binary on THIS tree's targets and modules: the same program, two runtimes
phorm bench/ab.phorm --target bench/actor_phorm_probe.phorm \
    base:exe=c:/dev/PhormLang-alternate/x64/Release/phorm.exe new:

# another checkout entirely: its phorm.exe, its modules, its copy of each target
phorm bench/ab.phorm base:root=c:/dev/PhormLang-alternate new:
```

* **`exe=` is the one to reach for.** Both arms run the same source, so a difference is
  the binaries'. `root=` also swaps the targets and modules, so it compares two programs
  as soon as either tree changed one of them.
* **Two builds are two code layouts.** The salts cover JIT code only; the runtime's C++
  is placed differently in each binary, so a delta of a percent or two in a C++-heavy
  path is within what placement alone moves.
* **The module caches are separated for you.** Two builds would otherwise share the
  default `O2.<module>.pmod` files, and since the compiler hash is checked inside a
  file rather than keyed into its name, each discards the other's: most runs then
  recompile (2026-11-23: an 8-round A/B took 5:43 instead of about 1 minute). When an
  arm uses `exe=` or `root=`, every arm on this tree's binary is given
  `PHORM_MODULE_CACHE_TAG=<its label>` (the `module-cache-tag` flag, keyed into the
  cache names) and gets cache files of its own. The other binary is never sent the tag,
  since an older build refuses an unknown flag.

### Across the self-test corpus: `selftest_ab.phorm`

The kernels are about twenty hand-picked hot loops, a good microscope and a bad
census: a flag tuned on matmul can be uniformly good on kernels and bad on
ordinary code. `tools/run_selftests.bat` already times every module self-test, so
`selftest_ab.phorm` reads two sets of its output and reports the delta with the same
statistic as `ab.phorm`:

```sh
tools\run_selftests.bat                          # flag off
copy trace\phorm_selftest.txt trace\st_off_1.txt
set PHORM_LSR_FORMULA=1                          # the flag under test
tools\run_selftests.bat
copy trace\phorm_selftest.txt trace\st_on_1.txt
# ... repeat, alternating sides, then:
phorm bench/selftest_ab.phorm --off trace/st_off_1.txt,trace/st_off_2.txt,trace/st_off_3.txt \
                              --on  trace/st_on_1.txt,trace/st_on_2.txt,trace/st_on_3.txt
```

Options: `--matrix 'jit -O2'` (default; also `'interp -O0'`, `'interp -O2'`,
`'jit -O0'`, `all`), `--min-us N`, `--keep-blocking`, `--min-speedup N`. The timer
covers program execution only, not compile. Tests that sleep or wait on the
scheduler are excluded by default, since their time is not codegen. The run script
does not pin the clock, so alternate the passes off/on/off/on and treat the CoV
column as load-bearing; three agreeing samples can still agree by luck, so take any
row that matters back to the test itself.

## Recording and comparing codegen baselines

`bench.phorm` reports Phorm's mnemonic counts per kernel (and per column). Baselines
store those counts, which are deterministic, so they are trustworthy on a machine
too noisy to time.

```sh
phorm bench/bench.phorm <kernel|all> [--diff] [--col-width N] [--phase-trace] [--record TAG] [--compare TAG]

phorm bench/bench.phorm all --record before      # writes bench/baselines/before.json
# ... change the compiler ...
phorm bench/bench.phorm all --compare before     # per-cell deltas, flagged at one instruction or more
```

`--diff` renders side-by-side assembly columns; `--phase-trace` adds the per-pass
attribution. Name a tag after the branch or topic. `baseline.phorm` is the library
that reads and writes the JSON; it holds counts only. Timings go to the results
database, not here.

## Why a gap exists

* **`phase_trace.phorm <source.phorm>`**: per-pass attribution. Compiles the source
  once per pass-ladder snapshot (0 baseline, 1 ConstProp, 2 CopyProp, 3 CSE,
  4 StrengthReduce, 5 DCE, 6 LICM, 7 TCO, 8 Peephole) and diffs adjacent snapshots:
  "ConstProp removed 3 `mov`, LICM hoisted 2 `lea`".
* **`phase_diff.phorm <source.phorm> [phaseA=0] [phaseB=8]`**: the instructions
  themselves, as a unified diff per changed function between two snapshots.
* **`ladder.phorm`**: attribute a Phorm-versus-reference gap to specific code
  differences by measuring hand-written `#asm` rungs.

  ```sh
  phorm bench/ladder.phorm --kernel branch_shapes --fn binary_search --ref clang
  ```

  It generates the two endpoints (our emitted instructions, and the reference's)
  from the dumps and the whole measurement harness, and refuses to guess: an
  instruction it cannot convert with certainty becomes a `TODO(ladder)` comment. What
  you get is a template. The rungs between the endpoints are the experiment and
  are yours to add, cumulatively, one more difference per rung. The harness checks
  that both endpoints reproduce the two things being compared, and prints VOID
  rather than a delta when they do not. Options: `--ref clang|gcc|phorm`
  (`phorm` compares two of our own compiles, with `--ref-env KEY=VALUE`),
  `--out PATH` (default `scripts/repro/<fn>_ladder.phorm`), `--wrap CALLEE=WRAPPER`,
  `--ours-only`, `--rung-prefix P`, `--extra-import M`, `--framed`, `--vectorize`.
* **`ladder_fit.phorm`** is the growth-exponent fit shared by the ladder drivers
  (`cpp_std_compile.phorm` uses it). A pass that is linear in the right quantity is
  finished however many milliseconds it costs; a superlinear one is a defect however
  small it is today.
* **`vec_probe.phorm`** reports, for every math-array form and rng fill, whether it
  vectorizes at `-O2` and a hash of what it computes, with a `--compare` against a
  saved run.

## Container comparison: `bench/cpp_std`

The paired corpus of Phorm containers and their C++ twins, with a driver for the
compile-time ladder and the execution rows, is described in
[`cpp_std/README.md`](cpp_std/README.md), which also has the latest compile times
against g++ and clang++, on one thread and with Phorm's compile pool.

```sh
phorm bench/check_cpp_std_twins.phorm      # the twins' loop shapes agree; exits 1 on a finding
PHORM_MODULES_PATH="bench/cpp_std;bench;scripts/modules" \
    phorm -O2 bench/cpp_std_compile.phorm --types 1,2,4,8,16 --rounds 5
```

## Numerics: BLAS, LAPACK and relaxation

`bench/blas/` compares the numerics libraries against OpenBLAS, single-threaded,
in the same process. OpenBLAS 0.3.34 (the official x64 release, 32-bit integers,
standard `cblas_*` names) must be on `PATH`; a missing library fails to load
`bench/blas/openblas.phorm` rather than skipping, so an absent baseline is never read
as a result.

```sh
# hardened throughput driver: clock pinned, one core, interleaved rounds
PHORM_MODULES_PATH="scripts/modules;bench" \
    phorm -O2 bench/blas/blas_bench_driver.phorm --rounds 8 [--affinity 4] [--only level1|level2|level3|batch|band|lu]

# correctness: every routine with an OpenBLAS counterpart, over lengths and strides
PHORM_MODULES_PATH="scripts/modules;bench" phorm -O2 bench/blas/blas_bench.phorm --check

# the library against LAPACK: SVD, steqr, procrustes, lanczos; --svd, --parts, --only, --max-n
PHORM_MODULES_PATH="scripts/modules;bench;bench/blas" \
    phorm -O2 bench/blas/eigen_bench.phorm --rounds 8

# agreement checks
PHORM_MODULES_PATH="bench/blas;bench;scripts/modules" phorm -O2 bench/blas/lu_check.phorm
PHORM_MODULES_PATH="bench/blas;bench;scripts/modules" phorm -O2 bench/blas/banded_check.phorm
PHORM_MODULES_PATH="scripts/modules;bench/blas" phorm -O2 bench/blas/eigen_check.phorm
```

For each cell the driver prints Phorm's time, its bandwidth and the fraction of the
roof that working set allows, and OpenBLAS's time beside it. The roofs
(`roof.read1`, `roof.copy`, `roof.triad`, `roof.update1`, ...) measure what that
working set can stream for each traffic shape (read-only, read-and-write,
float or integer), because a bandwidth-bound routine is judged against the
bandwidth it can reach, not against another library. `ptsv_batch_roof.phorm`
does the same for the batched tridiagonal solver against its two ceilings, the
divider and memory.

`bench/relax/` compares the relaxation sweeps (Jacobi, Gauss-Seidel, symmetric
Gauss-Seidel, multicolour) against hypre and oneMKL on a 2D Poisson problem, run
to the same true-residual tolerance. It needs both libraries installed; see the
headers of `relax_check.phorm`, `hypre.phorm` and `mkl.phorm`.

## Regex

```sh
# populate bench/corpora/ (prose and synthetic access logs, ASCII and Unicode)
PHORM_MODULES_PATH=scripts/modules phorm bench/fetch_corpora.phorm

# engines on 4 corpora x several pattern categories
phorm bench/regex/regex_bench.phorm [--mode perf|correctness|both|parity] [--engines native,regex,pcre2]

# the hardened version (pinned, interleaved rounds, trimmed mean + CoV)
PHORM_MODULES_PATH="scripts/modules;bench" \
    phorm -O2 bench/regex/regex_bench_driver.phorm --rounds 8 [--affinity 4] [--engines native,regex,regex_u,pcre2,rust] [--ab KEY=VAL]

phorm bench/regex/pikevm_bench.phorm      # Pike VM throughput microbenchmark
```

Engines: `native` is `regex_native`, the hand-written `#asm` engine; `regex` is the
same engine without its `#asm`; `regex_u` is `regex` in Unicode mode; `pcre2` is PCRE2
through the `re` module; `rust` is Rust's `regex` crate, built from
`tools/regex_bench_rs` with `cargo build --release` and run as a separate process.
The headline per cell is `regex` over `native`. `--mode correctness` diffs the
engine against PCRE2 on the corpora in `bench/regex/corpus/*.dat` (the Fowler and
other `.dat` suites). `--ab KEY=VAL[,...]` also times the Phorm engines under an extra
environment, interleaved in the same rounds.

`bench/rebar/` runs `phorm/regex` inside the third-party
[rebar](https://github.com/BurntSushi/rebar) regex benchmark; its own
[README](rebar/README.md) has the setup.

### greph against ripgrep and bgrep

`bench/regex/grep_bench.phorm` times three command-line search programs on the same searches:
`tools/greph.phorm`, [ripgrep](https://github.com/BurntSushi/ripgrep) and
[bgrep](https://github.com/anomalyco/blood/tree/HEAD/apps/bgrep). The results are in
[docs/regex.md](../docs/regex.md).

```sh
# LLVM's sources: a tree to search, and the text its large file is joined from
git -C <an llvm-project checkout> -c core.autocrlf=false archive -o llvm.tar 4434dabb6991 llvm/lib llvm/include
mkdir <LLVM> && tar -xf llvm.tar -C <LLVM>      # outside this repository, whose .gitignore would apply

PHORM_MODULES_PATH=scripts/modules phorm bench/fetch_corpora.phorm
PHORM_MODULES_PATH=scripts/modules phorm -O2 --aot tools/greph.phorm -o trace/greph.exe
PHORM_MODULES_PATH="scripts/modules;bench" phorm -O2 bench/regex/grep_bench.phorm \
    --greph trace/greph.exe --rg <ripgrep> --bgrep <bgrep> --tree <LLVM> \
    [--one HEX] [--all HEX] [--rounds N] [--only TEXT] [--unpinned] [--out FILE.md]
```

It times whole commands, start-up included, with the output going to a file, and compares every
output with ripgrep's. `--one` is the CPU of the one-CPU rows, `--all` the CPUs of the others.

After a change to the compiler or to a module, run it once with `--only import` first. On Linux a run
that compiles its modules has a larger heap, and starting a program from it takes longer: on one
machine every time was 6 ms too high.

## HTTP

`bench/http/` benchmarks the web stack.

```sh
# Phorm's web stack against Node, Flask and FastAPI (and Rust std / tokio servers)
phorm bench/http/http_compare.phorm [--servers phorm,rust-std,rust-tokio,node,flask,fastapi] \
    [--rounds N] [--requests N] [--concurrency N] [--keepalive 0|1] [--workers N] [--affinity HEX] [--skip-build]

# a full server and client in one process, and the host's own ceiling for it
PHORM_WORKERS=4 phorm bench/http/in_process_bench.phorm [requests] [concurrency] [keepalive] [timeout_ms]
PHORM_WORKERS=4 phorm bench/http/loopback_ceiling.phorm [requests] [concurrency] [msg_size] [timeout_ms] [mode]

# the HTTP bench as a percentage of the ceiling, across worker counts
phorm bench/http/http_sweep.phorm [--workers 1,2,4,8] [--rounds N] [--requests N] [--concurrency N]
```

`http_compare` serves byte-identical responses from every stack (the Rust servers in
`bench/http/rust_servers` are built with `cargo build --release`; Node, and Python
with Flask, FastAPI and uvicorn, must be installed, and a server that fails to start
is reported and skipped). The load generator is Phorm (`httpload.phorm`) on
purpose: a CPython thread-pool client tops out below what these servers can serve, so
racing against it measures the client. `phorm_min_server.phorm` is the hand-rolled
Phorm server that is the like-for-like opponent for the Rust and Node rows;
`server_demo`, the framework, does work (routing, CORS, compression) the others do
not.

Parallelism is matched: `--workers` (default: `--concurrency`) sets PHORM_WORKERS,
tokio's worker_threads, the number of Node `cluster` workers, and the number of uvicorn
worker processes for FastAPI and for Flask, which uvicorn serves as WSGI (one Python
process is one GIL, and Flask's development server is no deployment).
`phorm-min-thr` and `rust-std` run a thread per connection. The headers are matched too:
every stack sends the CORS header, and none sends `Date` or `Server`. The driver
starts each server with `RunOpts.kill_tree`, so stopping one also stops its worker
processes.

**The in-process req/s is bound by the host's loopback I/O, not by the compiler.**
Read it only against `loopback_ceiling.phorm`: the same I/O topology with the whole
HTTP path deleted (the server just echoes). `mode` 0 is actors on the async I/O
backend, 1 one OS thread per connection with blocking sockets, 2 async I/O polled
from plain threads with no scheduler. `in_process_bench / loopback_ceiling` is the
fraction of the achievable maximum the request path reaches, and one minus that
bounds what any request-path optimization can still buy. `http_sweep.phorm` computes
exactly that ratio at each worker count; the ceiling is not monotonic in workers, so
run it at the worker counts you care about. `bench/http/*.py` and `*.js` are the
Python and Node baseline servers and clients.

## Actors

```sh
phorm bench/actor_vs_tokio.phorm [--workers N] [--hogs N] [--rounds N] [--affinity HEX] [--dists] [--skip-build]
```

Phorm actors against Rust/tokio, symmetric and hardened. The two are opposite bets:
Phorm actors are stackful fibers the compiler makes preemptible at every loop head;
tokio tasks are stackless state machines that are never preempted. So Phorm should
win latency (it can take the worker from a CPU-bound actor; tokio structurally
cannot) and tokio should win spawn cost and bytes per task (a few hundred bytes
against a fiber stack). Message throughput has no strong prior. The driver builds
`bench/actor_rs/` (`cargo build --release`; from a Visual Studio developer shell on
Windows, since another `link.exe` earlier on `PATH` breaks the build), runs both halves
pinned, and prints a side by side. `bench/actor_phorm_probe.phorm` is the Phorm half;
both emit the same `BENCHRESULT` lines.

How to read it: `hogs` must be at least `workers` or nothing is contended and both
look perfect; every metric is lower-is-better; the CoV column is the honesty check,
so a double-digit CoV means do not quote the ratio beside it; and `us_per_turn`, not
percentiles, is the row to read for latency, because a starved task records no
samples while starved and full starvation collapses p50, p99 and max to one sample.
Reported against both a rude and a polite tokio hog, so the latency row is not a
strawman.

## How the measurement works

`pipeline.phorm` implements the shared two-level reduction used by `native`, `ab`,
the regex, BLAS and HTTP drivers:

1. **Within a round**, the harness runs each kernel for many repetitions and
   reports the minimum. Scheduling noise only ever slows a run, so the minimum
   recovers the steady state at that process's code alignment.
2. **Across rounds**, each round is a fresh process at a fresh address-space layout
   (the alignment lottery). The driver takes the trimmed mean (drop one low and one
   high round when there are three or more) and reports the CoV.

The CPU clock is pinned before the rounds and restored afterwards; each child runs
at `--affinity HEX`. On Windows the pin is the `powercfg` cap on turbo. On Linux it
is per CPU: the root helper `tools/phorm_cpu_cap.sh` (installed once as
`/usr/local/sbin/phorm-cpu-cap` with a sudoers line for it alone; the commands are in
its header) fixes the pinned CPUs and their SMT siblings at 3.0 GHz
(`scaling_min_freq` = `scaling_max_freq`, well under nominal so neither boost nor the
power limit moves it) and leaves the rest of the machine as it was. The pin is read
back from sysfs; without the helper the run warns "TURBO NOT CAPPED" and goes on. If the run is
killed, a watcher started beside it (`tools/cpu_pin_watch.ps1`, `.sh` on Linux) puts the clock
back within seconds. Rounds are interleaved
across arms so drift (monotonic means thermal, and hits every arm) is distinguishable
from scatter (per-process placement, which hits one arm).

## File index

| File | Purpose |
|------|---------|
| `native.phorm`, `native_cc.phorm` | cross-compiler runtime comparison; the reference compilers' flags |
| `ab.phorm` | N-arm A/B runner |
| `bench.phorm`, `baseline.phorm`, `report.phorm`, `diff.phorm`, `analyze.phorm` | codegen report, baselines, table and diff rendering, the reader of the `dump-code` formats |
| `disasm.phorm`, `codegen_compare.phorm`, `dump_clang_ir.phorm` | Phorm against the native compilers' code |
| `phase_trace.phorm`, `phase_diff.phorm`, `ladder.phorm`, `ladder_fit.phorm`, `vec_probe.phorm`, `listing_check.phorm` | why a gap exists, and that the listing is the bytes |
| `selftest_ab.phorm` | A/B across the module self-test corpus |
| `pipeline.phorm`, `harness.phorm`, `kernel_harness.phorm`, `kernel_macro.phorm`, `results_db.phorm` | shared measurement machinery |
| `loop_harness.phorm` | a differential correctness harness for loop-shape programs in `scripts/unroll_tests/` (flag off against on must print identical output), not a timing tool |
| `cpp_std_compile.phorm`, `check_cpp_std_twins.phorm`, `cpp_std/` | the paired container corpus |
| `fetch_corpora.phorm`, `regex/`, `rebar/` | regex benchmarks and their corpora |
| `blas/`, `relax/` | numerics against OpenBLAS, LAPACK, hypre and oneMKL |
| `http/` | HTTP benchmarks and the servers they race |
| `actor_vs_tokio.phorm`, `actor_phorm_probe.phorm`, `actor_rs/` | actors against Rust/tokio |
| `kernels/`, `micro/` | kernel modules with C++ twins; single-subject microbenchmarks |
