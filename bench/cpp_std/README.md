# bench/cpp_std -- the paired corpus: Phorm containers and their C++ twins

This directory holds a C++ port of the standard Phorm containers, one container
at a time, next to the Phorm exercise that drives each. Both halves of a pair do
the same work in the same order, so the same two questions can be asked of both:
how long does the compiler take to compile it, and how fast is the code it
emits.

## Why this corpus exists

A generated, identical-body C program emits `int` locals only. It cannot exercise
the passes that dominate real Phorm code: generics, RAII, copy and move, real
register pressure. A port of the std containers is that shape. The C++ half goes
through `g++` and `clang++`, front ends with template instantiation and overload
resolution; the generated C corpus goes through `gcc` as C. The two corpora are
not comparable to each other. Each compares only to its own Phorm side.

The containers covered: `array`, `deque`, `small_array`, `bitset`, `umap`,
`uset`, `oset`, `omap`, `span`, `stable_array`, `ring_array`, `priority_queue`
and `string`. Shared support headers (`memory`, `hash`, `pair`, `bits`, `heap`,
`closure`, `btree`, `thin_array`, `tu_iters`) are ports of the Phorm modules they
are named for and are not containers in their own right.

## What is in a pair

For a container `X`:

| Phorm | C++ | role |
|-------|-----|------|
| `exercise_X.phorm` | `exercise_X.hpp` | the exerciser: one generic body specialized per element type (or per N), calling every entry point |
| `X_tu.phorm` | `X_tu.cpp` | the translation unit whose COMPILE time is measured: a few rungs of the exerciser, returning the difference from a closed form |
| `run_X_tu.phorm` | `run_X_tu.cpp` | the runner whose EXECUTION time is measured: the same exerciser plus timed rows |
| the module in `scripts/modules` | `X.hpp` | the container itself |

`exercise.phorm` / `exercise.hpp` are the `array` exerciser, and `baseline_tu`
imports and includes the same things as `array_tu` while specializing nothing,
which is the fixed-cost rung. `tu_iters` carries the per-row iteration counts both
languages read.

## The fidelity rule

Port the Phorm source shape; use C++ idioms only where they carry the same
meaning.

Preserved, because changing it would make this a language-design comparison
instead of a compiler one:

* **The layouts.** `Array<T>` is 24 bytes, `{ ptr, length, capacity }`, with `ptr`
  the allocation itself. `ThinArray<T>` is 8 bytes, one `T*`, with capacity at
  `[ptr-16]` and length at `[ptr-8]`: the heap arm of `pstring` and `small_array`,
  as in the Phorm sources (`thin_array.hpp`). When a Phorm container changes its
  layout, its twin changes with it; a stale twin shows up as a checksum mismatch
  wherever a block size depends on `sizeof(Elem)`.
* **Free functions.** Everything but the constructors and destructor stays a free
  function, matching Phorm's UFCS API, which also keeps the overload-resolution
  load comparable.
* **No `inline` on functions.** Each runner is one translation unit, so the
  keyword buys no linkage, and it is not inert to the optimizers: clang raises its
  inline threshold for it and gcc switches to `max-inline-insns-single`. With it
  the twins would be compared with an inline hint against Phorm without one. Both
  sides are judged on their cost models alone. `inline constexpr` variables keep
  the keyword (linkage only).
* **Loop form.** A hand-written `while` measures against a range-`for` over the
  same work and loses, so a strided loop is a C-style `for` in both languages
  (`for (size_t i = 0; i < N; i += 2)`), not a `while` on the Phorm side.
* **No extra C++ templates.** A helper template the Phorm side does not have makes
  the C++ TU instantiate something Phorm never compiles, which is the difference a
  compile-axis TU must not carry. Each TU fills its arrays in the same loops as
  its twin.

Translated, because C++ owns the idiom: constructors and destructors become
members (Phorm's are free functions named after the type, but the lowering is
the same hidden receiver); `#if (...)` becomes `if constexpr` (or a
`std::conditional_t` chain in a member declaration); `#assert` becomes
`static_assert`.

Every header ends its description with "NOT a claim of identical programs": the
twins are the same shape, and the numbered divergences below are every place they
are known to differ and why.

### Checking the rule

Prose in 40 headers verifies nothing, so the rule is checked:

```
phorm bench/check_cpp_std_twins.phorm [corpus_dir]      # exits 1 on any finding
```

It pairs every `.phorm` here with its `.cpp` / `.hpp` twin and diffs the ordered
sequence of loop shapes, canonicalized so the spelling differences the two
languages force do not fire (a Phorm range-`for` and a C++ `++i` index-`for` are
both `COUNTED1`) while real ones do (`WHILE` against `COUNTED2`). Comments and
string literals are skipped.

Read what it does not cover before quoting it. A pass means the loop shapes
agree and nothing more: operation order (most of the contract), loop bounds,
bodies, the `const` / `constexpr` distinction, and whether a timed region holds
a collapsible call are all unverified. "Loop shapes match" is the whole claim a
green run licenses. Keep it green.

## Correctness: the closed-form oracle

Two runs agreeing proves the two ports match each other, not that either is
right: both were written to mirror each other, so a miscount in the shared
exerciser design agrees with itself. So each exerciser is built to be predictable
in closed form. Every term folded into the accumulator is a length, a flag or a
count, never a growth-policy capacity of another module and never anything
address-derived. The expected value is derived by hand and written down once,
next to the `return` of each `*_tu`:

```
return int(acc) - 894;     // array_tu: 0 means "matched the closed form"
```

The exit code is the signed DIFFERENCE from the prediction, not a reduction of
the accumulator. A reduction (`acc % 127`, `acc & 0x7f`) puts a free choice in each
half of a pair, and the halves drift apart; a difference is the same expression in
both languages and is zero for exactly one value. A TU returns 0 on both sides, in
every configuration, or it is wrong.

The oracle catches an exerciser that does something other than what it reads as,
and the cross-language agreement catches a port that behaves differently from the
module it mirrors; neither replaces the other. Neither catches a port that
computes the right answer at the wrong price (a closure copied per call where
Phorm passes the handle, say): check the cost of a surprising row, not only its
answer.

### Oracle derivations

Each total is the sum over the rungs in the module's `_tu` file.

**array: 298 per element type, TU total 894 (3 types).** `exercise<T>` returns
298 for every element type: the sequence reaches len 37 / cap 37 after
`shrink_to_fit` (37 + 37), `joined` reaches 111, `moved_into` 37, the four
predicates contribute 0 + 1 + 1 + 1 (`find` locates `b_val` at index 3, so it is
not `NPOS`), and the non-empty block adds `len - 1 = 36` and `end - begin = 37`.
37 + 37 + 111 + 37 + 3 + 36 + 37 = 298; 3 x 298 = 894.

**deque: `8 * B + 49` per element type, TU total 13795.** `B` is
`_deque_block_cap<T>()`: `4096 / sizeof(T)`, at least 16, or 16 for a type of 256
bytes or more. The loops are sized off `B` so every element type crosses a block
boundary. Reading the operation sequence off `exercise_deque`, the count reaches
`2B + 18`, is read twice (once directly, once through the const reader), drops by
16 across the eight-and-eight drain, is read twice more, then contributes 1 for
`empty` after `clear` and 8 for the refill:
`2(2B+18) + 2(2B+2) + 1 + 8 = 8B + 49`. That is 8241 for `int` (B = 1024), 4145
for `Point` (8 bytes, B = 512) and 1409 for `Owning`, which holds one 24-byte
`Array` (B = 170): `8 * (1024 + 512 + 170) + 3 * 49 = 13795`. Verify per type, not
only in total, so a compensating pair of errors cannot hide in the sum. The two
`deque_tu` files still subtract 16531, the total for an 8-byte `Owning`, so both
return -2736 instead of 0: the same value on each side.

**small_array: `7 * N + 10`, TU total 114 at N = 4 over 3 types (3 x 38).**
Accumulating only lengths and flags, never a capacity after the spill (that is
`Array<T>`'s growth policy, not this container's behaviour), the body returns
`7N + 10`. Check it at more than one N so the formula tracks N rather than
matching one point: N = 4, 16 and 64 give 38, 122 and 458.

**bitset: `2 * N + 33` per fixed width, and 352 for the growing set; TU total
852.** A bitset has no element type; its axis is N, and in the fixed-size set N
selects the storage type, so 8 / 16 / 32 / 128 is one rung per storage branch
(`u8`, `u16`, `u32`, multi-word `u64`). `2N` is the two `capacity_bits` reads (the
opening one and the one after `clear`); the 33 is the membership, scan, rank,
set-algebra and copy terms, all fixed by construction because bits 0..3 are valid
at every rung and the smallest N is 8. The growing-set body reserves 128 bits up
front so its adds do not also measure growth, and straddles the word boundary (bit
0 in word 0, bits 64..66 in word 1). Total: 49 + 65 + 97 + 289 + 352 = 852.

**umap: 396 per key and value pair (N = 64), TU total 1584 (4 rungs).** The rungs
are key/value pairs: three value shapes (scalar, trivial aggregate, owning)
against a fixed key type, plus one different key type that independently selects
a `hash` overload.

**uset: 293 per element type, TU total 879.** Elements are passed as an array,
because a set's element type need not support arithmetic. Rungs are two integer
widths and a managed, user-hashable struct. The set's load factor is 7/8
(`count * 8 >= cap * 7`), not the map's 3/4: a set stores less per entry.

**oset: 484 per element type, TU total 1452.** An order-10 B-tree (nodes hold up
to 9 keys and 10 children). The exerciser counts in-order adjacent pairs rather
than setting a sorted flag, and adds elements in a scrambled order (stride 23,
coprime with 64) because inserting in increasing order splits every node rightward
and never exercises the other direction.

**omap: 686 per key and value pair, TU total 2744 (4 rungs).** The same B-tree
with a parallel value array in every node, plus `lower_bound` / `upper_bound`; the
exerciser counts the entries from `lower_bound(keys[32])` to the end. Rungs are
three value shapes against an int key, plus a managed ordered key.

**span: 338 per element type, TU total 1014.** A span has no capacity, growth
policy or cleanup, so every term is a length or a flag. The exerciser takes the
backing array as a parameter, because constructing a span from a temporary is the
dangle the type warns about. Span has no `lifecycle` row: it allocates nothing,
and its pure exerciser with a loop-invariant argument lets the C++ side fold the
whole loop.

**stable_array: `8 * P + 5` per element type, TU total 111 at P = 4 over 3 types
(3 x 37).** In order of the statements:

```
len on empty                                      0
empty flag                                       +1
inline_capacity                                   +P
len after P pushes (inline segment exactly full)  +P
len after P more   (first heap shelf reached)    +2P
len after push_empty                         +(2P + 1)
const reads, returning len                   +(2P + 1)
empty flag after clear                           +1
len after clear                                  +0
len after one refilling push                     +1
                                                = 8P + 5
```

A closed form that is linear in a parameter should be checked at two values of it
or a constant that happens to fit at one value passes: P = 2 gives 21.
`inline_capacity` is safe to accumulate because it is exactly P, while a shelf
capacity is a function of `sizeof(T)`.

**ring_array: 179 per element type, TU total 537.** In order:

```
empty flag                              +1
capacity after reserve(16)             +16
len after 8 push_back                   +8
len after 4 push_front                 +12
const reads, returning len             +12
len after pop_front                    +11
len after pop_back                     +10
len of the make_contiguous span        +10
capacity after make_contiguous         +16
len after 7 more push_back             +17
capacity after crossing 16             +32
empty flag after clear                  +1
len after clear                         +0
capacity after clear                   +32
len after one refilling push_back       +1
                                      = 179
```

Capacity is in this oracle where `small_array` refused it, and that is
consistent: the rule is "never a value that depends on another module's growth
policy". `ring_array`'s capacity is its own policy (0 -> 8 -> doubling) and is
independent of `sizeof(T)`. The ring is deliberately wrapped before anything
interesting happens (8 `push_back` then 4 `push_front` leaves head at 12 with
capacity 16, so the elements occupy slots 12..15 and 0..7), so every later
operation takes the two-run path.

**priority_queue: 327 per element type, TU total 981.** The oracle is the pop
order, not a count: a queue that kept the right number of elements and lost the
heap property passes a length-only check. The body drains the queue and counts
descending adjacent pairs (64 distinct elements give 63).

```
len on empty                        0        len of the Floyd-built queue  +64
empty flag                         +1        its is_valid flag              +1
len after 64 scrambled pushes     +64        empty flag after clear         +1
is_valid flag                      +1        len after clear                +0
top == the largest                 +1        len of the min-heap queue     +64
elements popped                   +64        its is_valid flag              +1
descending adjacent pairs         +63        its top == the smallest        +1
len after draining                 +0                                     = 327
empty flag after draining          +1
```

**string: `exercise_string() == 391` and `exercise_string_view() == 201`, TU total
592.** Derived term by term in the running subtotals of `exercise_string`.
Take care with the byte-level terms: `rfind(s, 'o')` on
`"hello world and then more!"` is 22 (the `'o'` in "more"), and
`"a heap-backed string, definitely over fourteen"` is 46 bytes. An oracle adopted
from the measured value without finding errors like those is circular.

## Running it

Everything runs from the repository root. The driver needs `g++` and `clang++` on
the path for the C++ columns.

```
# the compile-time ladder over the element-type axis, plus the execution rows
PHORM_MODULES_PATH="bench/cpp_std;bench;scripts/modules" \
    phorm -O2 bench/cpp_std_compile.phorm --types 1,2,4,8,16 --rounds 5

# a targeted recheck: one container, execution rows only, -O2 only
phorm -O2 bench/cpp_std_compile.phorm --no-compile --modules oset --levels O2 --rounds 3
```

Run the driver under `configs/bench.conf` (`PHORM_CONFIG=configs/bench.conf`), so
every child inherits it: the file turns off the Release leak tracker, whose
per-allocation cost the C++ twins do not pay.

Options:

| flag | meaning |
|------|---------|
| `--types a,b,...` | element-type counts for the ladder (default `1,2,4,8,16`) |
| `--rounds N` | measured rounds per cell (default 5) |
| `--modules a,b,...` | which containers to measure (default: all thirteen) |
| `--levels O0,O1,O2` | optimization levels to measure (default all three) |
| `--parallel` | let Phorm use its compile pool (default serial, see below) |
| `--no-compile` / `--no-exec` | skip the compile ladder / the execution axis |
| `--iters N` | loop iterations per execution cell, for a row missing from its module's table (default 5000) |
| `--row-iters row=N,...` | per-row iteration overrides, in every module that measures the row |
| `--phorm-flags name=value,...` | measure a twin of each Phorm column under extra compiler flags (an A/B) |
| `--scalar` | add `-O2` compile columns with every compiler's vectorizers off (`native_cc`'s matched sets), so `-O2` reads without vectorization policy in it; compile axis only, the execution axis is scalar on every side already |
| `--modpath PATH` | `PHORM_MODULES_PATH` for the Phorm columns (an A/B of a module-source change) |
| `--mask HEX` | CPU affinity mask |
| `--json PATH`, `--html PATH`, `--render-only` | where the raw results and the report go, and re-render from saved JSON without measuring |
| `--rebuild` | rebuild the C++ execution twins even when their stamp says current |
| `--db PATH`, `--no-db` | record to a results database (default `bench/results.db`) / do not: the execution axis as tool `cpp_std`, the compile axis as tool `cpp_std_compile` (us, `<module>/compile/<level>#<col>` and `ladder/<rung>/<level>#<col>`) |

The ladder writes `trace/cpp_std_ladder/results.json` and
`trace/cpp_std_ladder/report.html` (log-log chart, fitted exponents, per-rung
cells). The C++ side builds with `-std=c++20` (the corpus needs `<bit>` for
`std::popcount` and `std::countr_zero`); a ladder recorded under another standard
is not comparable.

### What the numbers mean

* **The ladder.** The axis is the element type, the quantity instantiation cost
  should be proportional to: N distinct types means N specializations of the
  exerciser and of the whole `Array<T>` API on both sides. The fixed cost (process
  startup, module load or header parse) cancels out of a log-log slope instead of
  being subtracted from one reading, and a slope needs several points to move, so
  one jittery cell cannot flip it. The right answer is linear; anything
  superlinear is a defect in whichever compiler shows it. A slightly sublinear
  exponent on the cheapest configurations is the per-TU constant still inside the
  marginal, not evidence of sublinear growth.
* **`PHORM_FORCE_RECOMPILE=1` is mandatory, and the driver sets it.** Warm, Phorm
  reuses a module's `.pmod`, which already publishes the `Array<T>`
  specializations, so the exerciser would add almost no work: a comparison of
  module reuse against header re-instantiation, not of compiler speed. Forcing the
  recompile makes the Phorm side do the work a C++ header does per TU.
* **Import only what the corpus uses.** `import std;` compiles every std module;
  `import array;` pulls only `array` and what it needs. That is why the exerciser's
  `Owning` type holds an `int[]` and not a `string` (the `string` module drags in
  `hash`, and `io` drags in `string` and `result`), and why `main` returns its
  accumulator instead of printing it. Fixed cost is judged by the baseline rung.
* **Phorm runs serial by default.** Each C++ TU is single-threaded; Phorm's compile
  pool is not. Crediting Phorm for the pool beside two single-threaded compilers
  compares different machines, so the pool is off unless `--parallel` says
  otherwise. Report it, labelled.
* **`-O2` is a shared flag name, not a shared amount of optimization.** A
  compile-time comparison at `-O2` compares different amounts of work. The `-O0`
  columns do not have that problem and are what a parity claim should rest on.
  The `phorm-O0L` column is the linear-scan register allocator
  (`PHORM_SSA_REGALLOC=0`), which is what a plain `-O0` uses; `phorm-O0` is the
  same level with the SSA allocator of `-O1` and `-O2`.
* **Execution rows.** Each row has its own iteration count, calibrated so the
  fastest `-O2` C++ column takes about 30 ms: one shared count had rows about 50x
  apart. Both languages read the same counts, so the ratios survive. The C++ twins
  are rebuilt only when their stamp (command line, compiler version, runner and
  header content) is stale. Rows: `lifecycle` (build, use, destroy), `traverse`
  and `traverse_checked` (unchecked and bounds-checked accessor), `lookup`,
  `lookup_miss`, `walk` (and its `walk_cond`, `walk_for`, `walk_for_cond`
  variants for the ordered containers), `scan` / `probe` (bitset), `push` / `pop`
  (priority queue), and `search` / `sso` / `build` / `sv_traverse` (string).
  `span` has no `lifecycle` row, and `deque` and `stable_array` have no
  `traverse_checked` row because their `[]` forwards to the checked `at` in both
  languages, so a second row would run identical code under a different name.
* **`lifecycle` rows compare allocators as well as codegen.** Phorm reaches its own
  allocator where the C++ twins call `std::malloc`. Do not mix `lifecycle` rows
  into a codegen summary.
* **Read a ratio next to its CoV, and discard rows the C++ side deleted.** A
  workload the C++ compiler folds to microseconds (`string.sso`, `span.lifecycle`)
  is an artifact, not a result.
* **Compare arms with `bench/ab.phorm`.** Two single full-table runs differ by
  about 10% between nominally identical configurations. Use an A/B of one flag,
  interleaved, with rounds and code layouts.
* **An impossible ordering means the signal is under the noise floor.** An
  exerciser with one element type measuring slower than one with three, or an
  exerciser faster than the baseline it is a strict superset of, means the
  instrument cannot resolve the quantity. It does not mean the faster arm is
  faster.

## Compile-time results

Measured 2026-12-31 at `73c145e` on a laptop (Intel Core Ultra X7 358H, 16 cores,
Windows 11), turbo off, against g++ 16.2.0 (MinGW-w64) and clang++ 22.1.0. Each
cell is the median over the rounds of one whole compiler run, process start
included, in ms. g++ and clang++ use one thread for a file. Phorm is shown on one
thread and with its compile pool at the default size.

Sum over the 13 containers:

| | Phorm, 1 thread | Phorm, pool | clang++ | g++ |
|---|---|---|---|---|
| `-O0` | 2125 | 2046 | 3264 | 7376 |
| `-O2` | 10659 | 4533 | 7437 | 13631 |

Per container at `-O2`:

| container | Phorm, 1 thread | Phorm, pool | clang++ | g++ |
|---|---|---|---|---|
| array | 680 | 318 | 451 | 791 |
| bitset | 608 | 355 | 365 | 805 |
| deque | 574 | 295 | 500 | 920 |
| omap | 1694 | 488 | 1321 | 1947 |
| oset | 928 | 359 | 726 | 1367 |
| priority_queue | 690 | 330 | 615 | 1123 |
| ring_array | 415 | 252 | 354 | 644 |
| small_array | 528 | 265 | 427 | 770 |
| span | 295 | 210 | 251 | 437 |
| stable_array | 346 | 201 | 305 | 541 |
| string | 2221 | 748 | 900 | 1976 |
| umap | 956 | 359 | 713 | 1314 |
| uset | 723 | 354 | 508 | 996 |

The array exerciser over 16 element types, `-O2`: Phorm 3377 on one thread and 677
with the pool, clang++ 3662, g++ 4610.

* **One thread each.** At `-O2` Phorm takes less time than g++ on every container
  but `string`, and more than clang++ on all of them: 1.4 times as long over the
  sum. At `-O0` it takes less than both over the sum.
* **With the pool**, Phorm's `-O2` takes 0.61 of clang++'s time and a third of
  g++'s. `bitset` is level with clang++. The pool gains almost nothing at `-O0`,
  where these programs are mostly process start. This is the wait for one file: a
  C++ project of many files also runs several compilers side by side, which is not
  measured here.
* **The two sides return the same values** in all 13 programs, but Phorm compiles
  more. The share of its `-O2` compile spent on functions that clang++ does not
  emit for the same program, matched by name: `string` 39%, `span` 15%,
  `stable_array` 13%, `array` 10%, `ring_array` 9%, `uset` 8%, 2 to 6% for the
  rest. Nothing in the tables is adjusted for it.
* **Precision.** The one-thread column is from a run of 3 rounds in which the
  driver reported the clock capped but not steady; the others are from a run of 5
  without that warning. clang++'s and g++'s `-O2` sums agree within 3% between the
  two. One container's rounds typically spread by about 20%, so a difference under
  about 10% in one row means nothing.

The commands, run under `PHORM_CONFIG=configs/bench.conf`:

```
phorm -O2 bench/cpp_std_compile.phorm --no-exec --types 1,4,16 --rounds 3 --levels O0,O2 --scalar
phorm -O2 bench/cpp_std_compile.phorm --no-exec --types 1,4,16 --rounds 5 --levels O0,O2 --parallel
```

## Known limits of the correspondence

* **`priority_queue` compile row.** `priority_queue.phorm` imports `algorithm`
  (sort, introsort, the search and partition family); `heap.hpp` reproduces only
  the heap section, because that is all `priority_queue` calls. So the Phorm column
  pays for whatever of `algorithm` its import compiles and the C++ header is
  smaller. `heap.hpp` follows `libstdc++`'s `__adjust_heap` shape (walk the hole to
  the bottom at one comparison per level, sift the value back up), not the obvious
  sift-down.
* **The comparator is a value.** The Phorm module stores the comparator as a
  closure, so every comparison is an indirect call. `closure.hpp` mirrors that
  (a code pointer plus an environment pointer, heap-allocated even when nothing is
  captured, because the Phorm module names that exact cost for its default
  comparator) rather than using `std::function`, a template parameter, or a small
  buffer; any of those would hand the C++ column an inlined or allocation-free
  compare Phorm does not perform. It is passed by `const C&`: by value would clone
  the environment on every call, which Phorm's handle passing never does.
* **`string` compile row.** The backtick interpolation sigil is a comptime
  `#literal` macro and C++ has no such facility. `string.phorm` gates it on
  `NO_STRING_INTERP` and the driver passes that define on the Phorm compile axis,
  so the sigil is not in the row. The same trick gates `pair`'s `{}` map literal.
  The row is still not like for like: Phorm compiles its own number formatting
  (`float_decimal`, `bignat`), byte search (`simd_scan`) and UTF-8 (`unicode_utf8`)
  where the port calls the C library or has nothing, and it compiles the whole
  module where C++ emits only the functions the program uses. See "Compile-time
  results" for how much that is.
* **One `-O2` warning.** `array.hpp` can produce one gcc warning in `string`'s
  exerciser build ("array subscript -1 is outside array bounds"): gcc inlines
  `_set_size`, proves the SSO arm active and concludes `arr.ptr - 8` is index -1,
  on a path that runs only when the heap arm is active. It is not suppressed
  because that would mean editing a shared, correct header. `heap_ptr()` loads its
  pointer with `memcpy` rather than returning `heap.ptr` for the same family of
  points-to heuristics.
* **`bits.hpp` reproduces the instructions, not the comment.** `ilog2` lowers to
  `LZCNT` then `XOR 63`, so `ilog2(0)` is 127 here, not the 64 the module's comment
  states. `stable_array` never reaches it (its only argument is at least 1), but a
  port that "fixed" the discrepancy would measure a different function than the one
  Phorm runs.
* **The hash mirrors the module; `find` does not.** `pstring::find` uses `memchr` +
  `memcmp` for needles of 4 bytes or fewer and Boyer-Moore-Horspool with a
  256-entry skip table beyond that. The module's `find` calls `simd_scan`'s
  `memmem`, which filters on the needle's two rarest bytes, so the `string.search`
  row compares two algorithms. `_hash_bytes` is the module's
  length-branched mix with the loop bound `i + 16 <= n`; both exercisers check two
  36-byte keys differing at byte 17, so a port that reintroduced the old
  `i + 32 <= n` bound (which leaves bytes `[16, n-16)` unread for
  `33 <= n <= 47`) would disagree with the Phorm column about which keys collide.

## Numbered divergences

These are the places the two sides do not do the same thing. Each is here because
the languages differ, not because the port was abbreviated. The numbers are cited
from the headers (`DIVERGENCE 4`, `DIVERGENCE 11`, ...) and are stable; some
headers (`bitset.hpp`, `ring_array.hpp`, `stable_array.hpp`) also carry a short
local list of their own.

1. **`memmove` becomes a shift primitive.** `array.phorm` shifts elements with a
   raw `memmove`, licensed by Phorm's enforced relocatability contract
   (`is_relocatable<T>()` is asserted at instantiation). C++ has no equivalent
   before P1144, so `_shift_right` / `_shift_left` branch on
   `std::is_trivially_copyable_v<T>`: `memmove` when it holds, an element-wise
   `std::move` loop when it does not. The C++ side does strictly more work for a
   non-trivial `T`, and that is the honest translation.

2. **No element-level `move()` in the Phorm exerciser.** Phorm rejects `move()` on
   a type without ownership semantics ("move() is not meaningful for type 'int'"),
   so a generic exerciser cannot move an arbitrary `T`, where C++'s
   `std::move(int)` is legal and degrades to a copy. The rvalue `push` overload is
   still reached through the `Array` moves, which are owning for every `T`.

3. **`concat` copies under a guard.** The C++ `concat` follows `array.phorm`:
   reserve, two `memcpy`s and one `_set_size`, not a pre-reserve followed by two
   `append`s.

4. **`operator []` becomes a member.** `deque.phorm` and the other containers
   export it as a free function over a pointer; C++ requires `operator[]` to be a
   non-static member. Translated the same way the constructors and destructor are,
   and for the same reason: the lowering is a hidden receiver either way. The
   call-site difference is real: Phorm's indexing auto-dereferences the returned
   `T*`, so `d[0]` is the element there and `&d[0]` is the pointer the operator
   returned, where the C++ side gets the pointer directly.

5. **The const view is taken by pointer, not by copy.** `exercise.hpp` takes its
   const view of an `Array` as `const Array<T> ca = a;`. That cannot be done to a
   deque in either language: neither side declares a copy constructor, so a copy
   would deep-copy the map and leave two deques owning one set of blocks. Both
   exercisers reach the const readers through a `const deque<T>*` parameter. The
   absent copy constructor is faithful, not an omission.

6. **`operator []` on `small_array` is a member**, as for deque, and unchecked on
   both sides: the Phorm source sends `[]` straight to `data(sa) +@ i` while `at`
   is the checked one. A C++ spelling trap rides along: the member `data` and the
   free function `data` share a name, and inside a member function the member wins
   lookup, so `operator[]` and the copy constructor must say `pstd::data(this)`.

7. **One `push` where Phorm needs a `#if (is_pointer<T>())` split.** The Phorm
   source picks between `*slot =@ val` and `*slot = val` because plain `=` through
   a `T*` slot would copy the pointee when `T` is itself a pointer. C++ has no such
   ambiguity, so the split collapses to one line: a translated idiom, like `#if`
   becoming `if constexpr`, not a behavioural divergence.

8. **Two type names where Phorm has one.** Phorm has `bitset<N>` (fixed) and
   `bitset` (growing) as distinct types; C++ cannot have a class and a class
   template of the same name in one scope. The port keeps `bitset` for the growing
   set and calls the fixed one `bitset_n<N>`. Naming, not behaviour.

9. **Storage selection: an `#if` chain becomes a `std::conditional_t` chain.** The
   Phorm struct picks its word type with `#if (N <= 8) ... #elif` inside the body.
   A C++ member cannot be declared under `if constexpr`, so the same ladder moves
   into the type:

   ```
   using word = std::conditional_t<(N <= 8), uint8_t,
                std::conditional_t<(N <= 16), uint16_t,
                std::conditional_t<(N <= 32), uint32_t, uint64_t>>>;
   ```

10. **popcount and count-trailing-zeros come from `<bit>`.** Phorm's `bits` module
    provides them; C++20 has `std::popcount` and `std::countr_zero`, so the port
    calls those. This is what makes the corpus need C++20.

11. **Ten `hash` overloads against Phorm's twelve.** Phorm's `int` / `i32` and
    `size_t` / `u64` are distinct types; in C++ on this target they are the same
    type, so writing all twelve is a redefinition error. The set is the same set of
    distinct types. Phorm needs one overload per type because HASHABLE is derived
    from the registration of a `hash` taking exactly that type; here the overloads
    exist only to be called.

12. **`pair.phorm`'s `{}` map-literal sigil is not ported.** It is a `#literal`
    handler, a compile-time macro that re-splits a brace body into entries and
    emits `makePair` calls, and C++ has no user-extensible equivalent. The umap
    exercisers therefore build their maps with `set()` on both sides, so the two
    languages do the same work; a Phorm-only map literal would charge the Phorm
    column for a macro expansion the C++ column never pays. Only the type is ported.

13. **No HASHABLE assert.** `umap.phorm` opens its constructors with
    `#assert(hasTrait<K>("HASHABLE"))`. C++ has no trait registry to query, so a
    `K` with no `hash` overload fails inside `_um_find` instead of at the user's
    declaration. The error lands in a different place; nothing else differs.

14. **A user-defined `hash` must live in the type's namespace, not in `pstd`.**
    Phorm derives HASHABLE from registering a `hash` taking exactly that type and
    does not care where it sits. C++ parses `uset.hpp`'s templates before the user's
    type exists, so the call is resolved by argument-dependent lookup at
    instantiation, which searches the argument's namespace; a hash declared in
    `pstd` after the include is invisible to the template. Placement, not
    behaviour, but a real constraint on how a C++ user extends the container.

15. **`uint64_t` must be included explicitly.** `oset.hpp` has no `hash.hpp` in its
    include chain, so nothing pulls `<cstdint>`; clang supplies it transitively and
    g++ does not. `oset_tu.cpp` includes it.

16. **`_os_insert_nonfull` uses `<` where the Phorm source uses `>`.** Identical for
    any strict weak ordering, and it keeps the C++ element-type contract to `<` and
    `==`, the two `_os_search` already needs. A translated idiom, noted at the site.

17. **Phorm needs one span type where C++ needs two.** In Phorm the read-only view
    is a matter of the API, not of a second type: every reader takes
    `const span<T>` and hands back a `const T*` or a copy, while the writable
    `data` and `[]` take a mutable span, which a const one cannot bind (const is
    shallow, as in C++). C++'s `const std::span<T>` likewise only stops
    reassignment, which is why the standard library needs `span<const T>` as a
    separate type. The port mirrors the Phorm signatures but cannot reproduce the
    Phorm guarantee at the type level: a `const span<T>&` here does not stop a
    caller from writing through `data()`. An API-shape mirror rather than a
    semantic one at this one point. (`span(Array<T>&&) = delete` is the opposite
    case: the Phorm source can only warn in a comment against viewing a temporary,
    and C++ can make it an error, so the port does.)

18. **The buffer constructor takes a pointer to the array** (`T (*buf)[N]`),
    matching the Phorm source's `T<N>*`, for the same reason: a by-value buffer
    parameter would be the callee's copy, so the returned span would point into a
    frame that is gone on return.

19. **`stable_array<T, 0>` is legal in Phorm and inexpressible in C++**, where
    `T inline_seg[0]` is ill-formed. Both TUs instantiate `PREALLOC >= 1` only. The
    shelf arithmetic is independent of `PREALLOC`, so nothing measured changes;
    what is lost is a spelling, not a code shape.

20. **The copy is deleted rather than left to be synthesized.** The Phorm module
    exports no copy constructor, so a copy is not part of the type's interface
    there. C++ would generate one, and a memberwise copy of the shelf pointers
    would double-free every shelf, so the port says `= delete` to mean what the
    Phorm source means by saying nothing.

21. **`at` and `operator[]` return `T*`, not `T&`**, matching the module, where the
    pointer is the product. Phorm's auto-deref makes `at(sa, i).field` read like a
    value; C++ needs the arrow, which is the one character the two exercisers
    differ by.

22. **The pinned-type assert is enforced only as far as `is_relocatable_v`
    reaches.** `_ring_array_relinearize` memcpys every element to a new address
    without calling anything, so the Phorm source opens with
    `#assert(is_relocatable<T>(), ...)`. `array.hpp` carries the predicate, so the
    port `static_assert`s it, but neither side's predicate can see a type holding a
    pointer into itself. The same limit `memory.hpp` records for `swap`. The
    `memcpy`s cast to `unsigned char*`: the byte move is the semantics (it relocates
    without running a move constructor) and clang's `-Wnontrivial-memcall` rightly
    flags the typed spelling.

23. **No `is_pointer<T>()` branch in the by-value push.** Phorm's `push_back(r, val)`
    needs `*slot =@ val` for a pointer `T`, because plain `=` auto-derefs and would
    copy the pointee. C++ has no auto-deref, so `*slot = val` is already the pointer
    store and the `#if` has nothing to select between. The branch is absent because
    the ambiguity it resolves does not exist, not because the case is unhandled.

24. **No `is_pointer<T>()` branches in the heap operations.** The same divergence as
    23, in `heap.hpp`: Phorm needs `*dst =@ v` for a pointer element type, and C++'s
    `*dst = v` is already the pointer store.

25. **`operator+=` and `operator<<` take `pstring&`, not `pstring*`.** The module's
    receivers are pointers (`operator += (string* a, string b)`), which Phorm's
    auto-ref lets a caller invoke as `s += x`. C++ requires at least one operand of
    an overloaded operator to be of class type, so `operator+=(pstring*, const
    char*)` is ill-formed and g++ rejects it. A reference receiver is identical at
    the call site. The `append` functions keep their pointer receivers, matching the
    module, because functions have no such restriction.

26. **`substr`'s clamp is `n > slen - start`, not the module's `start + n > slen`.**
    The two agree for every input that does not overflow, and `slen - start` cannot
    underflow because `start < slen` was just checked; but `start + n` can overflow,
    leaving `n` unclamped, and gcc reports it (`memcpy specified bound
    18446744073709551615`). The module has the same latent exposure; it is noted
    here rather than changed underneath a live measurement.

27. **Both heap constructors bound the length** (`n > SIZE_MAX - 32` aborts). `n`
    arrives from an unbounded `strlen` or view length and flows into
    `reserve(heap, n + 1)`, where `n + 1` would wrap and hand `array.hpp` a
    capacity smaller than the `memcpy` that follows. Unreachable in practice; the
    module has the identical exposure through `_c_strlen` and is simply not
    diagnosed.
