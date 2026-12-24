# Regular expressions

Phorm's `regex` module is a regular expression engine written from scratch in Phorm: a
non-backtracking design (a Pike VM, a lazy DFA, OnePass and Glushkov matchers, and literal
prefilters), Unicode by default, so its time grows linearly with the input whatever the pattern.
Every scan in it but one is plain Phorm, left to the optimizer: the loop vectorizer widens the
byte scans and the DFA loops are ordinary scalar code. The exception is the scan for an
alternation of several literals (the Teddy algorithm), written in `#asm`.

Its literal is library code too (see [compile_time.md](compile_time.md)): `/pattern/flags` is a
`#literal` handler that parses the pattern while the program compiles, so a malformed pattern
fails the build at the literal.

```phorm
import std;
import regex;

function main() -> int {
    string log = "2026-12-15 build ok\n2026-12-16 build FAILED\n2026-12-17 build FAILED";
    Re failed = /\d{4}-\d{2}-\d{2} build FAILED/;
    print(`{count_matches(&log, failed)} failed builds`);   // 2 failed builds
    return 0;
}
```

PCRE2 is available as well, as the `re` module, for programs that want PCRE2's own semantics. It
is also the reference `regex` is checked against (`scripts/modules/regex_conformance.phorm`).

## Against Rust's regex

[rebar](https://github.com/BurntSushi/rebar) is the regex benchmark Rust's `regex` crate is
measured with: curated benchmarks, each with the match count every engine must report, run
against many engines. `bench/rebar/` is Phorm's engine for it (how to run it is in
`bench/rebar/README.md`).

Two machines, 2026-12-24, rebar `463d00f`, the curated set, one run each of rebar's own repeated
measurements, both engines pinned to the same two CPUs with the clock capped. `phorm/regex` is
this repository's engine at `b68f274`, `rust/regex` the crate at 1.12.4.

rebar's summary, the geometric mean of each engine's speed ratio to the faster engine on each
benchmark (1.00 is fastest everywhere), for all 52 benchmarks and for the two kinds apart:

| machine | engine | all 52 | 38 searches | 14 pattern compiles |
|---|---|---|---|---|
| Linux, AMD Ryzen 9 9950X | phorm/regex | 1.00 | 1.00 | 1.00 |
| | rust/regex | 1.75 | 1.59 | 2.29 |
| Windows, Intel Core Ultra X7 358H | phorm/regex | 1.00 | 1.00 | 1.00 |
| | rust/regex | 1.99 | 1.55 | 3.89 |

In the tables below a row is throughput (higher is better) or, for a `compile` row, the time to
compile the pattern (lower is better). The ratio is to the faster engine.

### Linux

| benchmark | phorm/regex | rust/regex |
|---|---|---|
| 01-literal/sherlock-en | 44.1 GB/s (1.00x) | 18.1 GB/s (2.43x) |
| 01-literal/sherlock-casei-en | 8.5 GB/s (1.00x) | 7.3 GB/s (1.16x) |
| 01-literal/sherlock-ru | 31.4 GB/s (1.00x) | 18.6 GB/s (1.69x) |
| 01-literal/sherlock-casei-ru | 8.4 GB/s (1.00x) | 6.0 GB/s (1.39x) |
| 01-literal/sherlock-zh | 54.7 GB/s (1.00x) | 21.2 GB/s (2.58x) |
| 02-literal-alternate/sherlock-en | 9.9 GB/s (1.00x) | 8.6 GB/s (1.15x) |
| 02-literal-alternate/sherlock-casei-en | 7.5 GB/s (1.00x) | 1955.8 MB/s (3.90x) |
| 02-literal-alternate/sherlock-ru | 10.0 GB/s (1.00x) | 6.6 GB/s (1.51x) |
| 02-literal-alternate/sherlock-casei-ru | 1684.9 MB/s (1.00x) | 948.0 MB/s (1.78x) |
| 02-literal-alternate/sherlock-zh | 11.2 GB/s (1.00x) | 10.1 GB/s (1.10x) |
| 03-date/ascii | 106.8 MB/s (1.00x) | 83.0 MB/s (1.29x) |
| 03-date/unicode | 106.8 MB/s (1.00x) | 79.9 MB/s (1.34x) |
| 03-date/compile-ascii | 718.22 us (1.00x) | 2.03 ms (2.83x) |
| 03-date/compile-unicode | 3.56 ms (1.00x) | 7.90 ms (2.22x) |
| 04-ruff-noqa/real | 974.8 MB/s (1.02x) | 991.0 MB/s (1.00x) |
| 04-ruff-noqa/tweaked | 1261.5 MB/s (1.00x) | 943.4 MB/s (1.34x) |
| 04-ruff-noqa/compile-real | 21.09 us (1.00x) | 66.65 us (3.16x) |
| 05-lexer-veryl/single | 9.6 MB/s (1.00x) | 6.2 MB/s (1.55x) |
| 05-lexer-veryl/compile-single | 272.62 us (1.00x) | 365.39 us (1.34x) |
| 05-lexer-veryl/multi | 60.1 MB/s (1.00x) | 41.9 MB/s (1.44x) |
| 06-cloud-flare-redos/original | 728.9 MB/s (1.00x) | 275.8 MB/s (2.64x) |
| 06-cloud-flare-redos/simplified-short | 884.3 MB/s (1.00x) | 884.3 MB/s (1.00x) |
| 06-cloud-flare-redos/simplified-long | 46.8 GB/s (1.11x) | 51.7 GB/s (1.00x) |
| 07-unicode-character-data/parse-line | 253.5 MB/s (1.00x) | 225.3 MB/s (1.12x) |
| 07-unicode-character-data/compile | 26.00 us (1.00x) | 38.01 us (1.46x) |
| 08-words/all-english | 80.7 MB/s (1.00x) | 59.7 MB/s (1.35x) |
| 08-words/all-russian | 27.7 MB/s (1.00x) | 13.9 MB/s (1.99x) |
| 08-words/long-english | 461.2 MB/s (1.00x) | 456.8 MB/s (1.01x) |
| 08-words/long-russian | 76.3 MB/s (1.00x) | 21.8 MB/s (3.50x) |
| 09-aws-keys/full | 1369.6 MB/s (1.00x) | 1109.0 MB/s (1.23x) |
| 09-aws-keys/quick | 1149.3 MB/s (1.02x) | 1168.8 MB/s (1.00x) |
| 09-aws-keys/compile-full | 45.34 us (1.00x) | 107.42 us (2.37x) |
| 09-aws-keys/compile-quick | 13.57 us (1.00x) | 17.48 us (1.29x) |
| 10-bounded-repeat/letters-en | 471.3 MB/s (1.00x) | 473.3 MB/s (1.00x) |
| 10-bounded-repeat/letters-ru | 447.3 MB/s (1.00x) | 436.7 MB/s (1.02x) |
| 10-bounded-repeat/context | 107.7 MB/s (1.00x) | 63.2 MB/s (1.70x) |
| 10-bounded-repeat/capitals | 900.6 MB/s (1.00x) | 473.9 MB/s (1.90x) |
| 10-bounded-repeat/compile-context | 31.76 us (1.00x) | 115.51 us (3.64x) |
| 10-bounded-repeat/compile-capitals | 27.91 us (1.00x) | 84.34 us (3.02x) |
| 11-unstructured-to-json/extract | 111.1 MB/s (1.00x) | 73.3 MB/s (1.52x) |
| 11-unstructured-to-json/compile | 18.01 us (1.00x) | 22.78 us (1.26x) |
| 12-dictionary/single | 427.0 MB/s (1.00x) | 406.0 MB/s (1.05x) |
| 12-dictionary/multi | 424.9 MB/s (1.00x) | 188.0 MB/s (2.26x) |
| 12-dictionary/compile-single | 5.57 ms (1.00x) | 11.09 ms (1.99x) |
| 12-dictionary/compile-multi | 5.76 ms (1.00x) | 18.34 ms (3.18x) |
| 13-noseyparker/single | 84.6 MB/s (1.00x) | 62.9 MB/s (1.34x) |
| 13-noseyparker/multi | 86.3 MB/s (1.00x) | 55.2 MB/s (1.56x) |
| 13-noseyparker/compile-single | 1.08 ms (1.00x) | 3.16 ms (2.93x) |
| 13-noseyparker/compile-multi | 1.08 ms (1.00x) | 3.74 ms (3.46x) |
| 14-quadratic/1x | 26.0 MB/s (1.00x) | 9.5 MB/s (2.72x) |
| 14-quadratic/2x | 18.1 MB/s (1.00x) | 5.3 MB/s (3.42x) |
| 14-quadratic/10x | 4.7 MB/s (1.00x) | 996.5 KB/s (4.87x) |

Where Rust is ahead: three searches, `06/simplified-long` (11%), `04/real` (2%) and `09/quick`
(2%). `06/simplified-short`, `08/long-english` and `10/letters-en` are level. Other programs were
running on the machine's other cores. This is the second of two runs: they had disturbed the
first, where the times of several rows, Rust's among them, spread many times wider than usual. In
this one `10/compile-context` ran about 40% slower than usual for both engines.

### Windows

| benchmark | phorm/regex | rust/regex |
|---|---|---|
| 01-literal/sherlock-en | 19.4 GB/s (1.00x) | 13.1 GB/s (1.48x) |
| 01-literal/sherlock-casei-en | 5.4 GB/s (1.00x) | 4.1 GB/s (1.30x) |
| 01-literal/sherlock-ru | 15.0 GB/s (1.00x) | 13.3 GB/s (1.12x) |
| 01-literal/sherlock-casei-ru | 5.3 GB/s (1.00x) | 3.5 GB/s (1.54x) |
| 01-literal/sherlock-zh | 23.7 GB/s (1.00x) | 15.8 GB/s (1.50x) |
| 02-literal-alternate/sherlock-en | 6.0 GB/s (1.00x) | 4.3 GB/s (1.39x) |
| 02-literal-alternate/sherlock-casei-en | 4.8 GB/s (1.00x) | 1267.5 MB/s (3.90x) |
| 02-literal-alternate/sherlock-ru | 6.1 GB/s (1.00x) | 2.4 GB/s (2.52x) |
| 02-literal-alternate/sherlock-casei-ru | 1005.2 MB/s (1.00x) | 573.9 MB/s (1.75x) |
| 02-literal-alternate/sherlock-zh | 6.8 GB/s (1.00x) | 4.7 GB/s (1.44x) |
| 03-date/ascii | 68.9 MB/s (1.00x) | 59.1 MB/s (1.17x) |
| 03-date/unicode | 67.5 MB/s (1.00x) | 59.2 MB/s (1.14x) |
| 03-date/compile-ascii | 1.18 ms (1.00x) | 4.98 ms (4.22x) |
| 03-date/compile-unicode | 5.29 ms (1.00x) | 21.58 ms (4.08x) |
| 04-ruff-noqa/real | 576.1 MB/s (1.00x) | 558.2 MB/s (1.03x) |
| 04-ruff-noqa/tweaked | 708.0 MB/s (1.00x) | 548.1 MB/s (1.29x) |
| 04-ruff-noqa/compile-real | 37.70 us (1.00x) | 199.70 us (5.30x) |
| 05-lexer-veryl/single | 6.2 MB/s (1.00x) | 3.7 MB/s (1.67x) |
| 05-lexer-veryl/compile-single | 389.70 us (1.00x) | 846.50 us (2.17x) |
| 05-lexer-veryl/multi | 39.3 MB/s (1.00x) | 32.6 MB/s (1.21x) |
| 06-cloud-flare-redos/original | 512.8 MB/s (1.00x) | 204.1 MB/s (2.51x) |
| 06-cloud-flare-redos/simplified-short | 488.8 MB/s (1.00x) | 486.4 MB/s (1.01x) |
| 06-cloud-flare-redos/simplified-long | 31.0 GB/s (1.00x) | 31.0 GB/s (1.00x) |
| 07-unicode-character-data/parse-line | 175.1 MB/s (1.00x) | 137.2 MB/s (1.28x) |
| 07-unicode-character-data/compile | 43.90 us (1.00x) | 89.40 us (2.04x) |
| 08-words/all-english | 52.4 MB/s (1.00x) | 48.9 MB/s (1.07x) |
| 08-words/all-russian | 20.9 MB/s (1.00x) | 8.5 MB/s (2.46x) |
| 08-words/long-english | 329.4 MB/s (1.01x) | 331.6 MB/s (1.00x) |
| 08-words/long-russian | 65.7 MB/s (1.00x) | 15.6 MB/s (4.21x) |
| 09-aws-keys/full | 753.2 MB/s (1.00x) | 633.1 MB/s (1.19x) |
| 09-aws-keys/quick | 671.2 MB/s (1.00x) | 631.5 MB/s (1.06x) |
| 09-aws-keys/compile-full | 71.20 us (1.00x) | 275.80 us (3.87x) |
| 09-aws-keys/compile-quick | 23.80 us (1.00x) | 53.70 us (2.26x) |
| 10-bounded-repeat/letters-en | 312.3 MB/s (1.00x) | 311.4 MB/s (1.00x) |
| 10-bounded-repeat/letters-ru | 272.8 MB/s (1.00x) | 258.9 MB/s (1.05x) |
| 10-bounded-repeat/context | 69.5 MB/s (1.00x) | 39.6 MB/s (1.76x) |
| 10-bounded-repeat/capitals | 541.7 MB/s (1.00x) | 340.1 MB/s (1.59x) |
| 10-bounded-repeat/compile-context | 33.90 us (1.00x) | 213.40 us (6.29x) |
| 10-bounded-repeat/compile-capitals | 41.10 us (1.00x) | 208.80 us (5.08x) |
| 11-unstructured-to-json/extract | 68.6 MB/s (1.00x) | 36.4 MB/s (1.88x) |
| 11-unstructured-to-json/compile | 30.00 us (1.00x) | 65.30 us (2.18x) |
| 12-dictionary/single | 308.7 MB/s (1.00x) | 301.4 MB/s (1.02x) |
| 12-dictionary/multi | 308.7 MB/s (1.00x) | 83.2 MB/s (3.71x) |
| 12-dictionary/compile-single | 10.01 ms (1.00x) | 36.51 ms (3.65x) |
| 12-dictionary/compile-multi | 9.92 ms (1.00x) | 59.28 ms (5.98x) |
| 13-noseyparker/single | 52.1 MB/s (1.00x) | 49.0 MB/s (1.07x) |
| 13-noseyparker/multi | 53.4 MB/s (1.00x) | 41.7 MB/s (1.28x) |
| 13-noseyparker/compile-single | 1.57 ms (1.00x) | 8.41 ms (5.36x) |
| 13-noseyparker/compile-multi | 1.58 ms (1.00x) | 9.84 ms (6.23x) |
| 14-quadratic/1x | 14.4 MB/s (1.00x) | 7.2 MB/s (2.00x) |
| 14-quadratic/2x | 9.9 MB/s (1.00x) | 3.5 MB/s (2.80x) |
| 14-quadratic/10x | 2.7 MB/s (1.00x) | 702.6 KB/s (4.00x) |

Rust is ahead by more than 1% nowhere. `06/simplified-short`, `06/simplified-long`,
`08/long-english` and `10/letters-en` are level. Phorm's `08/all-russian` is one of its slow runs:
about one process in five runs that row 15% slower with the same binary.

**Why the Windows compile rows are further apart.** Phorm is not faster at them on Windows; Rust
is slower. On that same laptop, Rust's engine searches at the same speed under Windows and under
Linux (in WSL), but takes about 60% longer to compile a pattern under Windows. Our guess is
memory allocation: compiling a pattern makes many small allocations, rust/regex's runner uses the
system's allocator, and Phorm brings its own on both systems. A profile fits that without proving
it: `ntdll`, the library that holds Windows' heap, takes 55% of Rust's time on
`10/compile-context` and 25% on `12/compile-multi`, where the C runtime takes another 30%. The
Linux table is the better guide to the two engines themselves.

## How to read it

- **The two engines are close relatives.** Phorm's engine follows the same design rust/regex
  documents (a lazy DFA, a Pike VM, literal prefilters), and its matches are checked against rebar's
  expected counts, as Rust's are. A difference in a row is one of implementation, not of what is
  computed.
- **One run, two CPUs.** rebar times each benchmark many times within a run; each table is one such
  run, both engines on the same two CPUs with the clock capped. rebar's README notes that the
  literal-alternation (Teddy) rows can, in about one process in twelve, run 15-18% slower for the
  same binary; a single row's few percent are not a verdict.
- **Semantics.** `unicode = false` benchmarks run in byte mode. An empty match never splits a
  UTF-8 codepoint here, where rust/regex's runner allows it; a benchmark whose pattern can match
  empty in the middle of a codepoint could count differently (none in this set does: every count
  matched).

## Seeing what the engine did

| | |
|---|---|
| `bench/rebar/README.md` | Running rebar with Phorm's engine: setup, build, measuring through `measure.phorm`. |
| `--define=PROFILE_REGEX` | Compiles timing zones into the engine's slots (prefilter, DFA, Pike VM), reported by the `profile` module. |
| `bench/regex/regex_bench_driver.phorm` | The engine against PCRE2 and its own frozen predecessor, outside rebar. |
