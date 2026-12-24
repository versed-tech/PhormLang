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
this repository's engine at `3374949`, `rust/regex` the crate at 1.12.4.

rebar's summary, the geometric mean of each engine's speed ratio to the faster engine on each
benchmark (1.00 is fastest everywhere), for all 52 benchmarks and for the two kinds apart:

| machine | engine | all 52 | 38 searches | 14 pattern compiles |
|---|---|---|---|---|
| Linux, AMD Ryzen 9 9950X | phorm/regex | 1.00 | 1.00 | 1.00 |
| | rust/regex | 1.73 | 1.57 | 2.26 |
| Windows, Intel Core Ultra X7 358H | phorm/regex | 1.00 | 1.00 | 1.00 |
| | rust/regex | 1.97 | 1.54 | 3.85 |

In the tables below a row is throughput (higher is better) or, for a `compile` row, the time to
compile the pattern (lower is better). The ratio is to the faster engine.

### Linux

| benchmark | phorm/regex | rust/regex |
|---|---|---|
| 01-literal/sherlock-en | 43.3 GB/s (1.00x) | 18.3 GB/s (2.37x) |
| 01-literal/sherlock-casei-en | 8.5 GB/s (1.00x) | 7.4 GB/s (1.15x) |
| 01-literal/sherlock-ru | 31.4 GB/s (1.00x) | 18.8 GB/s (1.67x) |
| 01-literal/sherlock-casei-ru | 8.4 GB/s (1.00x) | 6.1 GB/s (1.38x) |
| 01-literal/sherlock-zh | 54.9 GB/s (1.00x) | 21.1 GB/s (2.60x) |
| 02-literal-alternate/sherlock-en | 9.9 GB/s (1.00x) | 8.7 GB/s (1.13x) |
| 02-literal-alternate/sherlock-casei-en | 7.5 GB/s (1.00x) | 1989.6 MB/s (3.87x) |
| 02-literal-alternate/sherlock-ru | 10.1 GB/s (1.00x) | 6.2 GB/s (1.64x) |
| 02-literal-alternate/sherlock-casei-ru | 1687.5 MB/s (1.00x) | 954.0 MB/s (1.77x) |
| 02-literal-alternate/sherlock-zh | 11.2 GB/s (1.00x) | 10.2 GB/s (1.09x) |
| 03-date/ascii | 106.4 MB/s (1.00x) | 83.5 MB/s (1.27x) |
| 03-date/unicode | 106.4 MB/s (1.00x) | 82.4 MB/s (1.29x) |
| 03-date/compile-ascii | 701.66 us (1.00x) | 2.02 ms (2.88x) |
| 03-date/compile-unicode | 3.53 ms (1.00x) | 7.81 ms (2.21x) |
| 04-ruff-noqa/real | 952.6 MB/s (1.05x) | 999.9 MB/s (1.00x) |
| 04-ruff-noqa/tweaked | 1225.1 MB/s (1.00x) | 946.5 MB/s (1.29x) |
| 04-ruff-noqa/compile-real | 21.50 us (1.00x) | 65.13 us (3.03x) |
| 05-lexer-veryl/single | 9.4 MB/s (1.00x) | 6.3 MB/s (1.49x) |
| 05-lexer-veryl/compile-single | 283.33 us (1.00x) | 366.28 us (1.29x) |
| 05-lexer-veryl/multi | 58.1 MB/s (1.00x) | 40.9 MB/s (1.42x) |
| 06-cloud-flare-redos/original | 728.9 MB/s (1.00x) | 283.5 MB/s (2.57x) |
| 06-cloud-flare-redos/simplified-short | 884.3 MB/s (1.00x) | 810.6 MB/s (1.09x) |
| 06-cloud-flare-redos/simplified-long | 46.8 GB/s (1.11x) | 51.7 GB/s (1.00x) |
| 07-unicode-character-data/parse-line | 250.3 MB/s (1.00x) | 222.6 MB/s (1.12x) |
| 07-unicode-character-data/compile | 25.62 us (1.00x) | 36.59 us (1.43x) |
| 08-words/all-english | 77.6 MB/s (1.00x) | 62.3 MB/s (1.25x) |
| 08-words/all-russian | 27.7 MB/s (1.00x) | 13.8 MB/s (2.01x) |
| 08-words/long-english | 459.7 MB/s (1.00x) | 458.2 MB/s (1.00x) |
| 08-words/long-russian | 76.3 MB/s (1.00x) | 21.8 MB/s (3.49x) |
| 09-aws-keys/full | 1318.4 MB/s (1.00x) | 1112.6 MB/s (1.18x) |
| 09-aws-keys/quick | 1130.5 MB/s (1.03x) | 1165.7 MB/s (1.00x) |
| 09-aws-keys/compile-full | 45.50 us (1.00x) | 107.05 us (2.35x) |
| 09-aws-keys/compile-quick | 13.41 us (1.00x) | 17.28 us (1.29x) |
| 10-bounded-repeat/letters-en | 476.4 MB/s (1.00x) | 477.1 MB/s (1.00x) |
| 10-bounded-repeat/letters-ru | 450.0 MB/s (1.00x) | 435.4 MB/s (1.03x) |
| 10-bounded-repeat/context | 104.5 MB/s (1.00x) | 65.2 MB/s (1.60x) |
| 10-bounded-repeat/capitals | 892.6 MB/s (1.00x) | 473.9 MB/s (1.88x) |
| 10-bounded-repeat/compile-context | 22.89 us (1.00x) | 78.51 us (3.43x) |
| 10-bounded-repeat/compile-capitals | 27.69 us (1.00x) | 84.65 us (3.06x) |
| 11-unstructured-to-json/extract | 104.7 MB/s (1.00x) | 73.7 MB/s (1.42x) |
| 11-unstructured-to-json/compile | 17.84 us (1.00x) | 22.81 us (1.28x) |
| 12-dictionary/single | 428.6 MB/s (1.00x) | 410.9 MB/s (1.04x) |
| 12-dictionary/multi | 429.7 MB/s (1.00x) | 200.3 MB/s (2.15x) |
| 12-dictionary/compile-single | 5.59 ms (1.00x) | 10.94 ms (1.96x) |
| 12-dictionary/compile-multi | 5.57 ms (1.00x) | 17.60 ms (3.16x) |
| 13-noseyparker/single | 80.5 MB/s (1.00x) | 63.0 MB/s (1.28x) |
| 13-noseyparker/multi | 80.4 MB/s (1.00x) | 54.6 MB/s (1.47x) |
| 13-noseyparker/compile-single | 1.07 ms (1.00x) | 3.13 ms (2.93x) |
| 13-noseyparker/compile-multi | 1.07 ms (1.00x) | 3.72 ms (3.48x) |
| 14-quadratic/1x | 26.9 MB/s (1.00x) | 11.5 MB/s (2.34x) |
| 14-quadratic/2x | 18.1 MB/s (1.00x) | 5.3 MB/s (3.38x) |
| 14-quadratic/10x | 4.7 MB/s (1.00x) | 966.9 KB/s (5.02x) |

Where Rust is ahead: three searches, `06/simplified-long` (11%), `04/real` (5%) and `09/quick`
(3%). `08/long-english` and `10/letters-en` are level. Other programs were running on the
machine's other cores.

### Windows

| benchmark | phorm/regex | rust/regex |
|---|---|---|
| 01-literal/sherlock-en | 19.3 GB/s (1.00x) | 13.0 GB/s (1.49x) |
| 01-literal/sherlock-casei-en | 5.4 GB/s (1.00x) | 4.2 GB/s (1.29x) |
| 01-literal/sherlock-ru | 15.4 GB/s (1.00x) | 13.3 GB/s (1.16x) |
| 01-literal/sherlock-casei-ru | 5.3 GB/s (1.00x) | 3.5 GB/s (1.53x) |
| 01-literal/sherlock-zh | 23.7 GB/s (1.00x) | 15.8 GB/s (1.50x) |
| 02-literal-alternate/sherlock-en | 6.0 GB/s (1.00x) | 4.3 GB/s (1.39x) |
| 02-literal-alternate/sherlock-casei-en | 4.8 GB/s (1.00x) | 1269.5 MB/s (3.88x) |
| 02-literal-alternate/sherlock-ru | 6.1 GB/s (1.00x) | 2.4 GB/s (2.52x) |
| 02-literal-alternate/sherlock-casei-ru | 1018.9 MB/s (1.00x) | 573.9 MB/s (1.78x) |
| 02-literal-alternate/sherlock-zh | 6.8 GB/s (1.00x) | 4.7 GB/s (1.44x) |
| 03-date/ascii | 66.1 MB/s (1.00x) | 59.9 MB/s (1.10x) |
| 03-date/unicode | 65.9 MB/s (1.00x) | 58.3 MB/s (1.13x) |
| 03-date/compile-ascii | 1.20 ms (1.00x) | 4.91 ms (4.09x) |
| 03-date/compile-unicode | 5.48 ms (1.00x) | 20.19 ms (3.68x) |
| 04-ruff-noqa/real | 559.0 MB/s (1.02x) | 570.3 MB/s (1.00x) |
| 04-ruff-noqa/tweaked | 672.6 MB/s (1.00x) | 536.8 MB/s (1.25x) |
| 04-ruff-noqa/compile-real | 37.00 us (1.00x) | 203.00 us (5.49x) |
| 05-lexer-veryl/single | 5.7 MB/s (1.00x) | 3.4 MB/s (1.66x) |
| 05-lexer-veryl/compile-single | 395.40 us (1.00x) | 841.80 us (2.13x) |
| 05-lexer-veryl/multi | 37.6 MB/s (1.00x) | 32.9 MB/s (1.14x) |
| 06-cloud-flare-redos/original | 512.8 MB/s (1.00x) | 204.1 MB/s (2.51x) |
| 06-cloud-flare-redos/simplified-short | 488.8 MB/s (1.00x) | 486.4 MB/s (1.01x) |
| 06-cloud-flare-redos/simplified-long | 31.0 GB/s (1.00x) | 31.0 GB/s (1.00x) |
| 07-unicode-character-data/parse-line | 156.8 MB/s (1.00x) | 138.5 MB/s (1.13x) |
| 07-unicode-character-data/compile | 43.10 us (1.00x) | 89.00 us (2.06x) |
| 08-words/all-english | 50.6 MB/s (1.00x) | 49.6 MB/s (1.02x) |
| 08-words/all-russian | 25.1 MB/s (1.00x) | 8.5 MB/s (2.94x) |
| 08-words/long-english | 331.5 MB/s (1.00x) | 331.6 MB/s (1.00x) |
| 08-words/long-russian | 66.0 MB/s (1.00x) | 16.0 MB/s (4.14x) |
| 09-aws-keys/full | 744.5 MB/s (1.00x) | 649.4 MB/s (1.15x) |
| 09-aws-keys/quick | 686.0 MB/s (1.00x) | 643.3 MB/s (1.07x) |
| 09-aws-keys/compile-full | 71.10 us (1.00x) | 274.90 us (3.87x) |
| 09-aws-keys/compile-quick | 24.00 us (1.00x) | 53.90 us (2.25x) |
| 10-bounded-repeat/letters-en | 322.3 MB/s (1.00x) | 306.3 MB/s (1.05x) |
| 10-bounded-repeat/letters-ru | 273.2 MB/s (1.00x) | 255.4 MB/s (1.07x) |
| 10-bounded-repeat/context | 67.6 MB/s (1.00x) | 39.5 MB/s (1.71x) |
| 10-bounded-repeat/capitals | 541.7 MB/s (1.00x) | 340.5 MB/s (1.59x) |
| 10-bounded-repeat/compile-context | 34.00 us (1.00x) | 209.40 us (6.16x) |
| 10-bounded-repeat/compile-capitals | 39.80 us (1.00x) | 214.30 us (5.38x) |
| 11-unstructured-to-json/extract | 66.5 MB/s (1.00x) | 43.4 MB/s (1.53x) |
| 11-unstructured-to-json/compile | 29.80 us (1.00x) | 64.10 us (2.15x) |
| 12-dictionary/single | 308.2 MB/s (1.00x) | 301.4 MB/s (1.02x) |
| 12-dictionary/multi | 308.2 MB/s (1.00x) | 83.7 MB/s (3.68x) |
| 12-dictionary/compile-single | 10.10 ms (1.00x) | 36.73 ms (3.64x) |
| 12-dictionary/compile-multi | 10.19 ms (1.00x) | 58.89 ms (5.78x) |
| 13-noseyparker/single | 53.9 MB/s (1.00x) | 48.6 MB/s (1.11x) |
| 13-noseyparker/multi | 54.4 MB/s (1.00x) | 42.1 MB/s (1.29x) |
| 13-noseyparker/compile-single | 1.57 ms (1.00x) | 8.37 ms (5.33x) |
| 13-noseyparker/compile-multi | 1.59 ms (1.00x) | 10.04 ms (6.31x) |
| 14-quadratic/1x | 14.2 MB/s (1.00x) | 7.2 MB/s (1.97x) |
| 14-quadratic/2x | 9.7 MB/s (1.00x) | 3.5 MB/s (2.76x) |
| 14-quadratic/10x | 2.6 MB/s (1.00x) | 692.6 KB/s (3.91x) |

Where Rust is ahead: one search, `04/real` (2%). `06/simplified-long` and `08/long-english` are
level.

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
