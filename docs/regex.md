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

Linux box (AMD Ryzen 9 9950X), rebar `463d00f`, both engines on two pinned cores (12 and 13,
clock capped), the curated set, one run of rebar's own repeated measurements.
`phorm/regex` is this repository's engine, `rust/regex` the crate at 1.12.4.

rebar's summary, the geometric mean of each engine's speed ratio to the faster engine on each
benchmark (1.00 is fastest everywhere):

| engine | geometric mean | benchmarks |
|---|---|---|
| phorm/regex | 1.03 | 52 |
| rust/regex 1.12.4 | 1.49 | 52 |

Every benchmark; throughput (higher is better) or, for a `compile` row, the time to compile the
pattern (lower is better). The ratio is to the faster engine.

| benchmark | phorm/regex | rust/regex |
|---|---|---|
| 01-literal/sherlock-en | 30.6 GB/s (1.00x) | 18.0 GB/s (1.70x) |
| 01-literal/sherlock-casei-en | 8.4 GB/s (1.00x) | 7.4 GB/s (1.13x) |
| 01-literal/sherlock-ru | 24.3 GB/s (1.00x) | 18.3 GB/s (1.33x) |
| 01-literal/sherlock-casei-ru | 8.2 GB/s (1.00x) | 6.0 GB/s (1.36x) |
| 01-literal/sherlock-zh | 52.2 GB/s (1.00x) | 21.2 GB/s (2.47x) |
| 02-literal-alternate/sherlock-en | 9.9 GB/s (1.00x) | 8.6 GB/s (1.16x) |
| 02-literal-alternate/sherlock-casei-en | 7.3 GB/s (1.00x) | 1981.6 MB/s (3.80x) |
| 02-literal-alternate/sherlock-ru | 10.1 GB/s (1.00x) | 6.2 GB/s (1.63x) |
| 02-literal-alternate/sherlock-casei-ru | 1613.6 MB/s (1.00x) | 948.0 MB/s (1.70x) |
| 02-literal-alternate/sherlock-zh | 11.2 GB/s (1.00x) | 10.2 GB/s (1.10x) |
| 03-date/ascii | 105.5 MB/s (1.00x) | 81.6 MB/s (1.29x) |
| 03-date/unicode | 104.2 MB/s (1.00x) | 81.4 MB/s (1.28x) |
| 03-date/compile-ascii | 1.29 ms (1.00x) | 2.03 ms (1.57x) |
| 03-date/compile-unicode | 4.64 ms (1.00x) | 7.89 ms (1.70x) |
| 04-ruff-noqa/real | 1011.0 MB/s (1.00x) | 1000.6 MB/s (1.01x) |
| 04-ruff-noqa/tweaked | 1263.6 MB/s (1.00x) | 945.4 MB/s (1.34x) |
| 04-ruff-noqa/compile-real | 37.80 us (1.00x) | 66.13 us (1.75x) |
| 05-lexer-veryl/single | 8.6 MB/s (1.00x) | 6.2 MB/s (1.40x) |
| 05-lexer-veryl/compile-single | 398.66 us (1.09x) | 365.65 us (1.00x) |
| 05-lexer-veryl/multi | 58.1 MB/s (1.00x) | 42.1 MB/s (1.38x) |
| 06-cloud-flare-redos/original | 728.9 MB/s (1.00x) | 283.5 MB/s (2.57x) |
| 06-cloud-flare-redos/simplified-short | 884.3 MB/s (1.00x) | 884.3 MB/s (1.00x) |
| 06-cloud-flare-redos/simplified-long | 49.0 GB/s (1.12x) | 54.8 GB/s (1.00x) |
| 07-unicode-character-data/parse-line | 268.8 MB/s (1.00x) | 223.1 MB/s (1.20x) |
| 07-unicode-character-data/compile | 40.37 us (1.10x) | 36.56 us (1.00x) |
| 08-words/all-english | 75.1 MB/s (1.00x) | 62.3 MB/s (1.21x) |
| 08-words/all-russian | 27.4 MB/s (1.00x) | 13.5 MB/s (2.04x) |
| 08-words/long-english | 459.0 MB/s (1.00x) | 459.1 MB/s (1.00x) |
| 08-words/long-russian | 74.3 MB/s (1.00x) | 21.8 MB/s (3.41x) |
| 09-aws-keys/full | 1402.5 MB/s (1.00x) | 1123.1 MB/s (1.25x) |
| 09-aws-keys/quick | 1133.8 MB/s (1.04x) | 1180.4 MB/s (1.00x) |
| 09-aws-keys/compile-full | 72.94 us (1.00x) | 107.92 us (1.48x) |
| 09-aws-keys/compile-quick | 27.98 us (1.60x) | 17.46 us (1.00x) |
| 10-bounded-repeat/letters-en | 443.4 MB/s (1.09x) | 481.9 MB/s (1.00x) |
| 10-bounded-repeat/letters-ru | 427.5 MB/s (1.01x) | 433.6 MB/s (1.00x) |
| 10-bounded-repeat/context | 101.3 MB/s (1.00x) | 60.5 MB/s (1.68x) |
| 10-bounded-repeat/capitals | 862.0 MB/s (1.00x) | 474.6 MB/s (1.82x) |
| 10-bounded-repeat/compile-context | 31.99 us (1.00x) | 79.02 us (2.47x) |
| 10-bounded-repeat/compile-capitals | 50.56 us (1.00x) | 84.85 us (1.68x) |
| 11-unstructured-to-json/extract | 94.1 MB/s (1.00x) | 73.2 MB/s (1.29x) |
| 11-unstructured-to-json/compile | 30.99 us (1.37x) | 22.62 us (1.00x) |
| 12-dictionary/single | 427.9 MB/s (1.00x) | 411.2 MB/s (1.04x) |
| 12-dictionary/multi | 427.9 MB/s (1.00x) | 207.3 MB/s (2.06x) |
| 12-dictionary/compile-single | 14.10 ms (1.28x) | 11.04 ms (1.00x) |
| 12-dictionary/compile-multi | 14.25 ms (1.00x) | 17.51 ms (1.23x) |
| 13-noseyparker/single | 78.4 MB/s (1.00x) | 62.9 MB/s (1.25x) |
| 13-noseyparker/multi | 79.7 MB/s (1.00x) | 54.7 MB/s (1.46x) |
| 13-noseyparker/compile-single | 1.88 ms (1.00x) | 3.14 ms (1.67x) |
| 13-noseyparker/compile-multi | 1.88 ms (1.00x) | 3.73 ms (1.98x) |
| 14-quadratic/1x | 26.3 MB/s (1.00x) | 11.4 MB/s (2.31x) |
| 14-quadratic/2x | 17.8 MB/s (1.00x) | 5.3 MB/s (3.35x) |
| 14-quadratic/10x | 4.7 MB/s (1.00x) | 996.5 KB/s (4.84x) |

Where Rust is ahead: one search benchmark (`06/simplified-long`, 12%), the bounded-repeat letter
counts (9% and 1%), one AWS-key search (4%), and five pattern compiles, the largest
`09/compile-quick` at 1.60x.

## How to read it

- **The two engines are close relatives.** Phorm's engine follows the same design rust/regex
  documents (a lazy DFA, a Pike VM, literal prefilters), and its matches are checked against rebar's
  expected counts, as Rust's are. A difference in a row is one of implementation, not of what is
  computed.
- **One run, two cores.** rebar times each benchmark many times within a run; this table is one such
  run, both engines on the same two cores with the clock capped. rebar's README notes that the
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
