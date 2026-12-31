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
this repository's engine, at `d42b7f5` on Linux and at `115c2a4` on Windows, which has faster
searches for patterns that open with `.*`; `rust/regex` is the crate at 1.12.4.

rebar's summary, the geometric mean of each engine's speed ratio to the faster engine on each
benchmark (1.00 is fastest everywhere), for all 52 benchmarks and for the two kinds apart:

| machine | engine | all 52 | 38 searches | 14 pattern compiles |
|---|---|---|---|---|
| Linux, AMD Ryzen 9 9950X | phorm/regex | 1.01 | 1.01 | 1.00 |
| | rust/regex | 1.74 | 1.58 | 2.27 |
| Windows, Intel Core Ultra X7 358H | phorm/regex | 1.00 | 1.00 | 1.00 |
| | rust/regex | 2.03 | 1.59 | 3.90 |

In the tables below a row is throughput (higher is better) or, for a `compile` row, the time to
compile the pattern (lower is better). The ratio is to the faster engine.

### Linux

| benchmark | phorm/regex | rust/regex |
|---|---|---|
| 01-literal/sherlock-en | 45.0 GB/s (1.00x) | 18.3 GB/s (2.45x) |
| 01-literal/sherlock-casei-en | 8.6 GB/s (1.00x) | 7.4 GB/s (1.16x) |
| 01-literal/sherlock-ru | 31.6 GB/s (1.00x) | 18.4 GB/s (1.72x) |
| 01-literal/sherlock-casei-ru | 8.4 GB/s (1.00x) | 6.0 GB/s (1.39x) |
| 01-literal/sherlock-zh | 54.7 GB/s (1.00x) | 21.3 GB/s (2.57x) |
| 02-literal-alternate/sherlock-en | 10.0 GB/s (1.00x) | 8.6 GB/s (1.16x) |
| 02-literal-alternate/sherlock-casei-en | 7.5 GB/s (1.00x) | 1987.7 MB/s (3.88x) |
| 02-literal-alternate/sherlock-ru | 10.1 GB/s (1.00x) | 6.3 GB/s (1.59x) |
| 02-literal-alternate/sherlock-casei-ru | 1686.8 MB/s (1.00x) | 942.0 MB/s (1.79x) |
| 02-literal-alternate/sherlock-zh | 11.2 GB/s (1.00x) | 10.2 GB/s (1.10x) |
| 03-date/ascii | 108.6 MB/s (1.00x) | 82.7 MB/s (1.31x) |
| 03-date/unicode | 105.9 MB/s (1.00x) | 81.9 MB/s (1.29x) |
| 03-date/compile-ascii | 696.03 us (1.00x) | 2.04 ms (2.93x) |
| 03-date/compile-unicode | 3.61 ms (1.00x) | 8.48 ms (2.35x) |
| 04-ruff-noqa/real | 951.5 MB/s (1.03x) | 982.5 MB/s (1.00x) |
| 04-ruff-noqa/tweaked | 1245.8 MB/s (1.00x) | 939.1 MB/s (1.33x) |
| 04-ruff-noqa/compile-real | 21.29 us (1.00x) | 64.92 us (3.05x) |
| 05-lexer-veryl/single | 9.8 MB/s (1.00x) | 6.1 MB/s (1.59x) |
| 05-lexer-veryl/compile-single | 284.83 us (1.00x) | 366.48 us (1.29x) |
| 05-lexer-veryl/multi | 61.4 MB/s (1.00x) | 41.5 MB/s (1.48x) |
| 06-cloud-flare-redos/original | 680.3 MB/s (1.00x) | 268.5 MB/s (2.53x) |
| 06-cloud-flare-redos/simplified-short | 810.6 MB/s (1.09x) | 884.3 MB/s (1.00x) |
| 06-cloud-flare-redos/simplified-long | 44.4 GB/s (1.17x) | 51.7 GB/s (1.00x) |
| 07-unicode-character-data/parse-line | 261.5 MB/s (1.00x) | 224.2 MB/s (1.17x) |
| 07-unicode-character-data/compile | 26.05 us (1.00x) | 37.19 us (1.43x) |
| 08-words/all-english | 81.2 MB/s (1.00x) | 61.2 MB/s (1.33x) |
| 08-words/all-russian | 27.7 MB/s (1.00x) | 14.1 MB/s (1.97x) |
| 08-words/long-english | 459.7 MB/s (1.00x) | 456.3 MB/s (1.01x) |
| 08-words/long-russian | 76.3 MB/s (1.00x) | 21.3 MB/s (3.58x) |
| 09-aws-keys/full | 1366.6 MB/s (1.00x) | 1122.3 MB/s (1.22x) |
| 09-aws-keys/quick | 1145.1 MB/s (1.02x) | 1170.6 MB/s (1.00x) |
| 09-aws-keys/compile-full | 46.16 us (1.00x) | 108.93 us (2.36x) |
| 09-aws-keys/compile-quick | 13.60 us (1.00x) | 17.20 us (1.26x) |
| 10-bounded-repeat/letters-en | 477.6 MB/s (1.00x) | 479.9 MB/s (1.00x) |
| 10-bounded-repeat/letters-ru | 450.1 MB/s (1.00x) | 438.8 MB/s (1.03x) |
| 10-bounded-repeat/context | 107.9 MB/s (1.00x) | 63.9 MB/s (1.69x) |
| 10-bounded-repeat/capitals | 904.0 MB/s (1.00x) | 474.9 MB/s (1.90x) |
| 10-bounded-repeat/compile-context | 22.89 us (1.00x) | 81.34 us (3.55x) |
| 10-bounded-repeat/compile-capitals | 28.19 us (1.00x) | 82.28 us (2.92x) |
| 11-unstructured-to-json/extract | 109.6 MB/s (1.00x) | 72.9 MB/s (1.50x) |
| 11-unstructured-to-json/compile | 18.12 us (1.00x) | 22.89 us (1.26x) |
| 12-dictionary/single | 411.0 MB/s (1.00x) | 411.7 MB/s (1.00x) |
| 12-dictionary/multi | 429.8 MB/s (1.00x) | 197.6 MB/s (2.17x) |
| 12-dictionary/compile-single | 5.69 ms (1.00x) | 11.22 ms (1.97x) |
| 12-dictionary/compile-multi | 5.71 ms (1.00x) | 18.08 ms (3.17x) |
| 13-noseyparker/single | 83.9 MB/s (1.00x) | 63.7 MB/s (1.32x) |
| 13-noseyparker/multi | 84.9 MB/s (1.00x) | 54.8 MB/s (1.55x) |
| 13-noseyparker/compile-single | 1.06 ms (1.00x) | 3.18 ms (3.00x) |
| 13-noseyparker/compile-multi | 1.12 ms (1.00x) | 3.77 ms (3.37x) |
| 14-quadratic/1x | 26.9 MB/s (1.00x) | 11.3 MB/s (2.38x) |
| 14-quadratic/2x | 17.7 MB/s (1.00x) | 5.3 MB/s (3.31x) |
| 14-quadratic/10x | 4.7 MB/s (1.00x) | 986.4 KB/s (4.91x) |

Where Rust is ahead: four searches, `06/simplified-long` (17%), `06/simplified-short` (9%),
`04/real` (3%) and `09/quick` (2%). The two `06` rows are single searches of 0.1 to 0.2 us, timed
by a clock that ticks every 10 ns: the first is three ticks apart, the second one.
`08/long-english`, `10/letters-en` and `12/single` are level. Other programs were running on the machine's other
cores, none on the two measured.

### Windows

| benchmark | phorm/regex | rust/regex |
|---|---|---|
| 01-literal/sherlock-en | 19.3 GB/s (1.00x) | 13.0 GB/s (1.48x) |
| 01-literal/sherlock-casei-en | 5.5 GB/s (1.00x) | 4.2 GB/s (1.33x) |
| 01-literal/sherlock-ru | 15.4 GB/s (1.00x) | 13.4 GB/s (1.15x) |
| 01-literal/sherlock-casei-ru | 5.4 GB/s (1.00x) | 3.4 GB/s (1.60x) |
| 01-literal/sherlock-zh | 23.7 GB/s (1.00x) | 15.8 GB/s (1.50x) |
| 02-literal-alternate/sherlock-en | 6.0 GB/s (1.00x) | 4.3 GB/s (1.39x) |
| 02-literal-alternate/sherlock-casei-en | 4.9 GB/s (1.00x) | 1251.4 MB/s (3.98x) |
| 02-literal-alternate/sherlock-ru | 6.1 GB/s (1.00x) | 2.4 GB/s (2.51x) |
| 02-literal-alternate/sherlock-casei-ru | 991.9 MB/s (1.00x) | 573.9 MB/s (1.73x) |
| 02-literal-alternate/sherlock-zh | 6.8 GB/s (1.00x) | 4.7 GB/s (1.43x) |
| 03-date/ascii | 67.1 MB/s (1.00x) | 59.6 MB/s (1.13x) |
| 03-date/unicode | 66.8 MB/s (1.00x) | 57.3 MB/s (1.16x) |
| 03-date/compile-ascii | 1.20 ms (1.00x) | 5.03 ms (4.19x) |
| 03-date/compile-unicode | 5.38 ms (1.00x) | 22.64 ms (4.21x) |
| 04-ruff-noqa/real | 696.8 MB/s (1.00x) | 558.2 MB/s (1.25x) |
| 04-ruff-noqa/tweaked | 705.1 MB/s (1.00x) | 541.2 MB/s (1.30x) |
| 04-ruff-noqa/compile-real | 38.50 us (1.00x) | 199.90 us (5.19x) |
| 05-lexer-veryl/single | 6.1 MB/s (1.00x) | 3.6 MB/s (1.67x) |
| 05-lexer-veryl/compile-single | 396.60 us (1.00x) | 863.60 us (2.18x) |
| 05-lexer-veryl/multi | 39.1 MB/s (1.00x) | 31.6 MB/s (1.24x) |
| 06-cloud-flare-redos/original | 512.8 MB/s (1.00x) | 204.1 MB/s (2.51x) |
| 06-cloud-flare-redos/simplified-short | 982.6 MB/s (1.00x) | 486.4 MB/s (2.02x) |
| 06-cloud-flare-redos/simplified-long | 31.0 GB/s (1.00x) | 31.0 GB/s (1.00x) |
| 07-unicode-character-data/parse-line | 170.2 MB/s (1.00x) | 138.6 MB/s (1.23x) |
| 07-unicode-character-data/compile | 42.50 us (1.00x) | 87.40 us (2.06x) |
| 08-words/all-english | 51.0 MB/s (1.00x) | 49.6 MB/s (1.03x) |
| 08-words/all-russian | 24.4 MB/s (1.00x) | 8.5 MB/s (2.88x) |
| 08-words/long-english | 321.8 MB/s (1.03x) | 331.6 MB/s (1.00x) |
| 08-words/long-russian | 66.4 MB/s (1.00x) | 15.1 MB/s (4.40x) |
| 09-aws-keys/full | 742.7 MB/s (1.00x) | 638.3 MB/s (1.16x) |
| 09-aws-keys/quick | 677.2 MB/s (1.00x) | 561.5 MB/s (1.21x) |
| 09-aws-keys/compile-full | 71.90 us (1.00x) | 282.70 us (3.93x) |
| 09-aws-keys/compile-quick | 23.90 us (1.00x) | 58.80 us (2.46x) |
| 10-bounded-repeat/letters-en | 308.8 MB/s (1.02x) | 313.8 MB/s (1.00x) |
| 10-bounded-repeat/letters-ru | 268.1 MB/s (1.00x) | 257.4 MB/s (1.04x) |
| 10-bounded-repeat/context | 70.8 MB/s (1.00x) | 38.8 MB/s (1.82x) |
| 10-bounded-repeat/capitals | 524.0 MB/s (1.00x) | 333.6 MB/s (1.57x) |
| 10-bounded-repeat/compile-context | 34.20 us (1.00x) | 201.30 us (5.89x) |
| 10-bounded-repeat/compile-capitals | 41.00 us (1.00x) | 202.40 us (4.94x) |
| 11-unstructured-to-json/extract | 69.9 MB/s (1.00x) | 43.0 MB/s (1.63x) |
| 11-unstructured-to-json/compile | 30.70 us (1.00x) | 64.80 us (2.11x) |
| 12-dictionary/single | 310.7 MB/s (1.00x) | 301.2 MB/s (1.03x) |
| 12-dictionary/multi | 310.8 MB/s (1.00x) | 82.4 MB/s (3.77x) |
| 12-dictionary/compile-single | 9.99 ms (1.00x) | 37.56 ms (3.76x) |
| 12-dictionary/compile-multi | 9.97 ms (1.00x) | 59.34 ms (5.95x) |
| 13-noseyparker/single | 49.3 MB/s (1.00x) | 48.5 MB/s (1.02x) |
| 13-noseyparker/multi | 51.3 MB/s (1.00x) | 41.2 MB/s (1.24x) |
| 13-noseyparker/compile-single | 1.57 ms (1.00x) | 8.36 ms (5.32x) |
| 13-noseyparker/compile-multi | 1.55 ms (1.00x) | 9.99 ms (6.45x) |
| 14-quadratic/1x | 14.4 MB/s (1.00x) | 7.2 MB/s (2.00x) |
| 14-quadratic/2x | 9.9 MB/s (1.00x) | 3.5 MB/s (2.80x) |
| 14-quadratic/10x | 2.7 MB/s (1.00x) | 692.6 KB/s (3.96x) |

Where Rust is ahead: `08/long-english` (3%) and `10/letters-en` (2%). `06/simplified-long` is level.
Two rows flatter Phorm. `06/simplified-short` is one search of under 0.2 us, timed by a clock that
ticks every 100 ns: by the averages, 151 ns against 177, Phorm is 17% ahead and not 102%. And Rust's
`09/quick` was disturbed: in a second run Phorm is 7% ahead and not 21%. With those two corrected,
Rust's mean is 2.00 over all 52 benchmarks and 1.57 over the searches.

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

## greph, against ripgrep and bgrep

`tools/greph.phorm` is a command-line search tool on this engine, with
[ripgrep](https://github.com/BurntSushi/ripgrep)'s options and output for what both have.
[bgrep](https://github.com/anomalyco/blood/tree/HEAD/apps/bgrep), written in Blood, is a third
program of the kind. These are times of whole commands, start-up and printing included, so they
measure the programs and not only their engines.

Two machines, 2026-12-31: ripgrep 16.0.0 (on Windows its own release, on Linux Arch's package),
bgrep 0.1.9, and greph built ahead of time from the revision these numbers came with. 62 searches, up
to 15 rounds of each with the three programs taking turns, the clock capped, files in the cache,
output to a file. Every run printed the lines ripgrep printed.

The geometric mean of each program's time over the fastest program's on each search (1.00 is
fastest everywhere). Linux is an AMD Ryzen 9 9950X, Windows an Intel Core Ultra X7 358H:

| searches | Linux: greph | ripgrep | bgrep | Windows: greph | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| 48 MiB access log, one CPU (14) | 1.00 | 1.99 | 2.22 | 1.00 | 2.22 | 1.92 |
| 48 MiB access log, 16 CPUs (14) | 1.00 | 3.81 | 1.89 | 1.00 | 3.61 | 1.89 |
| 48 MiB of C++ source, one CPU (12) | 1.03 | 1.20 | 1.14 | 1.00 | 2.04 | 1.17 |
| 48 MiB of C++ source, 16 CPUs (12) | 1.00 | 2.33 | 1.23 | 1.00 | 3.16 | 1.34 |
| Phorm's source tree, 16 CPUs (4) | 1.06 | 1.84 | 1.17 | 1.00 | 2.99 | 1.47 |
| LLVM's source tree, 16 CPUs (5) | 1.02 | 1.48 | 1.02 | 1.00 | 1.72 | 1.26 |
| all 62, with a one-line file | 1.01 | 2.08 | 1.49 | 1.00 | 2.58 | 1.53 |

On Windows greph is the fastest in all 62. On Linux it is the fastest, or level with the fastest, in
49, and bgrep in 14.

**Where greph is behind.** On Linux, listing Phorm's tree (`--files`) takes it 26% longer than bgrep by
the least time, though not by the median; `-n TODO|FIXME` on LLVM's tree 9%. In one large file, on one
CPU, bgrep is 5 to 7% ahead in four counts of the C++ source (`getOperand`, `TODO|FIXME|XXX`,
`static (bool|void) \w+\(`, `^\s+//`).

**These texts are ones greph was tuned on.** The log is generated (`bench/fetch_corpora.phorm`), and
greph was made fast on a log of the same kind. On the C++ source five searches first took it 2.5 to
7.2 times as long as the fastest program, and the engine was changed for them before these numbers
were taken; so was the way greph walks a tree. A search of another kind may find another such case.

In the tables below a time is the least of the rounds, in ms (lower is better). "One CPU" gives each
program one thread (`-j1`) on one CPU; "16 CPUs" lets each choose its own number of threads.
ripgrep searches one file with one thread, so more CPUs do not help it there. The C++ source is the
first 48 MiB of LLVM's `.cpp` and `.h` files, joined. Phorm's tree is 1,245 files, LLVM's
(`llvm/lib` and `llvm/include`) 7,096. "One line" is a file of one line on one CPU, which is mostly
start-up.

### greph on Linux

| access log | greph, one CPU | ripgrep | bgrep | greph, 16 CPUs | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| `-c zzzqqq` | 6.3 | 6.9 | 6.3 | 5.6 | 8.9 | 5.6 |
| `-c PATCH` | 7.2 | 9.6 | 7.0 | 5.0 | 10.4 | 5.5 |
| `-c -i firefox` | 7.4 | 15.4 | 8.0 | 5.2 | 16.7 | 6.4 |
| `-c Chrome\|Firefox\|Safari` | 12.6 | 20.9 | 16.4 | 6.1 | 22.4 | 6.8 |
| `-c (Chrome\|Firefox)/1` | 11.6 | 19.7 | 15.7 | 6.2 | 21.1 | 7.6 |
| `-c (GET\|POST) /api/v[0-9]+/users/` | 11.9 | 14.7 | 14.1 | 5.3 | 16.9 | 7.4 |
| `-c [0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ - carol` | 9.3 | 17.6 | 13.3 | 5.5 | 19.4 | 7.0 |
| `-c [a-z]+/[0-9]+ HTTP` | 9.1 | 14.6 | 103.0 | 4.8 | 16.2 | 29.0 |
| `-c (GET\|POST\|PUT) .*firefox` | 6.4 | 55.7 | 80.4 | 4.4 | 56.0 | 24.0 |
| `-c [a-z]+[0-9]+[a-z]+[0-9]+` | 71.5 | 105.4 | 71.2 | 9.3 | 106.0 | 21.5 |
| `-n Safari` | 16.2 | 42.3 | 17.0 | 10.6 | 42.1 | 13.0 |
| `-n Chrome\|Firefox\|Safari` | 26.0 | 67.2 | 27.9 | 12.5 | 65.4 | 18.2 |
| `-o [a-z]+/[a-z]+` | 104.8 | 202.6 | 782.5 | 62.4 | 203.2 | 207.8 |
| `-o "[^"]+"` | 88.0 | 240.2 | 1599.4 | 87.5 | 239.9 | 423.4 |

| C++ source | greph, one CPU | ripgrep | bgrep | greph, 16 CPUs | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| `-c zzzqqq` | 6.3 | 6.9 | 6.3 | 4.5 | 8.6 | 5.3 |
| `-c getOperand` | 7.3 | 8.0 | 6.9 | 5.1 | 9.2 | 5.3 |
| `-c -i todo` | 8.4 | 9.8 | 8.5 | 4.7 | 11.6 | 5.0 |
| `-c TODO\|FIXME\|XXX` | 9.5 | 8.9 | 9.0 | 5.8 | 11.0 | 6.0 |
| `-c static (bool\|void) \w+\(` | 9.2 | 11.4 | 8.6 | 6.1 | 13.3 | 6.5 |
| `-c \bint \w+ =` | 14.8 | 15.7 | 14.6 | 6.7 | 17.5 | 7.4 |
| `-c [A-Z][a-z]+Inst\b` | 9.8 | 13.5 | 14.7 | 6.0 | 13.6 | 6.9 |
| `-c ^\s+//` | 18.6 | 36.5 | 17.7 | 6.8 | 37.0 | 8.2 |
| `-c unsigned .*= 0;` | 11.3 | 10.9 | 11.3 | 6.1 | 12.4 | 6.2 |
| `-n getOperand` | 9.0 | 10.8 | 8.9 | 5.1 | 12.3 | 7.8 |
| `-n return (true\|false);` | 13.5 | 15.1 | 14.5 | 6.2 | 16.8 | 10.2 |
| `-o [A-Za-z]+Ptr` | 11.2 | 12.1 | 30.9 | 7.2 | 12.2 | 15.3 |

| trees, 16 CPUs, and one line | greph | ripgrep | bgrep |
|---|---|---|---|
| Phorm, `-n PikeState` | 5.9 | 11.4 | 7.7 |
| Phorm, `-n \bint \w+ =` | 7.1 | 11.7 | 9.4 |
| Phorm, `-n TODO\|FIXME` | 6.9 | 11.0 | 7.5 |
| Phorm, `--files` | 5.8 | 10.5 | 4.6 |
| LLVM, `-n SelectionDAGISel` | 9.9 | 13.0 | 10.2 |
| LLVM, `-n \bint \w+ =` | 10.7 | 16.1 | 10.9 |
| LLVM, `-n TODO\|FIXME` | 10.7 | 14.9 | 9.8 |
| LLVM, `-l -i copyright` | 8.9 | 13.6 | 9.2 |
| LLVM, `--files` | 5.1 | 7.7 | 5.0 |
| one line, `-c import` | 2.7 | 3.2 | 2.6 |

### greph on Windows

| access log | greph, one CPU | ripgrep | bgrep | greph, 16 CPUs | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| `-c zzzqqq` | 25.9 | 60.3 | 28.4 | 20.8 | 60.0 | 22.8 |
| `-c PATCH` | 28.9 | 60.9 | 31.1 | 21.1 | 61.9 | 23.4 |
| `-c -i firefox` | 29.8 | 69.3 | 32.0 | 21.2 | 69.2 | 23.7 |
| `-c Chrome\|Firefox\|Safari` | 37.8 | 78.1 | 48.6 | 21.2 | 76.9 | 26.7 |
| `-c (Chrome\|Firefox)/1` | 37.3 | 76.5 | 42.8 | 21.6 | 76.3 | 25.8 |
| `-c (GET\|POST) /api/v[0-9]+/users/` | 35.8 | 68.7 | 42.5 | 22.1 | 69.3 | 25.7 |
| `-c [0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ - carol` | 32.0 | 70.9 | 41.3 | 21.5 | 70.8 | 25.9 |
| `-c [a-z]+/[0-9]+ HTTP` | 33.4 | 67.5 | 160.9 | 21.4 | 68.0 | 56.1 |
| `-c (GET\|POST\|PUT) .*firefox` | 26.1 | 122.8 | 151.1 | 21.1 | 124.2 | 53.3 |
| `-c [a-z]+[0-9]+[a-z]+[0-9]+` | 133.3 | 189.6 | 138.7 | 28.1 | 190.7 | 49.3 |
| `-n Safari` | 53.7 | 135.2 | 53.8 | 33.1 | 139.0 | 113.7 |
| `-n Chrome\|Firefox\|Safari` | 70.7 | 185.9 | 78.5 | 39.2 | 187.3 | 149.3 |
| `-o [a-z]+/[a-z]+` | 186.6 | 322.5 | 1295.4 | 104.7 | 323.5 | 397.0 |
| `-o "[^"]+"` | 184.3 | 411.5 | 2684.9 | 183.3 | 414.5 | 835.4 |

| C++ source | greph, one CPU | ripgrep | bgrep | greph, 16 CPUs | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| `-c zzzqqq` | 25.7 | 60.0 | 28.7 | 20.5 | 60.3 | 22.4 |
| `-c getOperand` | 27.4 | 62.2 | 29.6 | 21.2 | 61.8 | 23.3 |
| `-c -i todo` | 30.3 | 59.0 | 32.8 | 21.0 | 59.6 | 23.2 |
| `-c TODO\|FIXME\|XXX` | 30.9 | 58.2 | 34.0 | 21.8 | 58.3 | 24.2 |
| `-c static (bool\|void) \w+\(` | 31.9 | 68.4 | 35.1 | 22.0 | 68.7 | 25.1 |
| `-c \bint \w+ =` | 41.3 | 75.7 | 45.3 | 23.9 | 75.7 | 27.1 |
| `-c [A-Z][a-z]+Inst\b` | 32.2 | 69.4 | 44.6 | 21.2 | 69.6 | 25.9 |
| `-c ^\s+//` | 48.1 | 105.1 | 50.6 | 23.1 | 105.4 | 27.4 |
| `-c unsigned .*= 0;` | 34.1 | 66.5 | 39.2 | 22.3 | 66.8 | 24.6 |
| `-n getOperand` | 32.6 | 67.4 | 34.9 | 21.3 | 68.6 | 44.5 |
| `-n return (true\|false);` | 40.7 | 74.4 | 44.3 | 22.3 | 75.5 | 54.0 |
| `-o [A-Za-z]+Ptr` | 35.6 | 70.6 | 71.2 | 22.1 | 70.4 | 49.3 |

| trees, 16 CPUs, and one line | greph | ripgrep | bgrep |
|---|---|---|---|
| Phorm, `-n PikeState` | 45.3 | 128.2 | 64.2 |
| Phorm, `-n \bint \w+ =` | 46.5 | 133.2 | 68.9 |
| Phorm, `-n TODO\|FIXME` | 45.9 | 130.3 | 65.1 |
| Phorm, `--files` | 32.8 | 113.6 | 51.6 |
| LLVM, `-n SelectionDAGISel` | 81.6 | 151.8 | 102.2 |
| LLVM, `-n \bint \w+ =` | 88.8 | 158.0 | 105.6 |
| LLVM, `-n TODO\|FIXME` | 85.3 | 156.4 | 103.1 |
| LLVM, `-l -i copyright` | 79.9 | 152.4 | 98.5 |
| LLVM, `--files` | 22.7 | 29.6 | 32.9 |
| one line, `-c import` | 10.7 | 13.0 | 13.1 |

How to run it is in [bench/README.md](../bench/README.md), "greph against ripgrep and bgrep".

## Seeing what the engine did

| | |
|---|---|
| `bench/rebar/README.md` | Running rebar with Phorm's engine: setup, build, measuring through `measure.phorm`. |
| `bench/regex/grep_bench.phorm` | greph against ripgrep and bgrep. |
| `--define=PROFILE_REGEX` | Compiles timing zones into the engine's slots (prefilter, DFA, Pike VM), reported by the `profile` module. |
| `bench/regex/regex_bench_driver.phorm` | The engine against PCRE2 and its own frozen predecessor, outside rebar. |
