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

Two machines, 2026-12-30: ripgrep 16.0.0 (on Windows its own release, on Linux Arch's package),
bgrep 0.1.9, and greph built ahead of time from the revision that adds this section. 62 searches, up
to 15 rounds of each with the three programs taking turns, the clock capped, files in the cache,
output to a file. Every run printed the lines ripgrep printed.

The geometric mean of each program's time over the fastest program's on each search (1.00 is
fastest everywhere). Linux is an AMD Ryzen 9 9950X, Windows an Intel Core Ultra X7 358H:

| searches | Linux: greph | ripgrep | bgrep | Windows: greph | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| 48 MiB access log, one CPU (14) | 1.02 | 1.91 | 2.13 | 1.00 | 2.11 | 1.83 |
| 48 MiB access log, 16 CPUs (14) | 1.00 | 3.37 | 1.72 | 1.00 | 3.16 | 1.89 |
| 48 MiB of C++ source, one CPU (12) | 1.06 | 1.18 | 1.12 | 1.01 | 1.94 | 1.10 |
| 48 MiB of C++ source, 16 CPUs (12) | 1.03 | 2.06 | 1.17 | 1.00 | 2.94 | 1.42 |
| Phorm's source tree, 16 CPUs (4) | 1.02 | 1.42 | 1.03 | 1.00 | 2.73 | 1.43 |
| LLVM's source tree, 16 CPUs (5) | 1.16 | 1.41 | 1.00 | 1.00 | 1.71 | 1.23 |
| all 62, with a one-line file | 1.03 | 1.91 | 1.41 | 1.00 | 2.40 | 1.50 |

On Windows greph is the fastest in 57 of the 62. On Linux it is the fastest, or level with the
fastest, in 36, and bgrep in 26.

**Where greph is behind.** On Linux bgrep is 12 to 24% faster on LLVM's tree, in all five searches. In
one large file the widest gaps there are `static (bool|void) \w+\(` (28% on 16 CPUs, 18% on one),
`-n Safari` (20%, one CPU) and `^\s+//` (17%, one CPU). On Windows bgrep is ahead in five, all on one
CPU and by 4% at most.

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
| `-c zzzqqq` | 7.0 | 7.6 | 6.8 | 5.2 | 7.0 | 5.1 |
| `-c PATCH` | 7.9 | 10.2 | 7.8 | 5.2 | 9.5 | 5.2 |
| `-c -i firefox` | 8.2 | 16.0 | 8.8 | 5.3 | 15.4 | 5.5 |
| `-c Chrome\|Firefox\|Safari` | 13.4 | 21.5 | 17.1 | 6.0 | 21.0 | 7.6 |
| `-c (Chrome\|Firefox)/1` | 12.4 | 20.5 | 16.6 | 5.9 | 19.8 | 7.5 |
| `-c (GET\|POST) /api/v[0-9]+/users/` | 12.6 | 15.3 | 14.7 | 6.0 | 14.8 | 7.0 |
| `-c [0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ - carol` | 10.2 | 18.0 | 14.2 | 5.6 | 17.6 | 6.9 |
| `-c [a-z]+/[0-9]+ HTTP` | 12.0 | 15.4 | 106.4 | 5.7 | 14.9 | 30.1 |
| `-c (GET\|POST\|PUT) .*firefox` | 7.2 | 56.4 | 80.9 | 5.3 | 55.9 | 23.8 |
| `-c [a-z]+[0-9]+[a-z]+[0-9]+` | 72.4 | 105.9 | 71.5 | 10.8 | 105.8 | 21.3 |
| `-n Safari` | 18.9 | 43.6 | 15.8 | 11.8 | 43.2 | 12.0 |
| `-n Chrome\|Firefox\|Safari` | 29.0 | 68.0 | 27.0 | 15.8 | 67.6 | 17.4 |
| `-o [a-z]+/[a-z]+` | 106.2 | 201.9 | 781.2 | 64.3 | 202.2 | 207.4 |
| `-o "[^"]+"` | 88.9 | 241.0 | 1572.7 | 88.3 | 241.7 | 426.4 |

| C++ source | greph, one CPU | ripgrep | bgrep | greph, 16 CPUs | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| `-c zzzqqq` | 6.8 | 7.2 | 6.6 | 5.1 | 7.0 | 5.0 |
| `-c getOperand` | 7.5 | 8.3 | 7.2 | 5.3 | 8.0 | 5.1 |
| `-c -i todo` | 9.0 | 10.4 | 9.2 | 5.3 | 10.1 | 5.6 |
| `-c TODO\|FIXME\|XXX` | 10.0 | 9.5 | 9.5 | 5.6 | 9.2 | 5.7 |
| `-c static (bool\|void) \w+\(` | 10.6 | 12.1 | 9.0 | 7.4 | 11.8 | 5.8 |
| `-c \bint \w+ =` | 15.5 | 16.2 | 14.7 | 6.6 | 16.0 | 7.2 |
| `-c [A-Z][a-z]+Inst\b` | 10.5 | 13.5 | 14.9 | 5.8 | 13.2 | 7.2 |
| `-c ^\s+//` | 21.1 | 36.7 | 18.1 | 6.8 | 36.7 | 7.8 |
| `-c unsigned .*= 0;` | 11.8 | 11.3 | 11.8 | 5.8 | 11.1 | 6.3 |
| `-n getOperand` | 9.5 | 11.2 | 9.1 | 6.0 | 11.1 | 7.2 |
| `-n return (true\|false);` | 16.2 | 15.5 | 14.8 | 6.4 | 15.4 | 8.7 |
| `-o [A-Za-z]+Ptr` | 11.6 | 12.1 | 30.9 | 7.2 | 11.9 | 15.6 |

| trees, 16 CPUs, and one line | greph | ripgrep | bgrep |
|---|---|---|---|
| Phorm, `-n PikeState` | 7.0 | 8.9 | 6.8 |
| Phorm, `-n \bint \w+ =` | 8.2 | 11.0 | 8.7 |
| Phorm, `-n TODO\|FIXME` | 7.5 | 9.0 | 7.2 |
| Phorm, `--files` | 4.8 | 8.9 | 5.1 |
| LLVM, `-n SelectionDAGISel` | 11.3 | 12.9 | 9.8 |
| LLVM, `-n \bint \w+ =` | 13.9 | 16.6 | 12.1 |
| LLVM, `-n TODO\|FIXME` | 12.9 | 15.6 | 10.4 |
| LLVM, `-l -i copyright` | 11.0 | 13.4 | 9.6 |
| LLVM, `--files` | 5.8 | 7.8 | 5.2 |
| one line, `-c import` | 4.3 | 4.8 | 4.2 |

### greph on Windows

| access log | greph, one CPU | ripgrep | bgrep | greph, 16 CPUs | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| `-c zzzqqq` | 29.4 | 61.2 | 29.6 | 27.2 | 66.3 | 31.2 |
| `-c PATCH` | 31.2 | 62.0 | 31.9 | 24.4 | 70.4 | 30.1 |
| `-c -i firefox` | 32.1 | 71.2 | 33.5 | 25.8 | 78.5 | 28.7 |
| `-c Chrome\|Firefox\|Safari` | 41.3 | 78.9 | 50.4 | 26.7 | 83.8 | 33.7 |
| `-c (Chrome\|Firefox)/1` | 39.8 | 78.3 | 45.1 | 26.9 | 82.1 | 32.0 |
| `-c (GET\|POST) /api/v[0-9]+/users/` | 37.8 | 68.7 | 42.9 | 24.5 | 73.8 | 33.3 |
| `-c [0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ - carol` | 34.6 | 72.2 | 43.3 | 24.3 | 75.6 | 31.5 |
| `-c [a-z]+/[0-9]+ HTTP` | 37.9 | 69.0 | 162.5 | 27.3 | 72.9 | 63.5 |
| `-c (GET\|POST\|PUT) .*firefox` | 29.2 | 125.6 | 152.4 | 26.2 | 129.9 | 60.8 |
| `-c [a-z]+[0-9]+[a-z]+[0-9]+` | 133.6 | 191.1 | 139.2 | 31.1 | 195.5 | 57.5 |
| `-n Safari` | 60.5 | 147.2 | 59.0 | 49.8 | 156.0 | 145.0 |
| `-n Chrome\|Firefox\|Safari` | 81.8 | 199.9 | 81.7 | 56.3 | 208.8 | 191.4 |
| `-o [a-z]+/[a-z]+` | 190.4 | 326.8 | 1289.5 | 134.0 | 329.4 | 481.3 |
| `-o "[^"]+"` | 191.5 | 420.4 | 2693.9 | 191.8 | 422.5 | 955.4 |

| C++ source | greph, one CPU | ripgrep | bgrep | greph, 16 CPUs | ripgrep | bgrep |
|---|---|---|---|---|---|---|
| `-c zzzqqq` | 31.1 | 67.2 | 32.1 | 24.7 | 67.9 | 30.7 |
| `-c getOperand` | 32.1 | 67.5 | 33.4 | 25.9 | 72.8 | 30.1 |
| `-c -i todo` | 34.0 | 66.0 | 35.4 | 25.6 | 69.9 | 30.2 |
| `-c TODO\|FIXME\|XXX` | 36.1 | 63.6 | 37.3 | 26.6 | 67.7 | 32.7 |
| `-c static (bool\|void) \w+\(` | 37.6 | 74.6 | 37.2 | 29.9 | 76.4 | 33.7 |
| `-c \bint \w+ =` | 47.1 | 83.4 | 49.4 | 29.3 | 86.1 | 36.3 |
| `-c [A-Z][a-z]+Inst\b` | 38.4 | 76.7 | 47.6 | 25.2 | 78.3 | 34.3 |
| `-c ^\s+//` | 57.3 | 113.3 | 55.2 | 26.6 | 112.1 | 34.4 |
| `-c unsigned .*= 0;` | 39.7 | 73.5 | 42.9 | 27.8 | 76.3 | 33.8 |
| `-n getOperand` | 37.1 | 75.7 | 37.9 | 27.8 | 83.0 | 56.4 |
| `-n return (true\|false);` | 48.3 | 81.1 | 46.7 | 28.0 | 88.6 | 68.2 |
| `-o [A-Za-z]+Ptr` | 40.6 | 79.2 | 75.3 | 27.9 | 84.1 | 62.5 |

| trees, 16 CPUs, and one line | greph | ripgrep | bgrep |
|---|---|---|---|
| Phorm, `-n PikeState` | 52.0 | 137.8 | 75.2 |
| Phorm, `-n \bint \w+ =` | 56.7 | 142.0 | 74.2 |
| Phorm, `-n TODO\|FIXME` | 51.7 | 137.4 | 70.8 |
| Phorm, `--files` | 37.8 | 118.4 | 60.2 |
| LLVM, `-n SelectionDAGISel` | 90.6 | 164.9 | 111.2 |
| LLVM, `-n \bint \w+ =` | 96.2 | 176.2 | 116.6 |
| LLVM, `-n TODO\|FIXME` | 96.6 | 172.9 | 113.9 |
| LLVM, `-l -i copyright` | 92.4 | 169.4 | 111.3 |
| LLVM, `--files` | 28.4 | 38.0 | 37.3 |
| one line, `-c import` | 12.1 | 13.2 | 13.6 |

How to run it is in [bench/README.md](../bench/README.md), "greph against ripgrep and bgrep".

## Seeing what the engine did

| | |
|---|---|
| `bench/rebar/README.md` | Running rebar with Phorm's engine: setup, build, measuring through `measure.phorm`. |
| `bench/regex/grep_bench.phorm` | greph against ripgrep and bgrep. |
| `--define=PROFILE_REGEX` | Compiles timing zones into the engine's slots (prefilter, DFA, Pike VM), reported by the `profile` module. |
| `bench/regex/regex_bench_driver.phorm` | The engine against PCRE2 and its own frozen predecessor, outside rebar. |
