# `phorm/regex` in rebar

[rebar](https://github.com/BurntSushi/rebar) is the regex barometer: curated benchmarks,
each with an expected count, run against many engines. This directory is Phorm's engine
for it.

| file | what |
|---|---|
| `main.phorm` | the runner: reads one benchmark in rebar's KLV format on stdin, runs its model (`compile`, `count`, `count-spans`, `count-captures`, `grep`, `grep-captures`, `regex-redux`), prints `<ns>,<count>` per iteration |
| `phorm-regex.conf` | the flags the runner is built with (`opt-level`, `modules-path`) |
| `setup.phorm` | registers the engine in a rebar checkout: the `engines.toml` entry, and `phorm/regex` beside `rust/regex` in every benchmark definition |

## Running it

```sh
# core.autocrlf=false: rebar's haystacks are LF, and its expected counts were taken on
# them. Converted to CRLF (Git for Windows' default), `.` matches each `\r` and
# count-spans benchmarks miss by one per line -- for every engine.
git clone -c core.autocrlf=false https://github.com/BurntSushi/rebar <path to a rebar checkout>
phorm bench/rebar/setup.phorm --rebar <path to a rebar checkout> --root <repository root>
cd <path to a rebar checkout>
cargo build --release          # from PowerShell on Windows: Git Bash's link.exe shadows MSVC's
./target/release/rebar build -e '^(phorm/regex|rust/regex)$'
./target/release/rebar measure -e '^(phorm/regex|rust/regex)$' -f '^curated/' > results.csv
./target/release/rebar cmp results.csv
./target/release/rebar rank results.csv
```

`rebar build -e phorm/regex` rebuilds the runner (`phorm --config phorm-regex.conf --aot
main.phorm`), so rerun it after a change to regex. `setup.phorm` is idempotent; rerun it
after pulling rebar.

Measure through `measure.phorm`, never a bare `rebar measure`: it holds the pinned
local-CPU lock (no other run lands on top of it) and the clock pin for the whole run, and
puts rebar and its engines on cores 2-3 (one core starves rebar's own process and times out
both engines). Run from the repo root:

```
phorm -O2 bench/rebar/measure.phorm --rebar <path to a rebar checkout> --out trace/rebar.csv -- \
    -e '^(phorm/regex|rust/regex)$' -f '^curated/'
```

**One run of a row is not a reading for the Teddy rows** (02-literal-alternate and anything
else in `_teddy_next`). A process can land in a slow state, about 1 in 12, 15-18% over the
fast level for the same binary, and can switch mid-run. Run a row in a few processes and
compare the fast levels before calling a change.

`REBAR_LARGE_PAGES=1` in the environment makes the runner scan a copy of the haystack in a
large page (it needs the "Lock pages in memory" right, and fails with the Windows error
rather than falling back). Not `PHORM_*`: the phorm driver running `measure.phorm` refuses an
unknown PHORM_ variable. The runner also reads its benchmark as rebar's KLV on stdin, so a
row can be run without rebar: `phorm-regex.exe < row.klv` prints one `ns,count` line an
iteration.

## Semantics

- `unicode = false` is byte mode, `(?-u)`; `case-insensitive` is the `i` flag.
- Several patterns are compiled as one leftmost-first alternation, as rust/regex's
  `build_many` counts them.
- An empty match never splits a codepoint, where rust/regex's runner
  allows it (`utf8_empty(false)`): a benchmark whose pattern can match empty mid-codepoint
  can count differently.
- A pattern regex refuses is an error on stderr and exit 1; rebar reports that benchmark as
  failed for this engine, so what it sits out is in the report.
