# Gate configurations

One flag-config file per configuration the gate runs. These use the flag
registry's config-file layer (`--config <path>` / `PHORM_CONFIG`).

## Using one

```
conphorm.exe --config configs/jit-o2.conf -O2 -r xml -o trace/out.xml
phorm.exe    --config configs/legacy-o0.conf script.phorm
```

or via the environment, which is what a `.bat` wrapper wants:

```
set PHORM_CONFIG=%ROOT%\configs\jit.conf
```

Format is the same grammar as the command line: one `name=value` per line (or an
aggregate `a,b=2` spec), `#` line comments, blank lines skipped, a leading `--`
tolerated. Names are the flag-registry names (`jit`, `omit-fp`), not the
`PHORM_*` environment spellings.

Precedence is **env < config < CLI**, so a config file overrides a stray
environment variable, and an explicit `--flag` on the command line still wins
over the file. That ordering is what makes these useful for a gate: the file
pins the configuration regardless of what leaked into the shell.

## The optimisation level IS in these files

`opt-level` is a registered flag (`PHORM_OPT_LEVEL` / `--flag opt-level=N`), so
every file pins its own level and is self-contained. Getting the level wrong is
silent: the right flags at the wrong optimisation level still look green.

The gate **also** passes `-O2` on the command line for the two `-o2` configs.
That is deliberate belt-and-braces: precedence is
`env < config < CLI`, so the two agree, and each covers the other's failure mode
-- a dropped `-O` argument still gets `-O2` from the file, and a mistyped
`--config` path still gets `-O2` from the command line.

The pin matters most for the **legacy pair**. Legacy linear-scan is an -O0-only
path (a build guard forces SSA at -O1+), so a legacy config run at -O2 would
exercise the SSA allocator and still report PASS -- the legacy configuration
testing nothing legacy.

`opt-level` is the one `ModuleOutput` flag deliberately EXCLUDED from the pmod
cache fingerprint, because `getModuleFilename` already keys the level into the
pmod name via its `O1.`/`O2.` prefix. Pinning it here therefore does not rename
any cached pmod: `-O2` and `PHORM_OPT_LEVEL=2` both produce `O2.<module>.pmod`.

## The configurations

Opt level is pinned in the file itself (`opt-level=`), not supplied by the
caller:

| File | Flags | Opt level | In release gate | In ASan gate |
|---|---|---|---|---|
| `nojit.conf` | `jit=0` | `opt-level=0` | yes | yes |
| `jit.conf` | `jit=1` | `opt-level=0` | yes | yes |
| `jit-o2.conf` | `jit=1` | **`opt-level=2`** | yes | yes |
| `noinline.conf` | `jit=0`, `no-inline=1` | `opt-level=0` | yes | yes |
| `framed-jit-o2.conf` | `jit=1`, `omit-fp=0` | **`opt-level=2`** | yes | yes |
| `ndc-jit-o2.conf` | `jit=1`, `no-direct-call=1` | **`opt-level=2`** | yes | yes |
| `legacy-o0.conf` | `jit=0`, `ssa-regalloc=0`, `force-recompile=1` | `opt-level=0` | yes | no |
| `legacy-jit-o0.conf` | `jit=1`, `ssa-regalloc=0`, `force-recompile=1` | `opt-level=0` | yes | no |
| `bench.conf` | `jit=1`, `track-allocs=0` | none (the driver picks it) | no | no |
| `inline-flags.conf` | `inline-straight-line=1` | none (the driver picks it) | no | no |

`bench.conf` is not a gate configuration: it is what a codegen MEASUREMENT runs under.
Set `PHORM_CONFIG` to it on the bench driver and every child inherits it. Its reason is
`track-allocs=0` -- the leak tracker costs ~30 ns per alloc/free that the C++ twins do not
pay, which doubled `priority_queue.lifecycle`. See the file.

The ASan gate runs a strict **subset**: the six non-legacy configurations. It
does not run either legacy-allocator configuration, so these eight files cover
both gates with nothing missing and two spare.

`ndc-jit-o2.conf` sends every call through its callee's dispatch table slot. Whether
a call goes direct is decided at emit time, after its caller was allocated, so the
table path's scratch register (R10, in every clobber mask) is reached only here.

That subset is the same on both platforms, and it is the same six files
driving it, which is the point of these configurations living outside the
scripts that run them. ASan is opt-in on both.

`verify=1` is in every file: the gate sets `PHORM_VERIFY=1` once
before the test block and it stays set for every configuration, so the SSA
verifier runs on all of them. It is `CacheImpact::ForcesRecompile`, which is why
it belongs in the pinned configuration rather than being left to the ambient
environment.

`track-allocs=1` is likewise in every file, for a sharper reason than symmetry:
the gate's leak / double-free / free-of-never-allocated detection is built on
that tracker, so an ambient `PHORM_TRACK_ALLOCS=0` would leave every
configuration reporting PASS while that entire half of the gate did nothing. The
flag is default-ON, so the pin changes no behaviour -- it removes a way for the
environment to make the gate quietly inert. Unlike the other pinned flags it
only *exists* when the `PHORM_TRACK_ALLOCS` compile-time define is set
(`platphorm.vcxproj` sets it for `Release` and `Release+ASan`, not `Debug`), so
running a Debug binary against one of these files prints a one-off
`unknown flag 'track-allocs'` warning and continues. That is a warning, not a
failure -- unknown config keys warn and are skipped
(`flag_registry.cpp` `applySpec`).

`force-recompile=1` appears only in the legacy pair because the legacy allocator
changes emitted code, so the pmod cache from an SSA-allocator run must not be
reused.
