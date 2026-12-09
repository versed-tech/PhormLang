# Third-party notices

Phorm is licensed under the MIT License with an exception for compiled programs (`LICENSE`). This
repository also contains, or contains code derived from, the components below. Each keeps its
own licence; the full texts are in the `LICENSES` directory, and `REUSE.toml` records which
licence applies to which file.

The exception covers only Phorm's own code. The last column says which components end up in, or
beside, a program you build, and through which module: if you distribute such a program, their
licences' notice terms still apply to it.

| Component | Files | Copyright | Licence | In your compiled program |
|---|---|---|---|---|
| Unicode Character Database 17.0.0 | `scripts/modules/unicode_data/` | 1991-2026 Unicode, Inc. | `Unicode-3.0` | Yes: tables generated from it are compiled in by `unicode`, and through it `regex`, `unicode_case`, `unicode_norm` |
| AT&T / Fowler regular-expression tests, as distributed with Go | `bench/regex/corpus/fowler_*.dat` | AT&T Corp.; The Go Authors | `BSD-3-Clause` | No (benchmark data) |
| Catch2 (single header) | `conphorm/catch.hpp` | 2022 Two Blue Cubes Ltd.; Catch2 Authors | `BSL-1.0` | No (the compiler's test harness) |
| SQLite 3.45.3 (DLL) | `deps/sqlite3.dll` | the SQLite authors, dedicated to the public domain | `blessing` | Beside it: loaded at run time by `sqlite` |
| zlib 1.3.1 (DLL) | `deps/zlib1.dll` | 1995-2024 Jean-loup Gailly and Mark Adler | `Zlib` | Beside it: loaded at run time by `gzip`, `png`, `pmd` |
| PCRE2 10.47 (DLL, built with its JIT) | `deps/pcre2-8.dll` | 1997-2007 University of Cambridge; 2007-2024 Philip Hazel; 2010-2024 Zoltan Herczeg (JIT compilation support); 2009-2024 Zoltan Herczeg (Stack-less Just-In-Time compiler) | `BSD-3-Clause WITH PCRE2-exception` | Beside it: loaded at run time by `re` |
| raylib 5.5.0 (DLL) | `scripts/modules/raylib.dll` | 2013-2024 Ramon Santamaria (@raysan5) | `Zlib` | Beside it: loaded at run time by `raylib` |
| raylib header (test data) and the Phorm binding derived from it | `scripts/bindgen/testdata/raylib/raylib.h`, `scripts/modules/raylib.phorm` | 2013-2026 Ramon Santamaria (@raysan5) | `Zlib` | Yes: the binding, by `raylib` |
| Iosevka fonts | `scripts/fonts/` | 2015-2026 Renzhi Li (Belleve Invis) | `OFL-1.1` | No (font files `ui_app` reads at run time) |
| LAPACK (routines ported to Phorm) | `scripts/modules/eigen.phorm`, `banded.phorm`, `lu.phorm`, `bidiag.phorm`, `svd.phorm`, `householder.phorm`, `lapack_aux.phorm` | 1992-2023 The University of Tennessee and The University of Tennessee Research Foundation; 2000-2023 The University of California Berkeley; 2006-2023 The University of Colorado Denver | `BSD-3-Clause` | Yes: by those modules, and through them `least_squares`, `pca` |
| LLVM MachineBlockPlacement (block placement, rewritten for Phorm's IR) | `transphorm/cfg/transforms/chain_placement.cpp` | The LLVM Project contributors | `Apache-2.0 WITH LLVM-exception` | No (part of the compiler) |
| Autobahn testsuite (two test-driver files, modified) | `tools/case12_x_x.py`, `tools/fuzzing.py` | typedef int GmbH | `Apache-2.0` | No (test tools) |

Modifications: the LAPACK and LLVM entries are ports to Phorm or to this compiler's IR, not
copies of the original files; each file says so at its top. The two Autobahn files are modified
copies; each says what was changed.
