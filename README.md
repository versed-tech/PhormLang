# Phorm

Phorm is a systems programming language with memory safety without a garbage collector, built
on deterministic destruction (RAII) and static analysis. It compiles to x86-64 machine code,
either just in time or ahead of time to an executable, and also has an interpreter.

```phorm
import std;

struct Point {
    double x;
    double y;
}

function length(Point p) -> double {
    return sqrt(p.x * p.x + p.y * p.y);
}

function main() -> int {
    Point[] points = [Point{3.0, 4.0}, Point{5.0, 12.0}, Point{8.0, 15.0}];
    double total = 0.0;
    for points : p {
        total += length(p);
    }
    print(`{len(points)} points, total length {total}`);

    umap<string, int> counts;
    for split("the cat and the hat", ' ') : word {
        const string w = word;
        int* n = get(counts, w);
        if (n !=@ null) {
            ++*n;
        } else {
            set(counts, w, 1);
        }
    }
    print(`"the" appears {*get(counts, string("the"))} times`);
    return 0;
}
```

## Status

Phorm is pre-1.0: the language and the standard library still change. It runs on x86-64,
on Windows and Linux.

## The language

**Any code can run at compile time.** A `#run` block is ordinary Phorm, executed while the
program compiles, with the whole language and standard library available, file I/O included;
its result is a constant in the program. `#insert` turns a compile-time string into code, and
macros are Phorm functions the compiler runs (string interpolation is one, written in the
library).

```phorm
// Runs while compiling; the program holds only the finished table.
const u64[] PRIMES = #run {
    u64[] found;
    for 2..200 : n {
        bool prime = true;
        for found : p {
            if (n % p == 0) { prime = false; break; }
        }
        if (prime) { push(found, u64(n)); }
    }
    return found;
};
```

- **Memory safety without a garbage collector.** Values are destroyed when they go out of
  scope; the compiler inserts the destructor calls and checks ownership statically.
- **Pointers that read like values.** A pointer dereferences automatically, and a value passed
  where a pointer is expected has its address taken for it; pointer arithmetic, rebinding and
  address comparison are explicit operators (`+@`, `=@`, `==@`).
- **Generics, user-defined operators and destructors.**
- **A library, not a built-in, for strings and containers.** `string`, arrays, hash and ordered
  maps and sets, deques and more are ordinary Phorm modules (`import std;` brings them in);
  string interpolation is a library macro.
- **Compile-time checks and branches:** conditional compilation, compile-time assertions, and
  traits a program can query and define.
- **Concurrency, both kinds:** the classic primitives -- threads, mutexes and lock guards,
  condition variables, spin locks, run-once, atomics with explicit fences, and parallel loops --
  and actors with mailboxes on an M:N scheduler with preemption, coroutines and generators, and
  I/O that yields an actor instead of blocking a thread.
- **Errors as values:** `Result<E, T>` with `!` to propagate; no exceptions.
- **C interop:** extern functions from DLLs and shared libraries, and Phorm modules built as a
  shared library C can call.
- **Its own backend:** an SSA optimizer with loop and SLP vectorization (AVX2 and AVX-512), and
  an x86-64 encoder written for it, used by the JIT and ahead-of-time compilation.

The language reference is in `reference/` (LaTeX; build it with `pdflatex phorm-reference.tex`,
twice for the table of contents).

## Using a release

Releases for Windows and Linux are on the
[releases page](https://github.com/versed-tech/PhormLang/releases). Unpack the archive and run
`bin/phorm` (`bin\phorm.exe` on Windows): it finds the standard library in `lib/` beside it, so
`PHORM_MODULES_PATH` is not needed. `doc/` holds the language reference and `editors/` the
VS Code extension.

```
bin/phorm -O2 hello.phorm
```

The rest of this file is about building and testing from the source.

## Building

**Windows:** Visual Studio 2026 with the C++ workload (toolset v145).

```
MSBuild PhormLang.sln -p:Configuration=Release -p:Platform=x64
```

**Linux:** CMake and a C++20 compiler.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --target phorm conphorm -j
```

The programs land in `x64/Release` on Windows and in `build` on Linux; the commands below
assume that directory is on your `PATH`.

## Running programs

In the source tree the standard library lives in `scripts/modules`; point `PHORM_MODULES_PATH`
at it.

```
PHORM_MODULES_PATH=scripts/modules phorm -O2 hello.phorm              # run, compiled just in time
PHORM_MODULES_PATH=scripts/modules PHORM_JIT=0 phorm -O2 hello.phorm  # run in the interpreter
PHORM_MODULES_PATH=scripts/modules phorm -O2 --aot hello.phorm -o hello.exe
phorm -e 'print(`2 + 2 = {2 + 2}`);'                                  # a one-liner
```

## Editor support

Phorm has a language server, the `lsp` module, and a VS Code extension for it: errors as you
type, hover, go to definition, references, rename, completion and the outline. Installing and
configuring it: [tools/vscode-phorm/README.md](tools/vscode-phorm/README.md). Any other editor
with an LSP client can run the same server.

## Testing

The compiler's tests are a Catch2 suite, `conphorm`; the standard library's are the self-tests
in `scripts/selftests`.

```
PHORM_MODULES_PATH=scripts/modules conphorm -O2                          # the whole suite
PHORM_MODULES_PATH=scripts/modules phorm -O2 tools/run_conphorm.phorm      # the same, in parallel legs
PHORM_MODULES_PATH=scripts/modules phorm -O2 tools/run_selftests.phorm --set core
```

## Contributing

Bug reports, feature requests, questions and code are welcome as issues; see `CONTRIBUTING.md`.

## License

Copyright (c) Marc Paschover. Phorm is licensed under the MIT License, with an exception
that lets programs compiled with Phorm be distributed without its notice (`LICENSE`). Third-party
components keep their own licences (`THIRD_PARTY_NOTICES.md`).
