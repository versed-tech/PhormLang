# Phorm

[![release](https://img.shields.io/github/v/release/versed-tech/PhormLang)](https://github.com/versed-tech/PhormLang/releases/latest)
![platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20(x86--64)-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A systems language with:**
- **pointer-lifetime checks without annotations**
- **RAII, generics and preemptive actors**
- **syntax extended by library code, not the compiler**
- **its own optimizing backend, no LLVM**
- **parallel compilation on every core, function by function**

[Why Phorm](#why-phorm) | [A tour](#the-language) | [Spotlights](#spotlights) |
[Install](#using-a-release) | [Build](#building) | [Reference](#language-reference)

```phorm
import std;

function first_after_push() -> int {
    int[] a = [1];
    int* p = at(a, 0);
    push(a, 2);          // may reallocate a's storage
    return *p;
}
```

```
error: `p` points into the storage of `a`, which the call to `push` on line 6 may have freed or moved
  --> borrow_push.phorm:7:13
   |
 7 |     return *p;
   |             ^
   |
 = help: take `p` again after that change, or make the change after the last use of `p`

note: the call to `push` is here
  --> borrow_push.phorm:6:10
```

Nothing in that program is annotated. The compiler learned from `push`'s body that it may move
the array's storage, and from `at`'s that `p` points into it.

## Why Phorm

**Memory safety you don't write down.** Values are destroyed deterministically (RAII), and the
compiler refuses a read through a pointer or view whose target has gone out of scope, been moved,
or may have been reallocated by a call, inferring which calls do from their bodies. Rust checks
the same kind of error from lifetimes the programmer writes; Phorm asks for none, and is honest
about what it therefore does not check: [docs/memory_safety.md](docs/memory_safety.md).

**A small compiler, and a library that builds the rest.** `string`, arrays, maps and sets are
ordinary structs in ordinary modules; the compiler knows none of them. String interpolation, the
regex literal (whose pattern is compiled while the program compiles), map literals and `int[]`
itself are library code that the compiler runs at compile time. A program adds its own literal
syntax the same way, in about twenty lines: [docs/compile_time.md](docs/compile_time.md).

**Its own backend, measured against the best.** No LLVM: an SSA optimizer, a graph-colouring
register allocator, loop and SLP vectorizers (AVX2, AVX-512) and an x86-64 encoder written for
Phorm, shared by the JIT and the ahead-of-time compiler. Across 106 kernels, scalar against
scalar, its code beats clang's on 49 to 64 and trails it on 5 to 13, depending on the machine;
every row is published, the losses first: [docs/codegen.md](docs/codegen.md).

**Fast feedback while you edit.** Phorm can put several cores to work even on a single large
module. On a Ryzen 9 9950X, the 43-module example took 94 ms to compile from scratch at
`-O0` on eight threads and 14 ms with modules cached on one thread.
See [the measurements and scheduler](docs/parallel_compilation.md) or
[explore a recorded compile](https://versed.tech/phormlang/#s-parallel).

**Preemptive actors without a garbage collector.** Actors with mailboxes on an M:N scheduler
that preempts a busy actor, each stack sized per spawn and checked at compile time. Under
CPU-bound load the longest wait for a turn is 11 us on Linux, against 979 us for Rust's tokio; the
price, a stack per actor, is in the same table: [docs/actors.md](docs/actors.md).

**Numbers with their losses.** Every comparison here (clang, gcc and MSVC; tokio; Rust's
`regex`; Rust, Node.js and nginx web servers; C and Rust executables) states its method and
machines and prints the rows where Phorm loses.

## Status

Phorm is pre-1.0: the language and the standard library still change. It runs on x86-64, on
Windows and Linux.

## Using a release

Releases for Windows and Linux are on the
[releases page](https://github.com/versed-tech/PhormLang/releases). Unpack the archive and run
`bin/phorm` (`bin\phorm.exe` on Windows): it finds the standard library in `lib/` beside it, so
`PHORM_MODULES_PATH` is not needed. `doc/` holds the language reference and `editors/` the
VS Code extension.

```phorm
import std;

function main() -> int {
    string name = "world";
    print(`Hello, {name}!`);
    return 0;
}
```

```
bin/phorm -O2 hello.phorm                  # compile just in time and run
bin/phorm -O2 --aot hello.phorm -o hello   # an executable (-o hello.exe on Windows)
bin/phorm -e 'print(`2 + 2 = {2 + 2}`);'   # a one-liner
```

Building from the source is [below](#building).

## The language

Each snippet below is part of a program like the one above: declarations at the top level,
statements inside a function.

### Memory without a garbage collector

Values are destroyed when they go out of scope, in reverse order; the compiler inserts the
destructor calls.

```phorm
struct Buffer { string name; u8* data; }
// A constructor is an ordinary function named after its type...
function Buffer(const char* name, size_t n) -> Buffer {
    Buffer b; b.name = name; b.data =@ alloc(n); return b;
}
// ...and only a destructor has syntax of its own.
destructor Buffer { free(this.data); print(`freed {this.name}`); }

Buffer a = Buffer("a", 1024);
Buffer b = Buffer("b", 4096);   // at the end of the scope: "freed b", then "freed a"
```

### Views checked against what they point into

The compiler refuses a read through a pointer or view after the value it points into has gone
out of scope, or after a call that may free or move that value's storage (the example at the
top). Which calls may do so is inferred from their bodies; nothing is annotated.

What is not checked: array indexing is unchecked unless the program is built with
`--define=ARRAY_CHECKED`; pointer arithmetic (below) is the programmer's; a change to one
element of a container is not tracked; and nothing stops two threads or actors writing the same
memory at once. The other checks (temporaries, scopes, moves), the runtime's allocation
tracker, and the full list of gaps: [docs/memory_safety.md](docs/memory_safety.md).

### Copies and destruction, generated

As in C++, the compiler writes the copy constructor and the destructor a struct needs from its
fields: a struct of strings copies and frees its strings with no code. `= delete` removes the
copy constructor. A type with its own destructor and no copy constructor cannot be copied at
all, since a field-by-field copy would free the same memory twice.

```phorm
struct Person { string name; string[] tags; }   // copied and destroyed field by field

struct Handle { u8* raw; }
function Handle(Handle* src) -> Handle = delete;   // never copied

Person p = Person{"Ada", ["math"]};
Person q = p;               // a deep copy: q has its own strings
Handle h;
Handle h2 = h;              // error: Handle's copy constructor is deleted
```

### Universal zero initialization

Every variable starts zeroed, so nothing is ever read uninitialized. A buffer that is about to
be overwritten opts out with `noinit`, which the compiler refuses for a type with a destructor.

```phorm
struct Point { double x; double y; }

Point p;                          // every field 0.0
int[] xs;                         // an empty array, ready to push to
double<4096> scratch = noinit;    // not zeroed: about to be overwritten
```

### Pointers that read like values

A pointer dereferences automatically, and a struct, string or container passed where a pointer
to it is expected has its address taken for it (auto-ref). An operator with `@` works on the
pointer itself: arithmetic (`+@`, `-@`, `++@`, `+=@`), rebinding (`=@`) and address comparison
(`==@`, `<@`).

```phorm
struct Counter { int hits; }
function record(Counter* c) -> void { ++c.hits; }   // c.hits reads through the pointer

Counter c;
record(c);                  // auto-ref: record gets &c
int[] xs = [10, 20, 30, 40];
int* p = &xs[0];
++@p;                       // the next element: xs[1]
p +=@ 2;                    // two further: xs[3]
p = 99;                     // write through it: xs[3] is 99
```

### Generics

```phorm
function<T> largest(const T[] xs) -> T {
    T best = xs[0];
    for xs : x { if (x > best) { best = x; } }
    return best;
}

int[] ints = [3, 9, 4];
double[] reals = [2.5, 1.5];
print(`{largest(ints)} {largest(reals)}`);   // 9 2.5
```

### User-defined operators

```phorm
struct Vec2 { double x; double y; }
operator + (Vec2 a, Vec2 b) -> Vec2 { return Vec2{a.x + b.x, a.y + b.y}; }
operator += (Vec2* a, Vec2 b) -> void { a.x += b.x; a.y += b.y; }

Vec2 v = Vec2{1.0, 2.0} + Vec2{3.0, 4.0};
v += Vec2{0.5, 0.5};        // auto-ref passes &v: v is {4.5, 6.5}
```

### Enums and switch instead of class hierarchies

Phorm has no classes. A value that is one of several kinds is an enum whose variants carry
their own data, and an operation on it is a function with one `switch`. The values sit in an
array by value, with no allocation each, and a new variant makes every `switch` that misses it
a compile error. `scripts/shapes_showcase.phorm` is the whole example, five shapes animated in a
window.

```phorm
struct Size { double w; double h; }
enum Shape : u8 { circle(double), rect(Size) }

function area(Shape s) -> double {
    switch (s) {
        case Shape::circle(r): return 3.14159 * r * r;
        case Shape::rect(sz): return sz.w * sz.h;
    }
}
```

### Strings and containers from a library

`string`, arrays, hash and ordered maps and sets, deques and more are ordinary Phorm modules,
not built into the compiler. `std` is an aggregate: `import std;` brings in all of them, and a
program can import just the ones it uses instead. String interpolation is a library macro too.

```phorm
import string;   // or `import std;`, which brings in every container module at once
import umap;

umap<string, int> counts;
for split("the cat and the hat", ' ') : word {
    ++*get(counts, string(word));   // get inserts 0 for a word not seen yet
}
for counts : word, n { print(`{word}: {n}`); }   // the: 2, cat: 1, hat: 1, and: 1
```

### Any code can run at compile time

A `#run` block is ordinary Phorm, executed while the program compiles, with the whole language
and standard library available, file I/O included; its result is a constant in the program.
A macro is a Phorm function that returns code: `quote { ... }` writes it, `$x` splices a piece
in, and `#graft` puts the result where it is written. Decorators are macros that read the
declaration under them (a struct's fields, a function's parameters) and write new ones, as
`@json` writes a struct's JSON reader and writer. Names a macro introduces are hygienic.

```phorm
const u64[] PRIMES = #run {     // the program holds only the finished table
    u64[] found;
    for 2..200 : n {
        bool prime = true;
        for found : p { if (n % p == 0) { prime = false; } }
        if (prime) { push(found, u64(n)); }
    }
    return found;
};

// x * x * ... * x, n factors, built while the program compiles
function power(Syntax x, int n) -> Syntax {
    Syntax e = x;
    for 1..n : _ { e = quote { $e * $x }; }
    return e;
}
double r = 1.5;
double v = #graft power(quote { r }, 4);   // compiles to r * r * r * r: 5.0625
```

String interpolation, the regex literal and `@json` are built this way. Macros that read a
struct's fields, hygiene, and writing your own literal syntax:
[docs/compile_time.md](docs/compile_time.md).

### Traits and compile-time assertions

A program defines its own traits, attaches them to types, and queries them at compile time.

```phorm
#trait "Shape";
struct Circle { double r; }
#addTrait Circle "Shape";

function<T> area(T s) -> double {
    #assert(hasTrait<T>("Shape"), "area() needs a Shape");
    return 3.14159 * s.r * s.r;
}
```

### Conditional compilation

An `#if` chooses between declarations, or between parts of one: the C interop example below
picks its library inline.

```phorm
#if (PLATFORM == "Windows")
const char* CONFIG_DIR = "AppData/Roaming";
#else
const char* CONFIG_DIR = ".config";
#endif
```

### Errors as values

A function that can fail returns `Result<E, T>`, and `!` hands an error on to the caller. There
are no exceptions. A call whose `Result` nothing uses is a warning; `must(...)` takes the value
where an error cannot happen, and stops the program with the error if it does.

```phorm
function parse_port(const string s) -> Result<string, int> {
    int n = 0;
    if (!parse_int(s, &n) || n > 65535) { return Result<string, int>::error(`bad port: {s}`); }
    return Result<string, int>::ok(n);
}
function next_port(const string s) -> Result<string, int> {
    return Result<string, int>::ok(parse_port(s)! + 1);   // "80x": the error "bad port: 80x"
}
```

### Threads, locks and parallel loops

The classic primitives: threads, mutexes and lock guards, condition variables, spin locks,
run-once, atomics with explicit fences, and parallel loops.

```phorm
import thread;

i64 total = 0;
i64* tp = &total;           // a closure captures copies: share state through a pointer
parallel(1000, closure(i64 i) -> void { atomic_fetch_add_at(tp, i); });
Mutex m;
Mutex* mp = &m;
Thread t = spawn_thread(closure() -> void { LockGuard g = mp; *tp += 1; });
join(t.ok);                 // total is 499501
```

### Actors

Actors with mailboxes, on an M:N scheduler with preemption. I/O inside an actor yields the
actor instead of blocking its thread. Actors share one heap, as threads do, and a global is not
synchronised between them: state two actors change goes behind a mutex or uses atomics.

```phorm
actor summer(int count) receives int {
    int total = 0;
    for 0..count : _ { total += receive(); }
    print(`received {total}`);
}

actor<summer>* a = spawn(summer, 3);
send(a, 1); send(a, 2); send(a, 3);
wait_for_actor(a, -1);      // "received 6"
```

### Coroutines and generators

```phorm
coroutine fib(int n) -> u64 {
    u64 a = 0;
    u64 b = 1;
    for 0..n : _ { yield a; u64 next = a + b; a = b; b = next; }
}

for fib(10) : x { print(`{x}`); }   // 0 1 1 2 3 5 8 13 21 34
```

### C interop

Extern functions come from DLLs and shared libraries; a Phorm module can also be built as a
shared library with a C header, for C to call.

```phorm
#from #if (PLATFORM == "Windows") "ucrtbase" #else "libc.so.6" #endif {
    extern function strlen(const char* s) -> size_t as c_strlen;
}

print(`{c_strlen("hello")}`);   // 5
```

Executables, C libraries and static libraries, what they link, and their sizes and start-up
against C and Rust: [docs/aot.md](docs/aot.md).

### Its own backend

The same optimizer and x86-64 encoder serve the JIT, ahead-of-time executables and libraries,
and the interpreter runs the same IR (`PHORM_JIT=0`). `phorm -O2 --flag dump-code=asm file.phorm`
prints the machine code a program compiles to; how it compares with clang, gcc and MSVC is in
[docs/codegen.md](docs/codegen.md).

## Spotlights

Each page takes one part in depth, with the machine code or the measurements behind it, on a
Linux machine (AMD Ryzen 9 9950X) and a Windows one (Intel Core i7-12650H; for regular
expressions, an Intel Core Ultra X7 358H).

| Page | What it shows | The headline |
|---|---|---|
| [Memory safety](docs/memory_safety.md) | Each check with its real error message, the runtime's allocation tracker, and a table of what is not checked | Pointer errors caught with no annotations; the gaps listed |
| [Macros and syntax from libraries](docs/compile_time.md) | `quote`, splices and `#graft`; a decorator that reads a struct's fields; hygiene; interpolation, regex and map literals as library code; a new literal in twenty lines | The compiler knows no library type |
| [Code quality](docs/codegen.md) | Phorm against clang, gcc and MSVC on 106 kernels, scalar against scalar, losses first | Ahead of clang on 49-64 kernels, behind on 5-13 |
| [Actors](docs/actors.md) | Preemption, per-spawn stacks checked at compile time, enum messages; against tokio | Longest wait for a turn 11 us against tokio's 979 us; a tokio task is ten times smaller |
| [Regular expressions](docs/regex.md) | A non-backtracking Unicode engine written in Phorm, in rebar against Rust's `regex` | Geometric mean 1.01 to Rust's 1.74 over 52 benchmarks on Linux (1.00 fastest) |
| [Web servers and WebSockets](docs/web.md) | HTTP/1.1, WebSockets (Autobahn passed in full), HTTPS; against Rust, Node.js, Python and nginx | Level with hand-written Rust over HTTP; latency percentiles |
| [Vectorization](docs/vectorization.md) | A loop before and after, AVX2 and AVX-512, `exp` and `log` that widen | `exp` on floats 5x faster at 256 bits, 9x at 512 (Linux) |
| [Parallel compilation](docs/parallel_compilation.md) | Modules and functions compiled on one work-stealing pool, byte-identical at any thread count | A cold Linux build of `std` and `ast` at `-O2` took 4,084 ms on one thread and 725 ms on eight (5.6x) |
| [Executables and libraries](docs/aot.md) | `--aot` executables, C libraries with a generated header; sizes and start-up against C and Rust | A two-function C library in 2.5 KB (Windows); a heavier hello program, stated |

## Language reference

The language reference is
[a PDF with each release](https://github.com/versed-tech/PhormLang/releases/latest/download/phorm-reference.pdf);
its source is in `reference/` (LaTeX; build it with `pdflatex phorm-reference.tex`, twice for the
table of contents).

## Building

**Windows:** Visual Studio 2026 with the C++ workload (toolset v145).

```
MSBuild PhormLang.sln -p:Configuration=Release -p:Platform=x64
```

Without Visual Studio, GCC or Clang for MinGW-w64 build it through CMake and Ninja. GCC must be
a build with MCF threads (WinLibs has one); builds with POSIX threads free thread-local storage
before its destructors run, which the runtime cannot work with. Clang is LLVM's, targeting
`x86_64-w64-windows-gnu` against the same MinGW-w64 headers and libraries, and linking with lld.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=g++
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++ \
      -DCMAKE_CXX_COMPILER_TARGET=x86_64-w64-windows-gnu -DCMAKE_LINKER_TYPE=LLD
cmake --build build --target phorm conphorm
```

**Linux:** CMake and a C++20 compiler.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --target phorm conphorm -j
```

The programs land in `x64/Release` for the Visual Studio build and in `build` for a CMake one;
the commands below assume that directory is on your `PATH`.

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
