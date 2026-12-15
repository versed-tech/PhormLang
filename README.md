# Phorm

Phorm is a systems programming language without a garbage collector: values are destroyed
deterministically (RAII), and the compiler checks that no pointer or view is read after what it
points into has been destroyed or reallocated, with no lifetime annotations. It compiles to
x86-64 machine code, either just in time or ahead of time to an executable, and also has an
interpreter.

```phorm
import std;

function main() -> int {
    string name = "world";
    print(`Hello, {name}!`);
    return 0;
}
```

## Status

Phorm is pre-1.0: the language and the standard library still change. It runs on x86-64,
on Windows and Linux.

## Using a release

Releases for Windows and Linux are on the
[releases page](https://github.com/versed-tech/PhormLang/releases). Unpack the archive and run
`bin/phorm` (`bin\phorm.exe` on Windows): it finds the standard library in `lib/` beside it, so
`PHORM_MODULES_PATH` is not needed. `doc/` holds the language reference and `editors/` the
VS Code extension.

```
bin/phorm -O2 hello.phorm                  # compile just in time and run
bin/phorm -O2 --aot hello.phorm -o hello   # an executable (-o hello.exe on Windows)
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
out of scope, or after a call that may free or move that value's storage. Which calls may do so
is inferred from their bodies; nothing is annotated.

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
```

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
    const string w = word;
    int* n = get(counts, w);
    if (n !=@ null) { ++*n; } else { set(counts, w, 1); }
}
for counts : word, n { print(`{word}: {n}`); }   // the: 2, cat: 1, hat: 1, and: 1
```

### Any code can run at compile time

A `#run` block is ordinary Phorm, executed while the program compiles, with the whole language
and standard library available, file I/O included; its result is a constant in the program.
`#insert` turns a compile-time string into code, and macros are Phorm functions the compiler
runs.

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
```

String interpolation, the regex literal and `@json` are built this way; how, and how to write
your own literal syntax: [docs/compile_time.md](docs/compile_time.md).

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

An SSA optimizer with loop and SLP vectorization (AVX2 and AVX-512), and an x86-64 encoder
written for it, used by the JIT and by ahead-of-time compilation to an executable. No LLVM:
`bench/native.phorm` times its code kernel by kernel against the same kernels in C++ compiled
by MSVC, clang and gcc. On 106 kernels, scalar against scalar, Phorm's code is faster than
clang's on 49-64 and slower on 5-13, depending on the machine; every row, the losses named:
[docs/codegen.md](docs/codegen.md).

## Spotlights

Pages that go into one part in depth, with the machine code or the measurements behind it.

### Memory safety

What the compiler refuses (a view of a temporary or of a variable gone out of scope, a pointer
read after a call that may have reallocated what it points into, a use after a move), each with
its real error message; what the runtime's allocation tracker reports; and a table of what is
not checked: [docs/memory_safety.md](docs/memory_safety.md).

### Syntax from libraries

String interpolation, the regex literal (whose pattern is parsed while the program compiles),
map literals and comprehensions are library functions the compiler runs, through `#literal`.
The page writes a new literal in twenty lines, and shows `@json` and `@memoize` with what
`--expand-macros` says they wrote: [docs/compile_time.md](docs/compile_time.md).

### Actors

Preemptive actors against Rust's tokio on two machines: under CPU-bound load the largest gap
between an actor's turns is 11 us on Linux against tokio's 979 us, and a tokio task costs a tenth
of the memory; the shared-heap caveat, both sides' wins and the limits:
[docs/actors.md](docs/actors.md).

### Code quality

Phorm's code against gcc, clang and MSVC, kernel by kernel, scalar against scalar, on both
machines, the kernels where Phorm is behind listed first: [docs/codegen.md](docs/codegen.md).

### Executables and libraries

`--aot` executables, C-callable shared libraries with a generated header, and their sizes and
start-up against C and Rust, the heavier hello program included: [docs/aot.md](docs/aot.md).

### Regular expressions

A non-backtracking engine written in Phorm, Unicode by default, raced against Rust's `regex`
crate in rebar, the benchmark that crate is measured with: across rebar's 52 curated benchmarks
its geometric-mean speed ratio is 1.03 to Rust's 1.49 (1.00 is fastest everywhere), with every row,
Rust's leads included: [docs/regex.md](docs/regex.md).

### Vectorization

At `-O2` the loop vectorizer turns a loop into one that handles four doubles at a time (eight
with AVX-512, by default on cores with a full 512-bit datapath such as desktop Zen 5), behind a runtime check that its arrays do not overlap, with the scalar loop
kept for that case and for the last few elements. Math functions such as `exp` and `log` are
written so that a loop calling them widens too, branches included. An example, with its
machine code before and after and how to
see what the vectorizer did with your own loop:
[docs/vectorization.md](docs/vectorization.md).

### Parallel compilation

The compiler uses every core it is given, at two levels: modules that don't import each
other compile at the same time, and inside a module each function is optimized and compiled
as a task of its own, all on one work-stealing thread pool. A module's dependents start once
its interface is ready, while its own functions are still compiling. Editing a function's body
recompiles only its module, not the modules that import it, and the output is byte-for-byte
the same whatever the thread count. A compile's tasks can be drawn as a Gantt chart, one row
per thread. How it works, and how to draw the chart:
[docs/parallel_compilation.md](docs/parallel_compilation.md).

### Web servers and WebSockets

An HTTP/1.1 server with routing, middleware and streamed responses (server-sent events), a
WebSocket server and client, and HTTPS and WSS through the platform's TLS, each connection an
actor. The WebSocket side passes the Autobahn test suite in full. Over HTTP, hand-written Phorm
servers run level with hand-written Rust: on Linux within 2-5% of Rust's thread-per-connection
server, and 10% ahead of tokio at 32 connections; over HTTPS they trail Rust (OpenSSL against
rustls) on Linux and lead it (SChannel) on Windows. The API, and the full comparison against Rust,
Node.js, Python and nginx on two machines: [docs/web.md](docs/web.md).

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
