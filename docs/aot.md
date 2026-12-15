# Executables and libraries

`phorm prog.phorm` compiles a program just in time and runs it. The same code can be compiled
ahead of time into a file that runs without the compiler: an executable, a shared library that C
(or anything with a C foreign-function interface) can call, or a static library for other Phorm
programs.

```
phorm -O2 --aot prog.phorm -o prog.exe          # Windows
phorm -O2 --aot prog.phorm -o prog              # Linux
phorm -O2 --aot-shared geom.phorm -o geom.dll   # a library and geom.h, for C callers
phorm -O2 --aot-static geom.phorm -o geom.lib   # a library for --aot Phorm programs
```

The code in the file is the code a run inside the compiler executes, from the same pipeline; what
differs is where it lands and what runtime comes with it. Building one needs the platform's linker:
MSVC's `link.exe` on Windows (found on `PATH` or through the Visual Studio installation), `cc` on
Linux.

## What an executable carries

An executable links the Phorm runtime and the C runtime statically, and only the parts its code
reaches: a program that never spawns an actor carries no scheduler, one that never calls an
`extern` function carries no library loader, and the allocation tracker is linked only when asked
(`--flag aot-track-allocs=1`). It imports only system libraries. `extern` functions are bound when
the program starts, from the library their `#from` names.

## A library for C

`--aot-shared` writes a shared library whose entry points are the module's `export`ed functions,
each under its own name, and a C header declaring them, with static assertions that the C compiler
lays out each struct as Phorm did. Exported functions take and return C types: integers, `float`,
`double`, `bool`, `char`, pointers, and structs of those without a destructor. Any C thread may call
an export.

A module whose code calls nothing outside itself compiles to a library with no Phorm runtime at
all, and when nothing else is left undefined, no C runtime either: each export is the function
itself. `bench/aot_size/arith.phorm` is two such functions:

```phorm
export function add(i64 a, i64 b) -> i64 { return a + b; }

export function dot3(const double* a, const double* b) -> double {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
```

## C libraries for Phorm

Calls the other way take no glue library. An `extern` function is declared in a `#from` block
naming its library, and called through a marshalling stub the compiler emits itself (no libffi).
The `bindgen` module writes that block from a C header: structs, enums, constants, typedefs and
functions, with their comments.

```phorm
#from #if (PLATFORM == "Windows") "ucrtbase" #else "libc.so.6" #endif {
    extern function strlen(const char* s) -> size_t as c_strlen;
}
```

## Sizes and start-up

`bench/aot_size.phorm` builds a hello program in Phorm, C and Rust, each with its language's plain
release build and nothing else (no size flags), and times its start-to-exit, the fastest of 30
runs. It also builds the two-function library above with `phorm --aot-shared` and the same
functions in C.

**Windows box** (Intel Core i7-12650H): Phorm `-O2 --aot`, C with MSVC `cl /O2`, Rust with
`rustc -C opt-level=2`.

| hello | size | start-up |
|---|---|---|
| Phorm | 405.0 KB | 7.28 ms |
| C (MSVC) | 108.5 KB | 5.14 ms |
| Rust | 127.0 KB | 5.19 ms |

| two-function library | size |
|---|---|
| Phorm (`--aot-shared`) | 2.5 KB |
| C (MSVC `cl /O2 /LD`) | 101.0 KB |

**Linux box** (AMD Ryzen 9 9950X): Phorm `-O2 --aot`, C with `cc -O2`, Rust as above. An ELF
release build keeps its symbols, and Phorm and Rust link their runtimes (and on Linux, C++'s)
statically, so the stripped size (`strip`) is shown beside it.

| hello | size | stripped | start-up |
|---|---|---|---|
| Phorm | 4504.9 KB | 770.2 KB | 2.85 ms |
| C (cc) | 15.6 KB | 14.1 KB | 2.82 ms |
| Rust | 4386.9 KB | 329.3 KB | 2.82 ms |

| two-function library | size |
|---|---|
| Phorm (`--aot-shared`) | 13.1 KB |
| C (`cc -O2 -shared -fPIC`) | 14.8 KB |

The hello programs show where Phorm is heavier: its executable is about four times C's on
Windows and twice Rust's stripped on Linux, and on Windows it starts about 2 ms later; on Linux all
three start in the same time. The executable links the Phorm runtime's start-up and exit path and
the C++ runtime beneath it; how much of the size each part accounts for has not been broken down
yet. A library of plain code has none of it, and there Phorm's is the smallest.

## Limits

- A program that calls the compiler at run time (the `compile` natives, reflection at run time)
  cannot be built ahead of time; the compiler refuses it by name. Code that runs at compile time
  (`#run`, literal handlers, decorators) is fine.
- Building needs the platform linker installed (`link.exe` or `cc`).
- A shared library's exports take C types only; a static library is how Phorm modules share code.

## Seeing what was linked

| | |
|---|---|
| `--flag aot-track-allocs=1` | Links the allocation tracker into the executable (leak and double-free reports). |
| `--subsystem windows` | A Windows program that opens no console. |
| `--flag linker=<path>`, `--flag linker-args="..."` | Another linker, or extra arguments to it. |
| `bench/aot_size.phorm` | The tables above. |
