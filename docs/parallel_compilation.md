# Parallel compilation

Phorm compiles in parallel at two levels:

* **across modules:** the modules a program imports are compiled at the same time when they
  don't depend on each other, and a module's dependents start as soon as its interface exists;
* **within a module:** each function's optimization, register allocation and code generation
  is a task of its own.

Both levels share one work-stealing thread pool. Parallel compilation is always on, and it
always gives the same output: every compiled module is byte-for-byte the same whatever the
thread count or the order the threads happened to finish in.

The code is in `transphorm/parallel_compiler.{h,cpp}` (the scheduler) and
`transphorm/work_stealing_pool.{h,cpp}` (the pool).

## The module graph

Before compiling anything, the compiler reads the `import` lines of the program and of every
module they reach, and builds the dependency graph from them. A circular import is an error
at this point. No module is compiled yet; only the import lines are read.

Each module keeps a count of the dependencies it is still waiting for. The modules with
none, the leaves, start first. When a module is ready (see below), each module that imports
it lowers its count, and any that reach zero start. The schedule is therefore not a fixed
order: a module starts the moment the last module it imports is ready.

## One module's compile

A module's compile is a short chain of tasks on the pool:

1. **Front end:** parsing, type checking (with the macros and compile-time code that run
   during it) and generating IR.
2. **Whole-module analysis:** the facts that need all of the module's functions at once, such
   as which functions may suspend a coroutine or actor.
3. **Backend, one task per function:** the SSA optimizer, register allocation and the
   lowerings. These run in parallel with each other and with everything else on the pool.
4. **Interface published:** as soon as the per-function tasks are queued, the module's
   interface (its exported types, functions, generics and macros) is made available, and
   the modules waiting on it start their front ends. A dependent's front end therefore runs
   while this module's backend is still running.
5. **Tail:** when the last of its function tasks finishes, the module's remaining
   whole-module work runs (the generated glue such as copy constructors and destructors),
   and the module is written to its `.pmod` file, the compiled form the next compile loads.

A dependent's front end needs only its dependencies' interfaces, but its backend uses facts
its dependencies' backends worked out. So a module's backend starts only when its own front
end is done and every module it imports has run its tail. That is an edge in the schedule,
not a wait: nothing blocks a thread for it.

## The pool

The pool has one deque of tasks per thread (a Chase-Lev deque): a thread pushes and pops its
own tasks at one end, and an idle thread steals from the other end of someone else's.

A thread that waits for tasks it started does not sleep. It runs other tasks, its own first,
then stolen ones, until the tasks it waits for are done. This is what keeps nested
fan-out cheap: a module's task that splits into per-function tasks keeps working instead of
holding a thread idle.

It also cannot deadlock. A module is started only when the modules it needs are ready, so a
module's task never waits on another module's task. The only waits inside the pool are a
task waiting for the tasks it started itself, and a waiting thread always makes progress on
available work.

Each thread also owns a bump allocator for a task's scratch memory, reset per task, so
short-lived allocations in the optimizer do not contend on the heap.

The pool exists only while something is compiling: the first compile creates its threads
and the last one to finish stops them, so a program never runs beside idle compiler threads.

## Why the threads do not get in each other's way

* **Each module has its own registries.** The type registry and the registry of functions
  and operators belong to one module's compile, not to the process. Two modules compiling at
  once are touching different tables.
* **Names are interned in a lock-free table**, shared by every thread.
* **Compile-time code runs per thread.** A `#run` block or a macro runs in an interpreter
  built for that evaluation, over the module's own registries, and the little ambient state
  it needs is thread-local.

## Compile-time code that needs compiled code

A module's compile-time code can call into another module, or need a generic instantiated,
whose code is a task that has not run yet. The task is keyed, so the thread that needs it
does not wait for the pool to reach it: it takes that task (and the other tasks of its call
graph) and runs them on the spot, then carries on.

## Not recompiling what has not changed

The `.pmod` files are a cache. When a module becomes ready, the scheduler decides whether to
load it or recompile it:

* its own source or the compiler changed: recompile;
* the **interface** of a module it imports changed: recompile;
* otherwise, load the `.pmod`, even if a module it imports was recompiled.

The last rule is what keeps an edit cheap. Changing the body of a function changes that
module's code but not its interface, so the modules above it are loaded, not recompiled.
This is decided per module as the schedule reaches it, because whether an import's interface
changed is known only once that import has published.

## The same output whatever the thread count

Threads finish in a different order on every run, so any part of the compiler that walks a
collection the threads filled (the module's functions, its globals, a hash map) sorts it by
name before writing or numbering anything. A module's `.pmod`, and the hash of its interface
the cache decides by, are then a function of the source alone.

This is checked by compiling the standard library and a large module once on one thread and
then repeatedly on eight, with the pool's torture mode on (it shrinks the deques and yields
at the points where threads race), and comparing every compiled module byte for byte. The
self-tests that do it are `scripts/selftests/program_determinism_selftest.phorm` (modules),
`program_determinism_threads_selftest.phorm` (across thread counts) and
`program_determinism_image_selftest.phorm` (executables built ahead of time).

## How long it takes

A program that imports the standard library and the `ast` module (42 modules, compiled from
nothing, or loaded from their cached `.pmod` files), compile only (`--norun`), on one thread and on
eight. Median of 7 runs, milliseconds; "parallel" is CPU time over wall time.

| | Linux box (Ryzen 9 9950X) | Windows box (Core i7-12650H) |
|---|---|---|
| `-O2`, from nothing, 1 thread | 4155 | 6481 |
| `-O2`, from nothing, 8 threads | 762 (5.5x; parallel 5.96) | 1508 (4.3x; parallel 6.07) |
| `-O0` (its default, linear-scan register allocator), from nothing, 1 thread | 359 | 801 |
| `-O0`, from nothing, 8 threads | 94 (3.8x) | 234 (3.4x) |
| `-O0` with the `-O2` register allocator, 1 thread | 712 | 1346 |
| `-O0` with the `-O2` register allocator, 8 threads | 192 (3.7x) | 373 (3.6x) |
| every module cached, 1 thread | 15 | 38 |

At `-O2` the backend (optimization and code generation) is most of the work, and it spreads across
the threads; the front end (parsing and type checking, about 150 ms here on the Linux box) runs
largely in module order. Code run at compile time (`#run`, literal handlers) takes 7-11 ms of
the Linux box's 712 ms `-O0` compile. The program is two lines, `import std; import ast;` with an empty
`main`, timed with `--flag compile-timings=1`.

## The JIT

When a program runs just in time, turning each function's IR into machine code is also a
task per function on the same pool.

## Seeing it: a timeline of one compile

The compiler records every task it runs (which thread, when it started and ended, its kind,
module and function). `scripts/gantt.phorm` draws those records as a Gantt chart, one row per
thread:

```
phorm --norun --flag timings-dump=trace/gantt.json program.phorm
phorm scripts/gantt.phorm --title "Cold compile of program.phorm"
```

Both run from the repository root, with `PHORM_MODULES_PATH` naming `scripts/modules`. The
second writes `trace/gantt.html`, a self-contained page: open it in a browser and hover over a
bar for its kind, module, function and duration. `--in` and `--out` name other files for the
records and the page, and `--help` lists the options. Add `PHORM_FORCE_RECOMPILE=1` to the first
command to time a cold compile, since otherwise unchanged modules are loaded from their
`.pmod` files and barely appear. Leaving out `--norun` also records the JIT turning each
function into machine code before the program runs.

![A cold compile of import std; import ast; on 8 threads](images/compile_gantt.png)

A cold compile of `import std; import ast;` (the standard library and the largest module, 42
modules in all) on 8 threads of an Intel Core Ultra X7 358H laptop. t0 is the main thread.
Green bars are front ends, blue are per-function backend tasks, orange is writing `.pmod`
files. The gaps are threads with nothing to run, which mostly happens when the modules that
remain are waiting on a module still being compiled.

## Controls

| | |
|---|---|
| `--flag parallel-threads=N` (or `PHORM_PARALLEL_THREADS=N`) | Threads taking part, the main thread included. The default is half the hardware threads; `1` compiles on the main thread alone. |
| `--flag compile-timings=1` | Wall time, CPU time and the parallelism achieved, with the largest functions. |
| `--flag timings-dump=FILE` | Every task's record as JSON, for `scripts/gantt.phorm` (above). |
| `--flag dump-dag=1` | The module graph: each module's imports and level, and the longest chain against the widest level. |
| `--flag recompile-reason=1` | Why each module was recompiled instead of loaded. |
| `--flag critpath-sched=1` | Of the modules ready to start, start first the one with the longest chain of dependents behind it, instead of taking them in the order they became ready. Off by default. |

The parallelism a program's compile can reach depends on its graph: a long chain of modules,
each importing the last, compiles mostly in order however many threads there are, while the
per-function work inside each module still spreads across all of them.
