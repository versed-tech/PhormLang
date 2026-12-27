# Parallel compilation

## How long does it take?

**94 ms from scratch, 14 ms with the modules cached.** That's the time to compile a program
importing `std` and `ast` on a Ryzen 9 9950X. The cold build used eight threads at `-O0`.
The cached build ran on one thread. At `-O2`, eight threads cut the cold
build from 4.08 seconds to 725 ms.

These are the medians of seven compile-only runs (`--norun`) in milliseconds. Cold runs
rebuild all 43 modules. Cached runs load their `.pmod` files. The default `-O0` build uses
linear scan for register allocation. The last two rows substitute the SSA allocator
used at `-O2`. The parallelism figure divides CPU time by wall time.

| | Linux box (Ryzen 9 9950X) | Windows box (Core i7-12650H) |
|---|---|---|
| every module cached, 1 thread | 14 | 38 |
| `-O0`, from nothing, 8 threads | 94 (3.7x) | 234 (3.4x) |
| `-O0` (its default, linear-scan register allocator), from nothing, 1 thread | 351 | 801 |
| `-O2`, from nothing, 8 threads | 725 (5.6x; parallel 6.09) | 1508 (4.3x; parallel 6.07) |
| `-O2`, from nothing, 1 thread | 4084 | 6481 |
| `-O0` with the `-O2` register allocator, 8 threads | 184 (3.8x) | 373 (3.6x) |
| `-O0` with the `-O2` register allocator, 1 thread | 700 | 1346 |

The Linux column is commit 5c5ce67 on eight cores of an otherwise idle machine (CPUs 8-15
and their SMT siblings). The Windows column was measured earlier, at 464b900.

The input was `import std; import ast;` with an empty `main`. These are compile times.
They exclude running the program. The cached row measures an unchanged module graph.
An edit that changes a widely used interface can cost close to a cold build.

## Where does the parallelism come from?

**You can keep a large module in one file.** Suppose three workers finish small modules
while a fourth is still compiling a large one. If a module is the smallest unit of work,
three workers have to wait. Phorm lets them take individual functions from the large
module as soon as its front end and imported backend facts are ready.

```text
Illustrative schedule, time runs left to right

One task per module                    Phorm, tasks within modules too
T0  [large front end][all functions]   T0  [large front end][f1][f5]
T1  [small module]                     T1  [small module]   [f2][f6]
T2  [small module]                     T2  [small module]   [f3][f7]
T3  [small module]                     T3  [small module]   [f4][f8]
```

Go arrived at a similar division of work. Its [build tool](https://go.dev/src/cmd/go/internal/work/exec.go)
schedules independent packages and its [compiler](https://go.dev/src/cmd/compile/internal/gc/compile.go)
distributes functions among backend workers. Phorm puts both levels on one pool inside the
compiler. Parallel compilation is on by default.

### The module graph

Before compiling anything, the compiler reads the `import` lines of the program and of every
module they reach, and builds the dependency graph from them. A circular import is an error
at this point. No module is compiled yet; only the import lines are read.

Each module keeps a count of the dependencies it is still waiting for. The modules with
none, the leaves, start first. When a module is ready (see below), each module that imports
it lowers its count, and any that reach zero start. The schedule is therefore not a fixed
order: a module starts the moment the last module it imports is ready.

### When can an importer start?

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

### One pool for modules, functions and the JIT

Module stages and functions wait in one shared queue, ordered by how much work waits behind
each: a function's rank is its own instructions plus the longest chain of its callers and of
the modules importing its module. A free thread takes the highest. A pass that splits its own
work uses the thread's deque of tasks (a Chase-Lev deque): the thread pushes and pops at one
end, and an idle thread steals from the other end of someone else's.

A thread that waits for tasks it started does not sleep. It runs other tasks, its own first,
then stolen ones, until the tasks it waits for are done. This is what keeps nested
fan-out cheap: a module's task that splits into per-function tasks keeps working instead of
holding a thread idle.

A `#run` block can need a function body from an imported module whose interface is already
available but whose backend is still running. While waiting for that module's backend to
finish, the worker runs other ready tasks. Even with one thread, it can run the imported
module's final tasks itself. This wait cannot form a cycle because the imported module
doesn't wait for its importer.

Each thread also owns a bump allocator for a task's scratch memory, reset per task, so
short-lived allocations in the optimizer do not contend on the heap.

The pool exists only while something is compiling: the first compile creates its threads
and the last one to finish stops them, so a program never runs beside idle compiler threads.

When a program runs just in time, turning each function's IR into machine code is also a
task per function on the same pool.

See the [module scheduler](../transphorm/parallel_compiler.cpp) and
[work-stealing pool](../transphorm/work_stealing_pool.cpp).

## Watch the compiler work

[Explore six recorded builds](https://versed.tech/phormlang/#s-parallel). Each row is a
thread. Hover or tap a bar, or use the slider and arrow keys to inspect individual tasks.
Each view has its own time scale.

* **One module.** The array view isolates 284 backend tasks from the first recording.
  All eight threads worked on that one module. The clock starts at its first backend task.
* **One versus eight threads.** Compare the cold `std` and `ast` runs at `-O0`, then
  switch to eight threads at `-O2` to see the extra work in the backend.
* **Cold versus cached.** Try both the import example and [the GL widget demo](../scripts/ui_gl_demo.phorm).
  With the demo's imports cached, the compiler still distributes hundreds of function
  tasks from the application and its specializations across the pool.

The recordings are single runs on the same machine, cores and build as the table's Linux
column: 43 modules for the import example and 85 for the demo. The table's figures are
medians of seven runs, so a recording's length can differ from its row by several percent.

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

## What makes this difficult?

### Shared state

* **Each module has its own registries.** The type registry and the registry of functions
  and operators belong to one module's compile, not to the process. Two modules compiling at
  once are touching different tables.
* **Names are interned in a lock-free table**, shared by every thread.
* **Compile-time code runs per thread.** A `#run` block or a macro runs in an interpreter
  built for that evaluation, over the module's own registries, and the little ambient state
  it needs is thread-local.

### A macro can need a function before its module finishes

A module's compile-time code can call into another module, or need a generic instantiated,
whose code is a task that has not run yet. The task is keyed, so the thread that needs it
does not wait for the pool to reach it: it takes that task (and the other tasks of its call
graph) and runs them on the spot, then carries on.

The [specialization test](../scripts/selftests/specstore_selftest.phorm) forces the issue.
It holds back the final stage of `ss_box` until `ss_comptime` has run its front end.
The compile-time call must work even under that ordering.

### Which edits can reuse the cache?

The `.pmod` files are a cache. When a module becomes ready, the scheduler decides whether to
load it or recompile it:

* its own source or the compiler changed: recompile;
* the **interface** of a module it imports changed: recompile;
* otherwise, load the `.pmod`, even if a module it imports was recompiled.

The last rule is what keeps an edit cheap. Changing the body of a function changes that
module's code but not its interface, so the modules above it are loaded, not recompiled.
This is decided per module as the schedule reaches it, because whether an import's interface
changed is known only once that import has published. A generic body or macro is different:
importers compile it themselves, so it is part of the interface, and changing it recompiles
them. And if a cached importer used
facts computed by a dependency's backend, the scheduler defers that cache decision until
those facts are final. Treating unfinished facts as absent would trigger needless rebuilds.

## How do we check that scheduling preserves the output?

Consider a call to a destructor inserted during drop elaboration. It was missing from
the original call graph. If register allocation used whichever information happened to
be available, one run could assume the full set of registers the calling convention
allows the destructor to overwrite. Another could use the smaller set the compiled
destructor actually overwrites. Both programs could return the right answer and still
contain different instructions. The [thread-count regression](../scripts/selftests/program_determinism_threads_selftest.phorm)
checks the generated code and function placement for this case.

Threads finish in a different order on every run, so any part of the compiler that walks a
collection the threads filled (the module's functions, its globals, a hash map) sorts it by
name before writing or numbering anything. A module's `.pmod`, and the hash of its interface
the cache decides by, are then independent of worker completion order.

This is checked by compiling the standard library and a large module once on one thread and
then repeatedly on eight, with the pool's torture mode on (it shrinks the deques and yields
at the points where threads race), and comparing every compiled module byte for byte. The
self-tests that do it are `scripts/selftests/program_determinism_selftest.phorm` (modules),
`program_determinism_threads_selftest.phorm` (across thread counts) and
`program_determinism_image_selftest.phorm` (executables built ahead of time).

The [pool tests](../conphorm/test_work_stealing.cpp) separately exercise nested joins,
deque growth, contention and exactly-once execution.

## Where does scaling stop?

At `-O2` the backend (optimization and code generation) is most of the work, and it spreads across
the threads; the front end (parsing, type checking and generating IR, about 300 ms here on the
Linux box at `-O2`, 150 ms at `-O0`) runs largely in module order. Code run at compile time
(`#run`, literal handlers) takes 7-11 ms of the Linux box's 700 ms `-O0` compile with the SSA
allocator.

At eight threads the default development build finishes sooner than the optimized build
but gets a smaller speedup. It spends less time on the independent work. A single expensive
function can also leave one worker busy after the others finish. The timeline shows whether
that happens in your program.

### Controls

| | |
|---|---|
| `--flag parallel-threads=N` (or `PHORM_PARALLEL_THREADS=N`) | Threads taking part, the main thread included. The default is one per physical core the process may run on, leaving out the low-power cores some laptops keep outside the shared level 3 cache; `1` compiles on the main thread alone. |
| `--flag compile-timings=1` | Wall time, CPU time and the parallelism achieved, with the largest functions. |
| `--flag timings-dump=FILE` | Every task's record as JSON, for `scripts/gantt.phorm` (above). |
| `--flag dump-dag=1` | The module graph: each module's imports and level, and the longest chain against the widest level. |
| `--flag recompile-reason=1` | Why each module was recompiled instead of loaded. |
| `--flag rank-jobs=0` | By default a free thread takes, of every task ready to run, functions as well as module stages, the one with the longest chain of work behind it. This turns that off: each thread takes its own newest task, then steals. The compiled modules are the same bytes either way. |
| `--flag critpath-sched=1` | With `rank-jobs=0`: of the modules ready to start, start first the one with the longest chain of dependents behind it, instead of taking them in the order they became ready. Off by default. |

The parallelism a program's compile can reach depends on its graph: a long chain of modules,
each importing the last, compiles mostly in order however many threads there are, while the
per-function work inside each module still spreads across all of them.
