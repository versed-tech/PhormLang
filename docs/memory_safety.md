# Memory safety: what the compiler checks, and what it does not

Phorm has no garbage collector. Every value is destroyed at a known point, and the compiler
checks the mistakes that point makes possible: reading through a pointer or view after what it
points into is gone, using a value after it was moved away, skipping the initialization of
something that needs destroying. It does this with no lifetime annotations: what a function
does with its arguments is worked out from its body. A tracker in the runtime catches what the
compiler cannot see, such as leaks and double frees of raw allocations.

This is not Rust's guarantee. Array indexing is unchecked by default, raw pointers and their
arithmetic are allowed, and nothing stops two threads or actors writing the same memory. The
[last section](#what-is-not-checked) lists the gaps.

Every error and report below is the compiler's or runtime's own output, from the program above
it.

## Destruction at the end of scope

Values are destroyed when they go out of scope, in reverse order of construction; the compiler
inserts the destructor calls. A struct gets its copy constructor and destructor generated from
its fields, so a struct of strings and arrays copies and frees them with no code. A temporary
lives until the end of the statement that created it, as in C++.

```phorm
struct Buffer { string name; u8* data; }
function Buffer(const char* name, size_t n) -> Buffer {
    Buffer b; b.name = name; b.data =@ alloc(n); return b;
}
destructor Buffer { free(this.data); print(`freed {this.name}`); }

Buffer a = Buffer("a", 1024);
Buffer b = Buffer("b", 4096);   // at the end of the scope: "freed b", then "freed a"
```

Every variable starts zeroed. A scratch buffer that is about to be overwritten can skip that
with `noinit`, but not a value with a destructor, which would run on whatever the memory held:

```phorm
string s = noinit;
```

```
error: 'noinit' cannot be used with type 'string': it has a destructor (or fields that do), which would run on uninitialized memory. Use 'noinit' only for scratch buffers / values you fully assign before reading.
  --> ms_noinit.phorm:4:14
   |
 4 |     string s = noinit;
   |              ^^^^^^^^
```

## Views and pointers into values

A `string_view`, a pointer into an array, or a struct holding either, points into storage some
other value owns. The compiler refuses a **read** through one after that storage can be gone.
Holding such a value is not an error, and neither is destroying it; only reading it is. There
are three ways the storage goes away.

### The value was a temporary

A temporary is destroyed at the end of its statement:

```phorm
import std;

function title() -> string { return "phorm"; }

function main() -> int {
    string_view v = view(title());   // a view of the temporary title() returns
    print(v);
    return 0;
}
```

```
error: `v` points into the `string` returned by `title`, which was destroyed at the end of the statement on line 6
  --> ms_temp.phorm:7:11
   |
 7 |     print(v);
   |           ^
   |
 = help: bind it to a variable first, so it lives as long as `v`

note: the `string` returned by `title` is created here
  --> ms_temp.phorm:6:31
   |
 6 |     string_view v = view(title());   // a view of the temporary title() returns
   |                               ^^
```

### The variable went out of scope

```phorm
import std;

function main() -> int {
    string_view v;
    {
        string s = "scoped";
        v = view(s);
    }
    print(v);
    return 0;
}
```

```
error: `v` points into `s`, which went out of scope at the end of its block
  --> ms_scope.phorm:9:11
   |
 9 |     print(v);
   |           ^
   |
 = help: declare `s` where it lives as long as `v`

note: `s` is declared here
  --> ms_scope.phorm:6:18
   |
 6 |         string s = "scoped";
   |                  ^^^^^^^^
```

Returning a pointer into a local is the same mistake, caught at the `return`:

```phorm
function first(int n) -> int* {
    int[] a = [n, n + 1];
    return at(a, 0);
}
```

```
error: this returns a pointer into `a`, which is destroyed when the function returns
  --> ms_return.phorm:5:5
   |
 5 |     return at(a, 0);
   |     ^^^^^^^^^^^^^^^^
   |
 = help: return an owning value, or take the storage as a parameter
```

Returning the local itself is fine: it moves, and the storage moves with it.

### A call may have freed or moved the storage

An array that grows reallocates; a string that is appended to may replace its buffer. A view
taken before such a call points at freed memory after it:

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
   |
 6 |     push(a, 2);          // may reallocate a's storage
   |          ^
```

```phorm
string s = "abc";
string_view v = view(s);
s += "def";          // may move s's buffer
print(v);
```

```
error: `v` points into the storage of `s`, which the call to `+=` on line 6 may have freed or moved
  --> ms_append.phorm:7:11
```

`push` and `+=` are ordinary library functions: the compiler knows they may reallocate because
it read their bodies, the same way it learns that `view(s)` returns a pointer into `s`. A
function you write is analysed the same way, with nothing to annotate.

When a link in the chain is code the compiler cannot see (an `extern` function, or a call
through a function pointer or closure), it assumes the worst about that call, and reports the
read as a **warning** naming the call rather than an error.

## Moves

`move(x)` hands a value on without copying it and leaves `x` empty. Using `x` afterwards is an
error, on every path the move can reach:

```phorm
import std;

function main() -> int {
    int[] a = [1, 2, 3];
    int[] b = move(a);
    return a[0] + b[0];
}
```

```
error: Use of moved variable 'a'
  --> ms_move.phorm:6:12
   |
 6 |     return a[0] + b[0];
   |            ^
   |
 = help: Value was previously moved. Use clone() if you need to keep a copy.

note: 'a' is moved here
  --> ms_move.phorm:5:20
   |
 5 |     int[] b = move(a);
   |                    ^
```

A move inside a branch that returns does not reach the code after the branch, so moving out on
an early return is fine. A function that takes ownership of an argument declares the parameter
`T&&`; a plain parameter is a borrow and cannot be moved from. A value sent to an actor or handed
to a coroutine changes owner the same way, and the transfer is always written: `send(a,
move(x))` gives `x` up, `send(a, clone(x))` sends a copy, and `send(a, x)` alone is refused.

## The allocation tracker

Raw allocations (`alloc` and `free`) are the programmer's, and the compiler does not follow
them. The runtime does: in an ordinary run, every allocation and free on the Phorm heap is
recorded with the code that made it. A double free stops the program with where the block came
from and who freed it first:

```phorm
u8* p = alloc(64);
free(p);
free(p);
```

```
[TRACK_ALLOCS] phorm_free: double-free of 000001CD800C5180
  the block's last allocation and free:
    alloc (64B) at: main+0x1a
    first free at:  main+0x30
    offending free at: main+0x43
```

A free of a pointer that was never allocated is reported the same way. `--flag dump-allocs=1`
(or `PHORM_DUMP_ALLOCS=1`) lists what is still live when the program ends, after globals are torn
down. This list frees only the head of a three-node list:

```phorm
struct Node { int value; Node* next; }

function prepend(Node* head, int v) -> Node* {
    Node* n = alloc(sizeof<Node>());
    n.value = v;
    n.next =@ head;
    return n;
}

Node* list = null;
for 0..3 : i { list =@ prepend(list, int(i)); }
free(list);          // frees the first node only
```

```
[ALLOC] live=2 allocations, 32 bytes (+1 external, 65536 bytes)
[ALLOC] 2 unique call sites:
  site=000001BCA0000A68 (main+0x48) count=1 bytes=16
  site=000001BCA0000A43 (main+0x23) count=1 bytes=16
```

The external block is the JIT's own code page, kept on purpose. An executable built ahead of
time links the tracker only when asked, with `--flag aot-track-allocs=1`.

What it costs is per allocation. `bench/tracker_cost.phorm` times a million `alloc(64)` + `free`
pairs on one pinned core, best of seven:

| | untracked | tracked |
|---|---|---|
| Linux box (Ryzen 9 9950X) | 0.006 us | 0.070 us |
| Windows box (Core i7-12650H) | 0.013 us | 0.106 us |

About a tenth of a microsecond per allocation and free. Code that does not allocate in its hot
loops pays nothing measurable: hash-map lookups, sorting and string search ran the same with the
tracker on and off (`bench/ab.phorm`, within 0.7%). `--flag track-allocs=0` turns it off for a
run where allocation is the hot path.

## What is not checked

| | |
|---|---|
| Array indexing | `a[i]` out of range is undefined behaviour. `--define=ARRAY_CHECKED` makes `[]`, `pop` and `erase` check their bounds for a whole build (a violation stops the program); `at()` always checks. |
| Pointer arithmetic | The `@` operators (`p +=@ 2`, `++@p`) move a pointer anywhere; where it lands is the programmer's. |
| One element of a container | A view into `a[i]` is not invalidated by a write to `a[j]`, or to `a[i]` itself: which element is a run-time value. |
| `noinit` buffers | A buffer of plain values declared `noinit` holds whatever the memory held until written. |
| Data races | Threads and actors share one heap, and globals are not synchronised. Two actors incrementing one global lose updates with no diagnostic. State shared between them goes behind a mutex or uses atomics. |
| Code it cannot see | An `extern` function's effect on its pointers is assumed, not known: a finding through one is a warning. |

## Seeing what the compiler did

| | |
|---|---|
| `--flag borrow-check=0` | Turns the view checks off (for comparison; nothing is inferred or refused). |
| `--define=ARRAY_CHECKED` | Bounds checks on `[]`, `pop` and `erase` for the whole build. |
| `--flag dump-allocs=1` | The allocations still live at the end of the run, by the code that made them. |
| `--flag free-debug=1` | Every allocation and free as it happens, with its call site. |
| `--flag fill-freed=1` | Fills freed blocks with `0xDD` (and makes `realloc` always move), so a use after free reads the pattern. |
| `--flag track-allocs=0` | Turns the tracker off. |
| `--flag aot-track-allocs=1` | Links the tracker into an executable built with `--aot`. |
