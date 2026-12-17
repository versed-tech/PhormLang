# Macros and syntax from libraries: code that runs while the program compiles

Much of what looks like built-in syntax in Phorm is library code. Backtick string
interpolation is a function in the `string` module; the `/regex/` literal is a function in the
`regex` module, which runs the whole regex parser while your program compiles; map literals and
list comprehensions are functions in `pair` and `comprehension`. Each is an ordinary Phorm
function the compiler calls, through one mechanism a program can use too.

Four entry points run your code at compile time:

| | |
|---|---|
| `#run { ... }` | A block run while compiling; its result is a constant in the program. |
| `#graft macro(...)` | A macro: a function that returns code, built with `quote`, put where the `#graft` is. |
| `#literal name // lambda ...` | A literal syntax: `name/text/suffix` is handed to the function, which returns the code it stands for. |
| `@decorator` | A macro that takes a declaration and returns the declarations to put in its place. |

The code they run is ordinary Phorm with the whole language and standard library available,
file I/O included. It runs in the compiler's interpreter, so a program using any of them still
compiles to an executable ahead of time with nothing extra in it.

Every output and error below is the compiler's own, from the program above it.

## `#run`: a constant computed while compiling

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

## Literals are library functions

String interpolation is the `string` module's handler for the backtick. `--expand-macros`
prints the program after every handler has run:

```phorm
string name = "world";
int n = 3;
print(`Hello, {name}! {n * 2} items`);
```

```
phorm -O2 --expand-macros hello.phorm
```

```
print({ string __fs = string(""); __fs += "Hello, "; __fs += to_string(name); __fs += "! "; __fs += to_string(n * 2); __fs += " items"; __fs });
```

The `/regex/` literal is the `regex` module's. Its handler parses the pattern at compile time,
so a malformed pattern stops the build at the literal, with the parser's message:

```phorm
Re r = /(ab|c/;
```

```
error: regex literal /(ab|c/: missing closing ) (at offset 5)
  --> ct_regex_bad.phorm:5:12
   |
 5 |     Re r = /(ab|c/;
   |            ^
```

## Writing a literal

A handler gets the text between the delimiters and what follows them, both as `char*`, and
returns a `Syntax`: the code the literal stands for, usually written with `quote` and spliced
values (`$name` lifts an integer, a float, a `bool` or a `char*` into the code). This one makes
`ver/1.4.2/` a `Version`, checked while the program compiles:

```phorm
import std;

struct Version { int major; int minor; int patch; }

// "1.4.2" into a Version; false for anything else.
function parse_version(string_view text, Version* out) -> bool {
    string_view[] f = split(text, '.');
    return len(f) == 3 && parse_int(f[0], &out.major) && parse_int(f[1], &out.minor) &&
           parse_int(f[2], &out.patch);
}

// ver/1.4.2/ is a Version, checked while the program compiles.
#literal ver // lambda (char* body, char* suffix) -> Syntax {
    Version v;
    if (!parse_version(body, &v)) {
        string msg = `ver/{body}/ is not major.minor.patch`;
        return compile_error(data(&msg));
    }
    int major = v.major;
    int minor = v.minor;
    int patch = v.patch;
    return quote { Version{$major, $minor, $patch} };
}

function main() -> int {
    Version v = ver/1.4.2/;
    print(`{v.major}.{v.minor}.{v.patch}`);   // 1.4.2
    return 0;
}
```

The handler calls `parse_version`, the same function the program could call at run time. In
the compiled program, `ver/1.4.2/` is just `Version{1, 4, 2}`. A version that does not parse is
the handler's error, reported at the literal:

```
error: ver/1.4/ is not major.minor.patch
  --> ct_version_bad.phorm:26:17
   |
 26 |     Version v = ver/1.4/;
   |                 ^^^
```

## Macros: code that writes code

A macro is an ordinary Phorm function that returns `Syntax`, a piece of program. `quote { ... }`
builds one from code written as code, and two kinds of splice fill its holes: `$x` puts in a
`Syntax` value (or a number or `char*`, as a literal), `$@xs` a list of them, and `#x` parses the
text of a `char*` as code at that spot (an expression, a type, a name). `#graft` runs a macro
where it is written and puts its result there.

```phorm
// x * x * ... * x, n factors, built while the program compiles.
function power(Syntax x, int n) -> Syntax {
    Syntax e = x;
    for 1..n : _ { e = quote { $e * $x }; }
    return e;
}

double r = 1.5;
double v = #graft power(quote { r }, 4);   // 5.0625
```

`--expand-macros` shows what the program compiled: the multiplications, no call.

```
double v = { { { { r } * { r } } * { r } } * { r } };
```

### Reading a declaration

A macro written as a decorator receives the declaration under it, and the `macro` module reads
it: a struct's fields and their types, a function's parameters, return type and statements, an
enum's variants, the type parameters of a generic. This one writes a `describe` function for
any struct, from its fields:

```phorm
import std;
import macro;

function describe(Syntax decl) -> Syntax {
    string sname = decl.name();
    string[] fields = decl.field_names();
    Syntax[] parts;
    for 0..len(fields) : i {
        string label = i == 0 ? `{fields[i]}=` : `, {fields[i]}=`;
        char* f = data(&fields[i]);
        char* l = data(&label);
        push(parts, quote { out += $l; out += to_string(v.#f); });
    }
    char* s = data(&sname);
    return quote {
        $decl;                                // the struct itself, unchanged
        function describe(#s v) -> string {
            string out = $s;
            out += "{";
            $@parts;
            out += "}";
            return out;
        }
    };
}

@describe
struct Point { int x; int y; }

@describe
struct Reading { string sensor; double value; }

print(describe(Point{3, 4}));             // Point{x=3, y=4}
print(describe(Reading{"t1", 21.5}));     // Reading{sensor=t1, value=21.5}
```

What it wrote for `Point`:

```
function describe(Point v) -> string {
    string out = "Point";
    out += "{";
    out += "x=";
    out += to_string(v.x);
    out += ", y=";
    out += to_string(v.y);
    out += "}";
    return out;
}
```

### Hygiene

A name a macro introduces never captures, or is captured by, a name in the code it is handed
(Flatt's sets of scopes, as in Racket). Here the macro's `t` and the user's `t` sit in the same
block and stay two variables:

```phorm
function inject(Syntax fn) -> Syntax {
    Syntax[] stmts = body_stmts(fn);
    return quote {
        function wrapper(int x) -> int {
            int t = 999;       // the macro's t
            $@stmts            // the user's statements, at the same level
        }
    };
}

@inject
function dbl(int x) -> int {
    int t = 5;                 // the user's t
    return t + x;
}

print(`{wrapper(5)}`);         // 10, not 1004
```

The whole system (every splice position, `gensym`, `compile_error`, the reflection queries) is
chapter 12 of the [language reference](../README.md#language-reference).

## Decorators

A decorator receives the declaration it is written on and returns the declarations that
replace it. The standard library's are macros like the ones above. `@json`, from `json_derive`,
writes a struct's JSON reader and writer from its fields:

```phorm
import std;
import json_derive;

@json
struct Brick { float width; float height; string name; int[] tags; };

function main() -> int {
    Brick b = must(json_decode<Brick>(`{{"width": 2.5, "height": 1, "name": "red", "tags": [3, 7]}}`));
    print(`{b.name} {b.width}x{b.height} tags={len(b.tags)}`);
    print(json_encode(b));
    Brick c;
    JsonRead r = JsonRead(JsonMode::lenient, "");
    if (!json_decode(`{{"width": "wide", "colour": 4, "tags": [1, "x"]}}`, &c, &r)) {
        for r.problems : p { print(p); }
    }
    return 0;
}
```

```
red 2.5x1 tags=2
{"width":2.5,"height":1,"name":"red","tags":[3,7]}
colour: unknown field
width: expected a number
tags[1]: expected a number
```

The strict form (`json_decode<T>(text)`) returns the first problem as an error; the lenient
form records each problem with its path and reads what it can. A nested struct, an array of
structs or an `Optional` field needs nothing extra: each field's read is chosen by its type.

`@memoize` turns a function into one that caches its results by argument:

```phorm
import std;
import memoize;

@memoize
function paths(int rows, int cols) -> u64 {
    if (rows == 0 || cols == 0) { return 1; }
    return paths(rows - 1, cols) + paths(rows, cols - 1);
}
```

`--expand-macros` shows what it wrote: the original body renamed, a key struct with its own
`hash` and `==`, a cache, and a function of the original name in front of it.

```
function _paths_impl(int rows, int cols) -> u64 {
    if (rows == 0 || cols == 0) {
        return 1;
    }
    return paths(rows - 1, cols) + paths(rows, cols - 1);
}
struct _paths_key {
    int rows;
    int cols;
}
function hash(_paths_key k) -> size_t {
    size_t h = 0;
    h = h * 31 + hash(k.rows);
    h = h * 31 + hash(k.cols);
    return h;
}
operator ==(_paths_key a, _paths_key b) -> bool {
    return a.rows == b.rows && a.cols == b.cols;
}
umap<_paths_key,u64> paths_cache;
function paths(int rows, int cols) -> u64 {
    _paths_key key = _paths_key{rows, cols};
    if (contains(paths_cache, key)) {
        return get(paths_cache, key);
    }
    u64 result = _paths_impl(rows, cols);
    set(paths_cache, key, result);
    return result;
}
```

## Limits

- Compile-time code runs in the compiler's interpreter, slower than compiled code. A `#run`
  that computes a large table costs compile time on every cold build (a cached module keeps its
  result). How much the standard library's own spends: compiling `std` and `ast` from nothing (43
  modules, string interpolation throughout), compile-time code took 7-11 ms of a 700 ms `-O0`
  compile (with the SSA register allocator) on a Ryzen 9 9950X, 18-33 ms of 1346 ms on a Core i7-12650H laptop
  ([parallel_compilation.md](parallel_compilation.md#how-long-does-it-take) has the setup).
- A program that calls the compiler at run time (the `compile` natives, comptime reflection)
  cannot be built ahead of time; everything on this page runs at compile time and can.
- `--expand-macros` prints a handler's own `quote` bodies as a placeholder comment; the code
  they produce at each use prints in full.

## Seeing what the compiler did

| | |
|---|---|
| `--expand-macros` | The program after every decorator and literal handler has run, printed as source, and exits. |
| `--flag compile-timings=1` | The compile's phases, compile-time code (`comptime`) among them. |
