const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');

const dir = process.cwd();
const file = name => path.join(dir, name);
function run(args, success = true) {
    const r = spawnSync(process.argv[2], args, {
        encoding: 'utf8', timeout: 10000, env: {...process.env, PHORM_JIT: '1'}
    });
    if (r.error) throw r.error;
    assert.equal(r.signal, null);
    assert.equal(r.status, success ? 0 : 1, args.join(' ') + '\n' + r.stdout + r.stderr);
    return r.stdout + r.stderr;
}

const leaf = `export function<T> times(T a, T b) -> T { return a * b; }
#noinline function bias(int x) -> int { return x + 7; }
export function bump(int x) -> int { return bias(x); }
export function callbackOnly(int x) -> int { return bias(x) - 17; }
export function notNeeded(int x) -> int { return x / 5; }`;
fs.writeFileSync(file('wleaf.phorm'), leaf);
fs.writeFileSync(file('wmiddle.phorm'), `import wleaf;
#noinline function bias(int x) -> int { return x - 2; }
export function twiceBumped(int x) -> int { return times(bump(x), 2) + bias(x); }`);
fs.writeFileSync(file('wroot.phorm'), `import wmiddle;
import wleaf as leaf;
function<T> square(T x) -> T { return x * x; }
using Unary = function_ptr(int) -> int;
function negate(int x) -> int { return -x; }
function choose(int x) -> Unary {
    if (x < 0) { return negate; }
    return leaf.callbackOnly;
}
function invoke(Unary f, int x) -> int { return f(x); }
export function dispatch(int x) -> int { return invoke(choose(x), x); }
export function apply(int x) -> int { return twiceBumped(x) + leaf.times(x, 3) + square(x); }
export function product(double x, double y) -> double { return leaf.times(x, y); }`);
fs.writeFileSync(file('wmain.phorm'), `import wroot;
function main() -> int {
    if (dispatch(-5) != 5 || dispatch(5) != -5) { return 1; }
    return apply(5) - 67;
}`);
fs.writeFileSync(file('target.flags'), 'define=WASM_TEST_VALUE=42\n');
fs.writeFileSync(file('configured.phorm'), `export function configured() -> int {
    #if (WASM_TEST_VALUE == 42)
        return 42;
    #else
        return 0;
    #endif
}`);

const nativeCache = () => fs.readdirSync(dir).filter(x => x.endsWith('.pmod')).sort().map(name =>
    [name, fs.statSync(file(name)).mtimeMs, fs.readFileSync(file(name))]);
const output = file('wroot.wasm');
function checkStartup(level, withStack) {
    fs.writeFileSync(file('winitleaf.phorm'), `int value = 11;
export #noinline function advance(int n) -> int { value += n; return value; }
int initial = advance(2);
export function leafInitial() -> int { return initial; }`);
    fs.writeFileSync(file('winitmiddle.phorm'), `import winitleaf;
int middle = advance(3);
export function readMiddle() -> int { return middle; }`);
    fs.writeFileSync(file('winitroot.phorm'), `import winitmiddle;
import winitleaf;
int first = advance(4);
int second = advance(5);
export function snapshot() -> int {
    return leafInitial() * 1000000 + readMiddle() * 10000 + first * 100 + second;
}
export function next() -> int { return advance(1); }
${withStack ? `#noinline function bump(int* p) -> void { *p += 1; }
#noinline function prepare() -> int { int x = advance(1); bump(&x); return x; }
int prepared = prepare();
export function ready() -> int { return prepared; }` : ''}`);
    run([level, '--target', 'wasm64', file('winitroot.phorm'), '-o', file('winitroot.wasm')]);
    const module = new WebAssembly.Module(fs.readFileSync(file('winitroot.wasm')));
    const a = new WebAssembly.Instance(module).exports;
    assert.equal(a.snapshot(), 13162025);
    if (withStack) assert.equal(a.ready(), 27);
    const first = withStack ? 27 : 26;
    assert.equal(a.next(), first);
    assert.equal(a.next(), first + 1);
    const b = new WebAssembly.Instance(module).exports;
    assert.equal(b.next(), first);
    assert.equal(b.snapshot(), 13162025);
    assert.equal(a.next(), first + 2);
}

function checkHooks(level) {
    fs.writeFileSync(file('hookleaf.phorm'), `int events;
export function record(int digit) -> int { events = events * 10 + digit; return digit; }
export function log_ptr() -> u64 { return bit_cast<u64>(&events); }
#on_entry function start() -> void { record(2); }
#on_exit function finish() -> void { record(7); }`);
    fs.writeFileSync(file('hooks.phorm'), `import hookleaf;
struct Marker { int id; }
destructor Marker { record(this.id); }
Marker marker = Marker{8};
int initial = record(1);
#on_entry function start() -> void { record(3); }
#on_entry function second() -> void { record(4); }
#on_exit function finish() -> void { record(6); }
#on_exit function last() -> void { record(5); }
export function location() -> u64 { return log_ptr(); }`);
    const build = () => {
        run([level, '--target', 'wasm64', file('hooks.phorm'), '-o', file('hooks.wasm')]);
        return new WebAssembly.Module(fs.readFileSync(file('hooks.wasm')));
    };
    const mod = build();
    for (let i = 0; i < 2; ++i) {
        const w = new WebAssembly.Instance(mod).exports;
        const at = Number(w.location());
        const events = () => new DataView(w.memory.buffer).getInt32(at, true);
        assert.equal(events(), 1234);
        w.phorm_shutdown();
        w.phorm_shutdown();
        assert.equal(events(), 12345678);
    }
    // No owner or dynamic initializer to trigger start or shutdown.
    fs.writeFileSync(file('hooks.phorm'), `int events;
#on_entry function start() -> void { events = 1; }
#on_exit function finish() -> void { events += 1; }
export function location() -> u64 { return bit_cast<u64>(&events); }`);
    const w = new WebAssembly.Instance(build()).exports;
    const at = Number(w.location());
    const events = () => new DataView(w.memory.buffer).getInt32(at, true);
    assert.equal(events(), 1);
    w.phorm_shutdown();
    w.phorm_shutdown();
    assert.equal(events(), 2);
    assert.throws(() => w.location(), WebAssembly.RuntimeError);
    fs.writeFileSync(file('hooks.phorm'), `#on_entry function start() -> void { panic("startup"); }
export function value() -> int { return 1; }`);
    const badStart = build();
    assert.throws(() => new WebAssembly.Instance(badStart), WebAssembly.RuntimeError);
    fs.writeFileSync(file('hooks.phorm'), `#on_exit function finish() -> void { panic("shutdown"); }
export function value() -> int { return 1; }`);
    const badExit = new WebAssembly.Instance(build()).exports;
    assert.equal(badExit.value(), 1);
    assert.throws(() => badExit.phorm_shutdown(), WebAssembly.RuntimeError);
    badExit.phorm_shutdown();
    assert.throws(() => badExit.value(), WebAssembly.RuntimeError);
}

function checkShutdown(level) {
    fs.writeFileSync(file('lifeleaf.phorm'), `int events = 1;
export function record(int digit) -> void { events = events * 10 + digit; }
export function location() -> u64 { return bit_cast<u64>(&events); }
struct Leaf { int id; };
destructor Leaf { record(this.id); }
Leaf leaf = Leaf{4};`);
    fs.writeFileSync(file('life.phorm'), `import lifeleaf;
import string;
import array;
struct Root { int id; };
destructor Root { record(this.id); }
Root first = Root{3};
Root last = Root{2};
string label = "a long global string with dynamically allocated storage";
int[] values = [3, 5, 7];
using Counter = closure(int) -> int;
function make_counter(int start) -> Counter {
    int n = start;
    return closure(int step) -> int { n += step; return n; };
}
Counter f = make_counter(7);
Counter g = f;
export function counters(int x) -> int { int a = f(x); return a * 10 + g(2); }
export function grow(int x) -> int {
    if (x < 0) { panic("negative input"); }
    push(values, x);
    label += "!";
    return int(len(label)) + int(len(values)) + values[0];
}
export function where() -> u64 { return location(); }`);
    fs.writeFileSync(file('life_main.phorm'), `import life;
function main() -> int {
    if (counters(1) != 89 || counters(1) != 101) { return 1; }
    if (grow(5) != 63 || grow(6) != 65) { return 2; }
    return 0;
}`);
    run([level, file('life_main.phorm')]);
    run([level, '--target', 'wasm64', file('life.phorm'), '-o', file('life.wasm')]);
    const mod = new WebAssembly.Module(fs.readFileSync(file('life.wasm')));
    const a = new WebAssembly.Instance(mod).exports;
    const b = new WebAssembly.Instance(mod).exports;
    // Read the event log directly after shutdown. Calling an exported
    // function at that point would itself be a lifecycle violation.
    const offset = Number(a.where());
    const events = w => new DataView(w.memory.buffer).getInt32(offset, true);
    assert.equal(a.counters(1), 89);
    assert.equal(a.counters(1), 101);
    assert.equal(a.grow(5), 63);
    assert.equal(a.grow(6), 65);
    assert.equal(events(a), 1);
    assert.throws(() => a.grow(-1), WebAssembly.RuntimeError);
    assert.notEqual(a.panic_message.value, 0n);
    a.phorm_shutdown();
    assert.equal(a.panic_message.value, 0n);
    assert.equal(events(a), 1234);
    assert.throws(() => a.grow(0), WebAssembly.RuntimeError);
    assert.throws(() => a.where(), WebAssembly.RuntimeError);
    a.phorm_shutdown();
    assert.equal(events(a), 1234);
    assert.equal(events(b), 1);
    assert.equal(b.counters(1), 89);
    assert.equal(b.grow(5), 63);
    b.phorm_shutdown();
    assert.equal(events(b), 1234);

    // A trap halfway through shutdown must not let a later call repeat
    // any destructor or use a partially destroyed module.
    fs.writeFileSync(file('broken_drop.phorm'), `import lifeleaf;
struct Broken { int id; };
destructor Broken { record(this.id); panic("broken drop"); }
Broken item = Broken{8};
export function where() -> u64 { return location(); }`);
    run([level, '--target', 'wasm64', file('broken_drop.phorm'), '-o', file('broken_drop.wasm')]);
    const broken = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(file('broken_drop.wasm')))).exports;
    const log = Number(broken.where());
    assert.throws(() => broken.phorm_shutdown(), WebAssembly.RuntimeError);
    assert.notEqual(broken.panic_message.value, 0n);
    broken.phorm_shutdown();
    assert.throws(() => broken.where(), WebAssembly.RuntimeError);
    assert.equal(new DataView(broken.memory.buffer).getInt32(log, true), 18);
}

function checkGlobals(level) {
    fs.writeFileSync(file('wstate.phorm'), `int count = 11;
export #noinline function change(int n) -> int { count += n; return count; }
export function readOther() -> int { return count; }`);
    fs.writeFileSync(file('counters.phorm'), `import wstate;
int count = -3;
int calls;
double factor = 2.5;
const int step = 2;
#noinline function increment(int* p) -> void { *p += 1; }
export function update(int n) -> int {
    count += n;
    increment(&calls);
    return count + change(step * n) * 100;
}
export function visits() -> int { return calls; }
export function other() -> int { return readOther(); }
export function scale(double v) -> double { factor *= v; return factor; }
export function letter(int i) -> int { const char* text = "abc"; return text[i]; }`);
    run([level, '--target', 'wasm64', file('counters.phorm'), '-o', file('counters.wasm')]);
    const module = new WebAssembly.Module(fs.readFileSync(file('counters.wasm')));
    const a = new WebAssembly.Instance(module).exports;
    const host = new Uint8Array(a.memory.buffer, Number(a.buffer_start.value));
    assert.equal(a.phorm_shutdown, undefined);
    host.fill(91);
    assert.equal(a.visits(), 0);
    assert.equal(a.other(), 11);
    assert.equal(a.update(4), 1901);
    assert.equal(a.other(), 19);
    assert.equal(a.scale(-2), -5);
    const b = new WebAssembly.Instance(module).exports;
    assert.equal(b.visits(), 0);
    assert.equal(b.other(), 11);
    assert.equal(b.scale(1), 2.5);
    assert.equal(b.update(0), 1097);
    assert.equal(a.update(-1), 1700);
    assert.equal(a.visits(), 2);
    assert.equal(a.scale(3), -15);
    assert.equal(a.letter(1), 98);
    assert.ok(host.every(x => x === 91));
}

function checkThaw(level) {
    fs.writeFileSync(file('frozen.phorm'), `import array;
import string;
struct Item { int[] values; string name; }
function make() -> Item[] {
    Item[] rows;
    Item r;
    r.values = [3, 17];
    r.name = "a long string in a frozen table";
    push(rows, move(r));
    return rows;
}
Item[] items = #run { return make(); };
struct Config { char* label; string note; }
function config() -> Config {
    Config c;
    c.label =@ "literal";
    c.note = "an independently owned string";
    return c;
}
Config settings = #run { return config(); };
export function check_config() -> int {
    return int(settings.label[2]) + int(settings.note[0]);
}
int first;
#on_entry function observe() -> void { first = items[0].values[1]; }
export function change() -> int {
    items[0].values[1] += 1;
    return first + items[0].values[1] + int(items[0].name[0]);
}
function main() -> int { return change() - 132; }`);
    // The #run wrapper must not redirect a nested specialization's
    // int[] return into its own Item[] result on either backend.
    run([level, file('frozen.phorm')]);
    run([level, '--target', 'wasm64', file('frozen.phorm'), '-o', file('frozen.wasm')]);
    const bytes = fs.readFileSync(file('frozen.wasm'));
    run([level, '--target', 'wasm64', file('frozen.phorm'), '-o', file('frozen.wasm')]);
    assert.deepEqual(fs.readFileSync(file('frozen.wasm')), bytes);
    const mod = new WebAssembly.Module(bytes);
    const a = new WebAssembly.Instance(mod).exports;
    const b = new WebAssembly.Instance(mod).exports;
    assert.equal(a.check_config(), 116 + 97);
    assert.equal(a.change(), 132);
    assert.equal(a.change(), 133);
    a.phorm_shutdown();
    assert.equal(b.change(), 132);
    assert.equal(b.check_config(), 116 + 97);
    b.phorm_shutdown();
}

function checkLiterals(level) {
    const longText = 'A'.repeat(65535) + 'BC';
    fs.writeFileSync(file('wtext.phorm'), `struct Row { int key; const char* name; }
    const Row<2> rows = [Row{1, "one"}, Row{3, "three"}];
    int<3> counts = [2, 4, 6];
    struct View { int* current; }
    function view() -> View { return View{&counts[1]}; }
    const View selected = view();
    union Number { i(int), d(double) };
    Number initial = Number::i(60);
    export function bump() -> int {
        *selected.current += 1;
        return counts[1] + initial.i;
    }
    export function readRow(int i) -> int { return rows[i].name[rows[i].key]; }
    export #noinline function fromDep(int i) -> int {
        const char* s = "world";
        return s[i];
    }`);
    fs.writeFileSync(file('wliterals.phorm'), `import wtext;
    export function row(int i) -> int { return readRow(i); }
    export function update() -> int { return bump(); }
    #noinline function pick(const char* s, int i) -> int { return s[i]; }
    #noinline function addOne(int* p) -> void { *p += 1; }
    export function sample(int i) -> int {
        int value = pick("hello", i) + 256 * fromDep(i);
        addOne(&value);
        return value;
    }
    export function empty() -> int { return pick("", 0); }
    export function large(int i) -> int { return pick("${longText}", i); }
    export function host(const char* p, int i) -> int { return pick(p, i); }`);
    run([level, '--target', 'wasm64', file('wliterals.phorm'), '-o', file('wliterals.wasm')]);
    const module = new WebAssembly.Module(fs.readFileSync(file('wliterals.wasm')));
    const w = new WebAssembly.Instance(module).exports;
    const other = new WebAssembly.Instance(module).exports;
    assert.equal(w.row(0), 'n'.charCodeAt(0));
    assert.equal(w.row(1), 'e'.charCodeAt(0));
    assert.equal(w.update(), 65);
    assert.equal(w.update(), 66);
    assert.equal(other.update(), 65);
    const base = w.buffer_start.value;
    assert.equal(base % 16n, 0n);
    const host = new Uint8Array(w.memory.buffer, Number(base));
    assert.ok(host.length >= 65536);
    host.fill(37);
    assert.equal(w.host(base, 0), 37);
    assert.equal(w.empty(), 0);
    for (let i = 0; i <= 5; ++i)
        assert.equal(w.sample(i), 1 + 'hello\0'.charCodeAt(i) + 256 * 'world\0'.charCodeAt(i));
    for (const i of [0, 65534, 65535, 65536, 65537])
        assert.equal(w.large(i), (longText + '\0').charCodeAt(i));
    assert.ok(host.every(x => x === 37));
}

function checkFma(level) {
    const source = file('raw.phorm');
    const target = file('raw.wasm');
    const args = [level, '--target', 'wasm64', source, '-o', target];
    const empty = file('empty-library');
    fs.mkdirSync(empty, {recursive: true});
    const withoutLibrary = ['--flag', 'modules-path=' + empty, ...args];
    fs.writeFileSync(source, `
function unused(double x) -> double { return __fma(x, x, x); }
export function answer() -> int { return 42; }`);
    run(withoutLibrary);
    const saved = fs.readFileSync(target);
    fs.writeFileSync(source, `
export function raw(double a, double b, double c) -> double { return __fma(a, b, c); }
export function raw32(float a, float b, float c) -> float { return __fma(a, b, c); }`);
    assert.match(run(withoutLibrary, false), /__fma requires wasm_fma\.phorm/);
    assert.deepEqual(fs.readFileSync(target), saved);
    run(args);
    const mod = new WebAssembly.Module(fs.readFileSync(target));
    assert.deepEqual(WebAssembly.Module.imports(mod), []);
    const w = new WebAssembly.Instance(mod).exports;
    assert.deepEqual(Object.keys(w).sort(), ['buffer_start', 'memory', 'raw', 'raw32']);
    const e = Number.EPSILON;
    assert.equal(w.raw(1+e, 1-e, -1), -e*e);
    assert.equal(w.raw32(1+2**-23, 1.5, -(2**-149)), 1.5+2**-23);
    if (level === '-O2') {
        // Native store promotion leaves a loop PHI in fused64. The
        // Wasm hoisting pass has to preserve its mutable loop state.
        run(['--flag', 'wasm-licm=1', ...args]);
        const hoisted = new WebAssembly.Module(fs.readFileSync(target));
        assert.equal(new WebAssembly.Instance(hoisted).exports.raw(1+e, 1-e, -1), -e*e);
    }
    // An explicit source import and an intrinsic share one helper.
    fs.writeFileSync(source, `import wasm_fma;
export function combined(double a, double b) -> double {
    return __fma(a, b, -1.0) + fused64(a, b, -1.0);
}`);
    run(args);
    const combined = new WebAssembly.Module(fs.readFileSync(target));
    assert.equal(new WebAssembly.Instance(combined).exports.combined(1+e, 1-e), -2*e*e);
}

// A generic from another module evaluates its interpolated text in the unit that instantiates
// it. That unit has nothing of the kind itself, and imports a module with an initializer.
function checkInterpolatedGeneric(level) {
    fs.writeFileSync(file('wtell.phorm'), `import string;
export function<T> told(T x) -> size_t { return len(\`it is {x}!\`); }`);
    fs.writeFileSync(file('wnames.phorm'), `const char*<2> NAMES = ["Sunday", "Monday"];
export function letter(int day) -> int { return NAMES[day][0]; }`);
    fs.writeFileSync(file('wuses.phorm'), `import wtell;
import wnames;
export function measured(int x) -> int { return int(told<int>(x)) + letter(1); }`);
    fs.writeFileSync(file('wdirect.phorm'), `import wtell;
import wnames;
export function f(int x) -> int { return int(told<int>(x)) + letter(1); }`);
    fs.writeFileSync(file('wthrough.phorm'), `import wuses;
export function f(int x) -> int { return measured(x); }`);
    for (const name of ['wdirect', 'wthrough']) {
        run([level, '--target', 'wasm64', file(name + '.phorm'), '-o', output]);
        const told = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(output)));
        assert.equal(told.exports.f(125), 10 + 77);
    }
}

function compile(level, delta) {
    run([level, '--target', 'wasm64', file('wroot.phorm'), '-o', output]);
    const bytes = fs.readFileSync(output);
    const mod = new WebAssembly.Module(bytes);
    assert.deepEqual(WebAssembly.Module.imports(mod), []);
    const w = new WebAssembly.Instance(mod).exports;
    assert.deepEqual(Object.keys(w).sort(), ['apply', 'buffer_start', 'dispatch', 'memory', 'product']);
    for (let i = -32; i <= 32; ++i) {
        assert.equal(w.apply(i), i*i + 6*i + 2*delta - 2);
        assert.equal(w.dispatch(i), i < 0 ? -i : i + delta - 17);
        assert.equal(w.product(i, 1.25), i * 1.25);
    }
    return bytes;
}
{
    const level = process.argv[3];
    checkFma(level);
    checkGlobals(level);
    checkShutdown(level);
    checkHooks(level);
    checkStartup(level, false);
    checkStartup(level, true);
    checkLiterals(level);
    checkThaw(level);
    checkInterpolatedGeneric(level);
    run([level, '--target', 'wasm64', '--config', file('target.flags'),
         file('configured.phorm'), '-o', file('configured.wasm')]);
    const configured = new WebAssembly.Module(fs.readFileSync(file('configured.wasm')));
    assert.equal(new WebAssembly.Instance(configured).exports.configured(), 42);
    const before = nativeCache();
    const cold = compile(level, 7);
    assert.deepEqual(nativeCache(), before);
    run([level, file('wmain.phorm')]);
    const warm = nativeCache();
    assert.ok(warm.length > before.length);
    assert.deepEqual(compile(level, 7), cold);
    fs.writeFileSync(file('wleaf.phorm'), leaf.replace('x + 7', 'x + 8'));
    assert.notDeepEqual(compile(level, 8), cold);
    fs.writeFileSync(file('wleaf.phorm'), 'export function bad() -> int { return missing_value; }');
    const good = fs.readFileSync(output);
    assert.match(run([level, '--target', 'wasm64', file('wroot.phorm'), '-o', output], false), /missing_value/);
    assert.deepEqual(fs.readFileSync(output), good);
    assert.deepEqual(nativeCache(), warm);
    fs.writeFileSync(file('wleaf.phorm'), leaf);
    run([level, file('wmain.phorm')]);
    console.log(level, 'source imports, generic specializations, cold/warm cache and failure isolation passed');
}
