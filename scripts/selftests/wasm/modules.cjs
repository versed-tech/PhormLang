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
export function notNeeded(int x) -> int { return x / 5; }`;
fs.writeFileSync(file('wleaf.phorm'), leaf);
fs.writeFileSync(file('wmiddle.phorm'), `import wleaf;
#noinline function bias(int x) -> int { return x - 2; }
export function twiceBumped(int x) -> int { return times(bump(x), 2) + bias(x); }`);
fs.writeFileSync(file('wroot.phorm'), `import wmiddle;
import wleaf as leaf;
function<T> square(T x) -> T { return x * x; }
export function apply(int x) -> int { return twiceBumped(x) + leaf.times(x, 3) + square(x); }
export function product(double x, double y) -> double { return leaf.times(x, y); }`);
fs.writeFileSync(file('wmain.phorm'), `import wroot;
function main() -> int { return apply(5) - 67; }`);

const nativeCache = () => fs.readdirSync(dir).filter(x => x.endsWith('.pmod')).sort().map(name =>
    [name, fs.statSync(file(name)).mtimeMs, fs.readFileSync(file(name))]);
const output = file('wroot.wasm');
function compile(level, delta) {
    run([level, '--wasm', file('wroot.phorm'), '-o', output]);
    const bytes = fs.readFileSync(output);
    const mod = new WebAssembly.Module(bytes);
    assert.deepEqual(WebAssembly.Module.imports(mod), []);
    const w = new WebAssembly.Instance(mod).exports;
    assert.deepEqual(Object.keys(w).sort(), ['apply', 'buffer_start', 'memory', 'product']);
    for (let i = -32; i <= 32; ++i) {
        assert.equal(w.apply(i), i*i + 6*i + 2*delta - 2);
        assert.equal(w.product(i, 1.25), i * 1.25);
    }
    return bytes;
}
{
    const level = process.argv[3];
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
    assert.match(run([level, '--wasm', file('wroot.phorm'), '-o', output], false), /missing_value/);
    assert.deepEqual(fs.readFileSync(output), good);
    assert.deepEqual(nativeCache(), warm);
    fs.writeFileSync(file('wleaf.phorm'), leaf);
    run([level, file('wmain.phorm')]);
    console.log(level, 'source imports, generic specializations, cold/warm cache and failure isolation passed');
}
