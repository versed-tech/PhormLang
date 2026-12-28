const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');

function compile(file, out, defines) {
    const r = spawnSync(process.argv[2], [process.argv[3], '--target', 'wasm64',
        ...defines, file, '-o', out], {timeout: 10000, encoding: 'utf8'});
    if (r.error) throw r.error;
    assert.equal(r.status, 0, r.stdout + r.stderr);
}
function load(file) {
    const mod = new WebAssembly.Module(fs.readFileSync(file));
    assert.deepEqual(WebAssembly.Module.imports(mod), []);
    return () => new WebAssembly.Instance(mod).exports;
}
function panic(w, call, expected) {
    assert.equal(w.panic_message.value, 0n);
    assert.throws(call, WebAssembly.RuntimeError);
    const ptr = Number(w.panic_message.value);
    const bytes = Buffer.from(w.memory.buffer);
    assert.ok(ptr > 0 && ptr < bytes.length);
    const end = bytes.indexOf(0, ptr);
    assert.ok(end >= ptr);
    assert.equal(bytes.toString('utf8', ptr, end), expected);
}

const ordinary = load('program.wasm');
compile(path.join(__dirname, 'checked.phorm'), 'checked.wasm', ['--define=ARRAY_CHECKED']);
const checked = load('checked.wasm');
for (const create of [ordinary, checked]) {
    const w = create();
    assert.equal(w.get_at(0n), 11);
    assert.equal(w.get_index(2n), 33);
    assert.equal(w.const_index(1n), 8);
    assert.equal(w.remove_at(1n), 22);
    assert.equal(w.divide(-1, 10), 429496729);
    assert.equal(w.remainder(-1, 10), 5);
    panic(w, () => w.get_at(3n), 'array at: index 3 out of range, length 3');
    const other = create();
    const msg = 'a heap string panic';
    Buffer.from(other.memory.buffer).write(msg + '\0', Number(other.buffer_start.value));
    panic(other, () => other.fail_text(other.buffer_start.value), msg);
}
for (const [method, args, message] of [
    ['get_index', [-1n], 'array []: index 18446744073709551615 out of range, length 3'],
    ['const_index', [2n], 'array []: index 2 out of range, length 2'],
    ['empty_pop', [], 'array pop: index 0 out of range, length 0'],
    ['remove_at', [3n], 'array erase: index 3 out of range, length 3']
]) {
    const w = checked();
    panic(w, () => w[method](...args), message);
    assert.throws(() => w.divide(1, 0), WebAssembly.RuntimeError);
    assert.equal(w.panic_message.value, 0n);
}

// No stack or heap. Exercise the wrapper on a scalar function.
fs.writeFileSync('guard.phorm', 'export function guard(int n) -> int { if (n < 0) { panic("negative"); } return n; }');
compile('guard.phorm', 'guard.wasm', []);
const guard = load('guard.wasm');
const w = guard();
const other = guard();
panic(w, () => w.guard(-1), 'negative');
assert.equal(other.panic_message.value, 0n);
assert.equal(w.guard(42), 42);
assert.equal(w.panic_message.value, 0n);
console.log('checked access passed');
