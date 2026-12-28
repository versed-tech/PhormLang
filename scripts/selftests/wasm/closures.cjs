const assert = require('node:assert/strict');
const fs = require('node:fs');
const mod = new WebAssembly.Module(fs.readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
const native = fs.readFileSync('native.txt', 'utf8').trim().split(/\s+/).map(Number);
assert.equal(native.length, 123);
for (let i = -20; i <= 20; ++i) {
    const offset = (i + 20) * 3;
    assert.deepEqual([w.independent(i), w.nested(i), w.optional(i)], native.slice(offset, offset + 3));
}
assert.equal(w.independent(1), 408);
assert.throws(() => w.interrupted(-1), WebAssembly.RuntimeError);
assert.equal(w.record(), 21);
assert.equal(w.interrupted(13), 13);
assert.equal(w.record(), 21);
const bytes = w.memory.buffer.byteLength;
for (let i = 0; i < 4096; ++i) {
    assert.equal(w.nested(0), native[61]);
    assert.equal(w.optional(i), i * 2);
}
assert.equal(w.memory.buffer.byteLength, bytes);
console.log('closure comparisons passed');
