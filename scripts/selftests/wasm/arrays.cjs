const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
const start = Number(w.buffer_start.value);
const end = Number(w.buffer_end.value);
new Uint8Array(w.memory.buffer).fill(83, start, end);
for (let i = 0; i < 10; ++i) assert.equal(w.digit_at(i), 48 + i);
for (const n of [0, 1, 4, 5, 33, 2000]) assert.equal(w.sum(n), n * (n - 1) / 2 || 0);
assert.equal(w.count_drops(), 0);
function check(i) {
    assert.equal(w.early(-i), -i);
    assert.equal(w.count_drops(), i * 2 - 1);
    assert.equal(w.early(i), i + 2);
    assert.equal(w.count_drops(), i * 2);
    assert.equal(w.loops(10), 18);
    assert.equal(w.copy_test(i), 20 + i);
    assert.equal(w.nested(i), i);
    assert.equal(w.run(i), i);
}
check(1);
const highWater = w.memory.buffer.byteLength;
// Enough calls for even a single leaked array per call to grow memory.
for (let i = 2; i <= 4096; ++i) check(i);
for (let i = 0; i < 100; ++i) assert.equal(w.sum(2000), 1999000);
assert.equal(w.memory.buffer.byteLength, highWater);
assert.ok(new Uint8Array(w.memory.buffer, start, end - start).every(x => x === 83));
console.log('array checks passed');
