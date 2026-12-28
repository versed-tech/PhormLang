const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('fs').readFileSync('program.wasm'));
const w = new WebAssembly.Instance(mod).exports;
function test(name, arg, message, order) {
    assert.throws(() => w[name](arg), WebAssembly.RuntimeError);
    const p = Number(w.panic_message.value);
    const b = Buffer.from(w.memory.buffer);
    assert.ok(p > 0 && p < b.length);
    assert.equal(b.toString('utf8', p, b.indexOf(0, p)), message);
    assert.equal(w.record(), order, name);
    assert.equal(w.panic_message.value, 0n);
}
function round() {
    test('callback', -1, 'a message that lives on the heap', 321);
    assert.equal(w.callback(17), 17);
    assert.equal(w.record(), 921);
    test('run', -1, 'a message that lives on the heap', 321);
    test('chain', 3, 'array at: index 4 out of range, length 3', 1234);
    test('later', 2, 'in loop', 231);
    test('build_test', -1, 'return slot', 6);
}
assert.equal(w.run(1), 2);
assert.equal(w.record(), 921);
assert.equal(w.build_test(1), 43);
assert.equal(w.record(), 76);
round();
const high = w.memory.buffer.byteLength;
for (let i = 0; i < 2500; ++i) round();
assert.equal(w.memory.buffer.byteLength, high);
test('cleanup_call', 0, 'outer', 6);
w.normal_exit(0);
assert.equal(w.record(), 8);
test('normal_exit', 1, 'in destructor', 0);
test('dtor', -1, 'first panic', 0);
console.log('unwind checks passed');
