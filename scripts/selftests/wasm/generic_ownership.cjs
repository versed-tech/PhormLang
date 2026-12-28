const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
const baseline = w.live();
assert.ok(baseline > 0n);
for (let n = 0; n < 100; ++n) {
    assert.equal(w.imported_move(n), 2 * n + 9);
    assert.equal(w.live(), baseline);
    assert.equal(w.exercise(n), 21 + n);
    assert.equal(w.live(), baseline);
}
w.phorm_shutdown();
console.log('generic_ownership checks passed');
