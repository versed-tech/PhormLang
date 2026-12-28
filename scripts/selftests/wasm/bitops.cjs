const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
const addr = w.buffer_start.value;
const high = new DataView(w.memory.buffer, Number(addr), 8);
const mask = (1n << 64n) - 1n;
function check(a, b) {
    assert.equal(w.folded(a, b), BigInt.asIntN(64, (a * b) ^ ((a * b) >> 64n)));
    const lo = Number(BigInt.asUintN(32, a));
    assert.equal(w.negate8(lo), -lo & 255);
    assert.equal(w.negate16(lo), -lo & 65535);
    assert.equal(w.invert8(lo), ~lo & 255);
    assert.equal(w.invert16(lo), ~lo & 65535);
    assert.equal(w.rotate32(lo), (lo >>> 7) | (lo << 25));
    assert.equal(w.rotate64(a), BigInt.asIntN(64, (a << 45n) | (a >> 19n)));
    assert.equal(w.invert32(Number(BigInt.asUintN(32, a))), Number(BigInt.asIntN(32, ~a)));
    assert.equal(w.invert64(a), BigInt.asIntN(64, ~a));
    const bits = a.toString(2);
    const width = a === 0n ? 0 : bits.length;
    assert.equal(w.leading(a), BigInt(64 - width));
    assert.equal(w.trailing(a), BigInt(a === 0n ? 64 : width - bits.lastIndexOf('1') - 1));
    assert.equal(w.ones(a), BigInt(bits.replaceAll('0', '').length));
    assert.equal(w.highest(a), a === 0n ? 127n : BigInt(width - 1));
    assert.equal(w.width(a), BigInt(width));
    assert.equal(w.product(a, b, addr), BigInt.asIntN(64, a * b));
    assert.equal(high.getBigUint64(0, true), (a * b) >> 64n);
}
check(0n, 0n);
check(mask, mask);
for (let i = 0n; i < 64n; ++i) {
    check(1n << i, mask);
    check(mask ^ (1n << i), mask - 1n);
}
let seed = 17n;
const draw = () => seed = (seed * 6364136223846793005n + 1442695040888963407n) & mask;
for (let i = 0; i < 2048; ++i) check(draw(), draw());
for (const [after, next] of [[0n,63n], [62n,63n], [63n,64n], [64n,255n], [255n,-1n]]) {
    assert.equal(w.scan(after), next);
}
console.log('bitops checks passed');
