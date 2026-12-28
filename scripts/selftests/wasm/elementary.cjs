const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
// Use BigInt to compare the exact truncated integer with signed bounds.
// Round the float input before computing that reference.
for (const [convert, bits, round] of [
    [w.i32f, 32, Math.fround], [w.i32d, 32, Number],
    [w.i64f, 64, Math.fround], [w.i64d, 64, Number]
]) {
    const limit = 2 ** (bits - 1);
    const bound = BigInt(limit);
    for (const value of [0, -0, 0.99, -0.99, 17.9, -17.9, NaN, Infinity, -Infinity,
        Number.MIN_VALUE, Number.MAX_VALUE, limit - 0.25, -limit - 0.9,
        limit, -limit, limit + 1, -limit - 1,
        limit - limit * 2 ** -53, limit - limit * 2 ** -24,
        -limit + limit * 2 ** -53, -limit + limit * 2 ** -24]) {
        const x = round(value);
        const n = Number.isFinite(x) ? BigInt(Math.trunc(x)) : -bound;
        const expected = n >= -bound && n < bound ? n : -bound;
        assert.equal(convert(value), bits === 32 ? Number(expected) : expected,
            convert.name + ' input ' + value);
    }
}
assert.equal(w.widen_signed(-3.75), -3n);
assert.equal(w.widen_unsigned(-3.75), 4294967293n);
assert.equal(w.widen_unsigned(NaN), 2147483648n);
for (const n of [-1, 0, 1, 31, 32, 33, 63, 64, 65, 127]) {
    assert.equal(w.left32(3, n), 3 << n);
    const shifted = 0x8000000000000001n >> BigInt(n & 63);
    assert.equal(w.right64(0x8000000000000001n, n), BigInt.asIntN(64, shifted));
}
for (const x of [-1, -0, 0, 2, 4, Infinity, NaN]) {
    assert.equal(w.root(x), Math.sqrt(x));
    assert.equal(w.root32(x), Math.fround(Math.sqrt(x)));
}
const eps = Number.EPSILON, tiny = Number.MIN_VALUE, big = Number.MAX_VALUE;
for (const [a,b,c,expected] of [
    [1+eps, 1-eps, -1, -eps*eps],
    [1+eps, 2-eps, -2, eps-eps*eps],
    [2-eps, 2-eps, -4, -4*eps+eps*eps],
    [big, 2, -big, big], [big, 2, -Infinity, -Infinity],
    [tiny, 0.5, tiny, 2*tiny], [tiny, 0.5, -tiny, -0],
    [1, eps/2, 1, 1], [1, eps/2, 1+eps, 1+2*eps],
    [1, 1, -1, 0], [-0, 1, -0, -0], [Infinity, 0, 1, NaN],
    [1, Infinity, -Infinity, NaN], [1, NaN, 2, NaN]
]) assert.equal(w.fused(a,b,c), expected, [a,b,c].join(','));

// Compare exact integer products after subtracting the rounded product.
// These inputs have 52 fractional bits and the residual fits in a double.
const one = 1n << 52n;
let seed = 17n;
function mantissa() {
    seed = (seed * 6364136223846793005n + 1n) & (one - 1n);
    return one + seed;
}
for (let i = 0; i < 2048; ++i) {
    const x = mantissa(), y = mantissa();
    const a = Number(x) / 2**52, b = Number(y) / 2**52;
    const residual = x*y - BigInt(a*b * 2**104);
    assert.equal(w.fused(a,b,-(a*b)), Number(residual) / 2**104);
}
for (const x of [-50, -1, -0.1, 0, 0.1, 1, 50]) {
    assert.ok(Math.abs(w.expo(x) - Math.exp(x)) <= 2*eps*Math.exp(x));
    assert.ok(Math.abs(w.ln(Math.exp(x)) - x) <= 2*eps*Math.max(1, Math.abs(x)));
}
assert.equal(w.cdf(0), 0.5);
assert.ok(Math.abs(w.cdf(-1) - 0.15865525393145705) <= eps);
console.log('elementary checks passed');
