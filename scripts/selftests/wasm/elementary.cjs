const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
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
