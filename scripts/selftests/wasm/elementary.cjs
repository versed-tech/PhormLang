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
    assert.equal(w.signed32(-123456789, n), -123456789 >> n);
    assert.equal(w.signed64(-123456789012345n, n), -123456789012345n >> BigInt(n & 63));
    const shifted = 0x8000000000000001n >> BigInt(n & 63);
    assert.equal(w.right64(0x8000000000000001n, n), BigInt.asIntN(64, shifted));
}
for (const x of [-1, -0, 0, 2, 4, Infinity, NaN]) {
    assert.equal(w.root(x), Math.sqrt(x));
    assert.equal(w.root32(x), Math.fround(Math.sqrt(x)));
}
assert.equal(w.fixed32(-257), -3);
for (const x of [-1, 0x123480f0, 0x8000, 0x7fff, 0]) {
    assert.equal(w.high_nibble(x), (x & 255) >>> 4);
    assert.equal(w.signed_half(x), (x << 16) >> 21);
    for (const n of [0, 1, 7, 8, 15, 16, 31, 32, 33]) {
        assert.equal(w.promoted_shift(x, n), (x & 255) << n);
        assert.equal(w.byte_shift(x, n), (x << n) & 255);
        assert.equal(w.half_shift(x, n), (x & 65535) >>> n);
        assert.equal(w.signed_byte(x, n), ((x << 24) >> 24) >> n);
    }
}
assert.equal(w.fixed64(-(1n << 40n) - 1n), -3n);
for (const suffix of ['', '32']) {
    const belowHalf = 0.5 - 2 ** (suffix ? -25 : -54);
    for (const [x, even, away] of [
        [-0, -0, -0], [0, 0, 0], [belowHalf, 0, 0], [-belowHalf, -0, -0],
        [0.5, 0, 1], [-0.5, -0, -1], [1.5, 2, 2], [-1.5, -2, -2],
        [2.5, 2, 3], [-2.5, -2, -3], [3.75, 4, 4], [-3.75, -4, -4],
        [Infinity, Infinity, Infinity], [-Infinity, -Infinity, -Infinity], [NaN, NaN, NaN]
    ]) {
        assert.equal(w['down' + suffix](x), Math.floor(x));
        assert.equal(w['up' + suffix](x), Math.ceil(x));
        assert.equal(w['cut' + suffix](x), Math.trunc(x));
        assert.equal(w['nearest' + suffix](x), even);
        assert.equal(w['away' + suffix](x), away);
    }
}
const e = 2 ** -23, t = 2 ** -149, max = (2 - e) * 2 ** 127;
for (const [a, b, c, answer] of [
    [1+e, 1-e, -1, -e*e], [max, 2, -max, max], [max, 2, 0, Infinity],
    [t, 0.5, 0, 0], [-t, 0.5, 0, -0], [t, 0.5, t, 2*t],
    [-0, 1, -0, -0], [1, 1, -1, 0], [Infinity, 0, 1, NaN],
    [1, Infinity, -Infinity, NaN], [1, NaN, 2, NaN], [max, max, -Infinity, -Infinity],
    // The exact products are binary32 midpoints. The tiny addend
    // disappears in binary64 but must still break the tie.
    [1+e, 1.5, 0, 1.5+2*e], [1+e, 1.5, -t, 1.5+e],
    [1+3*e, 1.5, t, 1.5+5*e], [-1-e, 1.5, t, -1.5-e],
    [-1-3*e, 1.5, -t, -1.5-5*e]
]) assert.equal(w.fused32_test(a, b, c), answer, [a, b, c].join(','));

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
    assert.equal(w.product_error(a,b), Number(residual) / 2**104);
}
for (const x of [-50, -1, -0.1, 0, 0.1, 1, 50]) {
    assert.ok(Math.abs(w.expo(x) - Math.exp(x)) <= 2*eps*Math.exp(x));
    assert.ok(Math.abs(w.ln(Math.exp(x)) - x) <= 2*eps*Math.max(1, Math.abs(x)));
}
// Use the same correctly rounded tables and bounds as the
// native math self-test. See ref_data.phorm for the PHREF001 layout.
const data = require('node:fs').readFileSync(require('node:path').join(__dirname, '../math_ref.bin'));
assert.equal(data.toString('ascii', 0, 8), 'PHREF001');
const tables = new Map([
    ['EXP_REF_F', [4, w.expo32]], ['LOG_REF_F', [4, w.ln32]],
    ['EXP_REF_D', [8, w.expo]], ['LOG_REF_D', [8, w.ln]],
    ['FMOD_REF_F', [4, w.rem32, 3]], ['FMOD_REF_D', [8, w.rem, 3]]
]);
const word = at => Number(data.readBigUInt64LE(at));
const pad = n => Math.ceil(n / 8) * 8;
let pos = 16;
for (let i = 0; i < word(8) && tables.size; ++i) {
    const length = word(pos);
    const name = data.toString('ascii', pos + 8, pos + 8 + length);
    pos += 8 + pad(length);
    const width = word(pos), count = word(pos + 8), start = pos + 16;
    pos = start + pad(count * width);
    if (!tables.has(name)) continue;
    const [size, fn, columns = 2] = tables.get(name);
    assert.equal(width, size);
    assert.ok(count > 0 && count % columns === 0);
    const storage = new ArrayBuffer(width);
    const values = width === 4 ? new Float32Array(storage) : new Float64Array(storage);
    const bits = width === 4 ? new Uint32Array(storage) : new BigUint64Array(storage);
    const read = at => width === 4 ? data.readFloatLE(at) : data.readDoubleLE(at);
    for (let j = 0; j < count; j += columns) {
        const at = start + j * width;
        if (columns === 3) {
            const x = read(at), y = read(at + width);
            assert.equal(fn(x, y), read(at + 2 * width), name + ' at ' + x + ', ' + y);
            continue;
        }
        const x = read(at), expected = read(at + width), actual = fn(x);
        if (Object.is(actual, expected)) continue;
        assert.ok(Number.isFinite(actual) && Number.isFinite(expected));
        assert.equal(Math.sign(actual), Math.sign(expected));
        values[0] = actual;
        const a = BigInt(bits[0]);
        values[0] = expected;
        const diff = a - BigInt(bits[0]);
        assert.ok(diff >= -1n && diff <= 1n, name + ' at ' + x + ' differs by ' + diff + ' ulps');
    }
    tables.delete(name);
}
assert.equal(tables.size, 0);
for (const fn of [w.rem, w.rem32]) {
    assert.equal(fn(-8, 2), -0);
    assert.equal(fn(-7, Infinity), -7);
    assert.equal(fn(Infinity, 2), NaN);
    assert.equal(fn(1, 0), NaN);
    assert.equal(fn(NaN, 1), NaN);
}
assert.equal(w.cdf(0), 0.5);
assert.ok(Math.abs(w.cdf(-1) - 0.15865525393145705) <= eps);
console.log('elementary checks passed');
