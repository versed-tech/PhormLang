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

// a * b + c worked out in integers and rounded once to the nearest, a tie to the even one.
const scratch = new DataView(new ArrayBuffer(8));
const fromBits = u => { scratch.setBigUint64(0, u); return scratch.getFloat64(0); };
const toBits = x => { scratch.setFloat64(0, x); return scratch.getBigUint64(0); };
const hidden = 1n << 52n;
function integerAndExponent(x) {
    const u = toBits(x), field = Number((u >> 52n) & 2047n);
    const m = (u & (hidden - 1n)) | (field ? hidden : 0n);
    return [u >> 63n ? -m : m, (field || 1) - 1075];
}
function exactFused(a, b, c) {
    const [x, ex] = integerAndExponent(a), [y, ey] = integerAndExponent(b), [z, ez] = integerAndExponent(c);
    let e = Math.min(ex + ey, ez);
    const sum = (x * y << BigInt(ex + ey - e)) + (z << BigInt(ez - e));
    let m = sum < 0n ? -sum : sum;
    if (m === 0n) return 0;
    const drop = Math.max(m.toString(2).length - 53, -1074 - e);
    if (drop > 0) {
        const half = 1n << BigInt(drop - 1), rest = m & (2n * half - 1n);
        m >>= BigInt(drop);
        e += drop;
        if (rest > half || (rest === half && (m & 1n))) ++m;
    }
    // The hidden bit carries into the exponent field, also from a mantissa that rounded up to 2^53.
    const length = m.toString(2).length;
    if (length + e > 1024) return sum < 0n ? -Infinity : Infinity;
    const shift = Math.min(53 - length, e + 1074);
    const u = (BigInt(e - shift + 1074) << 52n) + (shift < 0 ? m >> BigInt(-shift) : m << BigInt(shift));
    return sum < 0n ? -fromBits(u) : fromBits(u);
}
// An addend below the product's last bit, where the product is all but halfway.
const nearHalfway = [-9.64162826555394e+60, -3.5725576976577665e+139, -4.3494346480343866e+167];
assert.equal(w.fused(...nearHalfway), 3.444527327805943e+200);   // what x64's instruction gives
let state = 99;
function random(n) {
    state = (Math.imul(state, 1103515245) + 12345) >>> 0;
    return ((state ^ (state >>> 15)) >>> 0) % n;
}
// Long runs of ones or zeros at the end make ties and near ties common.
function randomDouble(exponent) {
    let m = (BigInt(random(2 ** 32)) << 20n) | BigInt(random(2 ** 20));
    const run = (1n << BigInt(random(52))) - 1n, kind = random(4);
    if (kind === 0) m &= ~run;
    if (kind === 1) m |= run;
    const field = BigInt(Math.max(1, Math.min(2046, exponent + 1023)));
    return fromBits((BigInt(random(2)) << 63n) | (field << 52n) | (m & (hidden - 1n)));
}
for (let i = 0; i < 40000; ++i) {
    // Exponents around the edges of fused64's fast path, in the middle of it, and anywhere.
    const range = [20, 460, 1022][i % 3];
    const ea = random(2 * range) - range, eb = random(2 * range) - range;
    const a = randomDouble(ea), b = randomDouble(eb), product = a * b;
    let c;
    switch (random(4)) {
        case 0: c = -product; break;
        case 1: c = fromBits(toBits(-product) ^ BigInt(random(8))); break;
        case 2: c = randomDouble(ea + eb + random(240) - 120); break;
        default: c = randomDouble(ea + eb + random(6) - 3);
    }
    if (!Number.isFinite(c)) c = randomDouble(random(2000) - 1000);
    assert.ok(w.fused(a, b, c) === exactFused(a, b, c), [a, b, c].join(','));
}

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
    ['POW_REF_D', [8, w.power, 3]], ['EXPM1_REF_D', [8, w.expo_less_one]],
    ['LOG10_REF_D', [8, w.ln_ten]], ['LOG1P_REF_D', [8, w.ln_one_plus]],
    ['SIN_REF_D', [8, [w.sine, w.sine_acc]]], ['COS_REF_D', [8, [w.cosine, w.cosine_acc]]],
    ['TAN_REF_D', [8, [w.tangent, w.tangent_acc]]],
    ['ASIN_REF_D', [8, w.arcsine]], ['ACOS_REF_D', [8, w.arccosine]], ['ATAN_REF_D', [8, w.arctangent]],
    ['ATAN2_REF_D', [8, [w.angle, w.angle_acc], 3]], ['ATAN2_REF_F', [4, w.angle32, 3]],
    ['SINH_REF_D', [8, w.hyperbolic_sine]], ['COSH_REF_D', [8, w.hyperbolic_cosine]],
    ['TANH_REF_D', [8, w.hyperbolic_tangent]], ['CBRT_REF_D', [8, w.cube_root]],
    ['ERF_REF_D', [8, w.error_function]], ['ERFC_REF_D', [8, w.error_complement]],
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
    const [size, functions, columns = 2] = tables.get(name);
    assert.equal(width, size);
    assert.ok(count > 0 && count % columns === 0);
    const storage = new ArrayBuffer(width);
    const values = width === 4 ? new Float32Array(storage) : new Float64Array(storage);
    const bits = width === 4 ? new Uint32Array(storage) : new BigUint64Array(storage);
    const read = at => width === 4 ? data.readFloatLE(at) : data.readDoubleLE(at);
    for (const fn of [functions].flat()) for (let j = 0; j < count; j += columns) {
        const at = start + j * width;
        const x = Array.from({length: columns - 1}, (_, k) => read(at + k * width));
        const expected = read(at + (columns - 1) * width), actual = fn(...x);
        if (Object.is(actual, expected)) continue;
        assert.ok(!name.startsWith('FMOD'), name + ' at ' + x);   // exact by definition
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
