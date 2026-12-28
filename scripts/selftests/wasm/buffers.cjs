const assert = require('node:assert/strict');
const fs = require('node:fs');
const level = process.argv[3];
const file = 'program.wasm';
const expected = fs.readFileSync('native.txt', 'utf8').trim().split(/\s+/).map(Number);
assert.equal(expected.length, 5880);
const mod = new WebAssembly.Module(fs.readFileSync(file));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
for (const x of [-2147483648, -47, 0, 47, 2147483647])
    assert.equal(w.negate(x), (0 - x) | 0);
for (const x of [-(1n << 63n), -47n, 0n, 1n << 40n, (1n << 63n) - 1n])
    assert.equal(w.negate64(x), BigInt.asIntN(64, -x));
for (let i = -1; i <= 10; ++i)
    assert.equal(w.digit(i), i < 0 || i >= 10 ? -1 : 48 + i);
const start = w.buffer_start.value;
const buf = w.memory.buffer;
{
    const region = new Uint8Array(buf, Number(start), 640);
    const initial = Uint8Array.from(region, (_, i) => (i * 43 + 7) & 255);
    const ptr = i => start + BigInt(i);
    for (const n of [0, 1, 7, 16, 31, 64, 96, 255]) {
        for (const [d, s] of [[3, 321], [321, 3], [7, 7], [8, 7], [7, 8]]) {
            region.set(initial);
            w.moveBytes(ptr(d), ptr(s), BigInt(n));
            const wanted = initial.slice().copyWithin(d, s, s + n);
            assert.deepEqual(region, wanted);
            if (Math.abs(d - s) >= n) {
                region.set(initial);
                w.copyBytes(ptr(d), ptr(s), BigInt(n));
                assert.deepEqual(region, wanted);
            }
        }
        for (const value of [0, -1, 0x1234]) {
            region.set(initial);
            w.fillBytes(ptr(3), value, BigInt(n));
            assert.deepEqual(region, initial.slice().fill(value, 3, 3 + n));
        }
    }
    region.set(initial);
    w.copyBlock(ptr(3), ptr(321));
    assert.deepEqual(region, initial.slice().copyWithin(3, 321, 417));
    w.clearBlock(ptr(3));
    assert.deepEqual(region, initial.slice().fill(0, 3, 99));
    const end = BigInt(buf.byteLength);
    w.fillBytes(end - 1n, 0x1aa, 1n);
    assert.equal(new Uint8Array(buf).at(-1), 0xaa);
    for (const op of [w.copyBytes, w.moveBytes]) {
        op(0n, 0n, 0n);
        assert.throws(() => op(start, 0n, 1n), WebAssembly.RuntimeError);
        assert.throws(() => op(0n, start, 1n), WebAssembly.RuntimeError);
        assert.throws(() => op(end - 1n, start, 2n), WebAssembly.RuntimeError);
        assert.throws(() => op(start, end - 1n, 2n), WebAssembly.RuntimeError);
        assert.throws(() => op(start, ptr(4), 1n << 32n), WebAssembly.RuntimeError);
    }
    w.fillBytes(0n, 77, 0n);
    assert.throws(() => w.fillBytes(0n, 77, 1n), WebAssembly.RuntimeError);
    assert.throws(() => w.fillBytes(start, 77, 1n << 32n), WebAssembly.RuntimeError);
    assert.throws(() => w.fillBytes(end - 1n, 77, 2n), WebAssembly.RuntimeError);
    assert.equal(new Uint8Array(buf).at(-1), 0xaa);
    assert.deepEqual(region, initial.slice().fill(0, 3, 99));
}
const ints = new Int32Array(buf, Number(start), 48);
let cursor = 0;
for (let rows = 0; rows <= 4; ++rows) {
    for (let cols = 0; cols <= 5; ++cols) {
        for (const index of [0, 1, 2, 24]) {
            ints.forEach((_, i) => ints[i] = i * 7 - 103);
            const sum = w.grid(start + BigInt(index * 4), start + 4n, rows, cols);
            assert.deepEqual([sum, ...ints], expected.slice(cursor, cursor + 49),
                JSON.stringify({level, rows, cols, index}));
            cursor += 49;
        }
    }
}
assert.equal(cursor, expected.length);
assert.equal(w.widen(-2), -2n);
assert.equal(w.wideadd(-4, 1n), -3n);
assert.equal(w.widecalc(1, 3), -2n);
ints[0] = -99;
assert.equal(w.wideindex(start + 4n, -1), -99n);
assert.equal(w.unsignedwide(-1), 4294967295n);
assert.throws(() => w.grid(0n, start, 1, 1), WebAssembly.RuntimeError);
assert.throws(() => w.grid(start + 2n ** 32n, start, 1, 1), WebAssembly.RuntimeError);
assert.throws(() => w.grid(BigInt(buf.byteLength - 2), start, 1, 1), WebAssembly.RuntimeError);

const doubles = new Float64Array(buf, Number(start), 4);
doubles.set([1.25, -2, -0, Infinity]);
assert.equal(w.scale(start, doubles.length, -2.75), undefined);
assert.deepEqual([...doubles], [-3.4375, 5.5, 0, -Infinity]);
assert.equal(w.factor(-3), -7.5);
doubles.set([1, 2, -2.5, 4]);
assert.equal(w.dot(start, start + 16n, 2), 5.5);
assert.equal(w.dot(0n, 0n, 0), 0);
const floats = new Float32Array(buf, Number(start), 3);
floats.set([123, 1.0000001192092896, -123]);
const rounded = Math.fround(Math.fround(floats[1] * floats[1]) - 1);
assert.equal(w.affine(start, 1, floats[1], -1), rounded);
assert.deepEqual([...floats], [123, rounded, -123]);

const big = new BigInt64Array(buf, Number(start), 2);
big.set([-10n, 2n ** 40n]);
assert.equal(w.large(start, 0, -2n), -6n);
assert.equal(w.large(start, 1, 1n), 3n * 2n ** 40n);
assert.deepEqual([...big], [-2n, 2n ** 40n]);

const dst = start + 1024n;
const signed = new Int8Array(buf, Number(start), 256);
const shorts = new Int16Array(buf, Number(dst), 256);
for (let i = 0; i < 256; ++i) {
    signed[i] = i - 128;
    assert.equal(w.narrow(dst, start, i), signed[i]);
    assert.equal(shorts[i], signed[i]);
}
const words = new Uint16Array(buf, Number(start), 256);
const bytes = new Uint8Array(buf, Number(dst), 256);
for (let i = 0; i < 256; ++i) {
    words[i] = 0xff00 + i;
    assert.equal(w.bytesum(dst, start, i), i);
    assert.equal(bytes[i], i);
}
console.log(level, '120 native grid comparisons, store traps, floats, i64 and narrow buffers passed');
