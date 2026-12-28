const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
const view = new DataView(w.memory.buffer);
const start = w.buffer_start.value;
const end = BigInt(view.byteLength);
for (const [sum, width] of [[w.sum32, 4], [w.sum64, 8]]) {
    const lanes = 16 / width;
    const put = (p, x) => view[width === 4 ? 'setFloat32' : 'setFloat64'](Number(p), x, true);
    const read = p => Array.from({length: lanes}, (_, j) =>
        view[width === 4 ? 'getFloat32' : 'getFloat64'](Number(p) + j * width, true));
    const weights = start + 1n, rows = start + 35n, dst = end - 16n;
    const stride = BigInt(width);
    const tail = width === 4 ? w.tail32 : w.tail64;
    for (let n = 1; n < lanes; ++n) {
        const size = BigInt(n) * stride;
        const src = end - 2n * size;
        put(weights, 2);
        put(weights + stride, 3);
        for (let j = 0; j < 2 * n; ++j) put(src + BigInt(j) * stride, j + 1);
        // Read the last two rows, then overwrite the last one in place.
        tail(end - size, weights, src, BigInt(n));
        const last = read(dst).slice(-n);
        assert.deepEqual(last, Array.from({length:n}, (_, j) => 5 * (j + 1) + 3 * n));
        assert.throws(() => tail(rows, weights, src + 1n, BigInt(n)), WebAssembly.RuntimeError);
        assert.throws(() => tail(end - size + 1n, weights, rows, BigInt(n)), WebAssembly.RuntimeError);
    }
    put(weights, 2);
    put(weights + 2n * stride, -3);
    for (let i = 0; i < 2 * lanes; ++i) put(rows + BigInt(i) * stride, i + 1);
    sum(dst, weights + 2n * stride, -2n, rows, BigInt(lanes), 2n);
    assert.deepEqual(read(dst), Array.from({length: lanes}, (_, j) => 2 * lanes - j - 1));
    // Both source vectors must be read before the overlapping store.
    sum(rows, weights, 0n, rows + 16n, -BigInt(lanes), 2n);
    assert.deepEqual(read(rows), Array.from({length: lanes}, (_, j) => 2 * (lanes + 2 * j + 2)));
    for (const n of [0n, -1n]) {
        sum(dst, 0n, 1n, 0n, 1n, n);
        assert.deepEqual(read(dst), Array(lanes).fill(0));
    }
    for (const [d, a, b] of [[0n, weights, rows], [dst, 0n, rows], [dst, weights, 0n],
                             [dst + 1n, weights, rows], [dst, end - stride + 1n, rows],
                             [dst, weights, dst + 1n]]) {
        assert.throws(() => sum(d, a, 1n, b, 1n, 1n), WebAssembly.RuntimeError);
    }
}
console.log('simd checks passed');
