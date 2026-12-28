// Run with Node and two builds of scripts/selftests/wasm/products.phorm.
// Compare calls through the memory64 interface, including dispatch and packing.
const assert = require('node:assert/strict');
const fs = require('node:fs');
// Append --edges to vary one dimension at a time around a full panel.
const edges = process.argv.at(-1) === '--edges';
const paths = process.argv.slice(2, edges ? -1 : undefined);
assert.equal(paths.length, 2, 'expected baseline.wasm candidate.wasm');
const variants = paths.map(path => {
    const w = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(path))).exports;
    assert.equal(w.fractional(), 0);
    return w;
});

function workload(w, T, shape, reps) {
    const [m, n, k] = shape.map(BigInt);
    const a = w.buffer_start.value, b = a + 16384n, c = b + 16384n;
    assert.ok(Math.max(...shape) ** 2 * T.BYTES_PER_ELEMENT <= 16384 && c + 16384n <= w.buffer_end.value);
    for (const [offset, divisor, count] of [[a, 7, m*k], [b, 11, k*n]]) {
        const input = new T(w.memory.buffer, Number(offset), Number(count));
        for (let i = 0; i < input.length; ++i) input[i] = (i % 17 - 8) / divisor;
    }
    const mm = T === Float32Array ? w.mm32 : w.mm64;
    return {
        result: () => new T(w.memory.buffer, Number(c), Number(m*n)),
        run() {
            let status = 0;
            const start = process.hrtime.bigint();
            for (let j = 0; j < reps; ++j) status |= mm(m, n, k, 0, 1, a, b, 0, c);
            const ns = Number(process.hrtime.bigint() - start) / reps;
            assert.equal(status, 0);
            return ns;
        }
    };
}

function stats(samples) {
    const v = samples.sort((a, b) => a - b).slice(1, -1);
    const mean = v.reduce((a, b) => a + b) / v.length;
    const sd = Math.sqrt(v.reduce((a, x) => a + (x - mean) ** 2, 0) / v.length);
    return [mean, 100 * sd / mean, v[0], v.at(-1)];
}

const shapes = [4, 8, 16, 31, 32, 40].map(s => [s, s, s]);
if (edges) {
    for (let n = 28; n <= 36; ++n) {
        shapes.push([32, n, 32], [32, n, 40]);
        if (n !== 32) shapes.push([n, 32, 32], [32, 32, n]);
    }
}
console.log('type mxnxk reps base_ns cv% min max candidate_ns cv% min max speedup');
for (const T of [Float32Array, Float64Array]) {
    for (const shape of shapes) {
        const reps = Math.max(12, Math.floor(4000000 / (shape[0] * shape[1] * shape[2])));
        const arms = variants.map(w => workload(w, T, shape, reps));
        const results = [[], []];
        for (let r = -4; r < 10; ++r) {
            for (const i of r % 2 ? [1, 0] : [0, 1]) {
                const ns = arms[i].run();
                if (r >= 0) results[i].push(ns);
            }
            assert.deepEqual(arms[0].result(), arms[1].result());
        }
        const [a, b] = results.map(stats);
        console.log(T.name, shape.join('x'), reps, ...[...a, ...b, a[0] / b[0]].map(x => x.toFixed(2)));
    }
}
