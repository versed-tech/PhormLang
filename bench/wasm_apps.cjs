// Compile bench/wasm_apps.phorm (0) and scripts/selftests/wasm/provider.phorm (1)
// at -O2 --target wasm64 with --flag wasm-heap-cursor=X --flag wasm-heap-hint=Y.
// Use 0/0 for base, 1/0 for cursor and 1/1 (default) for hint. Pass the prefix,
// e.g. node bench/wasm_apps.cjs trace/wa2 loads trace/wa20base.wasm etc.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const arms = ['base', 'cursor', 'hint'];
const sample = process.argv.includes('--sample');
const modules = [0, 1].map(i => arms.map(arm => new WebAssembly.Module(
    fs.readFileSync(process.argv[2] + i + arm + '.wasm'))));
const range = (n, f) => Array.from({length: n}, (_, i) => f(i));

function textWork(w, fn, input, expected) {
    let at = w.buffer_start.value;
    const args = [];
    for (const s of input) {
        const n = BigInt(Buffer.byteLength(s));
        assert.ok(at + n <= w.buffer_end.value);
        Buffer.from(w.memory.buffer, Number(at), Number(n)).write(s);
        args.push(at, n);
        at += n;
    }
    const call = w[fn].bind(null, ...args);
    return {
        run: call, expected,
        check() {
            assert.equal(call(), expected, fn);
        }
    };
}

function scale(w, rows, retained) {
    // Two named columns of doubles. Reuse the encoded input across calls.
    const header = [7, 2, rows, 1, 65, 1, 66];
    function encode(input) {
        const out = Buffer.alloc(8 * (header.length + (input ? 3 : 0) + 2 * (rows + 1)));
        let off = 0;
        const word = x => { off = out.writeBigInt64LE(BigInt(x), off); };
        const real = x => { off = out.writeDoubleLE(x, off); };
        if (input) { word(2); word(1); real(2); }
        header.forEach(word);
        for (let c = 0; c < 2; ++c) {
            word(1);
            for (let i = 0; i < rows; ++i) real((i - 3 * c) * (input ? 1 : 2));
        }
        return out;
    }
    const input = encode(true), output = encode(false);
    const p = w.phlux_alloc(BigInt(input.length));
    Buffer.from(w.memory.buffer, Number(p), input.length).set(input);
    const held = range(retained, () => w.scale(p));
    function verify(q) {
        assert.deepEqual(Buffer.from(w.memory.buffer, Number(q), output.length), output);
        w.phlux_free(q);
    }
    return {
        run() {
            const q = w.scale(p);
            const value = new DataView(w.memory.buffer).getFloat64(Number(q) + output.length - 8, true);
            w.phlux_free(q);
            return value;
        },
        expected: (rows - 4) * 2,
        check() { verify(w.scale(p)); },
        finish() {
            held.forEach(verify);
            assert.deepEqual(Buffer.from(w.memory.buffer, Number(p), input.length), input);
            w.phlux_free(p);
        }
    };
}

const cases = [];
for (const n of [8, 128]) {
    const text = JSON.stringify(range(n, i => [i, 'inventory item ' + i, [i + 2, true, null]]));
    cases.push(['json-' + n, 0, w => textWork(w, 'round_trip', [text], text.length)]);
}
for (const n of [16, 384]) {
    const keys = range(n, i => 'warehouse/product/' + i + '/category/' + (i % 5));
    const input = range(n * 4, i => keys[(i * 37) % n]).join('\n');
    const expected = keys.reduce((s, k) => s + k.length * 16, 0);
    cases.push(['counts-' + n, 0, w => textWork(w, 'frequencies', [input], expected)]);
}
const lines = range(120, i => 'instruction number ' + i);
const edits = lines.map((line, i) => i % 10 ? line : 'replacement ' + i);
cases.push(['diff-120', 0, w => textWork(w, 'changes',
    [lines.join('\n'), edits.join('\n')], 12 * 65536 + 12)]);
for (const [rows, held] of [[16, 0], [2048, 0], [16, 128]])
    cases.push(['scale-' + rows + '-held-' + held, 1, w => scale(w, rows, held)]);

function stats(a) {
    const mid = [...a].sort((x, y) => x - y).slice(1, -1);
    const mean = mid.reduce((s, x) => s + x) / mid.length;
    const sd = Math.sqrt(mid.reduce((s, x) => s + (x - mean) ** 2, 0) / (mid.length - 1));
    return [mean, 100 * sd / mean].map(x => +x.toFixed(3));
}

console.log(process.version, 'trimmed us per call and CV% in base, cursor, hint order');
for (const [name, group, make] of cases) {
    const peers = modules[group].map(mod => {
        const w = new WebAssembly.Instance(mod, {phlux: {register() {}}}).exports;
        const job = make(w);
        job.check();
        function time(reps) {
            let total = 0;
            const t = performance.now();
            for (let i = 0; i < reps; ++i) total += job.run();
            const us = (performance.now() - t) * 1000 / reps;
            assert.equal(total, reps * job.expected, name);
            job.check();
            return us;
        }
        // Recalibrate through tier-up. A cold call can take hundreds
        // of times longer than the same call after V8 optimizes it.
        let warm = time(3);
        for (let i = 0; i < 6; ++i)
            warm = time(Math.max(16, Math.min(100000, Math.ceil(30000 / warm))));
        return {w, job, warm, time, bytes: w.memory.buffer.byteLength, us: []};
    });
    const reps = Math.max(1, Math.ceil(20000 / Math.min(...peers.map(p => p.warm))));
    const orders = ['012', '210', '120', '021', '201', '102'];
    for (let i = 0; i < (sample ? 1 : 12); ++i) {
        for (const j of orders[i % orders.length]) {
            const p = peers[j];
            p.us.push(p.time(reps));
        }
    }
    for (const p of peers) {
        p.job.finish?.();
        assert.equal(p.w.memory.buffer.byteLength, p.bytes, name);
    }
    const sizes = peers.map(p => p.w.memory.buffer.byteLength);
    assert.equal(new Set(sizes).size, 1, name);
    console.log(name, reps, JSON.stringify(peers.map(p => p.us)));
    console.log('result', name, sizes[0], JSON.stringify(peers.map(p => sample ? p.us : stats(p.us))));
}
