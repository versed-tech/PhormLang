// Compile bench/wasm_heap.phorm twice at -O2 --target wasm64 with
// --flag wasm-heap-cursor=X --flag wasm-heap-hint=Y. Use 0/0 for full scan,
// 1/0 for cursor only or 1/1 for the default size-aware search.
// node bench/wasm_heap.cjs trace/frag0.wasm trace/frag1.wasm [--sample]
const assert = require('node:assert/strict');
const fs = require('node:fs');
const modules = process.argv.slice(2, 4).map(path => new WebAssembly.Module(fs.readFileSync(path)));
assert.equal(modules.length, 2);
const sample = process.argv.includes('--sample');
const n = 2048;
const cases = [
    ['empty', 0, () => false, 16n],
    ['dense', n, () => false, 64n],
    ['head', n, i => i === 0, 64n],
    ['middle', n, i => i === n / 2, 64n],
    ['tail', n, i => i === n - 2, 64n],
    ['undersized', n, i => i % 2 === 0, 64n],
    ['matched', n, i => i % 2 === 0, 16n, 2],
    ['merge-split', n - 2, i => i % 3 !== 2, 48n, 3],
];

function prepare(mod, count, hole, size, stride) {
    const w = new WebAssembly.Instance(mod).exports;
    const start = w.buffer_start.value;
    const first = w.buffer_end.value + 16n;
    const address = i => first + BigInt(i * 32);
    const guards = [];
    for (let i = 0; i < count; ++i) assert.equal(w.take(16n), address(i));
    let memory = new Uint8Array(w.memory.buffer);
    for (let i = 0; i < count; ++i) {
        if (hole(i)) w.release_bytes(address(i));
        else {
            guards.push(Number(address(i)));
            memory[Number(address(i))] = 173;
        }
    }
    const batch = stride ? count / stride : count ? 2048 : 250000;
    const split = stride === 3;
    const ops = split ? batch * 3 : batch;
    assert.ok(!stride || start + BigInt(ops * 8) <= w.buffer_end.value);
    const sum = stride ? BigInt(batch) * (first + BigInt((batch - 1) * stride * 16))
                       : BigInt(batch) * address(count);
    const expected = split ? 3n * sum + 32n * BigInt(batch) : sum;
    const run = !stride ? () => w.churn(size, batch)
        : split ? () => w.refill(start, batch, size) + w.refill(start, batch * 2, 16n)
                : () => w.refill(start, batch, size);
    if (split) {
        assert.equal(w.refill(start, batch, size), sum);
        const merged = new BigUint64Array(w.memory.buffer, Number(start), batch);
        for (let i = 0; i < batch; ++i) assert.equal(merged[i], address(i * stride));
    }
    const initial = run();
    memory = new Uint8Array(w.memory.buffer);
    const length = memory.byteLength;
    const heapBytes = count * 32 + (stride ? 0 : Number(size) + 16);
    assert.equal(length, Number(w.buffer_end.value) + Math.ceil(heapBytes / 65536) * 65536);
    function check(result) {
        assert.equal(result, expected);
        assert.equal(w.live(), BigInt(guards.length));
        assert.equal(w.memory.buffer.byteLength, length);
        for (const p of guards) assert.equal(memory[p], 173);
        if (stride) {
            const slots = new BigUint64Array(memory.buffer, Number(start), split ? batch * 2 : batch);
            for (let i = 0; i < slots.length; ++i)
                assert.equal(slots[i], address(split ? i + Math.floor(i / 2) : i * stride));
        }
    }
    check(initial);
    function time(reps) {
        let result;
        const begin = performance.now();
        for (let i = 0; i < reps; ++i) result = run();
        const elapsed = performance.now() - begin;
        check(result);
        return elapsed * 1e6 / (ops * reps);
    }
    const warm = time(3);
    const reps = Math.min(4096, Math.max(1, Math.ceil(1e7 / (warm * ops))));
    function finish() {
        for (const p of guards) w.release_bytes(BigInt(p));
        assert.equal(w.live(), 0n);
        assert.equal(w.take(BigInt(heapBytes - 16)), first);
        assert.equal(w.memory.buffer.byteLength, length);
        w.release_bytes(first);
        assert.equal(w.live(), 0n);
    }
    return { measure: () => time(reps), length, first, reps, finish };
}

function summary(values) {
    const a = [...values].sort((x, y) => x - y).slice(1, -1);
    const mean = a.reduce((x, y) => x + y) / a.length;
    const cv = Math.sqrt(a.reduce((s, x) => s + (x - mean) ** 2, 0) / (a.length - 1)) / mean;
    return [mean, cv * 100, a[0], a.at(-1)].map(x => +x.toFixed(2));
}

console.log(process.version, 'ns per allocation/free pair, trimmed mean, CV%, min, max');
for (const [name, ...params] of cases) {
    const peers = modules.map(mod => prepare(mod, ...params));
    assert.equal(peers[0].length, peers[1].length);
    assert.equal(peers[0].first, peers[1].first);
    const times = [[], []];
    for (let i = 0; i < (sample ? 1 : 10); ++i)
        for (const j of [i % 2, 1 - i % 2]) times[j].push(peers[j].measure());
    for (const p of peers) p.finish();
    console.log(name, JSON.stringify({ reps: peers.map(p => p.reps), times }));
    if (!sample) console.log('result', name, ...times.map(summary));
}

// Both instances receive the same trace and carry the live set between batches.
const slots = 512;
const batch = 1536;
let state = 40127;
function random(n) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state >>> 8) % n;
}
const peers = modules.map(mod => new WebAssembly.Instance(mod).exports);
const base = peers[0].buffer_start.value;
const requests = base + BigInt(slots * 8);
const log = requests + BigInt(batch * 8);
const pointers = w => new BigUint64Array(w.memory.buffer, Number(base), slots);
const lengths = new Array(slots);
assert.ok(log + BigInt(batch * 8) <= peers[0].buffer_end.value);
for (let i = 0; i < slots; ++i) {
    lengths[i] = random(256) + 1;
    const addresses = peers.map(w => w.take(BigInt(lengths[i])));
    assert.equal(addresses[0], addresses[1]);
    peers.forEach((w, j) => { pointers(w)[i] = addresses[j]; });
}
const rounds = sample ? 1 : 10;
const batches = 12;
const mixed = [Array(rounds).fill(0), Array(rounds).fill(0)];
for (let r = -batches; r < rounds * batches; ++r) {
    const round = Math.floor(r / batches);
    const stream = new Int32Array(batch * 2);
    for (let i = 0; i < batch; ++i) {
        const slot = random(slots);
        stream[2 * i] = slot;
        stream[2 * i + 1] = lengths[slot] = random(256) + 1;
    }
    for (const j of [round & 1, 1 - (round & 1)]) {
        const w = peers[j];
        new Int32Array(w.memory.buffer, Number(requests), stream.length).set(stream);
        const begin = performance.now();
        w.replace_batch(base, requests, log, batch);
        const elapsed = performance.now() - begin;
        if (round >= 0) mixed[j][round] += elapsed * 1e6 / (batch * batches);
        assert.equal(w.live(), BigInt(slots));
        const ranges = Array.from(pointers(w), (p, i) => [Number(p), lengths[i]]);
        let end = Number(w.buffer_end.value);
        for (const [p, bytes] of ranges.sort((a, b) => a[0] - b[0])) {
            assert.ok(p >= end + 16 && p % 16 === 0);
            end = p + bytes;
        }
        assert.ok(end <= w.memory.buffer.byteLength);
    }
    assert.equal(peers[0].memory.buffer.byteLength, peers[1].memory.buffer.byteLength);
    assert.deepEqual(...peers.map(w => new BigUint64Array(w.memory.buffer, Number(log), batch)));
    assert.deepEqual(...peers.map(pointers));
}
for (const w of peers) {
    for (const p of pointers(w)) w.release_bytes(p);
    assert.equal(w.live(), 0n);
}
console.log('mixed', JSON.stringify(mixed), peers[0].memory.buffer.byteLength);
if (!sample) console.log('result mixed', ...mixed.map(summary));
