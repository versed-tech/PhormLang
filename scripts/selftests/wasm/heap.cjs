const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
const start = w.buffer_start.value;
const end = w.buffer_end.value;
const bytes = () => new Uint8Array(w.memory.buffer);
assert.equal(end, BigInt(bytes().length));
assert.ok(start < end);
bytes().fill(91, Number(start), Number(end));
w.release_bytes(0n);
assert.equal(w.live(), 0n);
const a = w.take(16n);
const b = w.reserve_bytes(16n);
const c = w.resize_bytes(0n, 16n);
assert.ok(a >= end && b > a && c > b);
assert.equal((a | b | c) % 16n, 0n);
bytes().fill(77, Number(a), Number(a + 16n));
bytes()[c] = 93;
w.release_bytes(a);
w.release_bytes(b);
assert.equal(w.take(48n), a);
assert.ok(bytes().slice(Number(a), Number(a + 48n)).every(x => x === 0));
w.release_bytes(a);
assert.equal(w.take(16n), a);
assert.equal(w.take(16n), b);
bytes()[a] = 7;
bytes()[a + 15n] = 19;
const grown = w.resize_bytes(a, 70000n);
assert.equal(w.live(), 3n);
assert.ok(grown > c);
assert.equal(bytes()[grown], 7);
assert.equal(bytes()[grown + 15n], 19);
assert.equal(w.resize_bytes(grown, 10n), grown);
assert.throws(() => w.resize_bytes(grown, 1n << 40n), WebAssembly.RuntimeError);
assert.equal(bytes()[grown], 7);
assert.equal(w.resize_bytes(grown, 0n), 0n);
assert.equal(w.live(), 2n);
assert.throws(() => w.release_bytes(grown), WebAssembly.RuntimeError);
assert.throws(() => w.release_bytes(start), WebAssembly.RuntimeError);
assert.equal(bytes()[c], 93);
w.release_bytes(b);
w.release_bytes(c);
const empty = [w.take(0n), w.reserve_bytes(0n), w.resize_bytes(0n, 0n)];
assert.equal(new Set(empty).size, 3);
assert.equal(w.live(), 3n);
for (const p of empty) {
    assert.ok(p >= end);
    w.release_bytes(p);
}
const highWater = bytes().length;
for (let i = 0; i < 100; ++i) assert.equal(w.work(16n), 17);
assert.equal(bytes().length, highWater);
assert.equal(w.buffer_end.value, end);
assert.ok(bytes().slice(Number(start), Number(end)).every(x => x === 91));
const other = new WebAssembly.Instance(mod).exports;
assert.equal(other.take(16n), a);
assert.equal(other.live(), 1n);
assert.equal(w.live(), 0n);
assert.equal(new Uint8Array(other.memory.buffer)[start], 0);

// A large allocation must leave an earlier undersized hole available.
// Moving a live block can then create an even earlier candidate.
const h = new WebAssembly.Instance(mod).exports;
const first = h.take(16n);
const hole = h.take(16n);
const guard = h.take(16n);
const large = h.take(112n);
h.release_bytes(hole);
h.release_bytes(large);
assert.equal(h.take(48n), large);
assert.equal(h.take(16n), hole);
assert.equal(h.take(48n), large + 64n);
assert.ok(h.resize_bytes(first, 1024n) > large);
assert.equal(h.take(16n), first);
h.release_bytes(guard);
h.release_bytes(hole);
assert.equal(h.take(48n), hole);
assert.equal(h.live(), 5n);

// The last block's space is free for a request of any size.
const t = new WebAssembly.Instance(mod).exports;
const tail = t.take(16n);
t.release_bytes(tail);
assert.equal(t.take(64n), tail);

// Moving the separator joins the free blocks on both sides of it.
const m = new WebAssembly.Instance(mod).exports;
const small = m.take(16n);
const separator = m.take(16n);
const big = m.take(112n);
m.release_bytes(small);
m.release_bytes(big);
assert.equal(m.take(48n), big);
m.release_bytes(big);
assert.equal(m.take(64n), big);
assert.equal(m.take(16n), small);
m.release_bytes(small);
m.release_bytes(big);
assert.equal(m.take(48n), big);
assert.ok(m.resize_bytes(separator, 512n) > big);
assert.equal(m.take(48n), small);
assert.equal(m.live(), 3n);

// A freed block that merged into the one before it is still known to be free.
const d = new WebAssembly.Instance(mod).exports;
const [left, right, last] = [d.take(16n), d.take(16n), d.take(16n)];
d.release_bytes(left);
d.release_bytes(right);
assert.throws(() => d.release_bytes(right), WebAssembly.RuntimeError);
assert.throws(() => d.release_bytes(left), WebAssembly.RuntimeError);
assert.equal(d.take(48n), left);
d.release_bytes(last);
assert.throws(() => d.release_bytes(last), WebAssembly.RuntimeError);

// Any order of calls: each block keeps its bytes, and the blocks tile the heap with no
// two free ones side by side and none at the end.
const s = new WebAssembly.Instance(mod).exports;
let seed = 12345;
const random = n => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return Math.floor(seed / 4294967296 * n); };
const size = () => { const k = random(20); return k < 12 ? random(100) : k < 19 ? random(3000) : random(200000); };
const live = [];
function holds(block) {
    const m = new Uint8Array(s.memory.buffer, block.at, block.n);
    return m.every(x => x === block.mark);
}
function fill(block, from) { new Uint8Array(s.memory.buffer, block.at, block.n).fill(block.mark, from); }
function wellFormed() {
    const m = new DataView(s.memory.buffer);
    const word = at => Number(m.getBigUint64(at, true));
    const starts = new Map(live.map(b => [b.at - 16, b]));
    const stop = Math.max(...live.map(b => b.at - 16 + word(b.at - 16) - word(b.at - 16) % 16), Number(s.buffer_end.value));
    let at = Number(s.buffer_end.value), previous = 0, seen = 0;
    while (at < stop) {
        const head = word(at), span = head - head % 16;
        assert.ok(span >= 32 && at + span <= stop);
        assert.equal(head % 16, starts.has(at) ? previous * 2 : 1);
        if (starts.has(at)) { assert.equal(word(at + 8), starts.get(at).n); ++seen; previous = 0; }
        else { assert.equal(word(at + span - 8), span); previous = 1; }
        at += span;
    }
    assert.equal(seen, live.length);
    assert.equal(s.live(), BigInt(live.length));
}
for (let i = 0; i < 20000; ++i) {
    const op = random(100);
    const wanted = i % 4000 < 2000 ? 60 : 40; // the heap grows, then shrinks
    if (op < wanted || !live.length) {
        const n = size(), zeroed = random(2);
        const block = {at: Number(zeroed ? s.take(BigInt(n)) : s.reserve_bytes(BigInt(n))), n, mark: 0};
        assert.equal(block.at % 16, 0);
        assert.ok(!zeroed || holds(block));
        block.mark = 1 + random(255);
        fill(block, 0);
        live.push(block);
    } else {
        const k = random(live.length), block = live[k];
        assert.ok(holds(block));
        if (op % 4 === 0) {
            const n = 1 + size(), kept = Math.min(n, block.n);
            block.at = Number(s.resize_bytes(BigInt(block.at), BigInt(n)));
            block.n = kept;
            assert.ok(holds(block));
            block.n = n;
            fill(block, kept);
        } else {
            s.release_bytes(BigInt(block.at));
            live[k] = live[live.length - 1];
            live.pop();
        }
    }
    if (i % 50 === 0) wellFormed();
}
assert.ok(live.every(holds));
while (live.length) s.release_bytes(BigInt(live.pop().at));
wellFormed();
assert.equal(s.take(16n), s.buffer_end.value + 16n);
console.log('heap checks passed');
