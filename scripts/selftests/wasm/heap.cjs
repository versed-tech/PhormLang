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

// An append can follow a short free tail. Freeing the new allocation
// makes the earlier tail usable even for another large request.
const t = new WebAssembly.Instance(mod).exports;
const tail = t.take(16n);
t.release_bytes(tail);
const appended = t.take(64n);
assert.ok(appended > tail);
t.release_bytes(appended);
assert.equal(t.take(64n), tail);

// A smaller request can pass the cached search boundary in either
// direction. Moving the separator makes the earlier merged span fit.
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
console.log('heap checks passed');
