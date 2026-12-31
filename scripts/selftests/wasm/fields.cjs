const assert = require('node:assert/strict');
const fs = require('node:fs');
const level = process.argv[3];
const w = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync('program.wasm'))).exports;

for (const [a, b] of [[1n, 2n], [-5n, 7n], [0n, 0n], [123456789012n, -3n]]) {
    assert.equal(w.chain(a, b), 11n * (a + b));
    for (let n = 0; n < 5; ++n) assert.equal(w.trade(a, b, n), n % 2 ? b * 10n + a : a * 10n + b, `trade ${n}`);
}
for (let n = 0; n < 8; ++n) {
    const v = [1n, 2n, 3n];
    let last = 0n;
    for (let i = 0; i < n; ++i) { last = v[1]; v.push(v.shift()); }
    assert.equal(w.rotate(1n, 2n, 3n, n), v[0] * 1000n + v[1] * 100n + v[2] * 10n + last, `rotate ${n}`);
}
assert.equal(w.partly(0, 4.25), 0);
assert.equal(w.partly(1, 4.25), 5.25);
assert.equal(w.partly(3, 4.25), 302.25);
assert.equal(w.partly(300, -1), 0 + 4400 - 300);   // the tag keeps 8 bits: 300 is 44
for (let n = 0; n < 30; ++n) {
    let a = 0n, b = 1n, before = 0n;
    for (let i = 0; i < n; ++i) { before = a; [a, b] = [b, a + b]; }
    assert.equal(w.fibonacci(n), a * 1000000n + before, `fibonacci ${n}`);
}
assert.equal(w.halves(0x12345678_9abcdef0n), 0x12345678n * 3n + 0x9abcdef0n);
assert.equal(w.halves(-1n), 0xffffffffn * 4n);
for (let n = 0; n < 6; ++n) {
    let a = 3n, b = 4n;
    for (let i = 0; i < n; ++i) { a += b; b += a; }
    assert.equal(w.escaping(3n, 4n, n), a * 10n + b, `escaping ${n}`);
}
for (let at = 0; at < 3; ++at) {
    const v = [11n, 22n, 33n];
    v[(at + 1) % 3] += 7n;
    assert.equal(w.chosen(11n, 22n, 33n, at), v[at] * 100n + v[(at + 1) % 3], `chosen ${at}`);
}
for (let n = 0; n < 12; ++n) {
    assert.equal(w.optional_values(n), (n % 3 && n % 2 === 0 ? 100 : 0) + (n > 4 ? n : -1), `optional ${n}`);
}
console.log(level, 'structs in registers and in memory passed');
