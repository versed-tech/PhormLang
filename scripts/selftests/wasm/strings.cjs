const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
assert.deepEqual([0, 1, 2].map(i => w.day_initial(i)), [83, 77, 70]);
const a = w.buffer_start.value;
const b = a + 4096n;
const dst = b + 4096n;
const memory = () => Buffer.from(w.memory.buffer);
function write(ptr, s) {
    s.copy(memory(), Number(ptr));
    memory()[ptr + BigInt(s.length)] = 0;
}
for (const pattern of ['a', 'abc', 'abx', 'xyz', 'z', '']) {
    const haystack = 'a'.repeat(1000) + 'abcxyz';
    write(a, Buffer.from(haystack));
    write(b, Buffer.from(pattern));
    assert.equal(w.locate(a, b), BigInt(haystack.indexOf(pattern)));
}
function check(s) {
    write(a, s);
    const n = BigInt(s.length);
    const zero = s.indexOf(0);
    const prefix = zero < 0 ? s : s.subarray(0, zero);
    assert.equal(w.work(a), BigInt(prefix.length + 1));
    assert.equal(w.render(a, n, dst), n + 1n);
    const t = Buffer.concat([s, Buffer.from('!\0')]);
    if (n) t[0] = 35;
    const out = Number(dst);
    assert.deepEqual(memory().subarray(out, out + s.length + t.length), Buffer.concat([s, t]));
    assert.equal(w.byte_at(a, BigInt(prefix.length)), 120);
    if (prefix.length) assert.equal(w.byte_at(a, 0n), prefix[0]);
    const slice = Buffer.concat([prefix.subarray(1, 16), prefix]);
    assert.equal(w.sliced(a, 1n, 15n, dst), BigInt(slice.length));
    assert.deepEqual(memory().subarray(out, out + slice.length + 1), Buffer.concat([slice, Buffer.alloc(1)]));
    assert.equal(w.twice(a, dst), BigInt(prefix.length * 2));
    assert.deepEqual(memory().subarray(out, out + prefix.length * 2 + 1),
                     Buffer.concat([prefix, prefix, Buffer.alloc(1)]));
}
for (const size of [0, 1, 7, 8, 13, 14, 15, 16, 31, 62, 255, 1024])
    check(Buffer.alloc(size, 65));
check(Buffer.from('a\0b'));
check(Buffer.from('caf\u00e9'));
for (const [x, y] of [['',''], ['aa','a'], ['abc','abcd'], ['abc','abd'], ['\u0080','z'], ['longer than fourteen','longer than fourteen']]) {
    const left = Buffer.from(x), right = Buffer.from(y);
    write(a, left);
    write(b, right);
    assert.equal(Math.sign(w.cmp(a, b)), Buffer.compare(left, right));
    assert.equal(w.bounded(a, b, 0n), 0);
    assert.equal(Math.sign(w.bounded(a, b, 2n)), Buffer.compare(left.subarray(0, 2), right.subarray(0, 2)));
    assert.equal(Math.sign(w.ccmp(a, b)), Buffer.compare(left, right));
}
write(a, Buffer.from([0, 255]));
write(b, Buffer.from([0, 1]));
assert.equal(w.bytes_cmp(a, b, 2n), 254);
assert.equal(w.bytes_cmp(0n, 0n, 0n), 0);
assert.throws(() => w.bytes_cmp(0n, b, 1n), WebAssembly.RuntimeError);
const high = w.memory.buffer.byteLength;
for (let i = 0; i < 512; ++i) check(Buffer.alloc(256, 90));
assert.equal(w.memory.buffer.byteLength, high);
console.log('string checks passed');
