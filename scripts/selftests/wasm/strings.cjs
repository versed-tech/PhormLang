const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
assert.equal(w.first_quote(), 36n);
assert.equal(w.unset(), 1);
assert.deepEqual([0, 1, 2].map(i => w.day_initial(i)), [83, 77, 70]);
const a = w.buffer_start.value;
const b = a + 4096n;
const dst = b + 4096n;
const memory = () => Buffer.from(w.memory.buffer);
function decimal(x, mode, precision) {
    const size = Number(w.decimal_text(x, mode, BigInt(precision), dst));
    assert.ok(size > 0 && size <= 341);
    return memory().toString('ascii', Number(dst), Number(dst) + size);
}
for (const [value, mode, digits, expected] of [
    [1234567, 0, 0, '1.23457e+06'], [0.0001, 0, 0, '0.0001'],
    [999999.5, 0, 0, '1e+06'], [1e-5, 0, 0, '1e-05'],
    [1.25, 1, 2, '1.2'], [1.75, 1, 2, '1.8'], [7.25, 1, 0, '7'],
    [0.1, 1, 31, '0.100000000000000005551115123126'],
    [1e23, 1, 30, '99999999999999991611392'],
    [Number.MIN_VALUE, 1, 30, '4.94065645841246544176568792868e-324'],
    [-0, 2, 2, '-0.00'], [-0.5, 2, 0, '-0'], [2.5, 2, 0, '2'],
    [-3.5, 2, 0, '-4'], [0.125, 2, 2, '0.12'], [0.375, 2, 2, '0.38'],
    [9.999, 2, 2, '10.00'], [0.1, 2, 40, '0.100000000000000005551115123126'],
    [Number.MAX_VALUE, 2, 0, BigInt(Number.MAX_VALUE).toString()],
    [0.1, 3, 0, '0.10000000000000001'], [0.1, 4, 0, '0.1'],
    [Infinity, 4, 0, 'inf'], [-Infinity, 2, 3, '-inf'], [NaN, 0, 0, 'nan'],
    [1 / 3, 5, 0, '0.333333']
]) assert.equal(decimal(value, mode, digits), expected);
function write(ptr, s) {
    s.copy(memory(), Number(ptr));
    memory()[ptr + BigInt(s.length)] = 0;
}
assert.equal(w.hex_widths(), 1);
for (const [text, expected] of [
    ['0', 0], ['  +12\t', 12], ['-17', -17], ['-2147483648', -2147483648],
    ['2147483647', 2147483647], ['2147483648', 2147483647], ['-2147483649', -2147483648],
    ['-'], [''], ['+ 4'], ['1x'], ['-99999999999999x']
]) {
    write(a, Buffer.from(text));
    memory().writeInt32LE(42, Number(dst));
    assert.equal(w.read_signed(a, dst), expected === undefined ? 0 : 1, text);
    assert.equal(memory().readInt32LE(Number(dst)), expected ?? 42, text);
}
for (const [text, base, expected] of [
    ['0', 0, 0n], [' +0XfF\t', 0, 255n], ['077', 0, 63n], ['0x10', 16, 16n],
    ['101', 2, 5n], ['z', 36, 35n], ['ffffffffffffffff', 16, (1n << 64n) - 1n],
    ['18446744073709551616', 10, (1n << 64n) - 1n],
    ['-1', 10], [' -1', 10], ['0x', 0], ['08', 0], ['12g', 16], ['+', 10],
    ['', 10], ['1', 1], ['1', 37], ['18446744073709551616!', 10]
]) {
    write(a, Buffer.from(text));
    memory().writeBigUInt64LE(42n, Number(dst));
    assert.equal(w.read_unsigned(a, base, dst), expected === undefined ? 0 : 1, text);
    assert.equal(memory().readBigUInt64LE(Number(dst)), expected ?? 42n, text);
}
function parse(text, expected, ok = 1) {
    write(a, Buffer.from(text));
    memory().writeDoubleLE(42, Number(dst));
    assert.equal(w.read_number(a, dst), ok, text);
    assert.equal(memory().readDoubleLE(Number(dst)), expected, text);
}
for (const text of ['', ' ', '-', '.', '+.', '1.2.3', '1e', '2e+', '1\n', '1x', '0x', '0xp1',
                    '0x1p', 'nan(', 'infini', '1 2']) parse(text, 42, 0);
parse('nAn(payload_1)', NaN);
parse('-INF', -Infinity);
parse('+Infinity', Infinity);
parse('0x1.8p+2', 6);
parse('-0X.8P-1073', -Number.MIN_VALUE);
parse('0x1.fffffffffffffp1023', Number.MAX_VALUE);
const halfway = '1.00000000000000011102230246251565404236316680908203125';
const halfMin = 5n ** 1075n;
for (const text of ['\n +.5\t', '1.', '-0', '9007199254740993', '9007199254740995',
                    '1.7976931348623159e308', '2.2250738585072012e-308', '5e-324',
                    '-1e-9999999999999999999999', '1e9999999999999999999999',
                    halfway, halfway + '0'.repeat(900) + '1', '1' + '0'.repeat(1000) + 'e-1000',
                    halfMin + 'e-1075', (halfMin + 1n) + 'e-1075', (halfMin - 1n) + 'e-1075'])
    parse(text, Number(text));
for (let e = -350; e <= 300; ++e) {
    const text = '3141592653589793238462643383279e' + e;
    parse(text, Number(text));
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
