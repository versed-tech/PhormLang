const assert = require('node:assert/strict');
const fs = require('node:fs');
const {execFileSync} = require('node:child_process');
const mod = new WebAssembly.Module(fs.readFileSync('program.wasm'));
function start(module) {
    assert.deepEqual(WebAssembly.Module.imports(module),
        [{module: 'phlux', name: 'register', kind: 'function'}]);
    const calls = [];
    const w = new WebAssembly.Instance(module, {phlux: {
        register: (at, n) => calls.push([Number(at), Number(n)])
    }}).exports;
    assert.equal(calls.length, 1);
    const [at, n] = calls[0];
    const manifest = JSON.parse(Buffer.from(w.memory.buffer, at, n).toString());
    assert.equal(manifest.protocol, 1);
    for (const f of manifest.functions) assert.equal(typeof w[f.export], 'function');
    return w;
}

const w = start(mod);
assert.equal(w.plus(13, 29), 42);
assert.equal(w.plus(43, NaN), 43);
function word(x) {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt.asUintN(64, BigInt(x)));
    return b;
}
function real(x) {
    const b = Buffer.alloc(8);
    b.writeDoubleLE(x);
    return b;
}
function encode(words) {
    return Buffer.concat(words.map(x => Buffer.isBuffer(x) ? x : word(x)));
}
function input(exports, data) {
    const p = exports.phlux_alloc(BigInt(data.length));
    assert.ok(p > 0n && p % 8n === 0n);
    Buffer.from(exports.memory.buffer, Number(p), data.length).set(data);
    return p;
}
function check(fn, args, result) {
    const data = encode(args);
    const expected = encode(result);
    const p = input(w, data);
    const q = w[fn](p);
    assert.ok(q > 0n && q !== p && q % 8n === 0n);
    assert.deepEqual(Buffer.from(w.memory.buffer, Number(p), data.length), data);
    w.phlux_free(p);
    assert.deepEqual(Buffer.from(w.memory.buffer, Number(q), expected.length), expected);
    w.phlux_free(q);
}
const table = [7, 2, 2, 1, 65, 1, 66, 1];
check('scale', [2, 1, real(2), ...table, real(3), real(NaN), 0, 4, 2, 0xa9c3, 3],
               [...table, real(6), real(NaN), 0, 4, 2, 0xa9c3, 3]);
check('scale', [2, 1, real(-1), 7, 0, 0], [8, 15, Buffer.from('negative factor\0')]);
const fields = [4, 0, 2, -9, 0x100000003, 5, -1, 6, 1, 6, 0, 0];
check('pack', [7, ...fields, 0], [6, 7, ...fields, 0]);
check('pack', [7, ...fields, 1, real(8)], [6, 7, ...fields, 1, real(8)]);

// A trap invalidates the instance. Check each bad payload in a fresh one.
for (const tail of [[7], [7, 1, -1, 0, 1], [7, 1, 0, 0, 2], [7, 1, 1, 0, 1],
                    [7, 0, 0, 0], [6, -1], [4, -1], [4, 1, 0xff], [4, 1, 0x141],
                    [8, 0], [0x200000003], [99], [...Array(65).fill([6, 1]).flat(), 0]]) {
    const x = start(mod);
    // Negative factor returns early, so only whole-message validation can catch these.
    const p = input(x, encode([2, 1, real(-1), ...tail]));
    assert.throws(() => x.scale(p), WebAssembly.RuntimeError);
}
for (const size of [-8n, 9n, 1n << 32n]) {
    const x = start(mod);
    assert.throws(() => x.phlux_alloc(size), WebAssembly.RuntimeError);
}

const desc = {protocol: 1, provider: 'scalar', functions: [{
    name: 'One', export: 'one', call: 'numbers', inputs: [], output: 'number'
}]};
fs.writeFileSync('scalar.phorm', 'import phlux;\nint ready = phlux_register(' +
    JSON.stringify(JSON.stringify(desc)) + ');\nexport function one() -> double { return 1.0; }\n');
execFileSync(process.argv[2], [process.argv[3], '--target', 'wasm64', 'scalar.phorm',
    '-o', 'scalar.wasm'], {timeout: 10000});
const scalar = start(new WebAssembly.Module(fs.readFileSync('scalar.wasm')));
assert.equal(scalar.one(), 1);
assert.equal(scalar.buffer_end, undefined);
console.log('provider checks passed');
