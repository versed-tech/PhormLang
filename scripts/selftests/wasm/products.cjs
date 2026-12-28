const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod).exports;
assert.equal(w.fractional(), 0);
for (const x of [-0, -1/7, 16777217, Infinity, NaN]) assert.equal(w.round32(x), Math.fround(x));
assert.equal(w.from64(-4294967297n), Math.fround(-4294967297));
assert.equal(w.from32(-2147483647), -2147483647);
assert.equal(w.combine_test(5n), 102n);
assert.equal(w.combine_test(-2n), 4n);
const a = w.buffer_start.value, b = a + 16384n, c = b + 16384n;
assert.ok(c + 16384n <= w.buffer_end.value);
for (const i of [0, -0, 1, -1, Infinity, -Infinity, NaN]) {
    for (const j of [0, -0, 1, -1, Infinity, -Infinity, NaN]) {
        assert.equal(w.cmp(i,j), (i < j) + 2*(i <= j) + 4*(i > j) + 8*(i >= j) + 16*(i === j) + 32*(i !== j));
    }
}
function fill(T, offset, n, fn) {
    const v = new T(w.memory.buffer, Number(offset), n);
    for (let i = 0; i < n; ++i) v[i] = fn(i);
    return Array.from(v);
}
const x = fill(Float64Array, a, 130, i => i - 8);
const y = fill(Float64Array, b, 130, i => 3 - i % 7);
for (const n of [0, 1, 15, 16, 33, 64, 129]) {
    assert.equal(w.dot(BigInt(n), a, 1n, b, 1n), x.slice(0,n).reduce((s,t,i) => s + t*y[i], 0));
}
assert.equal(w.dot(3n,a,-2n,b,1n), x[4]*y[0] + x[2]*y[1] + x[0]*y[2]);
const u = fill(Float32Array,a,67,i => i-4);
const v = fill(Float32Array,b,67,i => i+1);
w.ax(67n, 2, a, b);
assert.deepEqual(Array.from(new Float32Array(w.memory.buffer,Number(b),67)), u.map((t,i) => 2*t+v[i]));
for (const [T,mm] of [[Float64Array,w.mm64],[Float32Array,w.mm32]]) {
    for (const [m,n,k] of [[3,5,2],[7,9,35],[35,5,37],[5,6,32],[5,7,32],[5,6,40],[5,7,40]]) {
        for (let mode = 0; mode < 4; ++mode) {
            const x = fill(T,a,m*k,i => i%11-5);
            const y = fill(T,b,k*n,i => i%7-3);
            for (const beta of [0, -2]) {
                fill(T,c,m*n,() => beta ? 3 : NaN);
                assert.equal(mm(BigInt(m),BigInt(n),BigInt(k),mode,2,a,b,beta,c),0);
                const z = new T(w.memory.buffer,Number(c),m*n);
                for (let i=0; i<m; ++i) for (let j=0; j<n; ++j) {
                    let s=0;
                    for (let p=0; p<k; ++p) s += x[mode&1 ? p*m+i : i*k+p] * y[mode&2 ? j*k+p : p*n+j];
                    assert.equal(z[i*n+j], 2*s + 3*beta, [T.name,m,n,k,mode,beta,i,j].join(','));
                }
            }
        }
    }
}
fill(Float32Array, a, 8, i => i + 1);
fill(Float32Array, b, 4, i => [1, 2, 0, 3][i]);
assert.equal(w.batch(a, b, c), 0);
assert.deepEqual(Array.from(new Float32Array(w.memory.buffer, Number(c), 8)), [1,8,3,18,5,28,7,38]);
assert.equal(w.signed_div(-13, 3), -4);
assert.equal(w.signed_mod(-13n, 3n), -1n);
assert.throws(() => w.signed_div(7, 0), WebAssembly.RuntimeError);
assert.throws(() => w.signed_div(-2147483648, -1), WebAssembly.RuntimeError);
assert.throws(() => w.signed_mod(1n, 0n), WebAssembly.RuntimeError);
assert.equal(w.panic_message.value, 0n);
assert.deepEqual([-7, 5, 11].map(w.select_case), [1, 2, 3]);
assert.equal(w.payload(42), 42);
assert.throws(() => w.payload(0), WebAssembly.RuntimeError);
function message() {
    const p = Number(w.panic_message.value);
    const buf = Buffer.from(w.memory.buffer);
    assert.ok(p > 0 && p < buf.length);
    return buf.toString('utf8', p, buf.indexOf(0, p));
}
assert.match(message(), /payload of wrong variant/);
assert.throws(() => w.mm64(-1n,2n,3n,0,1,a,b,0,c), WebAssembly.RuntimeError);
assert.match(message(), /argument 4: m < 0/);
console.log('BLAS checks passed');
