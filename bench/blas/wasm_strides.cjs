// Compile with phorm -O2 --target wasm64 --flag wasm-licm=1 bench/blas/wasm_strides.phorm -o trace/strides.wasm
// Run node --no-liftoff bench/blas/wasm_strides.cjs trace/strides.wasm
// Repeat with --no-wasm-loop-unrolling. Use the same CPU and clock policy.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {run} = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(process.argv[2]))).exports;
const names = ['library', 'nested', 'single', 'strides'];

function reference(n, across) {
    const q = Array.from({length: n*n}, (_, i) => (i*i+7*i+11)%31-15);
    const at = (i, t) => q[across ? i*n+t : t*n+i];
    let orth = 0;
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            let d = 0;
            for (let t = 0; t < n; t++) d += at(i,t)*at(j,t);
            orth = Math.max(orth, Math.abs(d - Number(i === j)));
        }
    }
    return orth;
}

for (const n of [1, 7, 96]) {
    for (const rows of [0,1]) {
        for (const column of [0,1]) {
            const expected = reference(n, rows !== column);
            for (const mode of names.keys()) {
                assert.equal(run(mode, BigInt(n), 1, rows, column), expected, names[mode]);
            }
        }
    }
}
console.log('Validated all layouts and directions', process.version, process.execArgv);
const samples = names.map(() => []);
for (let r = -3; r < 10; r++) {
    for (const i of names.keys()) {
        const mode = (r+names.length+i)%names.length;
        const start = performance.now();
        const result = run(mode,96n,20,1,0);
        const ms = performance.now()-start;
        assert.equal(result,197060);
        if (r >= 0) samples[mode].push(ms);
    }
}
for (const [i, times] of samples.entries()) {
    const kept = [...times].sort((a,b) => a-b).slice(1,-1);
    const mean = kept.reduce((s,x) => s+x,0)/kept.length;
    const cv = Math.sqrt(kept.reduce((s,x) => s+(x-mean)**2,0)/kept.length)/mean;
    console.log(names[i], mean.toFixed(3), 'ms CV', cv.toFixed(4), times.map(x => x.toFixed(3)).join(' '));
}
