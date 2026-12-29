// Compile bench/blas/wasm_orth.phorm twice with -O2 --target wasm64
// --flag wasm-licm=1 and --flag wasm-const-prop=0 or 1.
// Run node bench/blas/wasm_orth.cjs baseline.wasm candidate.wasm under the CPU lock.
// Repeat with --no-liftoff and then add --no-wasm-loop-unrolling for attribution.
'use strict';
const fs = require('node:fs');
const assert = require('node:assert/strict');
const paths = process.argv.slice(2);
assert.equal(paths.length, 2);
const arms = paths.map(path => new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(path))).exports);
const names = ['orth_err', 'strided', 'dgemm'];
for (const mode of names.keys()) {
    for (const w of arms) assert.equal(w.run(mode,96n,20),197060);
    const results = [[], []];
    for (let r = -3; r < 10; ++r) {
        for (const i of (r % 2 ? [1,0] : [0,1])) {
            const t = performance.now();
            const v = arms[i].run(mode,96n,20);
            const dt = performance.now() - t;
            assert.equal(v,197060);
            if (r >= 0) results[i].push(dt);
        }
    }
    for (const times of results) {
        const x = times.slice().sort((a,b) => a-b).slice(1,-1);
        const mean = x.reduce((s,v) => s+v,0)/x.length;
        const cov = Math.sqrt(x.reduce((s,v) => s+(v-mean)**2,0)/x.length)/mean;
        console.log(names[mode], paths[results.indexOf(times)], mean.toFixed(3), 'ms CV', cov.toFixed(3),
                    times.map(t => t.toFixed(3)).join(' '));
    }
}
