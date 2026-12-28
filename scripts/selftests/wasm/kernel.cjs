const assert = require('node:assert/strict');
const fs = require('node:fs');
const file = 'program.wasm';
const mod = new WebAssembly.Module(fs.readFileSync(file));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const api = new WebAssembly.Instance(mod).exports;
assert.deepEqual(Object.keys(api).sort(), ['buffer_start', 'factorial', 'memory', 'plus', 'sum']);
const {memory, sum, plus} = api;
const start = api.buffer_start.value;
const data = new Int32Array(memory.buffer, Number(start), 64);
data.forEach((_, i) => data[i] = i * 37 % 101 - 50);

const answers = [];
for (let n = 0; n <= 64; ++n)
    for (let scale = -3; scale <= 3; ++scale)
        answers.push(sum(start, n, scale));
answers.push(plus(2147483647, 1), api.factorial(6), sum(start, -1, 1));
for (const address of [0n, start + 2n ** 32n]) {
    try { sum(address, 1, 1); answers.push(0); }
    catch (e) { if (!(e instanceof WebAssembly.RuntimeError)) throw e; answers.push(1); }
}
process.stdout.write(answers.join(' '));
