const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod).map(i => i.module + '.' + i.name).sort(),
    ['config.seed', 'device.fill', 'device.measure', 'device.notify']);
let seeds = 0;
const events = [];
let w;
const imports = {
    config: { seed() { return ++seeds; } },
    device: {
        measure(x, scale, n) {
            if (n < 0n) throw new Error('device failure');
            assert.equal(n, 5000000000n);
            assert.throws(() => w.work(1), WebAssembly.RuntimeError);
            assert.throws(() => w.phorm_shutdown(), WebAssembly.RuntimeError);
            return x * scale;
        },
        fill(ptr, count) {
            assert.equal(ptr, w.buffer_start.value);
            assert.equal(count, 2n);
            new Uint8Array(w.memory.buffer, Number(ptr), Number(count)).set([13, 29]);
        },
        notify(id) { events.push(id); }
    }
};
assert.throws(() => new WebAssembly.Instance(mod, {config: imports.config, device: {}}),
    WebAssembly.LinkError);
assert.equal(seeds, 0);
w = new WebAssembly.Instance(mod, imports).exports;
assert.equal(seeds, 1);
assert.equal(w.reading(5000000000n), 3.75);
assert.equal(w.work(37), 42);
assert.equal(w.receive(w.buffer_start.value), 42);
assert.deepEqual(events, []);
w.phorm_shutdown();
w.phorm_shutdown();
assert.deepEqual(events, [9]);
w = new WebAssembly.Instance(mod, imports).exports;
assert.throws(() => w.reading(-1n), /device failure/);
assert.throws(() => w.work(1), WebAssembly.RuntimeError);
assert.throws(() => w.phorm_shutdown(), WebAssembly.RuntimeError);
console.log('imports checks passed');
