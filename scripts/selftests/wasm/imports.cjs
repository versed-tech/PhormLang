const assert = require('node:assert/strict');
const mod = new WebAssembly.Module(require('node:fs').readFileSync('program.wasm'));
assert.deepEqual(WebAssembly.Module.imports(mod).map(i => i.module + '.' + i.name).sort(),
    ['config.seed', 'device.fill', 'device.measure', 'device.notify', 'device.verify',
     'phorm_clock_v1.local_offset_seconds', 'phorm_clock_v1.sleep_ms', 'phorm_clock_v1.timer_elapsed_ms',
     'phorm_clock_v1.timer_elapsed_us', 'phorm_clock_v1.timer_start', 'phorm_clock_v1.unix_ms']);
let seeds = 0;
const events = [];
let w;
const imports = {
    phorm_clock_v1: {
        timer_start() { return 5000000000n; },
        sleep_ms(ms) { assert.equal(ms, 7); },
        timer_elapsed_us(t) { assert.equal(t, 5000000000n); return 7000.5; },
        timer_elapsed_ms(t) { assert.equal(t, 5000000000n); return 7.25; },
        unix_ms() { return -1n; },
        local_offset_seconds(t) { assert.equal(t, -1n); return 19800; }
    },
    config: { seed() { return ++seeds; } },
    device: {
        verify(token) { return token === 0x123456789abcdefn ? 1 : 0; },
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
assert.throws(() => new WebAssembly.Instance(mod, {...imports, device: {}}),
    WebAssembly.LinkError);
assert.throws(() => new WebAssembly.Instance(mod, {...imports, phorm_clock_v1: {}}),
    WebAssembly.LinkError);
assert.equal(seeds, 0);
w = new WebAssembly.Instance(mod, imports).exports;
assert.equal(seeds, 1);
assert.equal(w.clock_sample(), 7007.75);
assert.equal(w.calendar(), 0);
assert.equal(w.check_token(0x123456789abcdefn), 1);
assert.equal(w.check_token(0n), 0);
assert.equal(w.reading(5000000000n), 3.75);
assert.equal(w.work(37), 42);
assert.equal(w.receive(w.buffer_start.value), 42);
w.set_handles();
assert.deepEqual(events, []);
w.phorm_shutdown();
w.phorm_shutdown();
assert.deepEqual(events.slice().sort((a, b) => a - b), [9, 11, 12, 13]);
w = new WebAssembly.Instance(mod, imports).exports;
assert.throws(() => w.reading(-1n), /device failure/);
assert.throws(() => w.work(1), WebAssembly.RuntimeError);
assert.throws(() => w.phorm_shutdown(), WebAssembly.RuntimeError);
console.log('imports checks passed');
