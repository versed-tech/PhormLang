// One instance per existing self-test. Never treat an empty run as a pass.
const fs = require('node:fs');
const path = require('node:path');
const files = new Map([[1, 'math_ref.bin'], [2, 'activation_ref.bin'], [3, 'colour_ref.bin']]);
const loaded = new Map();
function fixture(id) {
    if (!files.has(id)) throw new RangeError('unknown reference fixture');
    if (!loaded.has(id))
        loaded.set(id, fs.readFileSync(path.join(__dirname, '../scripts/selftests', files.get(id))));
    return loaded.get(id);
}
const mod = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const w = new WebAssembly.Instance(mod, {
    phorm_clock_v1: require('./wasm_clock.cjs'),
    fixtures: {
        handle_is_set(value) { return value === 0n ? 0 : 1; },
        byte_count(id) { return BigInt(fixture(id).length); },
        read_word(id, index) { return fixture(id).readBigUInt64LE(Number(index * 8n)); }
    },
    report: {
        message(pointer) {
            const bytes = Buffer.from(w.memory.buffer);
            if (pointer <= 0n || pointer >= BigInt(bytes.length)) throw new RangeError('invalid message address');
            const start = Number(pointer);
            const end = bytes.indexOf(0, start);
            if (end < 0) throw new RangeError('unterminated message');
            console.log(bytes.toString('utf8', start, end));
        },
        counted(pointer, count) {
            const bytes = Buffer.from(w.memory.buffer);
            if (pointer < 0n || count < 0n || (pointer === 0n && count !== 0n) ||
                pointer + count > BigInt(bytes.length)) throw new RangeError('invalid message span');
            console.log(bytes.toString('utf8', Number(pointer), Number(pointer + count)));
        }
    }
}).exports;
try {
    const result = w.compat_run();
    const checks = w.compat_checks();
    const failures = w.compat_failures();
    console.log('exit=' + result + ' checks=' + checks + ' failures=' + failures);
    if (result !== 0 || checks === 0n || failures !== 0n) process.exitCode = 1;
    if (w.phorm_shutdown) w.phorm_shutdown();
} catch (err) {
    if (w.panic_message?.value) {
        const p = Number(w.panic_message.value);
        const bytes = Buffer.from(w.memory.buffer).subarray(p, p + 4096);
        console.error(bytes.subarray(0, bytes.indexOf(0) < 0 ? bytes.length : bytes.indexOf(0)).toString());
    }
    throw err;
}
