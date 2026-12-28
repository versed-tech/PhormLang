// One instance per existing self-test. Never treat an empty run as a pass.
const fs = require('node:fs');
const mod = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const w = new WebAssembly.Instance(mod).exports;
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
