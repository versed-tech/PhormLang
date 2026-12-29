// Node implementation of the synchronous phorm_clock_v1 host interface.
const tick = process.hrtime.bigint;
const sleeper = new Int32Array(new SharedArrayBuffer(4));
module.exports = {
    unix_ms() { return BigInt(Date.now()); },
    local_offset_seconds(seconds) {
        const offset = new Date(Number(seconds) * 1000).getTimezoneOffset();
        if (!Number.isFinite(offset)) throw new RangeError('instant outside host calendar');
        return -60 * offset;
    },
    timer_start: tick,
    timer_elapsed_us(start) { return Number(tick() - start) / 1e3; },
    timer_elapsed_ms(start) { return Number(tick() - start) / 1e6; },
    sleep_ms(ms) { if (ms > 0) Atomics.wait(sleeper, 0, 0, ms); }
};
