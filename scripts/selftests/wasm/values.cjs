const assert = require('node:assert/strict');
const fs = require('node:fs');
const mod = new WebAssembly.Module(fs.readFileSync('program.wasm'));
function start() {
    const calls = [];
    const w = new WebAssembly.Instance(mod, {phlux: {
        register: (at, n) => calls.push([Number(at), Number(n)])
    }}).exports;
    assert.equal(calls.length, 1);
    const [at, n] = calls[0];
    assert.equal(JSON.parse(Buffer.from(w.memory.buffer, at, n).toString()).provider, 'Values check');
    return w;
}

function word(x) { const b = Buffer.alloc(8); b.writeBigInt64LE(BigInt(x)); return b; }
function real(x) { const b = Buffer.alloc(8); b.writeDoubleLE(x); return b; }
function chars(s) { const b = Buffer.alloc(Math.ceil(s.length / 8) * 8); b.write(s); return [word(s.length), b]; }
const blank = [word(0)];
const num = x => [word(1), real(x)];
const date = days => [word(5), word(days)];
const text = s => [word(4), ...chars(s)];
const list = (...all) => [word(6), word(all.length), ...all.flat()];

// The raw answer of `fn` for encoded arguments, from its first byte on.
function call(w, fn, ...args) {
    const data = Buffer.concat([word(args.length), ...args.flat()]);
    const p = w.phlux_alloc(BigInt(data.length));
    Buffer.from(w.memory.buffer, Number(p), data.length).set(data);
    const q = w[fn](p);
    return Buffer.from(w.memory.buffer, Number(q));
}
function check(fn, args, result) {
    const expected = Buffer.concat(result);
    assert.deepEqual(Buffer.from(call(w, fn, ...args).subarray(0, expected.length)), expected);
}

const w = start();
// One value each, a list with one value beside it, dates as texts and as days, blanks.
check('row_call', [text('a'), num(2), text('2026-12-28')], text('a:2:2026-12-30'));
check('row_call', [text('a'), list(num(0), blank, num(1)), date(0)],
    list(text('a:0:1970-01-01'), text('a:0:1970-01-01'), text('a:1:1970-01-02')));
check('row_call', [list(text('a'), num(5)), num(-1), list(date(1), text('2024-03-01'))],
    list(text('a:-1:1970-01-01'), text('5:-1:2024-02-29')));
function refused(message, ...args) {
    const x = start();
    assert.throws(() => call(x, 'row_call', ...args), WebAssembly.RuntimeError);
    const at = Number(x.panic_message.value), bytes = Buffer.from(x.memory.buffer);
    assert.equal(bytes.subarray(at, bytes.indexOf(0, at)).toString(), message);
}
refused('its lists are of different lengths', list(text('a'), text('b')), list(num(1), num(2), num(3)), date(0));
refused('this wants a number, and is given x', text('a'), text('x'), date(0));
refused('this wants a date, and is given soon', text('a'), num(1), text('soon'));

// A table: a column of numbers, one of entries, a blank in each. 1/0 is no number, and a blank.
const columns = [word(7), word(2), word(3)];
check('table_call', [[...columns, ...chars('n'), ...chars('m'), word(1), real(2), real(NaN), real(4),
    word(0), ...num(1), ...num(3), ...blank]],
    [...columns, ...chars('Sum'), ...chars('Inverse'), word(0), ...num(3), ...num(3), ...num(4),
        word(0), ...num(0.5), ...blank, ...num(0.25)]);
console.log('values checks passed');
