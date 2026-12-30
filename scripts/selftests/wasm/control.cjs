const assert = require('node:assert/strict');
const fs = require('node:fs');
const level = process.argv[3];
const file = 'program.wasm';
const {execFileSync} = require('node:child_process');

{
    const bytes = fs.readFileSync(file);
    const w = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
    assert.equal(w.copied(41, 255), 87);
    assert.equal(w.indexed(0, 1), 13);
    assert.equal(w.indexed(1, 0), 42);
    assert.equal(w.copied(-12, 17), -7);
    assert.equal(w.flat(7, -2), 33);
    assert.equal(w.pair.length, 2);
    assert.equal(w.pair(10, 5), 21);
    const base = w.buffer_start.value;
    assert.equal(base, 65536n);
    const data = new DataView(w.memory.buffer, Number(base));
    data.setInt32(0, 9, true);
    data.setInt32(4, 3, true);
    assert.equal(w.edit(base, -5), 1);
    assert.equal(data.getInt32(0, true), 4);
    data.setFloat64(8, -0.5, true);
    assert.equal(w.update(base, 13, 7), -3.5);
    assert.equal(data.getInt32(0, true), 13);
    assert.equal(data.getFloat64(8, true), -3.5);
    assert.equal(w.recurse(32), 627);
    assert.equal(w.localArray(50), 3826);
    assert.throws(() => w.localArray(70), WebAssembly.RuntimeError);
    assert.equal(w.localArray(50), 3826);
    assert.equal(data.getInt32(0, true), 13);
    for (let n = -1; n <= 15; ++n) {
        for (let m = -1; m <= 10; ++m) {
            let answer = 0;
            for (let i = 0; i < Math.min(n, 11); ++i) {
                if (i === 2) continue;
                for (let j = 0; j < Math.min(m, 7); ++j) answer += j < i ? j : -i;
            }
            assert.equal(w.nested(n, m), answer, JSON.stringify({level, n, m}));
        }
    }
    console.log(level, '204 nested control cases, structs, recursion and stack trap recovery passed');
}

// Exercise both sides of the label nesting limit.
function checkMany(count) {
    const many = 'wasm_many.phorm';
    const file = 'wasm_many.wasm';
    const cases = Array.from({length: count}, (_, i) => `if (n == ${i}) { answer += ${i + 1}; }`);
    fs.writeFileSync(many, `export function many(int n) -> int {
        int answer = 0;
        ${cases.join('\n')}
        return answer;
    }`);
    fs.rmSync(file, {force: true});
    execFileSync(process.argv[2], ['-O2', '--target=wasm64', many, '-o', file], {timeout: 10000});
    const bytes = fs.readFileSync(file);
    const w = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
    for (let i = -1; i <= count; ++i) assert.equal(w.many(i), i < 0 || i >= count ? 0 : i + 1);
    console.log(count + 2, 'large control cases passed');
}
// It ends in a loop with no way past it, and its inner loop is entered in the middle, so it is
// emitted through the dispatcher.
function checkEndlessLoop() {
    fs.writeFileSync('wasm_endless.phorm', `#noinline function open_day(int d, int shut) -> bool { return d % 7 != shut; }
    export function settles(int date, int lag) -> int {
        int fixing = date - lag, steps = 0;
        while (true) {
            int settle = fixing + lag;
            while (!open_day(settle, 5) || !open_day(settle, 6)) { ++settle; }
            if (settle == date) { return fixing; }
            --fixing;
            ++steps;
            if (steps > 19) { return -1; }
        }
    }`);
    execFileSync(process.argv[2], [level, '--target=wasm64', 'wasm_endless.phorm', '-o', 'wasm_endless.wasm'], {timeout: 10000});
    const w = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync('wasm_endless.wasm'))).exports;
    assert.equal(w.settles(9, 2), 7);
    assert.equal(w.settles(14, 2), 12);
    assert.equal(w.settles(12, 2), -1);
}
checkEndlessLoop();
if (level === '-O2') {
    checkMany(260);
    checkMany(600);
}
