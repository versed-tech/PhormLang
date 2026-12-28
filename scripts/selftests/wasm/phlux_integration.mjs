// Run from the public checkout with the loader path and compiled provider.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

const {wasmProviders} = await import(pathToFileURL(process.argv[2]));
const bytes = readFileSync(process.argv[3]);
let starts = 0;
let memory;
const {providers, trouble} = await wasmProviders(['test'], {
    fetch: async () => ({ok: true, arrayBuffer: async () => bytes}),
    instantiate: async (b, imports) => {
        const result = await WebAssembly.instantiate(b, imports);
        memory = result.instance.exports.memory;
        if (++starts === 3) {
            // Simulate a different provider registering after a trap.
            const view = Buffer.from(memory.buffer);
            const at = view.indexOf('Phorm check');
            assert.ok(at > 0);
            view[at] = 88;
        }
        return result;
    }
});
assert.deepEqual(trouble, []);
const p = providers['Phorm check'];
assert.deepEqual((await p.functions()).map(f => f.name), ['Add', 'Scale', 'Pack']);
assert.deepEqual(await p.call('Add', {x: 17, y: 25}), {type: 'number', value: 42});
assert.equal((await p.call('Add', {x: 43})).value, 43);
const t = {columns: ['price', 'name'], rows: [{price: 12.5, name: 'Fran\u00e7ois'}, {price: null, name: true}]};
const expected = {columns: t.columns, rows: [{price: 25, name: t.rows[0].name}, t.rows[1]]};
for (let i = 0; i < 100; ++i) {
    assert.deepEqual(await p.call('Scale', {factor: 2, t}), {type: 'table', value: expected});
}
await assert.rejects(p.call('Scale', {factor: -1, t}), /negative factor/);
const before = memory.buffer.byteLength;
const args = {text: 'a\0\u03c0'.repeat(before / 2), integer: -42, boolean: false, date: '1969-12-31',
              list: [true, [null, 6, t]], pairs: [{name: 'abc', value: 11}]};
async function checkPack() {
    const {value} = await p.call('Pack', args);
    assert.ok(value[0] === args.text);
    assert.deepEqual(value.slice(1), [-42, false, args.date, args.list, [['abc', 11]], args.extra ?? null]);
}
await checkPack();
const grown = memory.buffer.byteLength;
assert.ok(grown > before);
args.extra = 7;
await checkPack();
assert.equal(memory.buffer.byteLength, grown);
assert.equal(starts, 1);
await assert.rejects(p.call('Add', {x: -1}), /negative input/);
assert.equal((await p.call('Add', {x: 43})).value, 43);
assert.equal(starts, 2);
await assert.rejects(p.call('Add', {x: -1}), /negative input/);
await assert.rejects(p.call('Add', {x: 43}), /other functions/);
assert.equal(starts, 3);
console.log('Phlux loader checks passed');
