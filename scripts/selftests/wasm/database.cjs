const assert = require('node:assert/strict');
const fs = require('node:fs');
const {DatabaseSync} = require('node:sqlite');

const mod = new WebAssembly.Module(fs.readFileSync('program.wasm'));
// Nothing is given to it: no file system and no SQLite.
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const w = new WebAssembly.Instance(mod, {}).exports;

function given(bytes) {
    const at = w.room(BigInt(bytes.length));
    Buffer.from(w.memory.buffer, Number(at), bytes.length).set(bytes);
    return at;
}
function told(at) { return Buffer.from(w.memory.buffer, Number(at), Number(w.answer_size())).toString(); }
function open(bytes) { return told(w.open_database(given(bytes), BigInt(bytes.length))); }
function rows(name, from) { return told(w.table_rows(given(Buffer.from(name + '\0')), BigInt(from))); }

const db = new DatabaseSync('test.db');
db.exec(`PRAGMA page_size = 1024;
    CREATE TABLE bond(id INTEGER PRIMARY KEY, cusip TEXT NOT NULL, coupon REAL, issued TEXT, extra BLOB, big);
    CREATE TABLE holiday(calendar TEXT, day TEXT, PRIMARY KEY(calendar, day)) WITHOUT ROWID;
    WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5000)
        INSERT INTO bond SELECT x * 2, printf('9128%05d', x), x / 8.0, NULL, zeroblob(x % 3), x * 3000000000 - 7000000000000 FROM c;
    WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 3000)
        INSERT INTO holiday SELECT 'C' || (x % 7), date('2020-01-01', x || ' days') FROM c;
    UPDATE bond SET issued = printf('%.*c', 5000, 'x') WHERE id = 5000;`);

function shown(v) {
    if (v === null) return 'null';
    if (typeof v === 'bigint') return `int ${v}`;
    if (typeof v === 'number') return `real ${v}`;
    if (typeof v === 'string') return `text ${v}`;
    return ['bytes', ...v].join(' ');
}
function selected(sql) {
    const q = db.prepare(sql);
    q.setReadBigInts(true);
    return q.all().map(r => Object.values(r).map(shown).join('|') + '\n').join('');
}

const expected = {bond: selected('SELECT * FROM bond'), holiday: selected('SELECT * FROM holiday')};
const later = selected('SELECT * FROM bond WHERE id >= 4999');
db.close();
const bytes = fs.readFileSync('test.db');
fs.unlinkSync('test.db');

assert.equal(open(bytes), 'bond,holiday');
assert.equal(rows('bond', 0), expected.bond);
assert.equal(rows('holiday', 0), expected.holiday);
assert.equal(rows('bond', 4999), later);
assert.match(rows('nothing', 0), /^error: the database has no table nothing$/);
assert.match(open(Buffer.from('not a database')), /^error: this is not a SQLite database file$/);
assert.match(open(bytes.subarray(0, 4096)), /^error: the database file is cut short$/);
console.log('database checks passed');
