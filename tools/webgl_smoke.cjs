// Run from the checkout root after compiling scripts/selftests/wasm/webgl.phorm.
// Embed the module and font so this test works without a development server.
const fs = require('node:fs');
const src = fs.readFileSync('tools/webgl.mjs', 'utf8');
const wasm = fs.readFileSync('trace/webgl.wasm');
const font = fs.readFileSync('scripts/fonts/Iosevka-Regular.ttf');
const mod = new WebAssembly.Module(wasm);
const inst = process.argv.includes('--instancing') ? fs.readFileSync('trace/inst.wasm') : null;
console.log(WebAssembly.Module.imports(mod));
fs.writeFileSync('trace/webgl.html', `<!doctype html>
<canvas></canvas><pre>pending</pre><script type="module">
${src}
const report = document.querySelector('pre');
const bytes = s => Uint8Array.from(atob(s), x => x.charCodeAt(0));
function check(label, result) {
    if (result !== 0) throw new Error(label + ' returned ' + result);
}
try {
    const canvas = document.querySelector('canvas');
    const assets = new Map([['test.ttf', bytes('${font.toString('base64')}')]]);
    const w = (await instantiateWebGL(bytes('${wasm.toString('base64')}'), canvas, {}, assets)).exports;
    check('open', w.listen());
    canvas.width = 48;
    canvas.dispatchEvent(new KeyboardEvent('keydown', {code:'KeyA', key:'a'}));
    check('keyboard and resize', w.input_check());
    check('paint', w.paint());
    check('reopen', w.paint());
    check('widget font', w.widgets());
    w.phorm_shutdown?.();
    ${inst ? `
    const extra = (await instantiateWebGL(bytes('${inst.toString('base64')}'), canvas)).exports;
    check('instancing and post-processing', extra.instancing());
    extra.phorm_shutdown?.();
    document.body.dataset.instancing = 'passed';
    ` : ''}
    report.textContent = 'PASS';
} catch (e) {
    report.textContent = e.stack || String(e);
}
</script>`);
