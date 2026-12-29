// Create a portable demo and browser test page, including the real GL host.
const fs = require('node:fs');
const wasm = fs.readFileSync('trace/orbit.wasm').toString('base64');
const host = fs.readFileSync('tools/webgl.mjs', 'utf8');
fs.writeFileSync('trace/orbit.html', `<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Orbit | Phorm GL Kit</title>
<style>
body{background:#0b1525;color:#b5c7df;font:16px/1.55 system-ui;margin:0}
main{width:min(90vw,800px);margin:5vh auto}
header{display:flex;align-items:center;justify-content:space-between}
h1{color:#f3f7ff;font-size:26px}output{color:#60ead0;font:14px monospace}
canvas{display:block;width:100%;aspect-ratio:16/9;touch-action:none;cursor:crosshair;
border-radius:12px;outline:1px solid #314966}
canvas:focus-visible{outline:2px solid #60ead0}
button{background:#203651;color:white;border:0;border-radius:6px;padding:8px 14px;cursor:pointer}
</style>
<main><header><h1>Orbit</h1><output>Starting</output></header>
<canvas aria-label="Orbit controls" tabindex="0"></canvas>
<p>Drag to move the sun. Scroll to change the orbit. Use the arrow keys for small moves,
Space to pause and Escape to close.</p>
<button>Restart</button></main>
<script type="module">
${host}
const canvas = document.querySelector('canvas');
const status = document.querySelector('output');
document.querySelector('button').onclick = () => location.reload();
canvas.onkeydown = e => {
    if (e.code.startsWith('Arrow') || e.code === 'Space') e.preventDefault();
    if (e.code === 'Space' && e.repeat) e.stopImmediatePropagation();
};
canvas.addEventListener('wheel', e => e.preventDefault(), {passive:false});
const fail = e => { status.textContent = String(e); console.error(e); };
try {
    const bytes = Uint8Array.from(atob('${wasm}'), c => c.charCodeAt(0));
    const w = (await instantiateWebGL(bytes, canvas)).exports;
    if (w.start() !== 1) throw Error('Cannot open canvas');
    const observer = new ResizeObserver(() => {
        canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
        canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
    });
    observer.observe(canvas);
    canvas.focus();
    window.orbit = w;
    window.framesDrawn = 0;
    function tick() {
        try {
            const result = w.frame();
            if (result < 0) throw Error('Rendering failed');
            if (result === 0) {
                observer.disconnect();
                w.phorm_shutdown?.();
                status.textContent = 'Closed';
                return;
            }
            ++window.framesDrawn;
            status.textContent = (w.stopped() ? 'Paused' : 'Live') + ' / ' +
                canvas.width + ' x ' + canvas.height;
            requestAnimationFrame(tick);
        } catch (e) { fail(e); }
    }
    requestAnimationFrame(tick);
} catch (e) { fail(e); }
</script></html>`);
