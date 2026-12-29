# Phorm GL Kit in a browser

Compile with `--target wasm64`. The same imports select native OpenGL on
desktop and WebGL 2 in a browser. The browser needs both WebGL 2 and
WebAssembly memory64. The generated bindings use a JavaScript host because
WebAssembly has no direct access to a canvas.

## Try the rendering test

From the public checkout with the matching compiler and modules on the path,
create the trace directory if needed, then run

```
phorm -O2 --target wasm64 scripts/selftests/wasm/webgl.phorm -o trace/webgl.wasm
node tools/webgl_smoke.cjs
```

Open `trace/webgl.html` in Chrome. The page embeds the test module, host
and font. A PASS checks keyboard input and resize, colored pixels from
2D and 3D drawing, font loading, reopening the canvas, widget presentation,
and a PNG screenshot round trip. The last frame clears the canvas. The
result text is the test verdict. The generated page contains a test font
and is for local use.

## Embed an application

Serve the module and `tools/webgl.mjs` with your page. Put a canvas in the
page and import the host from a module script. This example assumes the
application exports `frame` returning an int, with zero meaning stop.

```js
import {instantiateWebGL} from './webgl.mjs';

async function read(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(url + ' ' + response.status);
    return new Uint8Array(await response.arrayBuffer());
}
const assets = new Map([['hud.ttf', await read('./hud.ttf')]]);
const app = await instantiateWebGL(await read('./app.wasm'),
                                   document.querySelector('canvas'), {}, assets);
function tick() {
    if (app.exports.frame()) requestAnimationFrame(tick);
    else app.exports.phorm_shutdown?.();
}
requestAnimationFrame(tick);
```

Keep the Phorm window and GPU resources alive between calls. Open once,
poll, draw, swap, and return to the browser every frame. Close on exit.
See [the test program](../scripts/selftests/wasm/webgl.phorm) for how to
move a window out of the result of `open`. A blocking desktop loop prevents
browser input and presentation. The browser schedules frames. `pace` does
not sleep. Set the canvas backing dimensions to resize the surface.

The third argument accepts additional Wasm imports. The fourth is a Map
from paths to Uint8Array values. Preload font and PNG bytes there before
calling Phorm. `save_png` and widget screenshots put bytes back into that
map. No files are written to the user's disk.

## Limits

One canvas per instance. The embedding page manages CSS size, window
chrome and privileged clipboard operations. Desktop window handles,
native message hooks, multi-window sharing, system clipboard and context
loss recovery are unavailable. The host adapts the kit's GLSL 330 header
to GLSL ES 300. Custom shaders and texture formats must otherwise be
WebGL 2 compatible. Floating-point render targets depend on browser
extensions. The host expects one Wasm memory and refreshes views after
memory growth.
