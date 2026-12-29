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

## Check hardware rendering

After compiling the rendering module above, run

```
phorm -O2 --target wasm64 scripts/selftests/gl_instancing_uitest.phorm -o trace/inst.wasm
node tools/webgl_smoke.cjs --instancing
phorm -O2 tools/webgl_gpu.phorm
```

The CDP driver opts into GPU rendering, prints Chrome's unmasked renderer
and rejects missing or known software renderers. The extra fixture checks
per-instance geometry and integer attributes, reads back the rendered
texture after a channel-swapping shader, and checks an odd-width R8
texture after a partial update. The default CDP launch still disables GPU
rendering unless `CdpOptions.enable_gpu` is set.

Applications with large nested stack frames can reserve additional
linear memory with `--flag wasm-stack-pages=4`. Each page is 64 KiB.
The default is one page when the module uses stack storage. Use the
exported buffer boundaries instead of assuming fixed host offsets.

## Try the interactive demo

Run these commands at the root of the public checkout with the same setup
as the rendering test.

```
phorm -O2 --target wasm64 scripts/webgl_orbit.phorm -o trace/orbit.wasm
node tools/webgl_orbit.cjs
phorm -O2 tools/webgl_interactive.phorm
```

The second command embeds the module and browser host in `trace/orbit.html`.
You can open that file directly. Drag the sun, roll the wheel to change
the orbit radius, use the arrow keys to nudge it, press Space to pause
or Escape to stop, and click Restart to reload the application.

The last command launches an isolated headless Chromium profile via Phorm
CDP and checks the rendered sun against a screenshot. It also tests focus,
key repeat, pointer capture, pausing, resizing, wheel units and restart.
Set `CDP_BROWSER` to choose the browser executable. The runner requests
software WebGL for repeatability and saves a preview in `trace/orbit.png`.

For the kit's wheel API, one notch is approximated by 100 CSS pixels,
three lines or one page. Browser devices vary. Pointer positions use
the canvas backing size when the event arrives.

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

For a large sprite atlas, the page can supply an ImageBitmap at its path
instead. Create it with `premultiplyAlpha: 'none'` and
`colorSpaceConversion: 'none'` to keep the same straight RGBA samples.
GL Kit's Wasm-only `texture_bitmap(path, &tex)` uploads to a normal Texture
with the same nearest filtering and edge clamp. It returns false for a
byte asset, so Phosphor can use its ordinary PNG decoder. Close the
bitmap after the last upload. Keep byte entries for assets read by Phorm.

## Limits

One canvas per instance. The embedding page manages CSS size, window
chrome and privileged clipboard operations. Desktop window handles,
native message hooks, multi-window sharing, system clipboard and context
loss recovery are unavailable. The host adapts the kit's GLSL 330 header
to GLSL ES 300. Custom shaders and texture formats must otherwise be
WebGL 2 compatible. Floating-point render targets depend on browser
extensions. The host expects one Wasm memory and refreshes views after
memory growth.
