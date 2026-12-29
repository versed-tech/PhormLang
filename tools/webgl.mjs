// One WebGL 2 canvas and one object namespace per Phorm Wasm instance.
// Instantiate before calling open(). No views survive a Wasm memory.grow.
export async function instantiateWebGL(source, canvas, imports = {}, assets = new Map()) {
    const gl = canvas.getContext('webgl2', {depth: true, stencil: true, antialias: false});
    if (!gl) throw new Error('WebGL 2 is unavailable');
    gl.getExtension('EXT_color_buffer_float');
    const objects = new Map([[0, null]]);
    const ids = new WeakMap();
    const locations = new Map();
    let next = 1, instance;
    function id(obj) {
        if (!obj) return 0;
        if (!ids.has(obj)) {
            objects.set(next, obj);
            ids.set(obj, next++);
        }
        return ids.get(obj);
    }
    function object(i) {
        if (!objects.has(i)) throw new Error('Unknown WebGL handle ' + i);
        return objects.get(i);
    }
    const memory = () => instance.exports.memory.buffer;
    const ints = (p, n) => new Int32Array(memory(), Number(p), n);
    const decoder = new TextDecoder(), encoder = new TextEncoder();
    function string(p, n = -1) {
        const bytes = new Uint8Array(memory(), Number(p), n < 0 ? undefined : n);
        if (n >= 0) return decoder.decode(bytes);
        const end = bytes.indexOf(0);
        if (end < 0) throw new Error('Unterminated WebGL string');
        return decoder.decode(bytes.subarray(0, end));
    }
    function write(p, cap, text) {
        if (cap <= 0) return 0;
        const out = new Uint8Array(memory(), Number(p), cap);
        const {written} = encoder.encodeInto(text, out.subarray(0, cap - 1));
        out[written] = 0;
        return written;
    }
    function pixels(p, type) {
        const T = type === gl.FLOAT ? Float32Array : type === gl.UNSIGNED_INT ? Uint32Array :
            type === gl.UNSIGNED_SHORT || type === gl.HALF_FLOAT ? Uint16Array : Uint8Array;
        return new T(memory(), Number(p));
    }
    function forgetUniforms(program) {
        for (const loc of locations.get(program)?.values() ?? []) objects.delete(loc);
        locations.delete(program);
    }
    const files = {
        writeAsset(path, src, size) {
            assets.set(string(path), new Uint8Array(memory(), Number(src), Number(size)).slice());
            return 1;
        },
        readAsset(path, dst, capacity) {
            const bytes = assets.get(string(path));
            if (!(bytes instanceof Uint8Array)) return 0;
            if (dst) {
                if (bytes.length > capacity) return 0;
                new Uint8Array(memory(), Number(dst), bytes.length).set(bytes);
            }
            return bytes.length;
        }
    };
    const api = {
        uploadBitmap(path, dims) {
            const bitmap = assets.get(string(path));
            if (typeof ImageBitmap === 'undefined' || !(bitmap instanceof ImageBitmap)) return 0;
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
            ints(dims, 2).set([bitmap.width, bitmap.height]);
            return 1;
        },
        glGetString(name, dst, cap) {
            const text = gl.getParameter(name);
            return typeof text === 'string' ? write(dst, cap, text) : 0;
        },
        glGetIntegerv(name, p) {
            const value = gl.getParameter(name);
            if (ArrayBuffer.isView(value) || Array.isArray(value)) ints(p, value.length).set(value);
            else ints(p, 1)[0] = typeof value === 'object' ? id(value) : Number(value);
        },
        glReadPixels(x, y, w, h, fmt, t, p) { gl.readPixels(x, y, w, h, fmt, t, pixels(p, t)); },
        glCreateProgram: () => id(gl.createProgram()),
        glCreateShader: type => id(gl.createShader(type)),
        glAttachShader: (program, shader) => gl.attachShader(object(program), object(shader)),
        glCompileShader: s => gl.compileShader(object(s)),
        glLinkProgram(p) { forgetUniforms(p); gl.linkProgram(object(p)); },
        glUseProgram: p => gl.useProgram(object(p)),
        glShaderSource(shader, n, strings, lengths) {
            const ptrs = new BigUint64Array(memory(), Number(strings), n);
            const sizes = lengths ? ints(lengths, n) : null;
            let src = '';
            for (let i = 0; i < n; ++i) src += string(ptrs[i], sizes ? sizes[i] : -1);
            // The kit's desktop shaders already use in/out and texture().
            src = src.replace(/^\s*#version\s+330(?:\s+core)?[ \t]*\r?\n/,
                '#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2DShadow;\n');
            gl.shaderSource(object(shader), src);
        },
        glGetAttribLocation: (p, name) => gl.getAttribLocation(object(p), string(name)),
        glGetUniformLocation(p, name) {
            const key = string(name);
            if (!locations.has(p)) locations.set(p, new Map());
            const cache = locations.get(p);
            if (!cache.has(key)) cache.set(key, id(gl.getUniformLocation(object(p), key)) || -1);
            return cache.get(key);
        },
        glUniformMatrix4fv(loc, count, transpose, p) {
            if (loc !== -1) gl.uniformMatrix4fv(object(loc), !!transpose,
                new Float32Array(memory(), Number(p), count * 16));
        },
        glBufferData(target, size, p, usage) {
            gl.bufferData(target, p ? new Uint8Array(memory(), Number(p), Number(size)) : Number(size), usage);
        },
        glBufferSubData(target, off, size, p) {
            gl.bufferSubData(target, Number(off), new Uint8Array(memory(), Number(p), Number(size)));
        },
        glVertexAttribPointer: (i, n, t, norm, stride, p) => gl.vertexAttribPointer(i, n, t, !!norm, stride, Number(p)),
        glVertexAttribIPointer: (i, n, t, stride, p) => gl.vertexAttribIPointer(i, n, t, stride, Number(p)),
        glDrawElements: (mode, n, t, p) => gl.drawElements(mode, n, t, Number(p)),
        glDrawElementsInstanced: (mode, n, t, p, k) => gl.drawElementsInstanced(mode, n, t, Number(p), k),
        glTexImage2D(target, level, internal, w, h, border, fmt, t, p) {
            if (internal === gl.RED) internal = gl.R8;
            gl.texImage2D(target, level, internal, w, h, border, fmt, t, p ? pixels(p, t) : null);
        },
        glTexSubImage2D: (target, level, x, y, w, h, fmt, t, p) =>
            gl.texSubImage2D(target, level, x, y, w, h, fmt, t, pixels(p, t)),
        glTexParameterfv(target, name, p) {
            if (name === 0x1004) throw new Error('WebGL 2 does not support GL_TEXTURE_BORDER_COLOR');
            gl.texParameterf(target, name, new Float32Array(memory(), Number(p), 1)[0]);
        },
        glDrawBuffer: mode => gl.drawBuffers([mode]),
        glFramebufferTexture2D: (t, a, target, tex, level) => gl.framebufferTexture2D(t, a, target, object(tex), level),
        glFramebufferRenderbuffer: (t, a, target, rb) => gl.framebufferRenderbuffer(t, a, target, object(rb))
    };
    for (const name of [
        'clear','clearColor','viewport','scissor','enable','disable','blendFunc','blendFuncSeparate',
        'blendEquation','depthFunc','depthMask','cullFace','frontFace','polygonOffset','lineWidth',
        'pixelStorei','getError','finish','flush','drawArrays','drawArraysInstanced','enableVertexAttribArray',
        'disableVertexAttribArray','vertexAttribDivisor','texParameteri','readBuffer','activeTexture',
        'generateMipmap','checkFramebufferStatus','renderbufferStorage','renderbufferStorageMultisample',
        'blitFramebuffer'
    ]) api['gl' + name[0].toUpperCase() + name.slice(1)] = gl[name].bind(gl);
    for (const type of ['1i','1f','2f','3f','4f']) {
        api['glUniform' + type] = (loc, ...values) => {
            if (loc !== -1) gl['uniform' + type](object(loc), ...values);
        };
    }
    for (const type of ['Program','Shader']) {
        api['glGet' + type + 'iv'] = (i, name, p) => {
            const obj = object(i);
            ints(p, 1)[0] = name === 0x8b84 ? encoder.encode(gl['get' + type + 'InfoLog'](obj)).length + 1
                : gl['get' + type + 'Parameter'](obj, name);
        };
        api['glGet' + type + 'InfoLog'] = (i, cap, len, p) => {
            const n = write(p, cap, gl['get' + type + 'InfoLog'](object(i)));
            if (len) ints(len, 1)[0] = n;
        };
        api['glDelete' + type] = i => {
            if (type === 'Program') forgetUniforms(i);
            if (i && objects.has(i)) { gl['delete' + type](object(i)); objects.delete(i); }
        };
    }
    for (const type of ['Buffer','VertexArray','Texture','Framebuffer','Renderbuffer']) {
        api['glGen' + type + 's'] = (n, p) => {
            const out = ints(p, n);
            for (let i = 0; i < n; ++i) out[i] = id(gl['create' + type]());
        };
        api['glDelete' + type + 's'] = (n, p) => {
            for (const i of ints(p, n)) {
                if (i && objects.has(i)) { gl['delete' + type](object(i)); objects.delete(i); }
            }
        };
        api['glBind' + type] = type === 'VertexArray' ? i => gl.bindVertexArray(object(i))
            : (target, i) => gl['bind' + type](target, object(i));
    }
    attachCanvas(api, canvas, gl, ints);
    const mod = source instanceof WebAssembly.Module ? source : await WebAssembly.compile(source);
    const diagnostics = {reportError: p => console.error(string(p)), ...imports.console};
    instance = await WebAssembly.instantiate(mod, {
        ...imports, console: diagnostics, assets: {...files, ...imports.assets}, webgl: api
    });
    return instance;
}

function attachCanvas(api, canvas, gl, ints) {
    let controller, width, height, numLock = -1;
    const events = [], keys = new Set();
    const codes = {Space:32, Escape:256, Enter:257, Tab:258, Backspace:259, Insert:260, Delete:261,
        ArrowRight:262, ArrowLeft:263, ArrowDown:264, ArrowUp:265, PageUp:266, PageDown:267,
        Home:268, End:269, ShiftLeft:340, ControlLeft:341, AltLeft:342, MetaLeft:343,
        ShiftRight:344, ControlRight:345, AltRight:346, MetaRight:347,
        Quote:39, Comma:44, Minus:45, Period:46, Slash:47, Semicolon:59, Equal:61,
        BracketLeft:91, Backslash:92, BracketRight:93, Backquote:96,
        NumpadDecimal:330, NumpadDivide:331, NumpadMultiply:332, NumpadSubtract:333,
        NumpadAdd:334, NumpadEnter:335, NumpadEqual:336};
    for (let i = 0; i < 10; ++i) codes['Numpad' + i] = 320 + i;
    const code = e => codes[e.code] ?? (/^(Key[A-Z]|Digit\d)$/.test(e.code) ? e.code.at(-1).charCodeAt(0)
        : /^F([1-9]|1[0-2])$/.test(e.code) ? 289 + Number(e.code.slice(1)) : 0);
    function move(e) {
        const r = canvas.getBoundingClientRect();
        // A resize can precede the next poll. Sample both coordinate spaces now.
        if (r.width && r.height)
            events.push([1, (e.clientX - r.left) * canvas.width / r.width,
                (e.clientY - r.top) * canvas.height / r.height]);
    }
    api.canvasOpen = (w, h) => {
        if (controller || w <= 0 || h <= 0 || gl.isContextLost()) return 0;
        canvas.width = width = w;
        canvas.height = height = h;
        if (canvas.tabIndex < 0) canvas.tabIndex = 0;
        controller = new AbortController();
        const on = (name, fn) => canvas.addEventListener(name, fn, {signal: controller.signal});
        on('pointermove', move);
        for (const name of ['pointerdown','pointerup']) on(name, e => {
            move(e);
            if (name === 'pointerdown') { canvas.focus(); canvas.setPointerCapture(e.pointerId); }
            events.push([2, [0, 2, 1][e.button] ?? e.button, Number(name === 'pointerdown')]);
        });
        on('keydown', e => {
            numLock = Number(e.getModifierState('NumLock'));
            const k = code(e);
            if (k) { keys.add(k); events.push([3, k, 0]); }
            if (!e.ctrlKey && !e.metaKey && [...e.key].length === 1)
                for (let i = 0; i < e.key.length; ++i) events.push([4, e.key.charCodeAt(i), 0]);
        });
        on('keyup', e => keys.delete(code(e)));
        on('blur', () => { keys.clear(); events.push([6, 0, 0]); });
        on('pointercancel', () => events.push([6, 0, 0]));
        on('wheel', e => {
            // Approximate a notch by 100 CSS pixels, three lines or one page.
            const unit = e.deltaMode === 1 ? 100 / 3 : e.deltaMode === 2 ? 100 : 1;
            events.push([5, Math.round(-e.deltaY * unit), Math.round(e.deltaX * unit)]);
        });
        return 1;
    };
    api.canvasClose = () => {
        controller?.abort();
        controller = undefined;
        numLock = -1;
        events.length = 0;
        keys.clear();
    };
    api.canvasTime = () => performance.now();
    api.canvasFocused = () => Number(canvas.ownerDocument.activeElement === canvas);
    api.canvasFocus = () => { canvas.focus(); return api.canvasFocused(); };
    api.canvasHover = () => Number(canvas.matches(':hover'));
    api.canvasScale = () => window.devicePixelRatio || 1;
    api.canvasNumLock = () => numLock;
    api.canvasKey = k => Number(keys.has(k));
    api.canvasEvent = p => {
        if (width !== canvas.width || height !== canvas.height)
            events.push([7, width = canvas.width, height = canvas.height]);
        if (!events.length) return 0;
        ints(p, 3).set(events.shift());
        return 1;
    };
}
