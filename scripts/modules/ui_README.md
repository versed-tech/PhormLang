# ui -- a UI kit for Phorm

A retained widget tree painted into a backend-neutral display list, drawn by an
OpenGL surface. Layout, painting, key handling, commands, styles and
configuration are all pure Phorm that runs with no display at all; only the
window itself touches the platform.

Two programs to start from:

* `scripts/ui_hello.phorm` -- the smallest real application: a window, a log
  pane, a status line and a key that quits. Read it first.
* `scripts/ui_gl_demo.phorm` -- the kit showcase: palette, tabs and panes,
  drag-and-drop between panes, several windows, effects.

Run either one from the repository root:

```
phorm --flag modules-path=scripts/modules --flag jit=1 scripts/ui_hello.phorm
```

(`PHORM_MODULES_PATH=scripts/modules` works instead of the first flag.) Sample
configuration is in `scripts/ui.sample.json`; `scripts/ui.json` is the demo's own
small config and `scripts/themes/nord.json` is a worked theme pack.

## The modules, and why they are separate

| module | holds | I/O? |
|--------|-------|------|
| `ui` | colours (`u32`, `0xRRGGBBAA`), `Rect`, `Edges`, `Span` (styled text run), the display list (`Decor`, `DecorList`, `TextLine`), `KeyEvent` / `KeyCode` / `MOD_*`, `MouseEvent`, `Choice`, `Size`, `Msg` | none |
| `ui_style` | the style model: named styles with context qualifiers, lengths (`px`, `rem`, `em`, `ch`), `StyleTable`, `style_resolve`, `style_override_*`, `style_merge_over` | none |
| `ui_pack` | the style pack format (JSON text to `StyleTable`), and the built-in default pack baked at compile time (`BASE_STYLES`) | none |
| `ui_core` | `UiCore` (the paint context), `Extent`, `ChildInfo`, `Overlay`, `WidgetCmd`, text measurement and wrapping, scrollbar helpers, drop-zone geometry | none |
| `uiw/*` | one module per widget: `stack`, `pstack`, `pane`, `tabs`, `logview`, `input`, `status`, `palette`, `whichkey`, `confirm`, `approve`, `diff`, `doc`, `form`, `tree` | none |
| `ui_widget_gen` | the comptime generator: reads a widget directory, checks each widget against the contract, emits the `Widget` enum, the dispatch, and the whole tree layer | comptime only |
| `ui_kit` | the API of the standard widget set: `add_log`, `log_append`, `add_stack`, `add_child_flex`, `add_tab`, `palette_*`, `confirm_*`, ... | none |
| `ui_cmd` | commands, binding syntax, chord sequences, fuzzy palette filtering | none |
| `ui_config` | JSON config to `UiConfig`, validation, `apply_bindings` | none (parses text, never reads a file) |
| `ui_table` | box-drawn tables rendered to plain lines | none |
| `ui_app` | application scaffolding: find and load the config, find fonts, open and close windows | files, window |
| `ui_app_run` | the ordinary frame loop, `app_run` | window |
| `ui_gl` | the OpenGL surface: window, input, glyph atlases, clipboard, effects, drawing the display list | window |
| `gl_kit`, `gl_font`, `gl_bindings`, `gl_load` | the renderer underneath `ui_gl`: window and context, frames, textures, shaders, glyph atlas and text drawing, generated GL entry points | window |

Everything with logic in it is pure, which is why the whole kit tests with no
display (`scripts/selftests/ui_*_uitest.phorm`, `uiw_uitest.phorm`). Widgets
paint into the display list and never learn which surface is attached.

**There is no widget module.** `Widget` is an enum GENERATED from whatever
directory you point `ui_widget_gen` at, so the widget set is open: a widget is a
module someone drops in a directory, and `stack` or `tabs` have no standing the
others lack. `uiw/` is the kit's own set, not a privileged one.

## A first application

The enum and the tree are generated in YOUR compilation unit, not imported --
that is what lets you add a widget directory of your own beside the kit's. This
is `scripts/ui_hello.phorm`, trimmed:

```phorm
import std;
import ui;
import ui_core;
import ui_style;
import ui_gl;
import ui_app;
import ui_app_run;
import ui_kit;
import ui_config;
import ui_widget_gen;

// Every directory feeding the enum must be named in THIS unit.
#module_dir "scripts/modules/uiw";
using enum Widget = #graft ui_widget_enum("scripts/modules/uiw");
using struct WidgetTree = #graft ui_widget_tree();
#graft ui_widget_dispatch("scripts/modules/uiw");

WidgetTree _tree;
UiConfig _cfg;
int _log = -1;
int _status = -1;

// The two functions app_run requires of the application.
// A key the widgets declined: the loop runs the modal and the focused widget
// first, so anything arriving here is genuinely the application's.
function app_key(WidgetTree* t, KeyEvent k) -> bool {
    if (is_chord(k, 'q', MOD_CTRL)) { gl_request_close(&app_window_at(0).gw); return true; }
    if (k.code == KeyCode::Tab()) { tree_focus_next(t); return true; }
    return false;
}

// Once per frame, before the frame is measured or painted.
function app_frame(WidgetTree* t) -> void {
    Span[] bar;
    push(bar, Span(`focus={t.focus}  `));
    push(bar, Span(string("Ctrl+Q quit   Tab next pane"), string("muted")));
    set_status_spans(t, _status, bar);
}

function main() -> int {
    _cfg = app_load_config();
    if (!app_open_main(&_cfg)) { return 1; }

    _tree = WidgetTree();
    style_merge_over(&_tree.core.styles, &_cfg.styleOverrides, Origin::User);

    // Nodes are INDICES into a flat array, not pointers (see "Why indices").
    int col = add_stack(&_tree, AXIS_VERTICAL);
    _log = add_log(&_tree, 200);                  // keeps at most 200 lines
    _status = add_status(&_tree, string("ready"));

    add_child_flex(&_tree, col, _log, 0, 1);              // takes what is left
    add_child_flex(&_tree, col, _status, STACK_CONTENT, 0); // exactly its own height
    _tree.root = col;
    _tree.focus = _log;

    // The window is told which root it shows.
    AppWindow* w = app_main_window();
    w.root = col;
    w.savedFocus = _log;

    log_append(&_tree, _log, string("hello"));

    int frames = app_run(&_tree, &_cfg);
    app_shutdown();
    return 0;
}
```

Order matters and is the same for every app: declare a widget set, read the
config, open the window, build the tree, run, shut down.

### What `app_run` does each frame

For every open window: move tree focus to that window's saved focus if the OS
focused it, resize the effects target if the window resized, set key repeat
(`cfg.repeat.interval`, or `modalInterval` while a modal is open), poll keys,
then hand each key to `handle_key` and only the keys it declines to your
`app_key`. Then mouse events go to `handle_mouse`. After input it calls your
`app_frame`, refreshes cell metrics, resets the rect table (`tree_begin_frame`),
paints every window (`tree_paint_root`) and presents it (`gl_present`).

`app_run` is generic because the tree type is generated into your unit and a
plain module cannot name it. It needs `app_key` and `app_frame` defined in the
unit that calls it; leaving one out is a compile error at the call site naming
the function.

For headless smoke runs, two environment variables are read once at startup:
`UI_SMOKE_FRAMES=N` stops the loop after N frames, and `UI_SMOKE_KEYS` feeds a
key script, one key per frame (for example `hello<enter>`). `UI_CONFIG=path`
points the config loader at a file other than `ui.json` beside the script.

An application with unusual needs writes its own loop from the same calls; the
demo does, for multi-window drag and screenshot capture.

## The tree

`WidgetTree` is generated. The pieces you use most:

| call | meaning |
|------|---------|
| `add_<kind>(&tree, State)` | generated, one per widget module: adds a node, returns its index |
| `add_stack`, `add_log`, `add_status`, `add_input`, `add_palette`, `add_tabs`, `add_pstack`, `add_confirm`, `add_whichkey`, `add_tree`, `add_diff`, `add_doc`, `add_approve` | the ergonomic forms from `ui_kit`, which shape the arguments each widget wants |
| `tree_add(&tree, Widget::stack(state))` | the underlying call: add a `Widget` value |
| `tree_attach(&tree, parent, child, pos)` | structural attach at a child position |
| `add_child(&tree, parent, child, basis)` / `add_child_flex(&tree, parent, child, basis, weight)` | attach to a `stack` and size it |
| `as_<kind>(&tree.nodes, idx)` | generated: a pointer to the node's state, or null if it is another kind |
| `tree.root`, `tree.focus` | the root node, and the node holding focus |
| `tree_focus_next(&tree)`, `tree_focus_prev` | move focus around the ring |
| `handle_key(&tree, key)` | route a key (modal first, then the focused widget, then up through ancestors); true if something took it |
| `tree_paint(&tree, rect)` | MEASURE, then ARRANGE, then paint, then overlays on top |
| `tree.core` | the `UiCore`: styles, display list, text metrics, cell size |

Sizing belongs to the container, not the child. A `stack` child has a basis and
a weight: a positive basis is a fixed size in pixels, `STACK_CONTENT` is the
child's own measured size, `STACK_FIT` fits to content up to a cap, and basis 0
with weight 1 shares what is left. `stack_set_basis`, `stack_set_limits`,
`stack_set_gap_style` and `stack_set_divider` adjust a stack afterwards.

### Why indices, not pointers

`WidgetTree` is a flat `Widget[]` and containers hold `int[]` child indices. The
natural `Widget[] children` inside a struct that the `Widget` enum holds does not
compile -- the type checker is single-pass with no forward declarations. This is
the same idiom `ast.phorm` uses for the whole AST.

## The standard widgets

| widget | what it is |
|--------|------------|
| `stack` | lays children out along an axis with basis, weight, bounds and optional dividers; draggable splitters |
| `pstack`, `pane` | the pair behind a pane workspace: a stack that splits on drops, and a framed pane that holds a tab bar |
| `tabs` | a tab bar showing one child at a time; a child's `label` is its title |
| `logview` | a scrolling log of styled lines with line-based selection |
| `input` | a text line (optionally multi-line) editor |
| `status` | one line of styled spans |
| `palette` | a filter box over a list of rows with caller-chosen ids |
| `whichkey` | a passive overlay listing what the held modifier can complete |
| `confirm`, `approve` | a trapping one-question dialog, and the same question inline |
| `diff`, `doc`, `form`, `tree` | a diff view, a mixed-block document, an editable list of named values, an expandable name tree |

`ui_kit` wraps the common operations on them so an application does not write
forwarders: `log_append`, `log_append_spans`, `log_clear`, `log_selecting`,
`log_selection`, `log_selection_count`, `input_text`, `input_clear`,
`set_status_text`, `set_status_spans`, `palette_set_items_spans`,
`palette_selected`, `palette_take_answer`, `confirm_ask`, `confirm_accepted`, and
more. Each takes the tree and a node index.

## Text, colour and styles

Text is a `Span[]`: a run of text plus a style NAME. A span carries no colour or
weight of its own, so a theme can restyle everything:

```phorm
Span[] line;
push(line, Span(string("12:01  ")));                         // style "default"
push(line, Span(string("build failed"), string("muted")));   // style "muted"
log_append_spans(&tree, logIdx, line);
```

A colour is a `u32` laid out `0xRRGGBBAA`, the order CSS and raylib use.
`COLOR_DEFAULT` is exactly 0: alpha 0 means "not specified", so the surface's own
foreground or background shows through. Black is `0x000000FF`. There are sixteen
named colours (`COLOR_RED`, `COLOR_BRIGHT_BLUE`, ...) and helpers `color_rgb`,
`color_rgba`, `parse_color("#RRGGBB", &ok)`, `color_fade`, `color_is_default`.

Styles are named bundles of properties (foreground, background, size, bold,
corner radius, outline, padding, margin, gap, ...). A name may carry a context
qualifier: `muted` is the general answer, `muted@status` the answer inside the
status bar. A qualifier is an unordered set matched by subset, not a CSS
selector. A pack is JSON:

```json
"styles": {
  "muted":        { "fg": "#808080" },
  "muted@status": { "fg": "#606060" },
  "card":         { "bg": "#101318", "cornerRadius": "6px" },
  "heading":      { "fg": "#7dd3fc", "bold": true, "size": "1.5rem" }
}
```

Lengths take a unit: `px`, `rem` (relative to the root size), `em` (this
style's own size) and `ch` (the cell advance width). Edges and corners accept
CSS's one, two or four value shorthand. The default look is itself a pack, parsed
at compile time. A file at `themes/<name>.json` beats a built-in pack of the same
name; built in are `quiet-dark` (the default) and `crt-dark`.

From code, `style_override_fg`, `style_override_bg`, `style_override_radius`,
`style_override_padding` and friends adjust a `StyleTable`, and
`style_merge_over(&dst, &src, Origin::User)` layers one table over another.

## Configuration

`ui_config` turns JSON text into a `UiConfig`; `ui_app.app_load_config()` reads
the file for you (missing file means defaults, an unreadable one is reported). The
sections are `themePack`, `keys`, `repeat`, `whichKey`, `font`, `effects`,
`window`, `layout` and `theme`; `scripts/ui.sample.json` documents each. JSON has
no comments, so any key beginning with `comment` is ignored wherever an object
appears. Every problem is collected rather than stopping at the first and ends up
in `cfg.problems`. `null` unbinds a default key.

```json
{
  "keys":    { "app.quit": "ctrl+q", "log.clear": "ctrl+k ctrl+c", "log.paste": null },
  "repeat":  { "delay": 0.35, "interval": 0.03, "modalInterval": 0.07 },
  "font":    { "path": "C:/Windows/Fonts/consola.ttf", "size": 18 },
  "effects": { "profile": "reading", "glow": 0.2 }
}
```

## Commands, bindings and the palette

One registry feeds three consumers -- the key dispatcher, generated help and the
palette -- so a displayed shortcut is derived from the binding that actually
fires and cannot drift.

```phorm
Registry reg = Registry();
add_command(&reg, string("app.quit"), string("Quit"), string("ctrl+q"), null, cmd_quit);
add_command(&reg, string("log.clear"), string("Clear log"), string("ctrl+k ctrl+c"),
            null, cmd_clear);                       // a chord SEQUENCE
add_command(&reg, string("app.about"), string("About"), string(""), null, cmd_about);
```

The arguments are an id, a title, a binding (empty means palette-only), a scope
predicate (`null` means always available) and the action. Both callbacks take a
`u8*` context that the application chooses (`CommandScope` is
`function_ptr(u8*) -> bool`, `CommandRun` is `function_ptr(u8*) -> void`).
`add_command` returns false when the binding is already taken in that keymap;
`add_command_in` registers into a named keymap. `apply_bindings(&reg, &cfg)`
applies the user's `keys` overrides and returns the problems it found.

Commands are global actions with a scope predicate, not methods on the focused
widget: a palette that can only reach the focused widget is not much of a
palette, since "clear the log" has to work while the cursor is in the input.
Scope decides availability, never who receives a key, and it is checked when a
key is matched, so an out-of-scope command cannot win a chord that an available
one is bound to.

Call `dispatch_key(&reg, key, ctx)` from `app_key`. Show `pending_name(&reg)` in a
status bar: a half-typed sequence that gives no feedback feels broken.
`palette_matches(&reg, filter, ctx)` gives the fuzzy-filtered command list for a
palette. `palette` is a generic filter box over rows with opaque caller ids it
never interprets, so a file picker is the same widget with a different source. It
does not consume Enter: running a selection needs a lookup the widget cannot do.

## Overlays

Any node can be raised as an overlay: it paints on top, in a framed opaque box,
above everything in the tree. There can be several, painted in the order they
were opened.

Floating and trapping are separate properties, which is why this is not called
"modals". A find bar, a toast, a tooltip and a minimap want to be drawn on top
without swallowing input. One flag decides only the second:

```phorm
int pal = add_palette(&tree, string("Command"));
palette_reset(&tree, pal);
open_overlay(&tree, pal, true);     // traps: a dialog
open_overlay(&tree, toast, false);  // modeless: floats, keys pass through
```

`open_overlay_at(&tree, node, traps, rect)` pins one to a rect instead of
centring it; `open_overlay_fit` sizes it to its content and can centre it over a
particular node. `close_overlay(&tree, node)` and `close_top_overlay` close
them. `open_modal`, `close_modal` and `modal_open` are the trapping case's shorter
names.

While a trapping overlay is open, `handle_key` gives the key to it first; if the
overlay declines, Esc closes it and every other key is swallowed, so `app_key`
(and any binding you dispatch from there) does not fire under a dialog. A
modeless overlay does none of this: it is an ordinary focusable node that floats,
and its keys arrive through the normal path.

Focus is restored when the last trapping overlay closes, not when any overlay
does, so dismissing a modeless box while a dialog is up does not pull focus out
of the dialog.

## Tabs and panes

```phorm
int bar  = add_tabs(&tree);
int page = add_stack(&tree, AXIS_VERTICAL);
add_tab(&tree, bar, page, string("main"));     // title lives on the CHILD
tabs_set_active(&tree, bar, 0);
tree.root = bar;
```

The title lives on the child, as its `label`. `tabs` holds no titles of its own:
a parent is told about its children by the generated walker, so there is no
second list to keep in step. Inactive tabs neither paint nor receive focus,
because `tabs` answers `visible_children` with just the active page while
`children` still reports all of them. Containment and traversal are different
questions.

`add_tab` also marks the page as CONTENT (`set_content_subtree(&tree, page,
true)`). A pane workspace is the region above the tab bars; what sits under one
is your own layout, and a plain `stack` there would otherwise answer a drag-drop
with a split exactly as a workspace stack does, leaving the dropped page with no
tab bar and nothing to grab. The mark is recursive; call
`set_content_subtree(&tree, node, false)` to nest a real workspace inside a page.

`tabs_next`, `tabs_count`, `tabs_active`, `split_active_tab`,
`merge_pane_into_sibling` and `close_tab` cover the common pane operations. Tabs
consumes no keys: switching is an application shortcut, so the binding stays
yours.

## Selection in the log

Selection is a mode on `logview`, line-based:

| key | effect |
|-----|--------|
| `v` | start or stop selecting, anchored at the newest visible line |
| Up / Down / PageUp / PageDown | extend (the view follows) |
| Home / End | extend to the oldest / newest line |
| Esc | cancel |

It is a mode rather than Shift+Arrow so plain Up and Down keep their meaning, and
it works by lines because a log is copied by the line. `log_selection(&tree, idx)`
returns the text (`""` when not selecting) and `log_selection_count` is there for
a status line; the selection always reads top to bottom regardless of drag
direction. Outside selection, Up/Down/PageUp/PageDown/Home/End scroll, and a mouse
press, drag and wheel work on the log too.

## Effects

GL-only and additive: the frame renders into a texture and is resampled through
a fragment shader, and glyphs can be offset in pixel space. All calls take the
window.

```phorm
GlWindow* gw = &app_window_at(0).gw;
if (gl_effects_init(gw)) {                         // false => run without effects
    gl_effects_set(gw, string("uScanline"), float(0.1));
    gl_effects_set(gw, string("uGlow"), float(0.35));
    gl_effects_set(gw, string("uVignette"), float(0.45));
    gl_effects_set(gw, string("uAberration"), float(0.6));
    gl_effects_set_wave(gw, true, float(3.0));
}
```

The built-in shader reads `uScanline`, `uGlow`, `uVignette` and `uAberration`.
`gl_effects_set` creates a knob the first time a name is mentioned, so a shader
of your own (`gl_effects_reload_source`) can declare more. `gl_effects_toggle`,
`gl_effects_enabled`, `gl_effects_get`, `gl_effects_knobs`, `gl_effects_resize`
(call after a window resize) and `gl_effects_shutdown` round it out. The config
`effects.profile` is `off` (the default), `reading` or `crt`, and other keys in
that object override whatever the profile set. `app_run` handles the resize.

The cell grid constrains layout, not rendering: it fixes where a glyph belongs
and says nothing about how it is drawn.

## Things that are easy to get wrong

**Unconsumed keys are the application's.** `handle_key` returns whether a widget
took the key. `input` and `palette` deliberately do not take Enter, so the app
decides what submission means.

**Do not bind bare letters to shortcuts.** With a text input focused, `q` must
type a `q`. Use a modifier chord (`is_chord(k, 'q', MOD_CTRL)`), and use
`is_text_key` when a widget needs to tell typing from a chord.

**Resize is polled.** `gl_resized(gw)` each pass, then `gl_effects_resize(gw)`:
the render target is sized in pixels and a stale one stretches the frame.
`app_run` does this; a custom loop must.

**Cell metrics are read every frame, not cached.** A font size change alters them
without changing the window. `app_run` sets `tree.core.cellW`, `cellH` and
`fontPx` each frame; a custom loop must too.

**Scrolling a log that fits is correctly a no-op.** `logview` clamps to the lines
that do not fit. If a demo starts with three lines in a tall window, scrolling
does nothing and looks broken; pre-fill past a screenful.

**Show what has focus.** An unfocused widget ignoring a key is indistinguishable
from a key that never arrived. `ui_hello` prints `focus=` in its status bar for
exactly this reason.

**Key repeat speed is app policy.** `gl_set_key_repeat(gw, delay, interval)` is a
surface setting, but the right value depends on what has focus. A log scrolls by
lines and wants to feel continuous; a selection cursor moves through discrete
choices and should land deliberately. `app_run` takes both from `cfg.repeat`.

**A window owns a GL context.** Windows live in a `stable_array` inside `ui_app`
and are reached through `app_window_at(i)` / `app_main_window()`; do not copy a
`GlWindow`.

## Adding a widget

A widget is a MODULE in a widget directory. You write the module; the generator
finds it and everything else follows. There is nothing to edit -- no enum, no
switch, no dispatch arm.

Two members are required:

```phorm
export struct State { /* whatever it needs */ };
export function paint(UiCore* c, .State* s, Rect r, bool focused) -> void { }
```

(`.State` is the module-qualified form with the module part left implicit: the
`State` declared here, which matters in a container that also imports its
child's module.) Then take what you need, and only that:

| member | gives you |
|--------|-----------|
| `measure(UiCore*, State*, Rect) -> Extent` | a say in your own height |
| `content_width(UiCore*, State*) -> i32` | an intrinsic width |
| `children` + `arrange` | being a CONTAINER (paired: both or neither) |
| `width_from_children` | a container's width from its children's |
| `adopt` + `remove_child` | accepting structural edits (paired; also needs `children`) |
| `visible_children` | traversing fewer children than you contain |
| `label`, `set_name` | a name your parent can display and set |
| `focusable` / `interactive` | being able to hold focus / being worth stopping on at this size |
| `key`, `paste`, `copy` | keyboard and clipboard events |
| `wheel`, `wheel_x` | scrolling |
| `mouse_press`, `mouse_drag` | pointer events on the widget |
| `drop`, `drag_handle` | being a drop target / saying which child a press picks up |
| `child_removed` | reacting when you lose a child (this is where collapse lives) |
| `splitter_at` + `splitter_drag_to` | draggable dividers between children |
| `set_axis` | answering `SplitChild` |
| `contexts` | naming the key-binding scopes you are in |
| `surface` | being drawn on a card |
| `State()` | required only if another widget names yours as its `ChildType` |
| `using ChildType = <mod>.State` (inside `State`) | children automatically wrapped in that type |

The paired sets are checked at compile time by signature, and a mismatch names
the member and prints both signatures through one renderer, so it cannot tell
you "needs X, found X". A missing member and a wrong-typed one are reported
differently, because they send you to different places. The exact signatures are
the `sig_*` functions at the top of `scripts/modules/ui_widget_gen.phorm`.

**A widget never calls back into the framework.** It declares its children and
arranges them; the generated walker does the recursion. When it wants something
structural it returns a command -- `cmd_adopt`, `cmd_split`, `cmd_remove_self`,
or `cmd_consumed` / `cmd_ignore` for plain input handling -- and the tree layer
executes it. That is what lets a widget change the tree without naming the enum
it sits inside, and why the widget set stays open.

## Testing

Build a tree, call `tree_paint`, and assert on `t.core.decor` and the text
lines: no display is required. `scripts/selftests/uiw_uitest.phorm` covers the
widgets over a generated tree, `ui_kit_uitest.phorm` the kit layer an application
builds on, and the other `ui_*_uitest.phorm` files cover config, commands,
styles, packs and tables.
