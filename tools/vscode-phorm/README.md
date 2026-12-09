# Phorm for Visual Studio Code

Language support for [Phorm](https://github.com/versed-tech/PhormLang) in VS Code: errors as you
type, hover, go to definition, find references, rename, completion, the outline and semantic
highlighting. The extension is a thin client: the work is done by Phorm's own language server,
the `lsp` module, which the `phorm` executable runs.

## What you need

- VS Code 1.75 or later.
- `phorm`: a release archive (unpack it anywhere; `bin/phorm` finds its library in `lib/`
  beside it), or a build from source.
- The extension, `phorm.vsix`: in every release archive as `editors/phorm.vsix` (the same file
  for every platform), or built from this directory (see
  [Building the extension](#building-the-extension)).

## Installing

1. Install the extension:

       code --install-extension phorm/editors/phorm.vsix

   or, in VS Code: Extensions view, the `...` menu, **Install from VSIX...**.

2. Tell it where `phorm` is. Either put the release's `bin/` directory on your `PATH`, or set
   **Phorm: Server Path** (`phorm.serverPath`) to the executable's full path:

       "phorm.serverPath": "C:\\phorm\\bin\\phorm.exe"

3. Open a folder with `.phorm` files and open one. The first time, the server compiles the `lsp`
   module and the file's imports, which takes a few seconds; after that it starts at once
   (compiled modules are cached: beside their source when that directory is writable, else in
   `%LOCALAPPDATA%\phorm\cache` or `~/.cache/phorm`).

To check that it works, put a mistake in a file (`return undefined_name;`): it is underlined
within a second, and **View > Output > Phorm Language Server** shows the server's traffic.

## Where the server finds modules

With **Phorm: Modules Path** (`phorm.modulesPath`) empty, the default:

- in a Phorm source checkout (the workspace has `scripts/modules/lsp.phorm`), that directory, so
  editing Phorm's own library is checked against itself;
- otherwise nothing is set, and `phorm` uses the library installed beside it (`../lib`).

Set it when your program imports modules from elsewhere. It becomes `PHORM_MODULES_PATH`, a
`;`-separated list (on Linux too) that REPLACES the default, so include the standard library's
directory in it as well:

    "phorm.modulesPath": "C:\\phorm\\lib;C:\\work\\mymodules"

## What it does

- **Diagnostics**: errors and warnings as you type (about 250 ms after the last keystroke) and on
  save, for the file being edited; an error in an imported module shows at the import.
- **Hover**: the kind, type and declaring module of a name; on a declaration, the whole
  declaration (a function's signature, a struct's fields, an enum's variants).
- **Go to definition** (F12): in the file, and into imported modules' source.
- **Find all references** (Shift+F12), from a use or from the declaration.
- **Rename** (F2): across the file and the modules it imports; the new name must be a valid
  identifier, and not a keyword, a contextual keyword or a built-in type name.
- **Completion** (Ctrl+Space, and after `.` and `::`): a value's fields and the functions that
  take it as their first argument; an enum's variants; everything in scope, imports included.
- **Signature help** while typing a call's arguments.
- **Outline** (Ctrl+Shift+O) and **workspace symbols** (Ctrl+T).
- **Semantic highlighting**: functions, types, enum variants, fields, directives, keywords,
  variables, numbers, strings, operators and regular expressions.
- **Syntax highlighting** before the server answers, and without it: a TextMate grammar,
  `syntaxes/phorm.tmLanguage.json`, generated from the compiler's word lists by
  `tools/editor_grammars.phorm` (edit the tool, not the grammar).
- When `.phorm` files change on disk (a `git pull`), open files are checked again.

Not yet: rename of locals and parameters (only top-level declarations), enum variants and struct
fields in workspace symbols, code actions and formatting.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `phorm.serverPath` | `phorm` | The phorm executable; a bare name is looked up on `PATH`. |
| `phorm.serverArgs` | `--flag`, `jit=1`, `-e`, `import lsp; function main() -> int { return run_stdio(); }` | How the server is started: a one-line program running the `lsp` module over stdio, compiled just in time (without `--flag jit=1`, phorm interprets it). |
| `phorm.modulesPath` | empty | `PHORM_MODULES_PATH` for the server; see above. |
| `phorm.trace.server` | `off` | `messages` or `verbose` log the LSP traffic in the Output panel. |

Why the server is JIT-compiled by default: on a 3,200-line file (the `lsp` module's own source),
it answers hovers about 5 times and semantic tokens about 100 times faster than interpreted, for
about 46 ms more at start-up (best of 8 rounds on a laptop, one core, 2026-12-08,
`bench/lsp_latency.phorm`; other machines will differ):

| | start | first diagnostics | hover | completion | semantic tokens |
|---|---|---|---|---|---|
| interpreted (`--flag jit=0`) | 183 ms | 753 ms | 361 ms | 3.6 ms | 1,066 ms |
| JIT (the default) | 229 ms | 488 ms | 76 ms | 0.17 ms | 11 ms |

Semantic tokens are asked for again after edits, so interpreted, highlighting lags by about a
second on a file this size.

## When it does not work

- **"Phorm: the language server did not start"**, or `write EPIPE`: `phorm` was not found, or it
  exited at once. **View > Output > Phorm Extension Bootstrap** shows the command and settings
  used. Run the same command in a terminal to see why it stops:

      phorm --flag jit=1 -e "import lsp; function main() -> int { return run_stdio(); }"

  It should wait for input (end it with Ctrl+C). Common causes:
  - `Cannot find module 'lsp'`: phorm does not find its library; set `phorm.modulesPath` to the
    directory holding `lsp.phorm` (the release's `lib/`, or a checkout's `scripts/modules`).
  - `unknown flag env var 'PHORM_...'`: phorm refuses environment variables starting with
    `PHORM_` that it does not know; remove the stray variable from the environment VS Code was
    started from.
- **Nothing is underlined**: the file must be saved with the `.phorm` extension, and the status
  bar's language must read **Phorm**.
- **Slow the first time**: the server is compiling modules; later starts reuse the cache.

## Other editors

The server speaks the Language Server Protocol over stdio, so any editor with an LSP client can
use it: run `phorm` with the arguments of `phorm.serverArgs`, for `.phorm` files. To attach
over TCP instead (loopback only), run `run_tcp(PORT)` in place of `run_stdio()`.

## Building the extension

From this directory, with Node.js 18 or later (Node is needed only to build; the installed
extension runs on VS Code's own runtime):

    npm install
    npm run package        # writes phorm.vsix

To work on it, open this directory in VS Code and press F5: a second window runs the extension
from source.

`npm test` checks the whole chain inside VS Code: it downloads a separate copy of VS Code into
`.vscode-test/` (so it never collides with an open window), opens the files in
`test/fixtures/` with this checkout as the workspace, and asks VS Code for diagnostics, hover,
definitions, references, the outline and completion. It uses the checkout's
`x64/Release/phorm.exe`, or the executable named by `VSCODE_PHORM_EXE`.
