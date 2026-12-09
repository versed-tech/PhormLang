// A thin VS Code language client for Phorm. The language server itself is the `lsp` module
// (scripts/modules/lsp.phorm), run by the phorm executable over stdio; this extension only
// starts it and passes the editor's LSP traffic through. Settings:
//   phorm.serverPath   -- the phorm executable (default "phorm", looked up on PATH)
//   phorm.serverArgs   -- its arguments (default: a one-line program running the server, JIT)
//   phorm.modulesPath  -- PHORM_MODULES_PATH for the server (see modulesPathFor)
//   phorm.trace.server -- LSP traffic in the Output panel

import * as fs from 'fs';
import * as path from 'path';
import {
    workspace, ExtensionContext, window,
} from 'vscode';
import {
    LanguageClient, LanguageClientOptions, ServerOptions, TransportKind,
} from 'vscode-languageclient/node';

let client: LanguageClient | undefined;

// The module search path the server runs with. An explicit setting wins. Otherwise a workspace
// that is a Phorm source checkout (it has scripts/modules/lsp.phorm) uses its own modules, so
// editing the compiler's library is checked against itself. Otherwise nothing is set and phorm
// finds the library installed beside it (<phorm's directory>/../lib). PHORM_MODULES_PATH
// REPLACES that default, so a wrong value here breaks `import lsp`.
function modulesPathFor(setting: string): string {
    if (setting) return setting;
    for (const folder of workspace.workspaceFolders || []) {
        const modules = path.join(folder.uri.fsPath, 'scripts', 'modules');
        if (fs.existsSync(path.join(modules, 'lsp.phorm'))) return modules;
    }
    return '';
}

export function activate(context: ExtensionContext): void {
    // A channel of its own, created first, so a server that never starts still leaves a trace:
    // this is where to look when "Phorm Language Server" does not appear in the Output panel.
    const diag = window.createOutputChannel('Phorm Extension Bootstrap');
    const log = (msg: string) => diag.appendLine(msg);

    const cfg = workspace.getConfiguration('phorm');
    const serverPath = cfg.get<string>('serverPath', 'phorm');
    // The default (package.json) runs the server compiled just in time (`--flag jit=1`; the
    // interpreter is phorm's default) from a whole program, not an expression: `phorm -e` puts
    // anything else inside main(), and an `import` is only allowed at the top level.
    const serverArgs = cfg.get<string[]>('serverArgs') || [];
    const modulesPath = modulesPathFor(cfg.get<string>('modulesPath', ''));

    log(`serverPath  = ${serverPath}`);
    log(`serverArgs  = ${JSON.stringify(serverArgs)}`);
    log(`modulesPath = ${modulesPath || '(not set: the library installed beside phorm)'}`);

    const env: NodeJS.ProcessEnv = { ...process.env };
    if (modulesPath) env.PHORM_MODULES_PATH = modulesPath;

    const serverOptions: ServerOptions = {
        run:   { command: serverPath, args: serverArgs, transport: TransportKind.stdio, options: { env } },
        debug: { command: serverPath, args: serverArgs, transport: TransportKind.stdio, options: { env } },
    };

    const clientOptions: LanguageClientOptions = {
        documentSelector: [{ scheme: 'file', language: 'phorm' }],
        synchronize: {
            fileEvents: workspace.createFileSystemWatcher('**/*.phorm'),
        },
        outputChannelName: 'Phorm Language Server',
    };

    client = new LanguageClient('phormLsp', 'Phorm Language Server', serverOptions, clientOptions);
    client.start().then(
        () => log('server started'),
        (err: any) => {
            log(`server failed to start: ${String(err)}`);
            diag.show(true);
            window.showErrorMessage(
                `Phorm: the language server did not start (${String(err)}). ` +
                'Check phorm.serverPath, and the "Phorm Extension Bootstrap" output.');
        }
    );
}

export function deactivate(): Thenable<void> | undefined {
    return client?.stop();
}
