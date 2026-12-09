// The checks `npm test` runs inside VS Code: each asks VS Code itself (its executeXProvider
// commands), so a pass means the editor, this extension and the Phorm language server work
// together. Each check prints one line; any failure throws, which fails the run.

import * as path from 'path';
import * as vscode from 'vscode';

const FIXTURES = path.resolve(__dirname, '../../test/fixtures');
const SERVER_TIMEOUT_MS = 180000;

function sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
}

function check(ok: boolean, what: string, detail: string): void {
    console.log(`  [${ok ? 'ok' : 'FAIL'}] ${what}${detail ? ': ' + detail : ''}`);
    if (!ok) throw new Error(`${what}: ${detail}`);
}

async function open(name: string): Promise<vscode.TextDocument> {
    const doc = await vscode.workspace.openTextDocument(path.join(FIXTURES, name));
    await vscode.window.showTextDocument(doc);
    return doc;
}

// The position of the `nth` occurrence of `text` in `doc`, `offset` characters into it.
function positionOf(doc: vscode.TextDocument, text: string, nth: number, offset: number): vscode.Position {
    let at = -1;
    for (let i = 0; i <= nth; i++) {
        at = doc.getText().indexOf(text, at + 1);
        if (at < 0) throw new Error(`fixture ${path.basename(doc.fileName)} has no "${text}" #${nth}`);
    }
    return doc.positionAt(at + offset);
}

function hoverText(hovers: vscode.Hover[] | undefined): string {
    const parts: string[] = [];
    for (const h of hovers || []) {
        for (const c of h.contents) {
            if (typeof c === 'string') parts.push(c);
            else parts.push((c as { value: string }).value);
        }
    }
    return parts.join('\n');
}

// Waits until `ask` answers with something `done` accepts: the server's first compile (of the
// lsp module and the file's imports) takes a while, and until then a request answers empty.
async function waitFor<T>(ask: () => Thenable<T>, done: (r: T) => boolean): Promise<T> {
    const start = Date.now();
    for (;;) {
        const r = await ask();
        if (done(r) || Date.now() - start > SERVER_TIMEOUT_MS) return r;
        await sleep(500);
    }
}

export async function run(): Promise<void> {
    const exe = process.env.VSCODE_PHORM_EXE || '';
    check(exe !== '', 'VSCODE_PHORM_EXE is set', exe);
    await vscode.workspace.getConfiguration('phorm').update(
        'serverPath', exe, vscode.ConfigurationTarget.Global);

    // A file with an error: the server is up once its diagnostic arrives.
    const bad = await open('error.phorm');
    const badDiags = await waitFor(
        () => Promise.resolve(vscode.languages.getDiagnostics(bad.uri)), d => d.length > 0);
    check(badDiags.some(d => d.severity === vscode.DiagnosticSeverity.Error),
          'an error is reported', badDiags.map(d => d.message).join(' | ') || 'no diagnostics');

    const doc = await open('sample.phorm');
    const call = positionOf(doc, 'add(p)', 0, 1);

    const hovers = await waitFor(
        () => vscode.commands.executeCommand<vscode.Hover[]>('vscode.executeHoverProvider', doc.uri, call),
        h => hoverText(h).includes('add'));
    check(hoverText(hovers).includes('add'), 'hover on a call names the function',
          hoverText(hovers).replace(/\s+/g, ' ').slice(0, 120));

    const diags = vscode.languages.getDiagnostics(doc.uri);
    check(diags.length === 0, 'a correct file has no diagnostics', diags.map(d => d.message).join(' | '));

    const defs = await vscode.commands.executeCommand<(vscode.Location | vscode.LocationLink)[]>(
        'vscode.executeDefinitionProvider', doc.uri, call);
    const defLine = positionOf(doc, 'function add', 0, 0).line;
    const lines = (defs || []).map(d => 'targetRange' in d ? d.targetRange.start.line : d.range.start.line);
    check(lines.includes(defLine), 'go to definition finds the function', `lines ${lines.join(',')}, want ${defLine}`);

    const lenCall = positionOf(doc, 'len(s)', 0, 1);
    const lenDefs = await vscode.commands.executeCommand<(vscode.Location | vscode.LocationLink)[]>(
        'vscode.executeDefinitionProvider', doc.uri, lenCall);
    const files = (lenDefs || []).map(d => path.basename(('targetUri' in d ? d.targetUri : d.uri).fsPath));
    check(files.includes('string.phorm'), 'go to definition crosses into an imported module', files.join(','));

    for (const [where, at] of [['call', call], ['declaration', positionOf(doc, 'function add', 0, 9)]] as const) {
        const refs = await vscode.commands.executeCommand<vscode.Location[]>(
            'vscode.executeReferenceProvider', doc.uri, at);
        const got = (refs || []).map(r => r.range.start.line).join(',');
        check((refs || []).length >= 2, `references from the ${where} find the declaration and the call`,
              `lines ${got || 'none'}`);
    }

    const symbols = await vscode.commands.executeCommand<vscode.DocumentSymbol[]>(
        'vscode.executeDocumentSymbolProvider', doc.uri);
    const names = (symbols || []).map(s => s.name);
    check(['Point', 'add', 'main'].every(n => names.includes(n)), 'the outline lists the declarations',
          names.join(','));

    const fieldAt = positionOf(doc, 'p.x + p.y', 0, 2);
    const items = await vscode.commands.executeCommand<vscode.CompletionList>(
        'vscode.executeCompletionItemProvider', doc.uri, fieldAt, '.');
    const labels = (items ? items.items : []).map(i => typeof i.label === 'string' ? i.label : i.label.label);
    check(labels.includes('x') && labels.includes('y'), 'completion after "." offers the fields',
          labels.slice(0, 10).join(','));

    console.log('vscode-phorm test: PASS');
}
