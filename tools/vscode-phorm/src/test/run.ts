// `npm test`: runs suite.ts inside a copy of VS Code that @vscode/test-electron downloads (into
// .vscode-test/), with this extension loaded from source and the Phorm checkout it sits in as the
// workspace. A separate copy, so it never collides with a VS Code window already open.
//
// The phorm executable is VSCODE_PHORM_EXE, else the checkout's x64/Release/phorm.exe (Windows).
// Not a PHORM_ name: the server inherits this environment, and phorm refuses to start on a
// PHORM_ variable it does not know.

import * as path from 'path';
import { runTests } from '@vscode/test-electron';

async function main(): Promise<void> {
    const extensionDevelopmentPath = path.resolve(__dirname, '../..');
    const extensionTestsPath = path.resolve(__dirname, './suite');
    const checkout = path.resolve(extensionDevelopmentPath, '../..');
    const exe = process.env.VSCODE_PHORM_EXE || path.join(checkout, 'x64', 'Release', 'phorm.exe');
    try {
        await runTests({
            extensionDevelopmentPath,
            extensionTestsPath,
            launchArgs: [checkout, '--disable-extensions'],
            extensionTestsEnv: { VSCODE_PHORM_EXE: exe },
        });
    } catch (err) {
        console.error(`vscode-phorm test: FAIL (${String(err)})`);
        process.exit(1);
    }
}

main();
