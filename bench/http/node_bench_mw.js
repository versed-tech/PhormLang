/**
 * Node.js counterpart of scripts/server_demo.phorm, for bench/http/http_compare.phorm.
 * Usage: node node_bench_mw.js [port]
 *
 * Serves the SAME routes and the SAME response bodies as server_demo.phorm and
 * the Flask / FastAPI counterparts, because a throughput comparison between
 * stacks is meaningless if they are not answering the same request with the
 * same bytes.
 *
 * No logging per request: two console.log calls PER REQUEST dominate the
 * handler at these rates, and server_demo.phorm has its logging middleware
 * disabled for exactly this reason ("prints 2 lines per request").
 *
 * CORS header matches server_demo's use(cors). Compression is not enabled on
 * either side for this bench: the load client sends no Accept-Encoding, so
 * server_demo's use(compression) never fires.
 *
 * `workers` cluster processes share the port, so Node gets the parallelism
 * every other stack gets; one Node process is one event loop on one core.
 * Usage: node node_bench_mw.js [port] [workers] [tls-dir]
 * With `tls-dir`, HTTPS with the certificate there (scripts/testdata/tls's test one).
 */
const cluster = require('cluster');
const http = require('http');
const https = require('https');
const fs = require('fs');
const pathMod = require('path');
const port = parseInt(process.argv[2]) || 9091;
const workers = parseInt(process.argv[3]) || 1;
const tlsDir = process.argv[4];

if (cluster.isPrimary && workers > 1) {
    for (let i = 0; i < workers; i++) cluster.fork();
    // /quit reaches one worker; the server is down when every worker is.
    let alive = workers;
    cluster.on('exit', () => { if (--alive === 0) process.exit(0); });
    console.log(`listening on ${port} (${workers} workers)`);
    return;
}

const HOME = '<h1>Welcome to Phorm!</h1><p>A web server written in Phorm.</p>';
const USERS = JSON.stringify(['alice', 'bob', 'charlie']);

const handler = (req, res) => {
    res.sendDate = false;   // the Phorm and Rust servers send no Date header
    res.setHeader('Access-Control-Allow-Origin', '*');

    const qm = req.url.indexOf('?');
    const path = qm === -1 ? req.url : req.url.slice(0, qm);

    if (path === '/hello') {
        let name = 'World';
        if (qm !== -1) {
            const v = new URLSearchParams(req.url.slice(qm + 1)).get('name');
            if (v !== null) name = v;
        }
        const body = `Hello, ${name}!`;
        res.writeHead(200, {'Content-Type': 'text/plain',
                            'Content-Length': Buffer.byteLength(body)});
        res.end(body);
        return;
    }

    if (path === '/api/users') {
        res.writeHead(200, {'Content-Type': 'application/json',
                            'Content-Length': Buffer.byteLength(USERS)});
        res.end(USERS);
        return;
    }

    if (path === '/quit') {
        res.writeHead(200, {'Content-Type': 'text/plain', 'Content-Length': 8});
        res.end('quitting');
        server.close();
        setImmediate(() => process.exit(0));
        return;
    }

    res.writeHead(200, {'Content-Type': 'text/html',
                        'Content-Length': Buffer.byteLength(HOME)});
    res.end(HOME);
};

const server = tlsDir
    ? https.createServer({key: fs.readFileSync(pathMod.join(tlsDir, 'localhost.key.pem')),
                          cert: fs.readFileSync(pathMod.join(tlsDir, 'localhost.crt.pem'))}, handler)
    : http.createServer(handler);

server.listen(port, '127.0.0.1', () => console.log(`listening on ${port}`));
