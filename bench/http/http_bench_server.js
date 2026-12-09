/**Minimal Node.js HTTP server for benchmarking. Usage: node http_bench_server.js [port]*/
const http = require('http');
const port = parseInt(process.argv[2]) || 9091;
const server = http.createServer((req, res) => {
    res.writeHead(200, {'Content-Length': '13', 'Connection': 'close'});
    res.end('Hello, World!');
});
server.listen(port, () => console.log(`listening on ${port}`));
