# Web servers, WebSockets and HTTPS

The modules that come with Phorm include an HTTP/1.1 server with routing and middleware, streamed
responses, a WebSocket server and client, and TLS on both sides, so a server can serve HTTPS and
WSS (`import webserver;`, `ws_server`, `ws_client`, `tls`; they are not part of `import std;`). Everything is written in Phorm; TLS comes from the platform (SChannel on Windows, OpenSSL on
Linux). This page shows the API, then measures the server against Rust, Node.js, Python and
nginx.

## A server

`scripts/web_example.phorm`:

```phorm
import webserver;
import http_proto;
import ws_server;
import websocket;
import os;

function hello(HttpRequestView req) -> HttpResponse {
    HeaderView query = get_query(&req);
    string_view name = "World";
    try_get(&query, "name", &name);
    return ok(`Hello, {name}!`);
}

function user(HttpRequestView req) -> HttpResponse {
    return ok(`user number {get_param(&req, "id")}`);
}

// Server-sent events: one line a second, sent as it is made.
function ticks(HttpRequestView req, StreamWriter* w) -> void {
    for 1..6 : i {
        if (!stream_send(w, `data: tick {i}\n\n`)) { return; }   // the client went away
        sleep_ms(1000);
    }
}

function echo_event(WsConn* conn, WsEvent ev) -> void {
    switch (ev) {
    case WsEvent::Text(msg):
        ws_send_text(conn, msg);
    default:
    }
}

function echo(HttpRequestView req) -> WsHandler {
    WsCallbacks cb;
    cb.on_event = echo_event;
    return ws_callbacks(cb);
}

function main(int argc, char** argv) -> int {
    use(logging);
    use(cors);

    Route[] routes = [
        get("/hello", hello),
        get("/users/{id:int}", user),
        stream("/ticks", ticks, "text/event-stream"),
        ws("/echo", echo)
    ];

    ServerConfig cfg = ServerConfig();
    cfg.port = 8080;
    if (argc > 1 && string(argv[1]) == "--tls") {
        cfg.port = 8443;
        cfg.tls.cert_pem = "scripts/testdata/tls/localhost.crt.pem";
        cfg.tls.key_pem = "scripts/testdata/tls/localhost.key.pem";
        cfg.tls.pfx = "scripts/testdata/tls/localhost.pfx";
        cfg.tls.pfx_password = "phorm-test";
    }
    serve(cfg, routes);
    return 0;
}
```

```
$ phorm scripts/web_example.phorm
$ curl "http://localhost:8080/hello?name=Phorm"
Hello, Phorm!
$ curl http://localhost:8080/users/42
user number 42
$ curl -N http://localhost:8080/ticks
data: tick 1

data: tick 2
...
```

`phorm scripts/web_example.phorm --tls` serves the same over HTTPS and WSS on port 8443, with the
test certificate described below.

* **Routes** are `get`, `post`, `put`, `del` and `any`, each a pattern and a handler from
  `HttpRequestView` to `HttpResponse`. A segment `{name}` captures part of the path, and
  `{name:int}` only an integer; `get_param` reads it, `get_query` the query string,
  `get_body_json` and `get_form_data` the body. `static_files` serves a directory.
* **Responses**: `ok`, `html`, `json_response`, `created`, `no_content`, `redirect`,
  `not_found`, `bad_request`, `status(code, body)`.
* **Middleware** wraps every route: `use(logging)`, `use(cors)`, `use(compression)` (gzip, when
  the client accepts it), `use(basic_auth)`, or a function of your own taking the request and the
  next handler. Static files, streams and WebSocket upgrades are behind it too: there the next
  handler gives the head of the response (200, or the upgrade's 101), and a middleware that answers
  something else has refused the connection. A server on `127.0.0.1` needs that: a browser lets any
  page open a WebSocket to it, and only the request's `Origin` says whose page it is.
* **Streaming**: a `stream` route sends its head at once and its body in pieces, each
  `stream_send` a chunk; that is how server-sent events and a model's tokens reach a client as
  they are made. `stream_send` returns false once the client has gone.
* **Configuration** (`ServerConfig`): port and interface, body size limit, read timeout,
  requests per keep-alive connection, an in-memory static file cache, compression.

Each connection is an actor, so a handler is plain sequential code: a read or write that has to
wait parks the actor and frees its thread for other connections.

## WebSockets

A `ws` route upgrades the connection and hands it to a callback table, or to one `on_event`
callback receiving every event (as above). `ws_send_text` / `ws_send_binary` answer on the
connection; `ws_broadcast_text` reaches a connection from another actor; `ws_close` ends one.
`ws_wake` has a connection run its `on_wake`, which sends what is so at that moment: a client that
reads slowly then gets fewer messages, where broadcasts would queue for it.
`WsConfig` sets the keepalive (a ping after `idle_ping_ms` of silence, a close when no pong comes
within `pong_timeout_ms`) and turns on permessage-deflate compression (RFC 7692). The `ws_client`
module is the client side.

The server and the client both pass the [Autobahn](https://github.com/crossbario/autobahn-testsuite)
WebSocket test suite in full: of its 301 core cases, 298 report OK and the other three
(7.1.6, 7.13.1 and 7.13.2) report INFORMATIONAL, which those cases always do; none is NON-STRICT
or FAILED. All 216 permessage-deflate cases report OK. (Autobahn 25.10.1, run on Linux; the
script is `tools/run_autobahn.sh`.)

## HTTPS and WSS

Give the server its certificate and it serves HTTPS, and its `ws` routes WSS:

```phorm
ServerConfig cfg = ServerConfig();
cfg.port = 8443;
cfg.tls.cert_pem = "localhost.crt.pem";   // Linux: certificate chain and key, PEM
cfg.tls.key_pem = "localhost.key.pem";
cfg.tls.pfx = "localhost.pfx";            // Windows: both in one PKCS#12 file
cfg.tls.pfx_password = "phorm-test";
serve(cfg, routes);
```

On Windows the private key is held by Windows' key storage while the server runs and removed when
it stops. The `tls` module has the lower level too: `tls_server` loads the certificate once and
`tls_accept` makes a connection of an accepted socket; `tls_connect` is the client, and
`tls_connect_trusting` a client that also accepts one given certificate (a test or internal
server's). `scripts/testdata/tls` holds a self-signed certificate for `localhost` and the script
that made it; its key is public, for tests only.

## Performance

`bench/http/http_compare.phorm` races the same three routes on every server:

| route | response |
|---|---|
| `GET /` | a 63-byte HTML page |
| `GET /hello?name=Phorm` | `Hello, Phorm!`, the query parsed |
| `GET /api/users` | a JSON array of three names |

The servers:

* **phorm**: `scripts/server_demo.phorm`, the framework above (routing, CORS and compression
  middleware, query parsing).
* **phorm-min** and **phorm-min-thr**: `bench/http/phorm_min_server.phorm`, the same three routes
  hand-written on sockets, the like-for-like opponent of the Rust pair: one actor per connection
  (against tokio) and one thread per connection (against Rust's standard library).
* **rust-tokio** and **rust-std**: `bench/http/rust_servers`, the same handling on tokio and on
  blocking threads, release build with LTO; HTTPS through rustls.
* **node**: `http` / `https` with a cluster of workers. **flask** and **fastapi**: served by
  uvicorn with worker processes. **nginx** (Linux only): `return 200` with the same bodies, a
  static-response ceiling rather than an application server.

Every server gets the same number of workers (8), its processes pinned to their own cores, and
the same certificate for HTTPS. The Phorm servers run under the JIT, the default (`phorm -O2
server.phorm`); `http_compare` can run them as ahead-of-time executables instead
(`--phorm-min-aot`, `--demo-aot`). On the Windows box the servers' cores have 6 logical CPUs, so
its 8 workers share them; the latency table below was run with 6. The load generator is Phorm (`bench/http/httpload.phorm`) on
other cores, its keep-alive connections each sending a request and waiting for the reply. With 8
connections a server is often idle between requests, so how quickly it wakes for the next one
counts as much as its work per request; with 32 there is always a request waiting, and the work
decides. Rounds are interleaved, so drift hits every server alike; the figures are trimmed means
of 8 rounds of 20000 requests per route, in thousands of requests per second, averaged over the
three routes (`http_compare` prints each route's, with its spread across rounds).

### The machines

Two machines: a recent Linux desktop and an older Windows laptop.

| | Linux box | Windows box |
|---|---|---|
| CPU | AMD Ryzen 9 9950X (2024), 16 cores / 32 threads | Intel Core i7-12650H (2022, laptop), 6 performance + 4 efficiency cores, 16 threads |
| memory | 64 GB | 16 GB |
| OS | Linux 7.2 (Omarchy) | Windows 11 (26H2) |
| servers on | 4 cores and their SMT siblings (CPUs 8-11, 24-27) | 3 performance cores and their siblings (CPUs 0-5) |
| load generator on | 4 other cores and siblings (CPUs 12-15, 28-31) | 3 other performance cores and siblings (CPUs 6-11) |
| clock | the server cores fixed at 3.0 GHz | boost off: 2.3 GHz base |
| TLS for Phorm | OpenSSL 3.6.5 | SChannel |
| the others | rustc 1.100, Node 26.12, Python 3.14 (Flask 3.1, FastAPI 0.166, uvicorn 0.56), nginx 1.30.6 | rustc 1.100, Node 24.14, Python 3.14 (Flask 3.1, FastAPI 0.168, uvicorn 0.57) |

The clock is held down so that boost and power limits do not move it during a run; the numbers are
therefore lower than the same machines give at full speed, and comparable within a table rather
than across the two machines. On the Linux box that held. The Windows laptop's clock still moved
with its temperature (below), so its table is read with a few percent of noise.

### Linux box

Thousands of requests per second, the mean of the three routes:

| server | HTTP, 8 connections | HTTP, 32 | HTTPS, 8 | HTTPS, 32 |
|---|---:|---:|---:|---:|
| phorm (framework) | 567 | 762 | 463 | 572 |
| phorm-min (actors) | 772 | **1250** | 602 | 821 |
| phorm-min-thr (threads) | 964 | 1161 | 676 | 725 |
| rust-tokio | 778 | 1131 | 665 | 871 |
| rust-std (threads) | **986** | 1221 | **756** | **900** |
| nginx | 604 | 930 | 408 | 514 |
| node | 237 | 235 | 183 | 184 |
| fastapi | 19.5 | 26.7 | 19.5 | 26.6 |
| flask | 16.8 | 18.7 | 19.3 | 18.4 |

### Windows box

| server | HTTP, 8 connections | HTTP, 32 | HTTPS, 8 | HTTPS, 32 |
|---|---:|---:|---:|---:|
| phorm (framework) | 93.0 | 150 | 76.7 | 108 |
| phorm-min (actors) | 119 | 160 | 89.6 | 111 |
| phorm-min-thr (threads) | 121 | 157 | 85.9 | 107 |
| rust-tokio | 84.4 | 108 | 76.5 | 83.5 |
| rust-std (threads) | 118 | 158 | 76.8 | 103 |

No figure is bold here: the leaders of each column are within the few percent the clock moved.
| node | 48.7 | 54.9 | 36.1 | 38.2 |
| fastapi | 3.79 | 5.49 | 3.10 | 4.82 |
| flask | 2.81 | 4.22 | 2.68 | 4.23 |

On the Windows box the four fastest servers at 32 connections are within a few percent of each
other because the load generator is the limit there: on Windows it spends about 10 us of CPU per
request (mostly in the kernel's loopback path), so its three cores are busy at that rate
(measured with `bench/http/server_cost.phorm`, which reports the CPU per request of each server
and of the load generator). Its clock also moved during three of the four runs (a laptop's thermal
state), so differences of a few percent there are noise.

### Reading the tables

* **Hand-written Phorm against hand-written Rust.** On the Linux box the thread-per-connection
  server is 2% behind Rust's standard library over HTTP at 8 connections and 5% at 32, and the
  actor server is level with tokio at 8 and 10% ahead of it at 32, the highest HTTP figure in the
  table. On the Windows box Phorm's two servers and Rust's threads are level over HTTP, with
  tokio about 30% behind them.
* **Actors or threads** (the Linux box). With 8 connections on 8 workers each connection has a
  thread anyway, and the thread server is faster: a blocking read wakes its own thread, where a
  parked actor goes through the scheduler. With 32 the actors serve more requests than the
  threads, over HTTP and HTTPS: 32 threads on 8 cores is what the actor runtime avoids.
* **HTTPS.** On Linux, Phorm uses OpenSSL and the Rust servers rustls. Over HTTPS the Phorm thread
  server spends about 0.65 us more CPU per request than Rust's (3.33 against 2.69 us at 8
  connections, measured with `bench/http/server_cost.phorm`, clock not capped); over plain HTTP the
  same pair is 0.22 us apart, so TLS adds about 0.4, most of it OpenSSL's record handling against
  rustls'. At 32 connections the servers are CPU-bound, and the thread server's 19% behind Rust
  there is that cost per request (3.87 against 3.22 us). On Windows, Phorm uses Windows' own TLS
  (SChannel) and is ahead of the Rust servers: 12-17% at 8 connections, 4-8% at 32.
* **The framework.** `server_demo` routes the request, runs the CORS and compression middleware
  and parses the query into a map; that costs 25-40% against the hand-written server. It is
  behind nginx over HTTP (6% at 8 connections, 18% at 32) and a little ahead of it over HTTPS.
* **nginx** answers from its configuration and does no work per request beyond HTTP itself; it
  is here as a ceiling for a mature C server. It listens with `reuseport`, without which its
  workers share one socket and all the client's connections landed on one of its eight workers.
* **node** runs a cluster of 8 processes; **flask** and **fastapi** run under uvicorn with 8
  worker processes. Python is 30-60 times slower than the compiled servers here. Over HTTPS on
  Windows, uvicorn now and then failed to answer a TLS handshake within 30 s (two connections of
  192 in a run, for Flask or FastAPI); those connections' requests are missing from its figures,
  which are per request served.

### Latency

`http_compare` also records every request's latency, from writing the request to having the whole
response, and reports percentiles: the trimmed mean over rounds of each round's percentile, in
microseconds, for the `/hello` route at 8 connections. The loop is closed (each connection sends
its next request when the last is answered), so these are the latencies at the throughputs above,
not at a fixed offered rate. Linux box as above; Windows box with 6 workers on its 6 server CPUs.

| server | Linux HTTP p50 / p99 / p99.9 | Linux HTTPS p50 / p99 / p99.9 | Windows HTTP p50 / p99 / p99.9 | Windows HTTPS p50 / p99 / p99.9 |
|---|---|---|---|---|
| phorm (framework) | 14 / 21 / 27 | 16 / 24 / 30 | 47 / 328 / 1156 | 64 / 403 / 1603 |
| phorm-min (actors) | 10 / 17 / 22 | 13 / 20 / 25 | 40 / 378 / 1136 | 51 / 798 / 1785 |
| phorm-min-thr (threads) | 8 / 11 / 18 | 11 / 15 / 22 | 38 / 451 / 1686 | 49 / 936 / 2222 |
| rust-tokio | 9 / 20 / 24 | 11 / 22 / 31 | 82 / 284 / 684 | 89 / 233 / 563 |
| rust-std (threads) | 8 / 10 / 16 | 10 / 13 / 20 | 40 / 476 / 1405 | 47 / 721 / 2120 |
| nginx | 10 / 15 / 20 | 15 / 22 / 32 | | |
| node | 16 / 277 / 2418 | 25 / 222 / 1677 | 101 / 838 / 2651 | 163 / 851 / 1814 |
| fastapi | 323 / 904 / 1179 | 359 / 1033 / 1326 | 2283 / 5263 / 11071 | 1480 / 4971 / 26283 |
| flask | 364 / 930 / 1277 | 394 / 950 / 1240 | 1955 / 7562 / 17379 | 2010 / 6433 / 14224 |

On the Linux box the compiled servers and nginx keep their slowest requests within a few tens of
microseconds; Node's slowest are milliseconds. On the Windows box tokio has the lowest tail
(p99.9 0.56-0.68 ms against 1.1-2.2 ms) at a higher median, the other compiled servers the lower
median and a longer tail.

### Limits

* HTTP/1.1 only: no HTTP/2 or HTTP/3.
* HTTPS through the platform's library: OpenSSL on Linux (certificate and key as PEM files),
  SChannel on Windows (a PFX file). No ACME (automatic certificates).
* These are loopback benchmarks: client and server on one machine, no network between them.

### Running it yourself

From the repository root (the module path takes `;` between directories on every platform):

```
cd bench/http/rust_servers && cargo build --release && cd ../../..
export PHORM_MODULES_PATH="$PWD/bench;$PWD/scripts/modules"
export PHORM_CONFIG=configs/bench.conf     # the allocation tracker off, as the tables were run
phorm -O2 bench/http/http_compare.phorm --rounds 8 --requests 20000 --concurrency 32 --workers 8
phorm -O2 bench/http/http_compare.phorm --rounds 8 --requests 20000 --concurrency 32 --workers 8 --tls
```

It needs node, Python with flask, fastapi and uvicorn (`--python` names the interpreter), cargo,
and nginx on Linux; `--servers` picks a subset, and a server that does not start is reported, not
counted. `--affinity` pins the servers (a hexadecimal CPU mask); pin the driver, which is also
the load generator, to other cores (`taskset` on Linux, `start /affinity` on Windows).
`bench/http/server_cost.phorm` (same options, plus `--connections 8,32`) reports the CPU each
server spends per request, and the load generator's own, which tells a server that works harder
from one that waits more, and a server's limit from the generator's.
