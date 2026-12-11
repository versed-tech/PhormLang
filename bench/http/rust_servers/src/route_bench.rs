// The request path of rust_std_server without the sockets: header_end and handle_request
// (routes.rs) on one request, a million times a round, 8 rounds, the minimum round reported in ns
// a request; then each step alone (the header search, the request line and the lowercased
// search, the response build). The twin of scripts/repro/http_route_probe.phorm
// (bench/http_min_routes.phorm), so the two languages' user-space work per request is compared
// directly, apart from the kernel's.
//
// Usage: route_bench

#[path = "routes.rs"]
mod routes;

use std::hint::black_box;
use std::time::Instant;

const REQUEST: &[u8] = b"GET /hello HTTP/1.1\r\nHost: 127.0.0.1:9106\r\nUser-Agent: phorm-load\r\nAccept: */*\r\nConnection: keep-alive\r\n\r\n";
const CALLS: u32 = 1_000_000;

// The minimum over 8 rounds of `CALLS` calls of `f`, in ns a call.
fn time(mut f: impl FnMut() -> usize) -> (f64, usize) {
    let mut best = f64::MAX;
    let mut sink = 0usize;
    for _ in 0..8 {
        let t0 = Instant::now();
        for _ in 0..CALLS {
            sink += f();
        }
        let ns = t0.elapsed().as_nanos() as f64 / CALLS as f64;
        if ns < best {
            best = ns;
        }
    }
    (best, sink)
}

fn main() {
    let (all, s0) = time(|| {
        let buf = black_box(REQUEST);
        let end = routes::header_end(buf).expect("complete request");
        match routes::handle_request(buf, end) {
            routes::Request::Reply(r, consumed, keep) => r.len() + consumed + keep as usize,
            routes::Request::Quit | routes::Request::Bad => panic!("not a reply"),
        }
    });
    let (search, s1) = time(|| routes::header_end(black_box(REQUEST)).expect("complete request"));
    let (parse, s2) = time(|| {
        let buf = black_box(REQUEST);
        let head = &buf[..buf.len() - 4];
        let sp1 = routes::find(head, b" ", 0).expect("space");
        let sp2 = routes::find(head, b" ", sp1 + 1).expect("space");
        let lc = head.to_ascii_lowercase();
        sp2 + routes::find(&lc, b"connection: close", 0).map_or(0, |i| i)
    });
    let (build, s3) = time(|| routes::build_response(black_box(b"/hello"), black_box(true)).len());
    println!("rust request path: {all:.1} ns a request (min of 8 rounds), sink {s0}");
    println!("  header search {search:.1}  request line + lowercase + search {parse:.1}  build {build:.1}  (sinks {s1} {s2} {s3})");
}
