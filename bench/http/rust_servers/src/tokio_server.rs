// Rust on tokio: async I/O, one task per connection, multi-threaded runtime.
//
// The "with tokio" half of the pair. Identical routing and identical response
// bytes to std_server.rs, so the difference between the two rows is the async
// runtime rather than anything about the HTTP handling.
//
// Deliberately no hyper/axum: a framework would do the interesting part and
// this row is about the runtime. Framework parity against server_demo's routing
// + middleware would be a separate entry.
//
// Usage: rust_tokio_server [port] [worker_threads]

#[path = "routes.rs"]
mod routes;

use routes::{request_target, route, wants_keep_alive, Action};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn find_headers_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

async fn handle(mut stream: TcpStream) -> bool {
    let _ = stream.set_nodelay(true);

    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    loop {
        let head_end = loop {
            if let Some(i) = find_headers_end(&buf) {
                break i;
            }
            match stream.read(&mut chunk).await {
                Ok(0) => return false,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(_) => return false,
            }
        };

        let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
        let request_line = head.lines().next().unwrap_or("");
        let target = request_target(request_line).to_string();
        let keep = wants_keep_alive(&head);

        buf.drain(..head_end + 4);

        match route(&target, keep) {
            Action::Quit => {
                let _ = stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nquitting",
                    )
                    .await;
                let _ = stream.flush().await;
                return true;
            }
            Action::Reply(bytes) => {
                if stream.write_all(&bytes).await.is_err() {
                    return false;
                }
            }
        }

        if !keep {
            return false;
        }
    }
}

fn main() {
    let port: u16 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(9105);

    // Worker count is an argument so the driver can match it to PHORM_WORKERS,
    // the way the poll mode's poller count is matched. Defaulting to tokio's
    // "one per core" against a Phorm server pinned to N workers would compare
    // thread counts, not runtimes.
    let workers: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_io()
        .build()
        .expect("runtime build failed");

    rt.block_on(async move {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .await
            .expect("bind failed");
        println!("listening on {} ({} workers)", port, workers);

        loop {
            match listener.accept().await {
                Ok((s, _)) => {
                    tokio::spawn(async move {
                        if handle(s).await {
                            std::process::exit(0);
                        }
                    });
                }
                Err(_) => continue,
            }
        }
    });
}
