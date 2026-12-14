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
// Usage: rust_tokio_server [port] [worker_threads] [tls-dir]
// With `tls-dir`, HTTPS with the certificate there (tls.rs), through tokio-rustls.

#[path = "routes.rs"]
mod routes;
#[path = "tls.rs"]
mod tls;

use routes::{handle_request, header_end, Request, BUF_LEN, QUIT_REPLY};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpListener;

// The request handling is routes.rs's, the same steps as the Phorm server's; only the I/O awaits.
// Over the socket or a TLS stream on it.
async fn handle<S: AsyncRead + AsyncWrite + Unpin>(mut stream: S) -> bool {
    let mut buf = [0u8; BUF_LEN];
    let mut total = 0usize;

    loop {
        let hdr_end = loop {
            if total > 0 {
                if let Some(i) = header_end(&buf[..total]) {
                    break i;
                }
            }
            if total >= BUF_LEN {
                return false;
            }
            match stream.read(&mut buf[total..]).await {
                Ok(0) | Err(_) => return false,
                Ok(n) => total += n,
            }
        };

        match handle_request(&buf[..total], hdr_end) {
            Request::Bad => return false,
            Request::Quit => {
                let _ = stream.write_all(QUIT_REPLY).await;
                return true;
            }
            Request::Reply(resp, consumed, keep) => {
                if stream.write_all(&resp).await.is_err() {
                    return false;
                }
                // Drop the consumed request, keeping any pipelined remainder.
                buf.copy_within(consumed..total, 0);
                total -= consumed;
                if !keep {
                    return false;
                }
            }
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

    let acceptor = std::env::args()
        .nth(3)
        .map(|dir| tokio_rustls::TlsAcceptor::from(tls::server_config(&dir)));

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
                    let _ = s.set_nodelay(true);
                    let acceptor = acceptor.clone();
                    tokio::spawn(async move {
                        let quit = match acceptor {
                            None => handle(s).await,
                            Some(a) => match a.accept(s).await {
                                Ok(t) => handle(t).await,
                                Err(_) => false,
                            },
                        };
                        if quit {
                            std::process::exit(0);
                        }
                    });
                }
                Err(_) => continue,
            }
        }
    });
}
