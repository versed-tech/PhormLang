// Rust, blocking sockets, one OS thread per connection. No async runtime.
//
// This is the "without tokio" half of the pair, and the direct counterpart of
// phorm_min_server.phorm's thread mode: the concurrency model a language gives
// you before any runtime is involved. The request handling is routes.rs's, the
// same steps as the Phorm server's.
//
// Usage: rust_std_server [port] [tls-dir]
// With `tls-dir`, HTTPS with the certificate there (tls.rs).

#[path = "routes.rs"]
mod routes;
#[path = "tls.rs"]
mod tls;

use routes::{handle_request, header_end, Request, BUF_LEN, QUIT_REPLY};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process;
use std::thread;

// One connection's requests, over the socket or a TLS stream on it.
fn handle<S: Read + Write>(mut stream: S) -> bool {
    let mut buf = [0u8; BUF_LEN];
    let mut total = 0usize;

    loop {
        // Accumulate until the header block is complete. GET carries no body,
        // so the terminator ends the request.
        let hdr_end = loop {
            if total > 0 {
                if let Some(i) = header_end(&buf[..total]) {
                    break i;
                }
            }
            if total >= BUF_LEN {
                return false;
            }
            match stream.read(&mut buf[total..]) {
                Ok(0) | Err(_) => return false,
                Ok(n) => total += n,
            }
        };

        match handle_request(&buf[..total], hdr_end) {
            Request::Bad => return false,
            Request::Quit => {
                let _ = stream.write_all(QUIT_REPLY);
                return true;
            }
            Request::Reply(resp, consumed, keep) => {
                if stream.write_all(&resp).is_err() {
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
        .unwrap_or(9104);

    let tls = std::env::args().nth(2).map(|dir| tls::server_config(&dir));

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind failed");
    println!("listening on {}", port);

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                // Nagle would batch small responses and add ~40ms to a request/response
                // ping-pong on loopback. Every other server in the comparison has it off.
                let _ = s.set_nodelay(true);
                let tls = tls.clone();
                thread::spawn(move || {
                    let quit = match tls {
                        None => handle(s),
                        Some(config) => match rustls::ServerConnection::new(config) {
                            Ok(conn) => handle(rustls::StreamOwned::new(conn, s)),
                            Err(_) => false,
                        },
                    };
                    if quit {
                        process::exit(0);
                    }
                });
            }
            Err(_) => continue,
        }
    }
}
