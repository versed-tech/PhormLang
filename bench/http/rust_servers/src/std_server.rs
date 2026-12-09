// Rust, blocking sockets, one OS thread per connection. No async runtime.
//
// This is the "without tokio" half of the pair, and the direct counterpart of
// loopback_ceiling.phorm's threads mode: the concurrency model a language gives
// you before any runtime is involved.
//
// Usage: rust_std_server [port]

#[path = "routes.rs"]
mod routes;

use routes::{request_target, route, wants_keep_alive, Action};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process;
use std::thread;

fn handle(mut stream: TcpStream) -> bool {
    // Nagle would batch small responses and add ~40ms to a request/response
    // ping-pong on loopback. Every other server in the comparison effectively
    // has it off for the same reason; leaving it on here would measure Nagle.
    let _ = stream.set_nodelay(true);

    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    loop {
        // Accumulate until a full header block is present. GET requests carry
        // no body, so the header terminator ends the request.
        let head_end = loop {
            if let Some(i) = find_headers_end(&buf) {
                break i;
            }
            match stream.read(&mut chunk) {
                Ok(0) => return false,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(_) => return false,
            }
        };

        let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
        let request_line = head.lines().next().unwrap_or("");
        let target = request_target(request_line).to_string();
        let keep = wants_keep_alive(&head);

        // Drop the consumed request, keeping any pipelined remainder.
        buf.drain(..head_end + 4);

        match route(&target, keep) {
            Action::Quit => {
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nquitting",
                );
                let _ = stream.flush();
                return true;
            }
            Action::Reply(bytes) => {
                if stream.write_all(&bytes).is_err() {
                    return false;
                }
            }
        }

        if !keep {
            return false;
        }
    }
}

fn find_headers_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn main() {
    let port: u16 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(9104);

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind failed");
    println!("listening on {}", port);

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                thread::spawn(move || {
                    if handle(s) {
                        process::exit(0);
                    }
                });
            }
            Err(_) => continue,
        }
    }
}
