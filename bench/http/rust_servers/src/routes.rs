// Shared route contract for both Rust servers.
//
// The bodies here must stay byte-identical to scripts/server_demo.phorm and the
// Node / Flask / FastAPI counterparts. A throughput comparison between stacks
// only means something if they answer the same request with the same bytes, so
// this lives in one place rather than being retyped per binary.

pub const HOME: &str = "<h1>Welcome to Phorm!</h1><p>A web server written in Phorm.</p>";
pub const USERS: &str = "[\"alice\",\"bob\",\"charlie\"]";

pub enum Action {
    Reply(Vec<u8>),
    Quit,
}

/// Extract the request target from a request line ("GET /path HTTP/1.1").
pub fn request_target(request_line: &str) -> &str {
    let mut it = request_line.split(' ');
    it.next();
    it.next().unwrap_or("/")
}

/// Percent-decoding is deliberately omitted: the bench only ever sends
/// `?name=Phorm`, and adding a decoder here would be work the other stacks are
/// not doing on this path either.
fn hello_body(query: &str) -> String {
    let mut name = "World";
    for pair in query.split('&') {
        if let Some(v) = pair.strip_prefix("name=") {
            if !v.is_empty() {
                name = v;
            }
        }
    }
    format!("Hello, {}!", name)
}

/// Build the full response for a target. `keep` selects the Connection header,
/// matching what the client asked for.
pub fn route(target: &str, keep: bool) -> Action {
    let (path, query) = match target.find('?') {
        Some(i) => (&target[..i], &target[i + 1..]),
        None => (target, ""),
    };

    if path == "/quit" {
        return Action::Quit;
    }

    let (body, ctype) = match path {
        "/hello" => (hello_body(query), "text/plain"),
        "/api/users" => (USERS.to_string(), "application/json"),
        _ => (HOME.to_string(), "text/html"),
    };

    let conn = if keep { "keep-alive" } else { "close" };
    // Access-Control-Allow-Origin matches server_demo's use(cors) and the Node
    // counterpart, so the header count is the same on both sides.
    let head = format!(
        "HTTP/1.1 200 OK\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Connection: {}\r\n\r\n",
        ctype,
        body.len(),
        conn
    );

    let mut out = Vec::with_capacity(head.len() + body.len());
    out.extend_from_slice(head.as_bytes());
    out.extend_from_slice(body.as_bytes());
    Action::Reply(out)
}

/// True unless the client explicitly asked to close. HTTP/1.1 defaults to
/// keep-alive, and header names are case-insensitive (RFC 9110): uvicorn sends
/// them lowercase.
pub fn wants_keep_alive(head: &str) -> bool {
    !head.to_ascii_lowercase().contains("connection: close")
}
