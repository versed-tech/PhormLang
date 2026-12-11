// Shared request handling for both Rust servers.
//
// The bodies here must stay byte-identical to scripts/server_demo.phorm and the
// Node / Flask / FastAPI counterparts. A throughput comparison between stacks
// only means something if they answer the same request with the same bytes, so
// this lives in one place rather than being retyped per binary.
//
// THE SAME STEPS AS bench/http/phorm_min_server.phorm's serve_conn and build_response, one for
// one, so the rust-std / phorm-min-thr and rust-tokio / phorm-min pairs measure the languages and
// runtimes, not two different amounts of work: the request read straight into one fixed buffer;
// the head, the target and the query taken as slices of it (no copy, no UTF-8 check); ONE copy,
// the lowercased head, searched for "connection: close"; the response built in ONE buffer
// reserved up front; the consumed request dropped by moving any pipelined remainder down. The
// searches are std's own hand-rolled form, `windows().position`: std has no byte memmem.

pub const HOME: &[u8] = b"<h1>Welcome to Phorm!</h1><p>A web server written in Phorm.</p>";
pub const USERS: &[u8] = b"[\"alice\",\"bob\",\"charlie\"]";

/// The request buffer's size, as the Phorm server's `u8<8192>`.
pub const BUF_LEN: usize = 8192;

pub const QUIT_REPLY: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nquitting";

/// The first position of `needle` in `hay` at or after `from`.
pub fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > hay.len() {
        return None;
    }
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|i| i + from)
}

/// What one complete request in the buffer asks for.
pub enum Request {
    /// The reply, how many bytes of the buffer the request took, and whether to keep the connection.
    Reply(Vec<u8>, usize, bool),
    Quit,
    /// A request line without a target: the connection ends.
    Bad,
}

/// The header block's end in buf[..total], if it is all there.
pub fn header_end(buf: &[u8]) -> Option<usize> {
    find(buf, b"\r\n\r\n", 0)
}

/// One request, whose header block ends at `hdr_end`.
pub fn handle_request(buf: &[u8], hdr_end: usize) -> Request {
    let head = &buf[..hdr_end];
    // Request target is the second space-separated field of the request line.
    let sp1 = match find(head, b" ", 0) {
        Some(i) => i,
        None => return Request::Bad,
    };
    let sp2 = match find(head, b" ", sp1 + 1) {
        Some(i) => i,
        None => return Request::Bad,
    };
    let target = &head[sp1 + 1..sp2];

    // HTTP/1.1 defaults to keep-alive; header names are case-insensitive.
    let head_lc = head.to_ascii_lowercase();
    let keep = find(&head_lc, b"connection: close", 0).is_none();

    if target == b"/quit" {
        return Request::Quit;
    }
    Request::Reply(build_response(target, keep), hdr_end + 4, keep)
}

/// The full response for a target, in one buffer reserved up front.
pub fn build_response(target: &[u8], keep: bool) -> Vec<u8> {
    let (path, query): (&[u8], &[u8]) = match find(target, b"?", 0) {
        Some(q) => (&target[..q], &target[q + 1..]),
        None => (target, b""),
    };

    let hello = path == b"/hello";
    let mut name: &[u8] = b"World";
    let mut ctype: &[u8] = b"text/html";
    let mut body_len = HOME.len();
    if hello {
        if let Some(np) = find(query, b"name=", 0) {
            let vs = np + 5;
            let amp = find(query, b"&", vs).unwrap_or(query.len());
            if amp > vs {
                name = &query[vs..amp];
            }
        }
        ctype = b"text/plain";
        body_len = name.len() + 8; // "Hello, " + name + "!"
    } else if path == b"/api/users" {
        ctype = b"application/json";
        body_len = USERS.len();
    }

    let mut r = Vec::with_capacity(160 + body_len); // the header block is under 160 bytes
    r.extend_from_slice(b"HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: ");
    r.extend_from_slice(ctype);
    r.extend_from_slice(b"\r\nContent-Length: ");
    push_decimal(&mut r, body_len);
    r.extend_from_slice(b"\r\nConnection: ");
    r.extend_from_slice(if keep { b"keep-alive" } else { b"close" });
    r.extend_from_slice(b"\r\n\r\n");
    if hello {
        r.extend_from_slice(b"Hello, ");
        r.extend_from_slice(name);
        r.push(b'!');
    } else if path == b"/api/users" {
        r.extend_from_slice(USERS);
    } else {
        r.extend_from_slice(HOME);
    }
    r
}

/// `n` in decimal, appended: the Phorm side's `<<` of an integer.
fn push_decimal(r: &mut Vec<u8>, mut n: usize) {
    let mut digits = [0u8; 20];
    let mut i = digits.len();
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    r.extend_from_slice(&digits[i..]);
}
