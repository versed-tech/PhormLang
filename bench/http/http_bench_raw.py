"""Raw socket HTTP benchmark. Usage: python http_bench_raw.py [url] [requests] [concurrency] [keepalive]
keepalive: number of requests per connection (0 = close after each, default)"""
import socket, struct, time, re, concurrent.futures, sys
from urllib.parse import urlparse

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9091/"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
c = int(sys.argv[3]) if len(sys.argv) > 3 else 10
ka = int(sys.argv[4]) if len(sys.argv) > 4 else 0

parsed = urlparse(url)
host = parsed.hostname
port = parsed.port or 80
path = parsed.path or "/"

def http_test_close(cid):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(10)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
    s.connect((host, port))
    s.sendall(f'GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n'.encode())
    resp = b''
    while True:
        chunk = s.recv(4096)
        if not chunk: break
        resp += chunk
    s.close()
    return b'200 OK' in resp

def http_test_keepalive(batch_size):
    """Send batch_size requests on one connection, return number of successes."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(10)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
    s.connect((host, port))
    ok = 0
    for i in range(batch_size):
        conn = 'keep-alive' if i < batch_size - 1 else 'close'
        s.sendall(f'GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: {conn}\r\n\r\n'.encode())
        resp = b''
        while b'\r\n\r\n' not in resp:
            chunk = s.recv(4096)
            if not chunk: break
            resp += chunk
        m = re.search(b'Content-Length: (\d+)', resp)
        if m:
            cl = int(m.group(1))
            hdr_end = resp.index(b'\r\n\r\n') + 4
            while len(resp) - hdr_end < cl:
                chunk = s.recv(4096)
                if not chunk: break
                resp += chunk
        if b'200 OK' in resp:
            ok += 1
    s.close()
    return ok

ok = err = 0
t0 = time.time()

if ka > 0:
    # Keep-alive mode: each worker sends ka requests per connection
    num_batches = (n + ka - 1) // ka
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        batch_sizes = []
        remaining = n
        for _ in range(num_batches):
            bs = min(ka, remaining)
            batch_sizes.append(bs)
            remaining -= bs
        futs = [pool.submit(http_test_keepalive, bs) for bs in batch_sizes]
        for f in concurrent.futures.as_completed(futs):
            try:
                ok += f.result()
            except:
                err += 1
else:
    # Close-per-request mode
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        futs = [pool.submit(http_test_close, i) for i in range(n)]
        for f in concurrent.futures.as_completed(futs):
            try:
                if f.result(): ok += 1
                else: err += 1
            except: err += 1

elapsed = time.time() - t0
mode = f'keep-alive ({ka}/conn)' if ka > 0 else 'close'
print(f'{ok}/{n}, {elapsed:.1f}s ({ok/max(elapsed,0.001):.0f} req/s) [{mode}, {c} concurrent]')
