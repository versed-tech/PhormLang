"""Compare HTTP servers: Phorm server_demo vs FastAPI vs Node.js
Usage: python http_bench_compare.py [port] [requests] [concurrency]
Start the server on [port] before running this script."""
import socket, struct, time, concurrent.futures, sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 9091
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
c = int(sys.argv[3]) if len(sys.argv) > 3 else 10
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3

endpoints = [
    ("GET /hello?name=Phorm", b"GET /hello?name=Phorm HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", b"Hello, Phorm!"),
    ("GET /api/users", b"GET /api/users HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", b"alice"),
    ("GET /", b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", b"Welcome"),
]

def http_test(req_bytes, expected):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(10)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
    s.connect(('127.0.0.1', port))
    s.sendall(req_bytes)
    resp = b''
    while True:
        chunk = s.recv(4096)
        if not chunk: break
        resp += chunk
    s.close()
    return expected in resp

for endpoint_name, req_bytes, expected in endpoints:
    print(f"\n--- {endpoint_name} ({n} requests, {c} concurrent, {rounds} rounds) ---")
    for r in range(rounds):
        ok = err = 0
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            futs = [pool.submit(http_test, req_bytes, expected) for _ in range(n)]
            for f in concurrent.futures.as_completed(futs):
                try:
                    if f.result(): ok += 1
                    else: err += 1
                except: err += 1
        elapsed = time.time() - t0
        rps = ok / max(elapsed, 0.001)
        print(f"  round {r+1}: {ok}/{n}, {elapsed:.1f}s ({rps:.0f} req/s){f'  [{err} errors]' if err else ''}")
