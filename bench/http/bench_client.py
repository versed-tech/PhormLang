"""Echo server benchmark client. Usage: python bench_client.py [port] [workers] [requests] [rounds]"""
import socket, struct, time, concurrent.futures, sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 9999
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 10
requests = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 10

def echo_test(cid):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(10)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
    s.connect(('127.0.0.1', port))
    s.sendall(b'hello\n')
    resp = s.recv(64)
    s.close()
    return resp == b'hello\n'

for run in range(rounds):
    ok = err = 0
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(echo_test, i) for i in range(requests)]
        for f in concurrent.futures.as_completed(futs):
            try:
                if f.result(): ok += 1
                else: err += 1
            except: err += 1
    elapsed = time.time() - t0
    print(f'run {run+1}: {ok}/{requests}, {elapsed:.1f}s ({ok/max(elapsed,0.001):.0f} req/s)')
