"""Concurrent HTTP benchmark — measures throughput under parallel load."""
import time
import urllib.request
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9091/"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 500
C = int(sys.argv[3]) if len(sys.argv) > 3 else 10

def fetch(i):
    resp = urllib.request.urlopen(URL)
    body = resp.read()
    return len(body)

# Warmup
fetch(0)

print(f"Benchmarking {URL}")
print(f"  {N} requests, {C} concurrent\n")

start = time.perf_counter()
total_bytes = 0
errors = 0

with ThreadPoolExecutor(max_workers=C) as pool:
    futures = [pool.submit(fetch, i) for i in range(N)]
    for f in as_completed(futures):
        try:
            total_bytes += f.result()
        except Exception:
            errors += 1

elapsed = time.perf_counter() - start
rps = N / elapsed
avg = elapsed / N * 1000

print(f"  Completed:    {N - errors} ok, {errors} errors")
print(f"  Total time:   {elapsed*1000:.1f} ms")
print(f"  Avg latency:  {avg:.2f} ms/req")
print(f"  Throughput:   {rps:.0f} req/s")
print(f"  Total bytes:  {total_bytes}")
