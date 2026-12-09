"""HTTP client benchmark — Python baseline using urllib (stdlib)."""
import time
import urllib.request

URL = "http://127.0.0.1:8765/"
N = 100

# Warmup
urllib.request.urlopen(URL).read()

start = time.perf_counter()
total_bytes = 0
for i in range(N):
    resp = urllib.request.urlopen(URL)
    body = resp.read()
    total_bytes += len(body)
elapsed = time.perf_counter() - start

print(f"Python urllib: {N} requests in {elapsed*1000:.1f} ms ({elapsed/N*1000:.2f} ms/req)")
print(f"  Total bytes: {total_bytes}")
print(f"  Requests/sec: {N/elapsed:.0f}")

# Also benchmark with requests if available
try:
    import requests as req_lib
    sess = req_lib.Session()
    # Warmup
    sess.get(URL)

    start = time.perf_counter()
    total_bytes = 0
    for i in range(N):
        r = sess.get(URL)
        total_bytes += len(r.content)
    elapsed = time.perf_counter() - start
    print(f"\nPython requests (Session): {N} requests in {elapsed*1000:.1f} ms ({elapsed/N*1000:.2f} ms/req)")
    print(f"  Total bytes: {total_bytes}")
    print(f"  Requests/sec: {N/elapsed:.0f}")
except ImportError:
    print("\n(requests library not installed, skipping)")
