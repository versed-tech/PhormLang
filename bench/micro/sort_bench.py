import time

def bench_sort_random(n):
    seed = 12345
    arr = []
    for _ in range(n):
        seed = (seed * 1103515245 + 12345) & 0xFFFFFFFF
        arr.append(seed if seed < 0x80000000 else seed - 0x100000000)
    start = time.perf_counter()
    arr.sort()
    ms = (time.perf_counter() - start) * 1000
    print(f"  random {n}: {ms:.1f}ms (sorted={arr == sorted(arr)})")

def bench_sort_sorted(n):
    arr = list(range(n))
    start = time.perf_counter()
    arr.sort()
    ms = (time.perf_counter() - start) * 1000
    print(f"  sorted {n}: {ms:.1f}ms")

def bench_sort_reversed(n):
    arr = list(range(n - 1, -1, -1))
    start = time.perf_counter()
    arr.sort()
    ms = (time.perf_counter() - start) * 1000
    print(f"  reversed {n}: {ms:.1f}ms (sorted={arr == sorted(arr)})")

def bench_sort_duplicates(n):
    seed = 12345
    arr = []
    for _ in range(n):
        seed = (seed * 1103515245 + 12345) & 0xFFFFFFFF
        val = seed if seed < 0x80000000 else seed - 0x100000000
        arr.append(val % 100)
    start = time.perf_counter()
    arr.sort()
    ms = (time.perf_counter() - start) * 1000
    print(f"  few-unique {n}: {ms:.1f}ms (sorted={arr == sorted(arr)})")

def bench_fib(n):
    if n < 2:
        return n
    return bench_fib(n - 1) + bench_fib(n - 2)

def bench_fibonacci():
    start = time.perf_counter()
    result = bench_fib(35)
    ms = (time.perf_counter() - start) * 1000
    print(f"  fib(35) = {result}: {ms:.1f}ms")

def bench_string_concat(n):
    parts = []
    start = time.perf_counter()
    for _ in range(n):
        parts.append("x")
    s = "".join(parts)
    ms = (time.perf_counter() - start) * 1000
    print(f"  string concat {n}: {ms:.1f}ms (len={len(s)})")

def bench_umap(n):
    start = time.perf_counter()
    m = {}
    for i in range(n):
        m[i] = i * 2
    total = 0
    for i in range(n):
        total += m[i]
    ms = (time.perf_counter() - start) * 1000
    print(f"  dict insert+lookup {n}: {ms:.1f}ms (sum={total})")

def bench_array_push(n):
    start = time.perf_counter()
    arr = []
    for i in range(n):
        arr.append(i)
    ms = (time.perf_counter() - start) * 1000
    print(f"  list append {n}: {ms:.1f}ms (len={len(arr)})")

def bench_closure_calls(n):
    offset = 5
    add_offset = lambda y: y + offset
    start = time.perf_counter()
    total = 0
    for i in range(n):
        total += add_offset(i)
    ms = (time.perf_counter() - start) * 1000
    print(f"  closure calls {n}: {ms:.1f}ms (total={total})")

def bench_indirect_calls(n):
    def add1(x): return x + 1
    def add2(x): return x + 2
    fp1 = add1
    fp2 = add2
    start = time.perf_counter()
    val = 0
    for i in range(n):
        if i % 2 == 0:
            val = fp1(val)
        else:
            val = fp2(val)
    ms = (time.perf_counter() - start) * 1000
    print(f"  indirect calls {n}: {ms:.1f}ms (val={val})")

def bench_string_search(n):
    haystack = "abcdefghij" * 10000 + "NEEDLE"
    start = time.perf_counter()
    found = 0
    for _ in range(n):
        pos = haystack.find("NEEDLE")
        if pos >= 0:
            found += 1
    ms = (time.perf_counter() - start) * 1000
    print(f"  string search {n}: {ms:.1f}ms (found={found})")

class Point:
    __slots__ = ('x', 'y')
    def __init__(self, x, y):
        self.x = x
        self.y = y

def bench_nested_structs(n):
    points = [Point(i, i * 2) for i in range(n)]
    start = time.perf_counter()
    total = 0
    for i in range(n):
        total += points[i].x + points[i].y
    ms = (time.perf_counter() - start) * 1000
    print(f"  struct array traverse {n}: {ms:.1f}ms (sum={total})")

n = 1000000

print("=== Sort benchmarks ===")
bench_sort_random(n)
bench_sort_sorted(n)
bench_sort_reversed(n)
bench_sort_duplicates(n)

print("=== Compute ===")
bench_fibonacci()

print("=== Data structures ===")
bench_string_concat(n)
bench_umap(n)
bench_array_push(n)

print("=== JIT-unfriendly ===")
bench_closure_calls(n)
bench_indirect_calls(n)
bench_string_search(1000)
bench_nested_structs(n)
