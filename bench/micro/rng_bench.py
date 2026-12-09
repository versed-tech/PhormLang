"""rng_bench.py — Python comparison for Phorm rng benchmark.

Uses the same xoshiro256** algorithm implemented in pure Python to be
a fair comparison (same algorithm, same work, different language).

Run: python bench/rng_bench.py
"""

import time
import math

N = 10_000_000

class Rng:
    """xoshiro256** — same algorithm as Phorm's rng module."""

    MASK = (1 << 64) - 1

    def __init__(self, seed):
        self.s0 = self._splitmix(seed)
        self.s1 = self._splitmix(self.s0)
        self.s2 = self._splitmix(self.s1)
        self.s3 = self._splitmix(self.s2)
        self.cached_normal = 0.0
        self.has_cached = False

    def _splitmix(self, z):
        M = self.MASK
        z = (z + 0x9E3779B97F4A7C15) & M
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
        return (z ^ (z >> 31)) & M

    def seed(self, s):
        self.s0 = self._splitmix(s)
        self.s1 = self._splitmix(self.s0)
        self.s2 = self._splitmix(self.s1)
        self.s3 = self._splitmix(self.s2)
        self.has_cached = False

    def next(self):
        M = self.MASK
        r1 = (self.s1 * 5) & M
        result = ((((r1 << 7) | (r1 >> 57)) & M) * 9) & M
        t = (self.s1 << 17) & M

        self.s2 ^= self.s0
        self.s3 ^= self.s1
        self.s1 ^= self.s2
        self.s0 ^= self.s3
        self.s2 ^= t
        self.s3 = ((self.s3 << 45) | (self.s3 >> 19)) & M

        return result

    def next_double(self):
        return (self.next() >> 11) * 1.1102230246251565e-16

    def next_int(self, lo, hi):
        return lo + (self.next() % (hi - lo + 1))

    def next_normal(self):
        if self.has_cached:
            self.has_cached = False
            return self.cached_normal

        while True:
            u = 2.0 * self.next_double() - 1.0
            v = 2.0 * self.next_double() - 1.0
            sq = u * u + v * v
            if sq < 1.0 and sq > 0.0:
                break

        mul = math.sqrt(-2.0 * math.log(sq) / sq)
        self.cached_normal = v * mul
        self.has_cached = True
        return u * mul


def bench_raw(r, n):
    s = 0
    for _ in range(n):
        s += r.next()
    return s

def bench_double(r, n):
    s = 0.0
    for _ in range(n):
        s += r.next_double()
    return s

def bench_normal(r, n):
    s = 0.0
    for _ in range(n):
        s += r.next_normal()
    return s

def bench_int_range(r, n):
    s = 0
    for _ in range(n):
        s += r.next_int(1, 100)
    return s


if __name__ == "__main__":
    print(f"RNG Benchmark: {N} iterations each")
    print("---")

    r = Rng(42)

    # 1. Raw u64
    r.seed(42)
    t0 = time.perf_counter()
    raw_sum = bench_raw(r, N)
    t_raw = (time.perf_counter() - t0) * 1000
    print(f"raw u64:      {t_raw:.1f} ms  ({N / t_raw * 1000:.0f} ops/sec)")

    # 2. Uniform double
    r.seed(42)
    t0 = time.perf_counter()
    dbl_sum = bench_double(r, N)
    t_dbl = (time.perf_counter() - t0) * 1000
    print(f"next_double:  {t_dbl:.1f} ms  ({N / t_dbl * 1000:.0f} ops/sec)")

    # 3. Uniform int
    r.seed(42)
    t0 = time.perf_counter()
    int_sum = bench_int_range(r, N)
    t_int = (time.perf_counter() - t0) * 1000
    print(f"next_int:     {t_int:.1f} ms  ({N / t_int * 1000:.0f} ops/sec)")

    # 4. Normal distribution
    r.seed(42)
    t0 = time.perf_counter()
    norm_sum = bench_normal(r, N)
    t_norm = (time.perf_counter() - t0) * 1000
    print(f"next_normal:  {t_norm:.1f} ms  ({N / t_norm * 1000:.0f} ops/sec)")

    print("---")
    print(f"Checksums: raw={raw_sum} dbl={dbl_sum:.6f} int={int_sum} norm={norm_sum:.6f}")
