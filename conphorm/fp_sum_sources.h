#pragma once

// The program of the in-order FP sum tests (test_loop_vectorize.cpp), shared with the colouring
// test its onest at v4/512 exposed (test_ssa_color.cpp).

// FP sums without fp-reassociate widen IN ORDER (gcc's fold-left): the lanes compute each
// iteration's addends, and the vector loop applies them to one scalar lane by lane. Inputs
// of mixed magnitude make the order observable, so each total must equal, bit for bit, the
// scalar loop's -- the reference calls a function per step and stays scalar. A sum, a chain
// of steps (`s + a - b`), the sum on the right, a descending loop (lane 0 its window's last
// iteration), f32, a sum written back every iteration, and nested_fp's loop: no stream, its
// lanes `double(k)`, made innermost by full unrolling (the late vectorizer).
// Each stream term is scaled (by 2, an exact product, so a contracted and a plain step agree):
// the lanes compute something. `oload` adds its values as loaded, which stays the scalar loop.
inline constexpr const char* kVecOrderedSrc = R"(
    import std;
    #noinline function osum(double* a, double c, int n) -> double {
        double s = 0.25;
        for 0..n : i { s = s + a[i] * c; }
        return s;
    }
    #noinline function ochain(double* a, double* b, double c, int n) -> double {
        double s = 0.0;
        for 0..n : i { s = s + a[i] * c - b[i]; }
        return s;
    }
    #noinline function orev(double* a, double c, int n) -> double {
        double s = 1.0;
        for 0..n : i { s = a[i] * c + s; }
        return s;
    }
    #noinline function odown(double* a, double c, int n) -> double {
        double s = 0.0;
        int k = n;
        while (k > 0) { s = s + a[k - 1] * c; --k; }
        return s;
    }
    #noinline function ofsum(float* a, float c, int n) -> float {
        float s = float(0.5);
        for 0..n : i { s = s + a[i] * c; }
        return s;
    }
    #noinline function oload(double* a, int n) -> double {
        double s = 0.25;
        for 0..n : i { s = s + a[i]; }
        return s;
    }
    #noinline function owb(double* a, double* out, int n) -> void {
        out[0] = 0.0;
        for 0..n : i { out[0] = out[0] + a[i]; }
    }
    #noinline function onest(int iters) -> double {
        double<64> buf = noinit;
        for 0..64 : t { buf[int(t)] = double(int(t)) * 1.5e15 + double(iters & 1); }
        double acc = 0.0;
        int k = 0;
        while (k < iters) {
            double s = 0.0;
            for 0..8 : i { for 0..8 : j { s = s + buf[int(i) * 8 + int(j)] + double(k); } }
            acc += s;
            ++k;
        }
        return acc;
    }
    #noinline function add(double x, double y) -> double { return x + y; }
    #noinline function sub(double x, double y) -> double { return x - y; }
    #noinline function addf(float x, float y) -> float { return x + y; }
    function main() -> int {
        double* a = alloc(8 * 64); double* b = alloc(8 * 64); double* o = alloc(8 * 4);
        float* f = alloc(4 * 64);
        for 0..64 : i {
            int v = (int(i) * 7919) % 401 - 200;
            a[i] = double(v) * (i % 5 == 0 ? 1.0e15 : 0.3);
            b[i] = double(v) * (i % 3 == 0 ? 0.7 : 1.0e14);
            f[i] = float(v) * (i % 4 == 0 ? float(1.0e7) : float(0.3));
        }
        int bad = 0;
        for 0..41 : n {
            double e = 0.25;
            for 0..n : i { e = add(e, a[i]); }
            if (oload(a, int(n)) != e) { bad += 1; }
            e = 0.25;
            for 0..n : i { e = add(e, a[i] * 2.0); }
            if (osum(a, 2.0, int(n)) != e) { bad += 1; }
            e = 0.0;
            for 0..n : i { e = sub(add(e, a[i] * 2.0), b[i]); }
            if (ochain(a, b, 2.0, int(n)) != e) { bad += 1; }
            e = 1.0;
            for 0..n : i { e = add(a[i] * 2.0, e); }
            if (orev(a, 2.0, int(n)) != e) { bad += 1; }
            e = 0.0;
            for 0..n : i { e = add(e, a[n - 1 - i] * 2.0); }
            if (odown(a, 2.0, int(n)) != e) { bad += 1; }
            float g = float(0.5);
            for 0..n : i { g = addf(g, f[i] * float(2.0)); }
            if (ofsum(f, float(2.0), int(n)) != g) { bad += 1; }
            e = 0.0;
            for 0..n : i { e = add(e, a[i]); }
            owb(a, o, int(n));
            if (o[0] != e) { bad += 1; }
            double acc = 0.0;
            for 0..n : k {
                double s = 0.0;
                for 0..64 : t {
                    s = add(add(s, double(int(t)) * 1.5e15 + double(int(n) & 1)), double(int(k)));
                }
                acc = add(acc, s);
            }
            if (onest(int(n)) != acc) { bad += 1; }
        }
        free(a); free(b); free(o); free(f);
        return bad;
    }
)";
