"""Correctly rounded reference tables for math's exp and log and the dd module.

Writes scripts/selftests/math_ref.bin and the math_ref.phorm naming its tables (write_ref): for
each function, the inputs and the correctly rounded result as raw bits, f64 and f32 -- and for dd, the value split hi + lo, to ~2^-106. The value is computed by mpmath at 200 bits and
rounded by comparing the nearest representable neighbours exactly, so the table holds the
correctly rounded result, subnormal and overflowing results included, with no double
rounding through a double for the f32 rows.

Deterministic (a fixed seed): rerunning rewrites the same file.

    py tools/gen_math_ref.py          (Windows: the launcher)
    python3 tools/gen_math_ref.py     (Linux)
"""

import math
import os
import random
import struct

import mpmath

mpmath.mp.prec = 200

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def d_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def d_from(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def f_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f_from(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def nearest(y, bits_of, from_bits, inf_bits, max_bits):
    """The representable value nearest the positive real y, as bits (ties to even)."""
    if y == 0:
        return 0
    top = mpmath.mpf(from_bits(max_bits))
    ulp_top = top - mpmath.mpf(from_bits(max_bits - 1))
    if y >= top + ulp_top / 2:
        return inf_bits
    c = bits_of(float(min(y, top)))
    best = None
    for b in (c - 1, c, c + 1):
        if b < 0 or b > max_bits:
            continue
        d = abs(mpmath.mpf(from_bits(b)) - y)
        if best is None or d < best[0] or (d == best[0] and b % 2 == 0):
            best = (d, b)
    return best[1]


def signed(y, bits_of, from_bits, inf_bits, max_bits, sign_bit):
    """nearest() of either sign: the magnitude's, with the sign bit set for a negative y."""
    b = nearest(abs(y), bits_of, from_bits, inf_bits, max_bits)
    return b | sign_bit if y < 0 else b


def ref_d(f, x):
    return signed(f(mpmath.mpf(x)), d_bits, d_from, 0x7FF0000000000000, 0x7FEFFFFFFFFFFFFF, 1 << 63)


def ref_f(f, x):
    return signed(f(mpmath.mpf(x)), f_bits, f_from, 0x7F800000, 0x7F7FFFFF, 1 << 31)


def as_f32(x):
    return f_from(f_bits(x))


def exp_inputs_d(rng):
    xs = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, math.log(2.0), -math.log(2.0),
          709.782712893384, 709.7827128933841, 709.78, -708.3964185322641, -708.4,
          -744.4400719213812, -745.1332191019411, -745.1332191019412, -745.2, 710.0, -746.0]
    xs += [rng.uniform(-745.2, 709.8) for _ in range(2400)]
    xs += [rng.uniform(-745.2, -700.0) for _ in range(400)]     # subnormal and tiny results
    xs += [rng.uniform(690.0, 709.79) for _ in range(300)]      # near overflow
    xs += [rng.uniform(-1.0, 1.0) for _ in range(500)]
    xs += [s * 10.0 ** rng.uniform(-300.0, 0.0) for s in (1.0, -1.0) for _ in range(240)]
    # Halfway points of the reduction: x = (k + 1/2) ln 2, where the reduced argument is
    # at its widest.
    xs += [(k + 0.5) * math.log(2.0) for k in range(-1074, 1024, 23)]
    return xs


def exp_inputs_f(rng):
    xs = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 88.72283, 88.72284, 88.7, -87.33654, -87.4,
          -103.27893, -103.972, -103.973, -104.0, 89.0, -105.0]
    xs += [rng.uniform(-103.98, 88.73) for _ in range(2400)]
    xs += [rng.uniform(-103.98, -87.0) for _ in range(400)]
    xs += [rng.uniform(85.0, 88.73) for _ in range(300)]
    xs += [rng.uniform(-1.0, 1.0) for _ in range(500)]
    xs += [s * 10.0 ** rng.uniform(-38.0, 0.0) for s in (1.0, -1.0) for _ in range(240)]
    xs += [(k + 0.5) * math.log(2.0) for k in range(-149, 128, 3)]
    return [as_f32(x) for x in xs]


def log_inputs(rng, min_sub, max_exp, ulp1, cast):
    """Positive finite x: the extremes, the whole exponent range log-uniformly, the mantissa
    swept at one exponent (every table bucket), and x within a few thousand ulps of 1, where
    log x is tiny and a table method loses the most."""
    xs = [min_sub, 2.0 ** -1022, 1.0, 2.0, 0.5, math.e, 10.0, 2.0 ** max_exp]
    xs += [2.0 ** rng.uniform(-1074.0 if max_exp > 200 else -149.0, max_exp) for _ in range(2000)]
    xs += [1.0 + rng.random() for _ in range(1000)]
    xs += [1.0 + s * ulp1 * rng.randint(1, 4096) for s in (1.0, -0.5) for _ in range(300)]
    xs += [2.0 ** k for k in range(-1022 if max_exp > 200 else -126, int(max_exp), 37)]
    return [cast(x) for x in xs if cast(x) > 0.0 and math.isfinite(cast(x))]


class Table:
    """One reference table: its name, element type (u64 or u32), flattened elements, row count and
    the comment describing a row."""
    def __init__(self, name, typ, values, rows, what):
        self.name, self.typ, self.values, self.rows, self.what = name, typ, values, rows, what


def write_ref(stem, head, tables, bin_dir=None, phorm_dir=None):
    """Writes scripts/selftests/<stem>.bin, the rows (ref_data.phorm's format), and <stem>.phorm,
    which names the tables and reads the file at entry. As literals the rows would fill the
    compiler's symbol pool, so they never pass through the lexer. bin_dir and phorm_dir put the
    two elsewhere (another repository's generator: the .bin beside the test program that reads it,
    since ref_load looks beside the program, and the .phorm on its module path); the base returned
    is the .bin's."""
    base = os.path.join(bin_dir or os.path.join(ROOT, "scripts", "selftests"), stem)
    phorm_base = os.path.join(phorm_dir, stem) if phorm_dir else base
    where = "beside this file" if not phorm_dir else "beside the test program that reads it"
    blob = bytearray(b"PHREF001")
    blob += struct.pack("<Q", len(tables))
    for t in tables:
        name = t.name.encode("ascii")
        blob += struct.pack("<Q", len(name)) + name + bytes(-len(name) % 8)
        w = 8 if t.typ == "u64" else 4
        blob += struct.pack("<QQ", w, len(t.values))
        body = struct.pack(f"<{len(t.values)}{'Q' if w == 8 else 'I'}", *t.values)
        blob += body + bytes(-len(body) % 8)
    with open(base + ".bin", "wb") as fh:
        fh.write(blob)
    out = [head + f"// The rows are in {stem}.bin {where}, read at entry by ref_data.", "",
           "import ref_data;", ""]
    for t in tables:
        out += [f"// {t.rows} rows: {t.what}.",
                f"export {t.typ}[] {t.name};",
                f"export const i64 {t.name}_ROWS = {t.rows};"]
    out += ["", f"#on_entry function _load_{stem}() -> void {{",
            f"    const RefData d = ref_load(\"{stem}.bin\");"]
    out += [f"    {t.name} = ref_table<{t.typ}>(&d, \"{t.name}\", {len(t.values)});" for t in tables]
    out += ["}"]
    with open(phorm_base + ".phorm", "w", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    return base


def table(name, typ, pairs):
    return Table(name, typ, [v for p in pairs for v in p], len(pairs),
                 "input bits, correctly rounded result bits")


def dd_pair(v):
    """v as a double-double: hi the nearest double, lo the nearest double to the rest."""
    hi = float(v)
    return d_bits(hi), d_bits(float(v - mpmath.mpf(hi)))


def dd_table(name, f, xs):
    """Rows of (input bits, hi bits, lo bits): the dd module's references, to ~2^-106."""
    values = []
    for x in xs:
        hi, lo = dd_pair(f(mpmath.mpf(x)))
        values += [d_bits(x), hi, lo]
    return Table(name, "u64", values, len(xs), "input bits, then the value as a double-double (hi, lo)")


def dd_inputs(rng, lo, hi, n):
    xs = [rng.uniform(lo, hi) for _ in range(n)]
    xs += [k / 128.0 for k in range(128)]          # 2^(j/128)'s arguments (times ln 2)
    return xs


def table2(name, rows):
    """Two-argument rows: first input bits, second input bits, correctly rounded result bits."""
    return Table(name, "u64", [v for a, b, r in rows for v in (d_bits(a), d_bits(b), r)], len(rows),
                 "first input bits, second input bits, correctly rounded result bits")


def mags(rng, lo, hi, n):
    """n magnitudes 2^u, u uniform in [lo, hi), each of either sign."""
    return [rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(lo, hi) for _ in range(n)]


def log10_inputs(rng):
    xs = log_inputs(rng, 5e-324, 1023.9, 2.0 ** -52, float)
    xs += [10.0 ** k for k in range(-307, 309)]           # exact only for 0..22, but all near
    xs += [10.0 ** k * (1.0 + s * 2.0 ** -52) for k in range(0, 23) for s in (1.0, -1.0)]
    return xs


def trig_hard_inputs(bound, n):
    """The n doubles below `bound` nearest a multiple of pi/2, closest first: where sin or cos
    is smallest, so an absolute error of the medium reduction weighs most (2^-60.49 at
    45.553093477052, k = 29, below 2^20). Deterministic: no draws."""
    pio2 = mpmath.pi / 2
    best = []
    k = 1
    while k * math.pi / 2.0 < bound:
        m = k * pio2
        d = float(m)
        best.append((abs(mpmath.mpf(d) - m), d))
        k += 1
    best.sort()
    return [d for _, d in best[:n]]


TRIG_HARD = None


def trig_inputs(rng):
    """The reduction's whole range: small, [-2 pi, 2 pi], every magnitude to 2^1023, and the
    doubles nearest multiples of pi/2 (the reduced argument at its smallest), with the one
    double closest to one of them (6381956970095103 * 2^797, |r| ~ 2^-61); last the 256
    closest below 2^20, the medium reduction's range (trig_hard_inputs)."""
    global TRIG_HARD
    xs = [rng.uniform(-2.0 * math.pi, 2.0 * math.pi) for _ in range(1500)]
    xs += mags(rng, -1074.0, 1024.0, 1200)
    xs += mags(rng, -30.0, 30.0, 600)
    xs += [k * math.pi / 2.0 for k in range(1, 200)]
    xs += [rng.randint(1, 1 << 40) * math.pi / 2.0 for _ in range(200)]
    xs += [6381956970095103.0 * 2.0 ** 797, 5.319372648326541e+255, 1e22, 1e300, 1.7976931348623157e308]
    if TRIG_HARD is None:
        TRIG_HARD = trig_hard_inputs(2.0 ** 20, 256)
    xs += TRIG_HARD
    return xs


def trig_inputs_f(rng):
    """trig_inputs for floats: small, [-2 pi, 2 pi], every magnitude to 2^128, and the floats
    nearest multiples of pi/2 (the reduced argument at its smallest), k to 2^24."""
    xs = [rng.uniform(-2.0 * math.pi, 2.0 * math.pi) for _ in range(1500)]
    xs += mags(rng, -149.0, 128.0, 1200)
    xs += mags(rng, -30.0, 30.0, 600)
    xs += [k * math.pi / 2.0 for k in range(1, 200)]
    xs += [rng.randint(1, 1 << 24) * math.pi / 2.0 for _ in range(300)]
    return floats(xs)


def floats(xs):
    """xs rounded to float, each once, smallest magnitude first."""
    return sorted(set(as_f32(x) for x in xs), key=lambda v: (abs(v), v))


def atan_inputs_f(rng):
    """atan_inputs for floats: the reduction's intervals, every magnitude to 2^128, the bounds."""
    xs = [rng.uniform(-4.0, 4.0) for _ in range(1500)]
    xs += mags(rng, -149.0, 128.0, 1500)
    xs += [s * v for s in (1.0, -1.0) for v in (7.0 / 16.0, 11.0 / 16.0, 19.0 / 16.0, 39.0 / 16.0, 1.0, 0.5, 2.0)]
    return floats(xs)


def unit_inputs_f(rng):
    """unit_inputs for floats: [-1, 1], the floats just inside +-1, every magnitude below 1, and
    either side of 1/2 (asin's switch to its sqrt form)."""
    xs = [rng.uniform(-1.0, 1.0) for _ in range(2000)]
    xs += [s * (1.0 - rng.randint(1, 4096) * 2.0 ** -24) for s in (1.0, -1.0) for _ in range(200)]
    xs += mags(rng, -149.0, 0.0, 1000)
    xs += [1.0, -1.0, 0.5, -0.5, 0.5 + 2.0 ** -24, 0.5 - 2.0 ** -25]
    return floats(xs)


def atan_inputs(rng):
    xs = [rng.uniform(-4.0, 4.0) for _ in range(1500)]
    xs += mags(rng, -1074.0, 1024.0, 1500)
    xs += [s * v for s in (1.0, -1.0) for v in (7.0 / 16.0, 11.0 / 16.0, 19.0 / 16.0, 39.0 / 16.0, 1.0, 0.5, 2.0)]
    return xs


def unit_inputs(rng):
    xs = [rng.uniform(-1.0, 1.0) for _ in range(2000)]
    xs += [s * (1.0 - rng.randint(1, 4096) * 2.0 ** -53) for s in (1.0, -1.0) for _ in range(200)]
    xs += mags(rng, -1074.0, 0.0, 1000)
    xs += [1.0, -1.0, 0.5, -0.5, 0.5 + 2.0 ** -53, 0.5 - 2.0 ** -54]
    return xs


def hyp_inputs(rng):
    xs = [rng.uniform(-30.0, 30.0) for _ in range(1500)]
    xs += mags(rng, -1074.0, 9.47, 1500)                 # to past e^710 (cosh overflow at 710.48)
    xs += [s * v for s in (1.0, -1.0) for v in (710.4758600739439, 710.475860073944, 22.0, 0.5 * math.log(2.0))]
    return xs


def expm1_inputs(rng):
    xs = [rng.uniform(-40.0, 709.78) for _ in range(1500)]
    xs += mags(rng, -1074.0, 0.0, 1500)
    xs += [rng.uniform(-1.0, 1.0) for _ in range(500)]
    return xs


def atan2_inputs(rng):
    rows = [(rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0)) for _ in range(1500)]
    rows += [(rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-1074.0, 1024.0),
              rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-1074.0, 1024.0)) for _ in range(1500)]
    rows += [(a, b) for a in (1.0, -1.0, 3.0, 1e-300) for b in (1.0, -1.0, 3.0, -1e-300)]
    return rows


def pow_inputs(rng):
    rows = [(2.0 ** rng.uniform(-30.0, 30.0), rng.uniform(-30.0, 30.0)) for _ in range(1500)]
    rows += [(2.0 ** rng.uniform(-1074.0, 1024.0), rng.uniform(-2.0, 2.0)) for _ in range(800)]
    rows += [(1.0 + rng.uniform(-1e-6, 1e-6), rng.uniform(-1e9, 1e9)) for _ in range(300)]
    rows += [(-(2.0 ** rng.uniform(-20.0, 20.0)), float(rng.randint(-40, 40))) for _ in range(300)]
    rows += [(rng.uniform(1.5, 3.0), rng.uniform(600.0, 1024.0)) for _ in range(200)]  # near overflow
    rows += [(rng.uniform(1.5, 3.0), -rng.uniform(600.0, 1100.0)) for _ in range(200)]  # subnormal
    rows += [(2.0, 0.5), (10.0, 2.0), (2.0, 1023.0), (2.0, -1074.0), (0.5, 3.0), (-2.0, 3.0), (-2.0, -3.0)]
    return [(x, y) for x, y in rows if x > 0.0 or y == int(y)]


def fmod_inputs(rng):
    rows = [(rng.uniform(-100.0, 100.0), rng.uniform(-10.0, 10.0)) for _ in range(1000)]
    rows += [(rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-1074.0, 1024.0),
              rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-1074.0, 1024.0)) for _ in range(2000)]
    rows += [(10.0, 3.0), (-10.0, 3.0), (5.5, 1.5), (1e300, 3.0), (3.0, 1e300), (-4.0, 2.0), (5e-324, 1e-320)]
    return [(x, y) for x, y in rows if y != 0.0]


def fmod_bits(x, y):
    """fmod is exact: x - trunc(x / y) y, by rational arithmetic; a zero keeps x's sign."""
    from fractions import Fraction
    fx, fy = Fraction(x), Fraction(y)
    q = fx / fy
    n = math.floor(q) if q >= 0 else math.ceil(q)
    r = fx - n * fy
    if r == 0:
        return (1 << 63) if math.copysign(1.0, x) < 0 else 0
    v = float(r)
    assert Fraction(v) == r, "fmod's result is a double"
    return d_bits(v)


def table2f(name, rows):
    """table2's f32 form: first input bits, second input bits, correctly rounded result bits, u32."""
    return Table(name, "u32", [v for a, b, r in rows for v in (f_bits(a), f_bits(b), r)], len(rows),
                 "first input bits, second input bits, correctly rounded result bits")


def hyp_inputs_f(rng):
    """hyp_inputs for floats: to past e^89.4 (sinh / cosh overflow at 89.415987), tanh's
    saturation near 9, and the bounds."""
    xs = [rng.uniform(-10.0, 10.0) for _ in range(1500)]
    xs += mags(rng, -149.0, 6.49, 1500)
    xs += [s * v for s in (1.0, -1.0) for v in (89.41598, 89.41599, 9.0, 22.0, 0.5 * math.log(2.0))]
    return floats(xs)


def expm1_inputs_f(rng):
    """expm1_inputs for floats: to past e^88.72 (overflow at 88.722839), every magnitude below 1."""
    xs = [rng.uniform(-20.0, 88.72) for _ in range(1500)]
    xs += mags(rng, -149.0, 0.0, 1500)
    xs += [rng.uniform(-1.0, 1.0) for _ in range(500)]
    return floats(xs)


def log1p_inputs(rng, lo, hi, min_exp, cast):
    """x in (-1, max]: tiny magnitudes of either sign (log1p x ~ x), x within a hair of -1
    (1 + x exact, a huge negative result), [-1/2, 1] where log's bucket around 1 sits, every
    magnitude up to the largest finite. `lo` / `hi` the log2 range of the tiny and the large
    draws, `min_exp` the most negative power of two below 1 tried beside -1."""
    xs = mags(rng, lo, 0.0, 1500)
    xs += [-1.0 + 2.0 ** -k for k in range(1, -min_exp)]
    xs += [-1.0 + 2.0 ** rng.uniform(min_exp, 0.0) for _ in range(300)]
    xs += [rng.uniform(-0.5, 1.0) for _ in range(1500)]
    xs += [2.0 ** rng.uniform(0.0, hi) for _ in range(1000)]
    return [cast(x) for x in xs if cast(x) > -1.0 and math.isfinite(cast(x))]


def erf_inputs(rng, lo, cast):
    """Either sign: uniform over the table's range and past it, tiny magnitudes, a dense draw
    near 1/256 (where the reduction's r is twice x), and both sides of the grid's rounding
    boundaries (j + 1/2) / 128, where d is largest. `lo` the log2 of the smallest tiny draw."""
    xs = [rng.uniform(-6.5, 6.5) for _ in range(2000)]
    xs += mags(rng, lo, 0.0, 800)
    xs += [rng.choice((1.0, -1.0)) * rng.uniform(1.0 / 512.0, 3.0 / 256.0) for _ in range(500)]
    xs += [(j + 0.5) / 128.0 * (1.0 + s * 2.0 ** -40) for j in range(0, 768, 3) for s in (1.0, -1.0)]
    return [cast(x) for x in xs if cast(x) != 0.0 and math.isfinite(cast(x))]


def erfc_inputs(rng, hi, cast):
    """Uniform over [-6.5, hi], where erfc goes from 2 to the least subnormal, a dense draw over
    its last unit (results subnormal for a double), tiny magnitudes, the grid's rounding boundaries."""
    xs = [rng.uniform(-6.5, hi) for _ in range(2500)]
    xs += [rng.uniform(hi - 1.3, hi) for _ in range(500)]
    xs += mags(rng, -60.0, 0.0, 400)
    xs += [(j + 0.5) / 128.0 * (1.0 + s * 2.0 ** -40) for j in range(0, int(hi * 128), 7) for s in (1.0, -1.0)]
    return [cast(x) for x in xs if math.isfinite(cast(x))]


def log10_inputs_f(rng):
    """log10_inputs for floats: every positive magnitude, the powers of ten and either side."""
    xs = log_inputs(rng, 1.4e-45, 127.9, 2.0 ** -23, as_f32)
    xs += [10.0 ** k for k in range(-45, 39)]
    xs += [10.0 ** k * (1.0 + s * 2.0 ** -23) for k in range(0, 11) for s in (1.0, -1.0)]
    return [x for x in floats(xs) if x > 0.0 and x < 3.4e38]


def atan2_inputs_f(rng):
    rows = [(rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0)) for _ in range(1500)]
    rows += [(rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-149.0, 128.0),
              rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-149.0, 128.0)) for _ in range(1500)]
    rows += [(a, b) for a in (1.0, -1.0, 3.0, 1e-30) for b in (1.0, -1.0, 3.0, -1e-30)]
    return [(as_f32(y), as_f32(x)) for y, x in rows]


def pow_inputs_f(rng):
    rows = [(2.0 ** rng.uniform(-20.0, 20.0), rng.uniform(-20.0, 20.0)) for _ in range(1500)]
    rows += [(2.0 ** rng.uniform(-149.0, 128.0), rng.uniform(-1.0, 1.0)) for _ in range(800)]
    rows += [(1.0 + rng.uniform(-1e-3, 1e-3), rng.uniform(-1e4, 1e4)) for _ in range(300)]
    rows += [(-(2.0 ** rng.uniform(-10.0, 10.0)), float(rng.randint(-12, 12))) for _ in range(300)]
    rows += [(rng.uniform(1.5, 3.0), rng.uniform(80.0, 128.0)) for _ in range(200)]    # near overflow
    rows += [(rng.uniform(1.5, 3.0), -rng.uniform(80.0, 150.0)) for _ in range(200)]   # subnormal
    rows += [(2.0, 0.5), (10.0, 2.0), (2.0, 127.0), (2.0, -149.0), (0.5, 3.0), (-2.0, 3.0), (-2.0, -3.0)]
    rows = [(as_f32(x), as_f32(y)) for x, y in rows]
    return [(x, y) for x, y in rows if x > 0.0 or y == int(y)]


def fmod_inputs_f(rng):
    rows = [(rng.uniform(-100.0, 100.0), rng.uniform(-10.0, 10.0)) for _ in range(1000)]
    rows += [(rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-149.0, 128.0),
              rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-149.0, 128.0)) for _ in range(2000)]
    rows += [(10.0, 3.0), (-10.0, 3.0), (5.5, 1.5), (1e38, 3.0), (3.0, 1e38), (-4.0, 2.0), (1.4e-45, 1e-40)]
    rows = [(as_f32(x), as_f32(y)) for x, y in rows]
    return [(x, y) for x, y in rows if y != 0.0]


def fmod_bits_f(x, y):
    """fmod_bits for floats: exact, so its result is a float."""
    from fractions import Fraction
    fx, fy = Fraction(x), Fraction(y)
    q = fx / fy
    n = math.floor(q) if q >= 0 else math.ceil(q)
    r = fx - n * fy
    if r == 0:
        return (1 << 31) if math.copysign(1.0, x) < 0 else 0
    v = as_f32(float(r))
    assert Fraction(v) == r, "fmod's result is a float"
    return f_bits(v)


def main():
    rng = random.Random(20261019)
    sections = []
    exp_d = [(d_bits(x), ref_d(mpmath.exp, x)) for x in exp_inputs_d(rng)]
    sections.append(table("EXP_REF_D", "u64", exp_d))
    exp_f = [(f_bits(x), ref_f(mpmath.exp, x)) for x in exp_inputs_f(rng)]
    sections.append(table("EXP_REF_F", "u32", exp_f))
    # The dd module's own references: exp over the range it serves, 2^x on [0, 1), and log
    # over (0, 2^20).
    sections.append(dd_table("DD_EXP_REF", mpmath.exp, dd_inputs(rng, -700.0, 700.0, 400)))
    sections.append(dd_table("DD_EXP2_REF", lambda v: mpmath.mpf(2) ** v, dd_inputs(rng, 0.0, 1.0, 100)))
    sections.append(dd_table("DD_LOG_REF", mpmath.log,
                             [2.0 ** rng.uniform(-30.0, 20.0) for _ in range(400)] + [1.0 + k / 256.0 for k in range(257)]))
    log_d = [(d_bits(x), ref_d(mpmath.log, x)) for x in log_inputs(rng, 5e-324, 1023.9, 2.0 ** -52, float)]
    sections.append(table("LOG_REF_D", "u64", log_d))
    log_f = [(f_bits(x), ref_f(mpmath.log, x)) for x in log_inputs(rng, 1.4e-45, 127.9, 2.0 ** -23, as_f32)]
    sections.append(table("LOG_REF_F", "u32", log_f))
    # dd's cos over [-2 pi, 2 pi] (remez's Chebyshev nodes are in [0, pi]), and the quadrant
    # edges k pi / 16. Drawn after every other table, so theirs are unchanged.
    sections.append(dd_table("DD_COS_REF", mpmath.cos,
                             [rng.uniform(-2.0 * math.pi, 2.0 * math.pi) for _ in range(300)] +
                             [k * math.pi / 16.0 for k in range(-32, 33)]))
    # The CRT replacements, drawn after every table
    # above. Finite inputs whose result is not a signed zero; math_selftest checks the special
    # values (zeros, infinities, NaNs) itself.
    sections.append(table("LOG10_REF_D", "u64", [(d_bits(x), ref_d(mpmath.log10, x))
                                                 for x in log10_inputs(rng)]))
    for name, f, xs in (("SIN", mpmath.sin, trig_inputs(rng)), ("COS", mpmath.cos, trig_inputs(rng)),
                        ("TAN", mpmath.tan, trig_inputs(rng)), ("ATAN", mpmath.atan, atan_inputs(rng)),
                        ("ASIN", mpmath.asin, unit_inputs(rng)), ("ACOS", mpmath.acos, unit_inputs(rng)),
                        ("SINH", mpmath.sinh, hyp_inputs(rng)), ("COSH", mpmath.cosh, hyp_inputs(rng)),
                        ("TANH", mpmath.tanh, hyp_inputs(rng)), ("EXPM1", mpmath.expm1, expm1_inputs(rng))):
        sections.append(table(f"{name}_REF_D", "u64", [(d_bits(x), ref_d(f, x)) for x in xs if f(mpmath.mpf(x)) != 0]))
    sections.append(table2("ATAN2_REF_D", [(y, x, ref_d(lambda _: mpmath.atan2(y, x), 0.0))
                                           for y, x in atan2_inputs(rng)]))
    sections.append(table2("POW_REF_D", [(x, y, ref_d(lambda _: mpmath.power(mpmath.mpf(x), mpmath.mpf(y)), 0.0))
                                         for x, y in pow_inputs(rng)]))
    sections.append(table2("FMOD_REF_D", [(x, y, fmod_bits(x, y)) for x, y in fmod_inputs(rng)]))
    # The f32 forms, drawn after every table above.
    for name, f, inputs in (("SIN", mpmath.sin, trig_inputs_f), ("COS", mpmath.cos, trig_inputs_f),
                            ("TAN", mpmath.tan, trig_inputs_f), ("ATAN", mpmath.atan, atan_inputs_f),
                            ("ASIN", mpmath.asin, unit_inputs_f), ("ACOS", mpmath.acos, unit_inputs_f)):
        sections.append(table(f"{name}_REF_F", "u32", [(f_bits(x), ref_f(f, x)) for x in inputs(rng)
                                                        if f(mpmath.mpf(x)) != 0]))
    # The other f32 forms, drawn after every table above.
    for name, f, inputs in (("SINH", mpmath.sinh, hyp_inputs_f), ("COSH", mpmath.cosh, hyp_inputs_f),
                            ("TANH", mpmath.tanh, hyp_inputs_f), ("EXPM1", mpmath.expm1, expm1_inputs_f),
                            ("LOG10", mpmath.log10, log10_inputs_f)):
        sections.append(table(f"{name}_REF_F", "u32", [(f_bits(x), ref_f(f, x)) for x in inputs(rng)
                                                        if f(mpmath.mpf(x)) != 0]))
    sections.append(table2f("ATAN2_REF_F", [(y, x, ref_f(lambda _: mpmath.atan2(y, x), 0.0))
                                            for y, x in atan2_inputs_f(rng)]))
    sections.append(table2f("POW_REF_F", [(x, y, ref_f(lambda _: mpmath.power(mpmath.mpf(x), mpmath.mpf(y)), 0.0))
                                          for x, y in pow_inputs_f(rng)]))
    sections.append(table2f("FMOD_REF_F", [(x, y, fmod_bits_f(x, y)) for x, y in fmod_inputs_f(rng)]))
    # log1p, erf and erfc, drawn after every table above.
    sections.append(table("LOG1P_REF_D", "u64", [(d_bits(x), ref_d(mpmath.log1p, x))
                                                 for x in log1p_inputs(rng, -1074.0, 1023.9, -52, float)
                                                 if x != 0.0]))
    sections.append(table("LOG1P_REF_F", "u32", [(f_bits(x), ref_f(mpmath.log1p, x))
                                                 for x in log1p_inputs(rng, -149.0, 127.9, -23, as_f32)
                                                 if x != 0.0]))
    sections.append(table("ERF_REF_D", "u64", [(d_bits(x), ref_d(mpmath.erf, x)) for x in erf_inputs(rng, -1074.0, float)]))
    sections.append(table("ERF_REF_F", "u32", [(f_bits(x), ref_f(mpmath.erf, x)) for x in erf_inputs(rng, -149.0, as_f32)]))
    sections.append(table("ERFC_REF_D", "u64", [(d_bits(x), ref_d(mpmath.erfc, x)) for x in erfc_inputs(rng, 27.3, float)
                                                if ref_d(mpmath.erfc, x) != 0]))
    sections.append(table("ERFC_REF_F", "u32", [(f_bits(x), ref_f(mpmath.erfc, x)) for x in erfc_inputs(rng, 10.1, as_f32)
                                                if ref_f(mpmath.erfc, x) != 0]))
    # cbrt (thesis 7.2's CIELAB), drawn after every table above: magnitudes over the whole range,
    # subnormals included, of either sign.
    # The REAL cube root: mpmath.cbrt of a negative number is the principal complex one.
    def real_cbrt(v):
        return mpmath.sign(v) * mpmath.cbrt(abs(v))

    sections.append(table("CBRT_REF_D", "u64", [(d_bits(x), ref_d(real_cbrt, x))
                                                for x in mags(rng, -1074.0, 1024.0, 2000)]))
    sections.append(table("CBRT_REF_F", "u32", [(f_bits(x), ref_f(real_cbrt, x))
                                                for x in [as_f32(v) for v in mags(rng, -149.0, 128.0, 2000)]
                                                if x != 0.0 and math.isfinite(x)]))
    head = ("// GENERATED by tools/gen_math_ref.py -- do not edit; rerun the generator.\n"
            "// Correctly rounded references (mpmath, 200 bits) for the math and dd self-tests.\n")
    base = write_ref("math_ref", head, sections)
    print(f"wrote {base}.bin / .phorm: {len(sections)} tables, {sum(t.rows for t in sections)} rows")


if __name__ == "__main__":
    main()
