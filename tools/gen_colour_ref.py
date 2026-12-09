"""Correctly rounded reference tables for the colour module.

Writes scripts/selftests/colour_ref.bin and the colour_ref.phorm naming its tables
(gen_math_ref.write_ref). Each conversion's definition as colour.phorm states it, in mpmath at 300
bits with the module's decimal constants taken as exact, rounded once per component:

  a conversion of colours: rows of (3 input bits, 3 correctly rounded result bits, 3 scales' bits),
    a scale the summed magnitude of the terms its component is computed from, which bounds a
    component that cancels (a*, b* of a grey; Cb, Cr of one) where no ulp bound is reachable;
  the sRGB transfer, per value: rows of (input bits, correctly rounded result bits).

The forward conversions read random colours in [0, 1]^3 plus named ones (black, white, the
primaries, greys); an inverse reads its forward's correctly rounded results, so the inputs are
colours the forward produces. f32 tables round the inputs to float first. Deterministic (a fixed
seed).

    py tools/gen_colour_ref.py        (Windows: the launcher)
    python3 tools/gen_colour_ref.py   (Linux)
"""

import os
import random
import sys

import mpmath

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_math_ref as gm  # noqa: E402  (its rounding and table writer; one copy of each)

mpmath.mp.prec = 300
F = mpmath.mpf

SRGB_TO_XYZ = [F(v) for v in ("0.412390799265959481289", "0.357584339383877963729", "0.180480788401834287505",
                              "0.21263900587151035754", "0.715168678767755927459", "0.0721923153607337150019",
                              "0.0193308187155918506854", "0.11919477979462598791", "0.950532152249660580858")]
XYZ_TO_SRGB = [F(v) for v in ("3.24096994190452134377", "-1.53738317757009345794", "-0.498610760293003283657",
                              "-0.969243636280879826129", "1.87596750150772066772", "0.041555057407175612476",
                              "0.0556300796969936084589", "-0.203976958888976564349", "1.05697151424287856072")]
WHITE_X = F("0.950455927051671732523")
WHITE_Z = F("1.08905775075987841945")
LAB_E = F("0.00885645167903563081717")
LAB_K = F("7.78703703703703703704")
LAB_C = F("0.137931034482758620690")
LAB_D = F("0.206896551724137931034")
LAB_KI = F("0.128418549346016646849")


def rd(y):
    return gm.signed(y, gm.d_bits, gm.d_from, 0x7FF0000000000000, 0x7FEFFFFFFFFFFFFF, 1 << 63)


def rf(y):
    return gm.signed(y, gm.f_bits, gm.f_from, 0x7F800000, 0x7F7FFFFF, 1 << 31)


# ---- the definitions: each returns (results, scales) -------------------------------------------

def ycbcr(c):
    r, g, b = c
    y = F("0.299") * r + F("0.587") * g + F("0.114") * b
    sy = F("0.299") * abs(r) + F("0.587") * abs(g) + F("0.114") * abs(b)
    return ([y, F("0.5") + (b - y) / F("1.772"), F("0.5") + (r - y) / F("1.402")],
            [sy, F("0.5") + (abs(b) + sy) / F("1.772"), F("0.5") + (abs(r) + sy) / F("1.402")])


def rgb_of_ycbcr(c):
    y, cb, cr = c
    r = y + F("1.402") * (cr - F("0.5"))
    b = y + F("1.772") * (cb - F("0.5"))
    sr = abs(y) + F("1.402") * (abs(cr) + F("0.5"))
    sb = abs(y) + F("1.772") * (abs(cb) + F("0.5"))
    g = (y - F("0.299") * r - F("0.114") * b) / F("0.587")
    return [r, g, b], [sr, (abs(y) + F("0.299") * sr + F("0.114") * sb) / F("0.587"), sb]


def linear_of(c):
    return c / F("12.92") if c <= F("0.04045") else ((c + F("0.055")) / F("1.055")) ** F("2.4")


def linear_deriv(c):
    return 1 / F("12.92") if c <= F("0.04045") else F("2.4") / F("1.055") * ((c + F("0.055")) / F("1.055")) ** F("1.4")


def srgb_deriv(v):
    return F("12.92") if v <= F("0.0031308") else F("1.055") / F("2.4") * v ** (1 / F("2.4") - 1)


def srgb_of(v):
    return F("12.92") * v if v <= F("0.0031308") else F("1.055") * v ** (1 / F("2.4")) - F("0.055")


def hsv(c):
    r, g, b = c
    v = max(c)
    chroma = v - min(c)
    h = F(0)
    if chroma > 0:
        if v == r:
            h = (g - b) / chroma
            if h < 0:
                h += 6
        elif v == g:
            h = (b - r) / chroma + 2
        else:
            h = (r - g) / chroma + 4
        h /= 6
    return [h, chroma / v if v > 0 else F(0), v], [F(1), F(1), abs(v)]


def hsv_jacobian(c):
    """d(H, S, V) / d(R, G, B) on the region hsv_of puts c in (its largest and smallest
    components chosen as colour.phorm's hsv_of chooses them), as three rows of three, with the
    scales of the terms each entry sums (H's two terms cancel at the smallest component)."""
    r, g, b = c
    a = 0 if (r >= g and r >= b) else (1 if g >= b else 2)
    li = 0 if r < g else 1
    lo = li if c[li] < b else 2
    v = c[a]
    chroma = v - c[lo]
    rows = [[F(0)] * 3 for _ in range(3)]
    scales = [[F(0)] * 3 for _ in range(3)]
    if chroma > 0:
        p, q = (a + 1) % 3, (a + 2) % 3
        k = 1 / (6 * chroma)
        d = (c[p] - c[q]) / (6 * chroma * chroma)
        for j, t in ((p, k), (q, -k), (a, -d), (lo, d)):
            rows[0][j] += t
            scales[0][j] += abs(t)
    if v > 0:
        rows[1][a] += c[lo] / (v * v)
        rows[1][lo] -= 1 / v
        scales[1] = [abs(x) for x in rows[1]]
    rows[2][a] = F(1)
    scales[2][a] = F(1)
    return rows, scales


def hsv_jacobian_row(i):
    """Row i of HSV's Jacobian (H, S or V's gradient in R, G, B) as a colour conversion."""
    def f(c):
        rows, scales = hsv_jacobian(c)
        return rows[i], scales[i]
    return f


def rgb_of_hsv(c):
    h, s, v = c
    h6 = h * 6
    sector = mpmath.floor(h6)
    f = h6 - sector
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    rgb = {0: (v, t, p), 1: (q, v, p), 2: (p, v, t), 3: (p, q, v), 4: (t, p, v), 5: (v, p, q)}[int(sector) % 6]
    return list(rgb), [abs(v) * 2] * 3


def lab_f(t):
    return mpmath.cbrt(t) if t > LAB_E else t * LAB_K + LAB_C


def lab_f_deriv(t):
    return 1 / (3 * mpmath.cbrt(t) ** 2) if t > LAB_E else LAB_K


def lab_f_inv(f):
    return f ** 3 if f > LAB_D else (f - LAB_C) * LAB_KI


def lab(c):
    lin = [linear_of(v) for v in c]
    x, y, z = (sum(SRGB_TO_XYZ[3 * i + j] * lin[j] for j in range(3)) for i in range(3))
    fx, fy, fz = lab_f(x / WHITE_X), lab_f(y), lab_f(z / WHITE_Z)
    return ([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)],
            [116 * abs(fy) + 16, 500 * (abs(fx) + abs(fy)), 200 * (abs(fy) + abs(fz))])


def rgb_of_lab(c):
    L, a, b = c
    fy = (L + 16) / 116
    xyz = [WHITE_X * lab_f_inv(fy + a / 500), lab_f_inv(fy), WHITE_Z * lab_f_inv(fy - b / 200)]
    lin = [sum(XYZ_TO_SRGB[3 * i + j] * xyz[j] for j in range(3)) for i in range(3)]
    scale = [sum(abs(XYZ_TO_SRGB[3 * i + j]) * abs(xyz[j]) for j in range(3)) for i in range(3)]
    # The encode's slope reaches 12.92 (at the linear segment), multiplying the linear value's error.
    return [srgb_of(v) for v in lin], [F(1) + F("12.92") * 2 * s for s in scale]


# ---- the tables ------------------------------------------------------------------------------

NAMED = [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
         (1.0, 1.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0)] + [(k / 16.0,) * 3 for k in range(1, 16)]


def colour_rows(f, inputs, bits, rnd):
    """Rows of (input bits, result bits, scale bits) of f over `inputs`, and the results as
    floats (an inverse's inputs)."""
    values, outs = [], []
    for c in inputs:
        res, scale = f([F(v) for v in c])
        rb = [rnd(y) for y in res]
        values += [bits(v) for v in c] + rb + [rnd(s) for s in scale]
        outs.append(tuple((gm.d_from if bits is gm.d_bits else gm.f_from)(b) for b in rb))
    return values, outs


def colour_table(name, typ, values, n):
    return gm.Table(name, typ, values, n, "three input bits, three correctly rounded result bits, three scales' bits")


def main():
    rng = random.Random(20261028)
    rgb_d = NAMED + [(rng.random(), rng.random(), rng.random()) for _ in range(2000)]
    rgb_f = [tuple(gm.as_f32(v) for v in c) for c in NAMED + [(rng.random(), rng.random(), rng.random())
                                                               for _ in range(2000)]]
    sections = []
    for suffix, typ, bits, rnd, inputs in (("D", "u64", gm.d_bits, rd, rgb_d), ("F", "u32", gm.f_bits, rf, rgb_f)):
        for name, fwd, inv in (("YCBCR", ycbcr, rgb_of_ycbcr), ("HSV", hsv, rgb_of_hsv), ("LAB", lab, rgb_of_lab)):
            values, outs = colour_rows(fwd, inputs, bits, rnd)
            sections.append(colour_table(f"{name}_REF_{suffix}", typ, values, len(inputs)))
            values, _ = colour_rows(inv, outs, bits, rnd)
            sections.append(colour_table(f"{name}_INV_REF_{suffix}", typ, values, len(outs)))
        # HSV's Jacobian, a row (H, S, V) a table
        for i, part in enumerate(("H", "S", "V")):
            values, _ = colour_rows(hsv_jacobian_row(i), inputs, bits, rnd)
            sections.append(colour_table(f"HSV_JAC_{part}_REF_{suffix}", typ, values, len(inputs)))
        xs = [v for c in inputs for v in c]
        sections.append(gm.table(f"SRGB_LINEAR_REF_{suffix}", typ, [(bits(x), rnd(linear_of(F(x)))) for x in xs]))
        sections.append(gm.table(f"LINEAR_SRGB_REF_{suffix}", typ, [(bits(x), rnd(srgb_of(F(x)))) for x in xs]))
        # The stages a model differentiates: the decode's derivative, CIELAB's f and its derivative
        # (f over [0, 1.1], past the white's normalized 1, and the region below the join).
        sections.append(gm.table(f"SRGB_LINEAR_DERIV_REF_{suffix}", typ,
                                 [(bits(x), rnd(linear_deriv(F(x)))) for x in xs]))
        sections.append(gm.table(f"LINEAR_SRGB_DERIV_REF_{suffix}", typ,
                                 [(bits(x), rnd(srgb_deriv(F(x)))) for x in xs if x > 0.0]))
        ts = [x * 1.1 for x in xs] + [x * 0.01 for x in xs[:300]]
        ts = [(gm.as_f32(t) if typ == "u32" else t) for t in ts]
        sections.append(gm.table(f"LAB_F_REF_{suffix}", typ, [(bits(t), rnd(lab_f(F(t)))) for t in ts]))
        sections.append(gm.table(f"LAB_F_DERIV_REF_{suffix}", typ,
                                 [(bits(t), rnd(lab_f_deriv(F(t)))) for t in ts]))
    head = ("// GENERATED by tools/gen_colour_ref.py -- do not edit; rerun the generator.\n"
            "// Correctly rounded references (mpmath, 300 bits) for the colour self-test.\n")
    base = gm.write_ref("colour_ref", head, sections)
    print(f"wrote {base}.bin / .phorm: {len(sections)} tables, {sum(t.rows for t in sections)} rows")


if __name__ == "__main__":
    main()
