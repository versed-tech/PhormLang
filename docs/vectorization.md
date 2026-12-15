# Vectorization

At `-O2`, Phorm's optimizer turns loops into vector code. The loop vectorizer widens an
innermost loop so that each iteration handles several elements at once: four doubles in a
256-bit `ymm` register, or eight in a 512-bit `zmm` register with AVX-512. By default the
compiler builds 512-bit loops only on cores with a full 512-bit datapath, such as desktop Zen 5;
on cores that run 512-bit instructions as two 256-bit halves (Zen 4, mobile Zen 5) and on
Intel's AVX-512 cores it stays at 256, as gcc and clang do. `--flag vector-width=512` or `256`
overrides the choice. A runtime check makes sure the arrays do not overlap,
and the original scalar loop stays behind it, both for that case and for the last few
elements. The SLP vectorizer packs similar independent operations in straight-line code
into vector instructions too.

Math functions are written to take part. `exp` and `log` in the `math` module are inline
functions built only from arithmetic, table lookups and bit operations, with no calls on
their fast path, so a loop that calls them widens like any other.

## An example

`scripts/vectorize_exp.phorm`:

```phorm
import std;

// y[i] = e^x[i] for every element.
#noinline function exp_all(const double[] x, double[] y) -> void {
    for 0..len(x) : i {
        y[i] = exp(x[i]);
    }
}

function main() -> int {
    double[] x;
    double[] y;
    for 0..1000 : i {
        push(x, i / 100.0);
        push(y, 0.0);
    }
    exp_all(x, y);
    print(`e^1 = {y[100]}, e^5 = {y[500]}`);
    return 0;
}
```

`#noinline` keeps `exp_all` a function of its own, so its code can be read on its own.

```
phorm -O2 --flag trace-loopvec=1 scripts/vectorize_exp.phorm
```

prints the vectorizer's verdict for every loop it looked at. For this one:

```
[LoopVec] exp_all@const Array<double>@Array<double> rangefor.body#1: WIDEN-WITH-CHECK f64 VF 4
[LoopVec]     overlap check: v372 vs v373 (|d| >= 32)
```

The loop is widened to four doubles at a time (VF 4), guarded by a check that `x` and `y` are
at least 32 bytes apart. A loop it declines gets `DECLINE` and the reasons.

## Without vectorization

`--flag dump-code=asm` compiles the program exactly as a run would and prints its machine
code instead of running it; `--flag loop-vectorize=0` turns the loop vectorizer off.

```
phorm -O2 --flag dump-code=asm --flag loop-vectorize=0 scripts/vectorize_exp.phorm
```

The scalar loop computes one `e^x` an iteration. This is its fast path, `exp` inlined
(blocks are labeled with their names in the compiler's control-flow graph):

```
rangefor.body.b2:
  movsd xmm9, [rax + r9*8 + 0]              ; x[i]
  vmovapd xmm10, xmm8
  vfmadd231sd xmm10, xmm9, xmm7             ; z = x * 128/ln2 + shifter
  vsubsd xmm11, xmm10, xmm8                 ; k = z - shifter
  ...
  vfmadd231sd xmm14, xmm11, xmm13           ; r = x - k * ln2/128, in two parts
  vfmadd231sd xmm14, xmm11, xmm12
  movq rbx, xmm10                           ; z's bits hold k
  mov rdi, rbx
  and rdi, 127                              ; j = k mod 128, the table index
  ...
  cmp rsi, 131072                           ; is x in the fast range?
  jb -> if.then.b7
  ...
if.then.b7:
  shl rbx, 45
  add rbx, qword [rdx + rdi*8 + 0]          ; 2^(j/128) from the table, k added to its exponent
  movq xmm9, rbx
  vmovapd xmm10, xmm3                       ; the polynomial in r
  vfmadd231sd xmm10, xmm0, xmm14
  vfmadd213sd xmm10, xmm14, xmm1
  vfmadd213sd xmm10, xmm14, xmm2
  vmulsd xmm11, xmm14, xmm14
  vfmadd213sd xmm10, xmm11, xmm14
  vaddsd xmm10, xmm10, [r10 + rdi*8 + 0]
  vfmadd231sd xmm9, xmm9, xmm10             ; s + s * (tail + poly)
latch.join.dup.b8:
  movsd [rcx + r9*8 + 0], xmm9              ; y[i]
  inc r9
  cmp r9, r8
  jb -> rangefor.body.b2
```

The `sd` suffix (scalar double) on every floating-point instruction says one value at a
time; the `xmm` registers use only their low 64 bits.

## With vectorization

```
phorm -O2 --flag dump-code=asm scripts/vectorize_exp.phorm
```

Before the loop, the arrays' data pointers are loaded once and the vector loop's trip count
(the length rounded down to a multiple of 4) is worked out. Short arrays, and arrays closer
than 32 bytes, take the scalar loop:

```
rangefor.preheader.b1:
  mov rax, qword [rcx + 0]                  ; x's data
  mov rcx, qword [rdx + 0]                  ; y's data
  mov rdx, r8
  and rdx, -4                               ; elements the vector loop covers
  cmp rdx, 8
  jae -> vec.overlap.b11
  ...
vec.overlap.b11:
  mov r10, rax
  sub r10, rcx
  add r10, 31
  cmp r10, 63                               ; |x - y| < 32 bytes: scalar loop
  jb -> vec.scalar.ph.b2
```

The vector loop computes four `e^x` an iteration:

```
vec.body.b13:
  vmovupd ymm9, [rax + r9*8 + 0]            ; x[i .. i+3]
  vmovapd ymm10, ymm0
  vfmadd231pd ymm10, ymm9, [rip -> const pool]
  vsubpd ymm11, ymm10, ymm0
  vmovapd ymm12, ymm9
  vfmadd231pd ymm12, ymm11, [rip -> const pool]
  vfmadd231pd ymm12, ymm11, ymm1
  vpand ymm11, ymm10, ymm2                  ; four table indexes
  vpsubq ymm13, ymm10, [rip -> const pool]
  vmovaps ymm14, ymm3
  vpxor xmm15, xmm15, xmm15
  vgatherqpd ymm15, [r10 + ymm11*8 + 0], ymm14   ; four table entries
  vpsllq ymm10, ymm10, 45
  vpaddq ymm10, ymm15, ymm10
  ...
  vfmadd231pd ymm10, ymm10, ymm11
  vptest ymm13, ymm8                        ; any lane outside the fast range?
  jne -> vec.arm.b15
vec.arm.join.b14:
  vmovupd [rcx + r9*8 + 0], ymm10           ; y[i .. i+3]
  add r9, 4
  cmp r9, rdx
  jb -> vec.body.b13
  jmp -> vec.middle.b16
vec.arm.b15:
  ...                                       ; the edge cases, all four lanes, then blended in
  vblendvpd ymm10, ymm10, ymm8, ymm9
  vbroadcastsd ymm8, [rip -> const pool]    ; the range constant back, for the next test
  jmp -> vec.arm.join.b14
vec.middle.b16:
  cmp rdx, r8                               ; elements left: the scalar loop finishes them
  je -> rangefor.end.b10
```

The same steps, each on four doubles: `pd` (packed double) instead of `sd`, `ymm` registers,
the two table lookups as `vgatherqpd`, the integer work on the exponent as `vpsllq` and
`vpaddq`. The scalar loop's branch to the edge cases (a NaN, an infinity, a result too large
or too small for the fast path) has become one `vptest` per four elements. When any lane
needs the slow path, all four run it and `vblendvpd` keeps its result only in the lanes that
needed it. The slow path is placed after the loop and treated as rare, so the common
iteration runs straight through, and the register it borrows is restored on its own way back
rather than on every iteration.

## How much faster

`exp` and `log` over a buffer of 4096 values, 16 passes per call (`bench/kernels/math_fn.phorm`,
run through `bench/ab.phorm`): every vectorizer off ("scalar") against the default build, one
pinned core, 8 rounds over 4 code layouts, microseconds per call (lower is better). The spread
across layouts was under 2.2% in every cell.

| | scalar | 256-bit | 512-bit |
|---|---|---|---|
| Windows box (Intel Core i7-12650H, AVX2): `exp` double | 204.4 | 86.6 (2.4x) | |
| `log` double | 321.1 | 130.6 (2.5x) | |
| `exp` float | 243.0 | 44.3 (5.5x) | |
| `log` float | 242.3 | 44.8 (5.4x) | |
| Linux box (AMD Ryzen 9 9950X, AVX-512): `exp` double | 123.2 | 68.9 (1.8x) | 56.8 (2.2x) |
| `log` double | 218.9 | 96.6 (2.3x) | 76.7 (2.9x) |
| `exp` float | 130.4 | 24.3 (5.4x) | 13.9 (9.4x) |
| `log` float | 165.2 | 29.4 (5.6x) | 16.8 (9.8x) |

Floats gain about twice what doubles do: a register holds twice as many. The 512-bit column is the
default on the Linux box's core.

How accurate they are: `scripts/selftests/math_selftest.phorm` compares `exp` and `log` with
correctly rounded results at a few thousand points across their range (run it with
`TK_VERBOSE=1` for the counts). In double precision, `exp` is correctly rounded at all but 7 of
4191 points and `log` at all but 2 of 3664, and no result is off by more than 1 ulp; the same
test checks that the vector form returns the scalar form's bits at every point.

The vector loop and the scalar loop give the same results, bit for bit: the conphorm test "a
loop over Arrays calling exp or log widens and computes what the scalar loop does"
(`conphorm/test_loop_vectorize.cpp`) runs loops like this one calling `exp` and `log`, checks
that they widened, and compares a hash of every result with the scalar loop's. The tests tagged
`[vec-differential]` do the same for the other math functions that widen.

## Seeing what the vectorizer did with your loop

| | |
|---|---|
| `--flag trace-loopvec=1` | For every innermost loop: widened, widened behind a runtime check, or declined, with the reasons. |
| `--flag dump-code=asm` | The machine code the run would execute (`--flag dump-code-imports=1` adds module functions). |
| `--flag loop-vectorize=0` | Turns the loop vectorizer off, for comparison. |
| `--flag vector-width=256` / `512` | The widest vector the vectorizers build, instead of the default chosen by core (`auto`); `512` needs AVX-512 (`isa=v4`). |

A loop is most likely to widen when its body reads and writes arrays at the loop index, with
no calls that cannot be inlined, and when its arrays do not depend on one another. The
vectorizers run at `-O2` only.
