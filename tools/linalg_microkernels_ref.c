/* Reference C for the linalg accumulator microkernels — the exact
 * shape of bench/micro/bench_linalg_microkernels.phorm, so godbolt asm
 * is an apples-to-apples REGISTER-ALLOCATION yardstick for Phorm's
 * JIT.
 *
 * Each kernel keeps N double accumulators loop-carried via a DISTINCT
 * per-accumulator recurrence:
 *
 *     a_i = a_i * C_i + x ,   x = (double)k ,   C_i = 0.50 + i*0.01
 *
 * Distinct C_i ⇒ distinct trajectories ⇒ no compiler can prove the
 * accumulators equal and CSE/collapse them (an `a_i += x` form is
 * degenerate: gcc folds it to one accumulator). A
 * data-dependent FP recurrence is not closed-formed /
 * strength-reduced / reduction-vectorized by any compiler, so this
 * isolates register allocation under genuine N-wide loop-carried
 * pressure with NO `volatile` (volatile would force memory
 * residency and destroy the measurement).
 *
 * Still compile SCALAR (these are scalar recurrences; flags are
 * belt-and-suspenders — see fetch_godbolt_linalg.py):
 *   gcc  : -O2 -fno-tree-vectorize -fno-tree-slp-vectorize
 *          -ffp-contract=off
 *   clang: -O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off
 *   msvc : /O2 /fp:strict
 */

double kern4(int n) {
    double a0=0,a1=0,a2=0,a3=0;
    for (int k=0;k<n;k++){ double x=(double)k;
        a0=a0*0.50+x; a1=a1*0.51+x; a2=a2*0.52+x; a3=a3*0.53+x; }
    return a0+a1+a2+a3;
}

double kern8(int n) {
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for (int k=0;k<n;k++){ double x=(double)k;
        a0=a0*0.50+x; a1=a1*0.51+x; a2=a2*0.52+x; a3=a3*0.53+x;
        a4=a4*0.54+x; a5=a5*0.55+x; a6=a6*0.56+x; a7=a7*0.57+x; }
    return a0+a1+a2+a3+a4+a5+a6+a7;
}

double kern12(int n) {
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,
           a8=0,a9=0,a10=0,a11=0;
    for (int k=0;k<n;k++){ double x=(double)k;
        a0=a0*0.50+x; a1=a1*0.51+x; a2=a2*0.52+x; a3=a3*0.53+x;
        a4=a4*0.54+x; a5=a5*0.55+x; a6=a6*0.56+x; a7=a7*0.57+x;
        a8=a8*0.58+x; a9=a9*0.59+x; a10=a10*0.60+x; a11=a11*0.61+x; }
    return a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10+a11;
}

double kern16(int n) {
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,
           a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;
    for (int k=0;k<n;k++){ double x=(double)k;
        a0=a0*0.50+x; a1=a1*0.51+x; a2=a2*0.52+x; a3=a3*0.53+x;
        a4=a4*0.54+x; a5=a5*0.55+x; a6=a6*0.56+x; a7=a7*0.57+x;
        a8=a8*0.58+x; a9=a9*0.59+x; a10=a10*0.60+x; a11=a11*0.61+x;
        a12=a12*0.62+x; a13=a13*0.63+x; a14=a14*0.64+x;
        a15=a15*0.65+x; }
    return a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10+a11+a12+a13+a14+a15;
}

double kern24(int n) {
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,
           a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0,
           a16=0,a17=0,a18=0,a19=0,a20=0,a21=0,a22=0,a23=0;
    for (int k=0;k<n;k++){ double x=(double)k;
        a0=a0*0.50+x; a1=a1*0.51+x; a2=a2*0.52+x; a3=a3*0.53+x;
        a4=a4*0.54+x; a5=a5*0.55+x; a6=a6*0.56+x; a7=a7*0.57+x;
        a8=a8*0.58+x; a9=a9*0.59+x; a10=a10*0.60+x; a11=a11*0.61+x;
        a12=a12*0.62+x; a13=a13*0.63+x; a14=a14*0.64+x; a15=a15*0.65+x;
        a16=a16*0.66+x; a17=a17*0.67+x; a18=a18*0.68+x; a19=a19*0.69+x;
        a20=a20*0.70+x; a21=a21*0.71+x; a22=a22*0.72+x;
        a23=a23*0.73+x; }
    return a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10+a11
         + a12+a13+a14+a15+a16+a17+a18+a19+a20+a21+a22+a23;
}

double kern32(int n) {
    double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,
           a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0,
           a16=0,a17=0,a18=0,a19=0,a20=0,a21=0,a22=0,a23=0,
           a24=0,a25=0,a26=0,a27=0,a28=0,a29=0,a30=0,a31=0;
    for (int k=0;k<n;k++){ double x=(double)k;
        a0=a0*0.50+x; a1=a1*0.51+x; a2=a2*0.52+x; a3=a3*0.53+x;
        a4=a4*0.54+x; a5=a5*0.55+x; a6=a6*0.56+x; a7=a7*0.57+x;
        a8=a8*0.58+x; a9=a9*0.59+x; a10=a10*0.60+x; a11=a11*0.61+x;
        a12=a12*0.62+x; a13=a13*0.63+x; a14=a14*0.64+x; a15=a15*0.65+x;
        a16=a16*0.66+x; a17=a17*0.67+x; a18=a18*0.68+x; a19=a19*0.69+x;
        a20=a20*0.70+x; a21=a21*0.71+x; a22=a22*0.72+x; a23=a23*0.73+x;
        a24=a24*0.74+x; a25=a25*0.75+x; a26=a26*0.76+x; a27=a27*0.77+x;
        a28=a28*0.78+x; a29=a29*0.79+x; a30=a30*0.80+x;
        a31=a31*0.81+x; }
    return a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10+a11+a12+a13+a14+a15
         + a16+a17+a18+a19+a20+a21+a22+a23+a24+a25+a26+a27+a28+a29
         + a30+a31;
}
