# Code quality against gcc, clang and MSVC

Phorm does not use LLVM or GCC. Its optimizer works on its own SSA form, allocates registers with
its own graph-colouring allocator, and its x86-64 encoder writes the bytes; the JIT and
ahead-of-time compilation emit the same code from the same pipeline. This page compares that code
with the three C++ compilers people use, kernel by kernel.

## How it is measured

`bench/native.phorm` runs the same kernels written twice: in Phorm (`bench/kernels/*.phorm`) and
in C++ (`bench/kernels/cpp/`), each pair doing the same work on the same data. Every kernel prints
a checksum, and a run whose Phorm and C++ checksums disagree is refused, so every row below
computed the same answer in every column. Each binary runs on one pinned core with the clock
capped; rounds alternate between the compilers, each round keeps its fastest time, and a cell is
the trimmed mean of 8 rounds.

This is a scalar comparison: it is about the code each compiler writes, not about who vectorizes.
Phorm's vectorizers are off; clang gets `-O2 -fno-vectorize -fno-slp-vectorize`, gcc
`-O2 -fno-tree-vectorize -fno-tree-slp-vectorize -funroll-loops` (gcc does not unroll a loop of
unknown trip count at `-O2` or `-O3`, which the others do), MSVC `/O2`, and every C++ build
`-fwrapv` where the compiler has it, since Phorm's integers wrap. Two differences remain and
favour different sides. The C++ builds target baseline x86-64 (no `-march=native`), while Phorm
targets the machine it runs on, so its scalar code may use FMA and BMI2. And MSVC has no switch
for its vectorizer: its column relies on a pragma per loop, which cannot reach a loop MSVC makes
itself (a recursion it turns into a loop), so a few MSVC rows are vectorized code.

| | Linux box | Windows box |
|---|---|---|
| CPU | AMD Ryzen 9 9950X, CPU 12 | Intel Core i7-12650H, CPU 2 (a performance core) |
| C++ compilers | clang 23.1.3, gcc 16.2.1 | clang 22.1.3 (Visual Studio's), gcc 16.2.0 (WinLibs), MSVC 19.51 |

Each cell below is the C++ compiler's time divided by Phorm's: above 1.00, Phorm's code is faster
by that factor; below, slower.

## Summary

Kernels where Phorm's code is more than 5% faster, more than 5% slower, and within 5%:

| | against clang | against gcc | against MSVC |
|---|---|---|---|
| Linux box, 106 kernels | 49 faster, 13 slower, 44 even | 41 faster, 22 slower, 43 even | |
| Windows box, 106 kernels | 64 faster, 5 slower, 37 even | 52 faster, 13 slower, 41 even | 70 faster, 3 slower, 33 even |

The math functions are counted apart, below: there the comparison is between libraries.

## Where Phorm is behind

Every kernel more than 10% behind any compiler, on either machine:

| kernel | machine | clang | gcc | MSVC | |
|---|---|---:|---:|---:|---|
| iter_gcd | Linux / Windows | 0.47 / 0.87 | 0.66 / 0.95 | 0.98 | Euclid's algorithm, a division per step |
| switch_const | Linux / Windows | 0.41 / 0.63 | 2.68 / 3.08 | 21.37 | clang ahead; gcc and MSVC far behind Phorm |
| count_lt_u8 | Linux | 0.69 | 1.17 | | |
| cvt_i32_f64 | Linux | 0.73 | 0.72 | | int-to-double conversions |
| cmul_aos | Linux | 0.75 | 0.77 | | complex multiply over an array of structs |
| band_ptsv | Linux | 0.77 | 0.77 | | a banded solver |
| histogram_u8 | Linux | 0.78 | 0.72 | | |
| callpress_norec | Linux | 1.17 | 0.79 | | |
| tree_sum_ptr | Linux | 0.95 | 0.81 | | |
| band_gbtrf | Linux / Windows | 0.91 / 1.04 | 0.86 / 0.80 | 0.98 | |
| gemv_row | Windows | 0.85 | 0.84 | 0.86 | |
| matmul_naive | Linux | 0.85 | 0.98 | | |
| state_machine, utf8_validate_ascii, memchr_short, clamp_loop, filter_compact | Linux | 0.95-1.18 | 0.67-0.89 | | gcc ahead |
| tre_walk | Windows | 1.15 | 0.95 | 0.46 | MSVC vectorized it (above) |
| strfind_invariant, tre_fp | both | 1.61-7.36 | 0.00-0.03 | 1.45-4.09 | gcc proved the work away; the row measures that |

## Math functions

The math rows compare Phorm's `math` module, written in Phorm, against each platform's C library
called from C++: glibc on Linux, Windows' UCRT for all three compilers on Windows. They measure the
library as much as the compiler, and are counted apart. Phorm's is faster on 35 of 38 functions
against clang and gcc on Windows (36 against MSVC), and on 26 of 38 against clang and gcc on Linux. The full rows are
in the tables below.

## Every kernel

Kernels whose Phorm time is under 1 us are left out: at that scale the timer, not the code, is
measured.

<details><summary>Linux box: every kernel</summary>

| kernel | Phorm (us) | clang | gcc |
|---|---:|---:|---:|
| abs_diff_sum | 115.8 | 1.21 | 0.95 |
| aos_dot | 26.1 | 1.20 | 0.99 |
| atax | 68.7 | 0.99 | 0.98 |
| atoi_loop | 437.8 | 2.61 | 2.39 |
| band_gbsv | 6377.7 | 0.95 | 0.91 |
| band_gbtrf | 3261.9 | 0.91 | 0.86 |
| band_gtsv | 18810.8 | 1.04 | 1.04 |
| band_ptsv | 17492.2 | 0.77 | 0.77 |
| band_ptsv_batch | 744.7 | 1.14 | 1.13 |
| binary_search | 2191.9 | 2.14 | 2.09 |
| bswap_buffer | 27.5 | 1.17 | 1.03 |
| call_overhead | 6706.3 | 1.00 | 1.00 |
| callpress | 23780.9 | 1.19 | 0.91 |
| callpress_norec | 22021.2 | 1.17 | 0.79 |
| clamp_loop | 216.1 | 0.95 | 0.87 |
| cmul_aos | 87.3 | 0.75 | 0.77 |
| conv1d | 24.6 | 1.00 | 1.00 |
| count_if | 71.0 | 1.23 | 1.24 |
| count_lt_u8 | 75.9 | 0.69 | 1.17 |
| countdown_iv | 51.8 | 1.08 | 1.34 |
| counting_sort_u8 | 247.1 | 0.91 | 0.90 |
| csv_split_count | 441.4 | 1.09 | 0.93 |
| cvt_i32_f64 | 22.8 | 0.73 | 0.72 |
| dot | 52.8 | 1.00 | 1.00 |
| early_exit_scan | 12.0 | 2.31 | 1.47 |
| fib_rec | 313.2 | 7.32 | 3.00 |
| filter_compact | 1205.4 | 0.97 | 0.89 |
| fmax_f64 | 174.5 | 1.00 | 1.00 |
| gather_sum | 17.2 | 1.58 | 1.58 |
| gemv_col | 12.2 | 1.01 | 1.04 |
| gemv_row | 12.0 | 1.00 | 1.00 |
| geom_series | 259.7 | 0.99 | 0.99 |
| ger | 12.7 | 1.00 | 1.00 |
| gesummv | 197.9 | 0.98 | 0.99 |
| heapsort_iter | 10572.7 | 0.96 | 1.98 |
| histogram_u8 | 29.8 | 0.78 | 0.72 |
| hmap_mixed | 974.4 | 1.03 | 1.00 |
| hmap_u_mixed | 891.2 | 1.00 | 0.96 |
| inline_leaves | 9231.2 | 1.13 | 0.98 |
| insertion_sort | 3664.1 | 1.09 | 1.10 |
| int_alu_mix | 30887.5 | 4.18 | 0.92 |
| interp_dispatch | 3292.2 | 2.03 | 1.25 |
| isum_i32 | 10.9 | 1.95 | 1.98 |
| isum_i64 | 10.8 | 1.97 | 1.98 |
| iter_gcd | 355.4 | 0.47 | 0.66 |
| iter_sum_n | 2.1 | 2.43 | 45.03 |
| line_hash | 224.5 | 1.11 | 0.99 |
| list_sum | 55.0 | 1.00 | 1.00 |
| many_leaves | 546.4 | 1.06 | 1.00 |
| matmul_arr | 102.1 | 1.02 | 1.04 |
| matmul_inter_unroll4 | 51192.5 | 1.23 | 1.20 |
| matmul_interchange | 45539.3 | 2.04 | 1.30 |
| matmul_naive | 378120.0 | 0.85 | 0.98 |
| matmul_tiled | 47990.3 | 1.33 | 1.18 |
| matmul_tiled64 | 48099.2 | 1.01 | 1.02 |
| matmul_tiled_unroll4 | 49126.6 | 1.50 | 1.25 |
| memchr_scalar | 11.6 | 2.41 | 1.48 |
| memchr_short | 251.1 | 1.18 | 0.67 |
| memcpy_loop | 49.8 | 1.05 | 0.94 |
| memset_loop | 5.6 | 7.86 | 7.85 |
| merge_pass | 583.3 | 0.99 | 0.98 |
| mm4x4 | 91.2 | 1.05 | 1.18 |
| mul_high_pattern | 81.6 | 1.00 | 1.15 |
| mutual_even_odd | 6.0 | 7.88 | 3.30 |
| nested_fp | 22597.2 | 0.96 | 0.97 |
| nested_rt | 538.3 | 0.93 | 1.24 |
| opaque_div | 131.5 | 1.00 | 1.00 |
| ordered_fp_sum | 86.4 | 1.00 | 0.99 |
| pack_bytes | 15.5 | 2.02 | 1.93 |
| poly_eval_iter | 38.3 | 1.28 | 1.48 |
| prefix_sum | 27.2 | 1.00 | 1.00 |
| qsort_int | 15669.4 | 0.97 | 0.95 |
| saxpy | 28.0 | 0.99 | 1.04 |
| saxpy_f32 | 22.4 | 0.98 | 1.04 |
| scatter_add | 26.8 | 1.00 | 1.01 |
| sdiv_const | 217.6 | 1.21 | 0.99 |
| select_f64 | 21.8 | 1.67 | 2.07 |
| sha1 | 2029.9 | 1.63 | 1.37 |
| shuffle | 6696.9 | 1.00 | 1.00 |
| slen_call_short | 345.1 | 1.00 | 1.01 |
| soa_dot | 27.7 | 0.98 | 0.92 |
| sparse_spmv | 211.9 | 0.98 | 1.03 |
| state_machine | 818.0 | 1.03 | 0.84 |
| stencil_1d | 13.9 | 1.26 | 1.16 |
| strfind | 20515.9 | 1.63 | 1.90 |
| strfind_deep | 12439.0 | 2.01 | 1.82 |
| strfind_invariant | 20223.1 | 1.63 | 0.00 |
| strided_sum | 21.8 | 1.99 | 2.00 |
| strlen_scalar | 27.9 | 1.97 | 1.01 |
| strlen_short | 233.5 | 1.19 | 1.18 |
| switch_const | 477.5 | 0.41 | 2.68 |
| switch_work | 7205.9 | 1.18 | 1.21 |
| transpose | 12.3 | 1.00 | 1.00 |
| tre_escape | 17.4 | 7.77 | 2.77 |
| tre_fact | 61.2 | 1.00 | 0.97 |
| tre_fp | 11.6 | 7.36 | 0.03 |
| tre_gcd | 263.3 | 0.99 | 0.99 |
| tre_horner | 19.3 | 6.96 | 1.12 |
| tre_sub | 11.4 | 7.55 | 2.40 |
| tre_walk | 11.8 | 1.00 | 0.99 |
| tree_sum_ptr | 851.4 | 0.95 | 0.81 |
| triangular_nest | 41.5 | 0.92 | 52.76 |
| unpack_bytes | 16.2 | 1.92 | 1.93 |
| utf8_validate_ascii | 647.1 | 1.02 | 0.84 |
| volatile_acc | 87.4 | 1.00 | 1.00 |
| ws_skip | 1226.1 | 0.93 | 1.02 |

</details>

<details><summary>Windows box: every kernel</summary>

| kernel | Phorm (us) | clang | gcc | MSVC |
|---|---:|---:|---:|---:|
| abs_diff_sum | 174.2 | 1.06 | 0.95 | 1.28 |
| aos_dot | 61.0 | 1.04 | 1.05 | 0.98 |
| atax | 103.5 | 1.03 | 1.02 | 1.05 |
| atoi_loop | 606.3 | 2.41 | 2.36 | 2.86 |
| band_gbsv | 7996.0 | 1.09 | 0.93 | 1.03 |
| band_gbtrf | 4589.5 | 1.04 | 0.80 | 0.98 |
| band_gtsv | 23005.3 | 1.11 | 1.12 | 1.04 |
| band_ptsv | 19313.1 | 0.97 | 0.99 | 1.04 |
| band_ptsv_batch | 1394.5 | 0.94 | 0.93 | 0.98 |
| binary_search | 2767.3 | 2.24 | 2.22 | 0.97 |
| bswap_buffer | 37.4 | 1.00 | 1.00 | 1.40 |
| call_overhead | 2283.3 | 1.00 | 4.25 | 1.00 |
| callpress | 29996.3 | 1.17 | 0.98 | 1.19 |
| callpress_norec | 23889.1 | 1.31 | 0.95 | 1.15 |
| clamp_loop | 176.7 | 1.13 | 1.08 | 1.56 |
| cmul_aos | 90.3 | 1.20 | 1.11 | 1.13 |
| conv1d | 34.8 | 1.38 | 1.26 | 1.29 |
| count_if | 93.8 | 1.28 | 1.28 | 2.55 |
| count_lt_u8 | 105.3 | 0.99 | 1.13 | 2.27 |
| countdown_iv | 89.8 | 1.00 | 1.36 | 1.00 |
| counting_sort_u8 | 414.1 | 1.03 | 1.07 | 1.13 |
| csv_split_count | 604.9 | 1.18 | 1.09 | 1.48 |
| cvt_i32_f64 | 32.3 | 0.93 | 0.93 | 0.94 |
| dot | 73.2 | 0.99 | 0.99 | 0.99 |
| early_exit_scan | 21.4 | 1.75 | 1.00 | 1.76 |
| fib_rec | 658.6 | 6.17 | 2.81 | 8.91 |
| filter_compact | 1498.2 | 0.95 | 0.95 | 1.15 |
| fmax_f64 | 477.3 | 1.00 | 1.00 | 1.00 |
| gather_sum | 26.1 | 1.42 | 1.42 | 1.40 |
| gemv_col | 14.8 | 1.21 | 1.10 | 1.14 |
| gemv_row | 19.8 | 0.85 | 0.84 | 0.86 |
| geom_series | 348.5 | 1.00 | 1.00 | 1.00 |
| ger | 17.1 | 1.21 | 1.16 | 1.20 |
| gesummv | 222.4 | 0.96 | 0.98 | 0.98 |
| heapsort_iter | 11596.3 | 2.29 | 2.41 | 1.19 |
| histogram_u8 | 36.0 | 1.03 | 1.05 | 1.30 |
| hmap_mixed | 1613.9 | 0.98 | 1.00 | 0.95 |
| hmap_u_mixed | 1457.4 | 1.02 | 1.00 | 0.98 |
| inline_leaves | 11663.1 | 1.37 | 1.07 | 2.27 |
| insertion_sort | 5248.9 | 1.14 | 1.15 | 1.01 |
| int_alu_mix | 50883.9 | 3.21 | 0.95 | 3.35 |
| interp_dispatch | 4409.8 | 1.98 | 1.26 | 1.83 |
| isum_i32 | 14.9 | 1.96 | 2.01 | 1.02 |
| isum_i64 | 14.8 | 1.96 | 1.96 | 1.02 |
| iter_gcd | 610.5 | 0.87 | 0.95 | 0.98 |
| iter_sum_n | 2.0 | 2.40 | 48.90 | 427.52 |
| line_hash | 321.5 | 1.10 | 0.98 | 1.25 |
| list_sum | 93.8 | 1.00 | 1.00 | 1.00 |
| many_leaves | 801.5 | 1.09 | 1.00 | 1.09 |
| matmul_arr | 119.7 | 1.78 | 1.15 | 1.40 |
| matmul_inter_unroll4 | 69063.2 | 1.39 | 1.56 | 1.23 |
| matmul_interchange | 65764.3 | 2.02 | 1.66 | 1.27 |
| matmul_naive | 532068.0 | 1.07 | 1.06 | 1.07 |
| matmul_tiled | 72347.9 | 1.50 | 1.52 | 1.28 |
| matmul_tiled64 | 72633.2 | 1.21 | 1.16 | 1.21 |
| matmul_tiled_unroll4 | 77237.8 | 1.51 | 1.47 | 1.19 |
| memchr_scalar | 23.2 | 1.62 | 0.93 | 1.63 |
| memchr_short | 354.4 | 1.62 | 0.91 | 1.92 |
| memcpy_loop | 68.3 | 1.03 | 0.96 | 2.72 |
| memset_loop | 7.7 | 7.83 | 7.80 | 1.02 |
| merge_pass | 833.0 | 1.21 | 0.93 | 0.98 |
| mm4x4 | 96.5 | 1.28 | 1.24 | 1.27 |
| mul_high_pattern | 135.2 | 1.14 | 1.08 | 1.17 |
| mutual_even_odd | 12.6 | 5.00 | 3.48 | 6.35 |
| nested_fp | 26436.2 | 0.96 | 0.97 | 0.98 |
| nested_rt | 506.2 | 1.96 | 1.80 | 3.18 |
| opaque_div | 179.1 | 1.00 | 1.00 | 1.00 |
| ordered_fp_sum | 117.3 | 1.00 | 1.00 | 1.00 |
| pack_bytes | 22.2 | 2.37 | 1.74 | 5.57 |
| poly_eval_iter | 53.8 | 1.05 | 1.42 | 1.60 |
| prefix_sum | 37.5 | 0.99 | 0.99 | 6.63 |
| qsort_int | 19915.3 | 0.99 | 1.02 | 1.10 |
| saxpy | 30.0 | 1.35 | 1.23 | 1.29 |
| saxpy_f32 | 30.4 | 0.99 | 0.93 | 0.98 |
| scatter_add | 37.9 | 1.00 | 1.00 | 1.24 |
| sdiv_const | 280.1 | 1.10 | 0.93 | 1.37 |
| select_f64 | 51.4 | 1.01 | 1.17 | 1.06 |
| sha1 | 3310.0 | 1.29 | 1.17 | 1.17 |
| shuffle | 9133.3 | 1.00 | 1.00 | 2.53 |
| slen_call_short | 579.4 | 1.13 | 1.00 | 0.98 |
| soa_dot | 56.1 | 1.00 | 1.00 | 1.00 |
| sparse_spmv | 273.6 | 1.18 | 1.37 | 1.16 |
| state_machine | 956.6 | 1.27 | 0.98 | 1.44 |
| stencil_1d | 18.8 | 1.00 | 1.00 | 1.59 |
| strfind | 37538.4 | 1.61 | 1.09 | 1.04 |
| strfind_deep | 20890.7 | 2.34 | 1.45 | 1.66 |
| strfind_invariant | 37520.4 | 1.61 | 0.00 | 1.45 |
| strided_sum | 39.4 | 1.52 | 1.51 | 1.79 |
| strlen_scalar | 63.6 | 1.33 | 1.00 | 1.00 |
| strlen_short | 493.1 | 1.23 | 0.96 | 0.99 |
| switch_const | 569.5 | 0.63 | 3.08 | 21.37 |
| switch_work | 10055.9 | 1.04 | 1.09 | 1.25 |
| transpose | 40.3 | 1.32 | 1.32 | 1.31 |
| tre_escape | 61.6 | 13.00 | 3.36 | 13.57 |
| tre_fact | 79.7 | 1.00 | 0.99 | 10.45 |
| tre_fp | 27.7 | 6.09 | 0.03 | 4.09 |
| tre_gcd | 447.2 | 1.00 | 0.99 | 1.08 |
| tre_horner | 32.0 | 25.27 | 1.78 | 25.14 |
| tre_sub | 25.0 | 4.80 | 1.86 | 4.56 |
| tre_walk | 16.4 | 1.15 | 0.95 | 0.46 |
| tree_sum_ptr | 1201.4 | 1.01 | 0.92 | 1.10 |
| triangular_nest | 46.5 | 1.20 | 64.16 | 104.36 |
| unpack_bytes | 22.2 | 2.18 | 1.73 | 4.35 |
| utf8_validate_ascii | 977.7 | 1.11 | 0.98 | 1.02 |
| volatile_acc | 119.3 | 1.00 | 1.02 | 1.38 |
| ws_skip | 1673.8 | 0.98 | 1.04 | 1.12 |

</details>

<details><summary>Linux box: math functions (Phorm's math against glibc)</summary>

| function | Phorm (us) | clang | gcc |
|---|---:|---:|---:|
| acos_f32 | 313.3 | 1.35 | 1.25 |
| acos_f64 | 385.5 | 0.81 | 0.82 |
| asin_f32 | 299.6 | 1.42 | 1.33 |
| asin_f64 | 413.1 | 0.80 | 0.78 |
| atan2_f32 | 281.1 | 2.41 | 2.41 |
| atan2_f64 | 643.4 | 1.77 | 1.69 |
| atan_f32 | 349.9 | 1.23 | 1.21 |
| atan_f64 | 327.6 | 2.03 | 2.02 |
| cos_f32 | 380.8 | 0.54 | 0.54 |
| cos_f64 | 293.8 | 2.53 | 2.52 |
| cosh_f32 | 294.4 | 1.20 | 1.11 |
| cosh_f64 | 294.3 | 1.62 | 1.62 |
| erf_f32 | 432.7 | 0.73 | 0.70 |
| erf_f64 | 596.7 | 3.41 | 3.37 |
| erfc_f32 | 590.1 | 1.26 | 1.20 |
| erfc_f64 | 1166.4 | 3.76 | 3.60 |
| exp_f32 | 126.4 | 1.43 | 1.44 |
| exp_f64 | 125.1 | 2.05 | 1.98 |
| expm1_f32 | 263.4 | 1.21 | 1.13 |
| expm1_f64 | 232.8 | 1.99 | 1.88 |
| fmod_f32 | 149.7 | 1.98 | 2.96 |
| fmod_f64 | 125.1 | 2.40 | 3.54 |
| log10_f32 | 155.0 | 1.34 | 1.31 |
| log10_f64 | 281.5 | 1.98 | 1.75 |
| log1p_f32 | 331.5 | 0.89 | 0.89 |
| log1p_f64 | 381.8 | 0.96 | 0.94 |
| log_f32 | 165.6 | 1.10 | 1.10 |
| log_f64 | 219.6 | 1.03 | 0.93 |
| pow_f32 | 661.3 | 0.43 | 0.43 |
| pow_f64 | 658.8 | 1.07 | 1.06 |
| sin_f32 | 528.2 | 0.37 | 0.37 |
| sin_f64 | 271.2 | 2.70 | 2.69 |
| sinh_f32 | 374.0 | 0.93 | 0.87 |
| sinh_f64 | 368.6 | 1.37 | 1.37 |
| tan_f32 | 602.4 | 0.67 | 0.66 |
| tan_f64 | 434.2 | 1.75 | 1.75 |
| tanh_f32 | 553.6 | 0.51 | 0.51 |
| tanh_f64 | 448.6 | 1.26 | 1.26 |

</details>

<details><summary>Windows box: math functions (Phorm's math against the UCRT)</summary>

| function | Phorm (us) | clang | gcc | MSVC |
|---|---:|---:|---:|---:|
| acos_f32 | 404.1 | 2.22 | 1.45 | 2.65 |
| acos_f64 | 503.8 | 1.87 | 1.19 | 1.77 |
| asin_f32 | 420.7 | 1.96 | 1.52 | 2.55 |
| asin_f64 | 546.6 | 2.07 | 1.14 | 1.70 |
| atan2_f32 | 457.3 | 2.63 | 1.63 | 2.78 |
| atan2_f64 | 886.5 | 1.64 | 1.10 | 1.77 |
| atan_f32 | 537.4 | 1.29 | 1.29 | 1.30 |
| atan_f64 | 405.8 | 1.39 | 1.54 | 1.44 |
| cos_f32 | 506.4 | 1.13 | 1.29 | 1.73 |
| cos_f64 | 382.3 | 1.90 | 1.87 | 2.20 |
| cosh_f32 | 448.2 | 1.61 | 1.56 | 2.02 |
| cosh_f64 | 408.2 | 1.86 | 1.53 | 2.10 |
| erf_f32 | 633.2 | 1.25 | 1.13 | 1.30 |
| erf_f64 | 819.1 | 1.22 | 1.55 | 1.43 |
| erfc_f32 | 871.2 | 2.33 | 2.13 | 2.27 |
| erfc_f64 | 1555.8 | 1.36 | 1.52 | 1.38 |
| exp_f32 | 242.4 | 1.13 | 1.19 | 1.16 |
| exp_f64 | 202.6 | 2.09 | 2.07 | 2.15 |
| expm1_f32 | 457.8 | 1.75 | 1.36 | 1.68 |
| expm1_f64 | 347.6 | 2.79 | 2.12 | 2.70 |
| fmod_f32 | 298.8 | 2.71 | 3.02 | 2.74 |
| fmod_f64 | 224.2 | 1.87 | 4.02 | 1.90 |
| log10_f32 | 260.4 | 1.22 | 1.23 | 1.24 |
| log10_f64 | 389.8 | 1.08 | 1.07 | 1.09 |
| log1p_f32 | 500.5 | 1.33 | 1.04 | 1.34 |
| log1p_f64 | 577.4 | 1.38 | 1.14 | 1.40 |
| log_f32 | 241.9 | 1.29 | 1.28 | 1.30 |
| log_f64 | 315.4 | 1.30 | 1.30 | 1.32 |
| pow_f32 | 891.4 | 0.85 | 0.86 | 0.87 |
| pow_f64 | 975.4 | 1.09 | 1.36 | 1.09 |
| sin_f32 | 562.0 | 1.07 | 1.17 | 1.47 |
| sin_f64 | 380.0 | 1.84 | 2.03 | 2.09 |
| sinh_f32 | 566.4 | 1.35 | 1.38 | 1.60 |
| sinh_f64 | 538.0 | 1.47 | 1.44 | 1.69 |
| tan_f32 | 706.1 | 0.78 | 0.81 | 1.04 |
| tan_f64 | 566.5 | 1.28 | 1.31 | 1.53 |
| tanh_f32 | 795.9 | 1.03 | 1.15 | 1.08 |
| tanh_f64 | 712.4 | 1.24 | 1.38 | 1.31 |

</details>

## Seeing what the compilers did

| | |
|---|---|
| `phorm bench/native.phorm --rounds 8 --affinity HEX` | The tables above (`--kernels a,b` for a subset, `--vectorize` for every compiler's vectorizers on). |
| `phorm bench/codegen_compare.phorm` | Phorm's listing of a kernel beside clang's or gcc's, aligned. |
| `phorm -O2 --flag dump-code=asm file.phorm` | The machine code a program compiles to. |
| `bench/README.md` | How to read these numbers, and the traps. |
