#pragma once

// Phorm functions whose clobber masks must count a write the IR does not show, shared by the
// compile-time mask tests (test_ssa_pipeline.cpp) and the run-time sentinel check
// (test_clobber_sentinel.cpp).

// A frame over a page: the JIT's stack probe ahead of its prologue writes RAX and R11.
inline constexpr const char* kClobberSrcLargeFrame = R"(
    #noinline function big(int n) -> int {
        u8<8192> buf;
        for 0..8192 : i { buf[i] = u8(i + n); }
        int s = 0;
        for 0..8192 : i { s += int(buf[i]); }
        return s;
    }
)";

// An #asm block counting down its in()-only register, which writes it.
inline constexpr const char* kClobberSrcAsmIn = R"(
    #noinline function counted(int n) -> int {
        int r = 0;
        #asm in(ecx, n), out(eax, r) {
            XOR eax, eax;
          top:
            INC eax;
            DEC ecx;
            JNZ top;
        }
        return r;
    }
)";
