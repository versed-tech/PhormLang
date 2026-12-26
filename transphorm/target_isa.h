#pragma once

// ============================================================================
// transphorm/target_isa.h -- the x86-64 level and vector width code is built for
// ============================================================================
//
// `--flag isa=v3|v4|auto` and `--flag vector-width=256|512|auto`
// resolve ONCE per process into one TargetIsa every consumer reads (the pmod name, the
// comptime defines, the JIT's run check, the vectorizers); after that both flags are frozen,
// so an in-process override throws instead of reaching some consumers and not others.
// `isa=auto` is the host's best level (v4 where the CPU and OS give AVX-512, else v3), with
// `vector-width=auto`'s width by core. Nothing checks a forced level
// against the host (Marc, 2026-12-03: whoever overrides it knows what they are doing).

#include <cstdint>
#include <string>

struct CpuInfo;

struct TargetIsa {
    int      level      = 3;     // the psABI level: 3 or 4
    int      vectorBits = 256;   // the widest vector the vectorizers build: 256 or 512 (512 only at v4)
    uint64_t extras     = 0;     // the extras the code may use, as CpuInfo::present bits (cpuExtrasAtLevel)
};

// The flags' strings resolved against `host`: the level, the width (`auto` from
// autoVectorBits at v4, 256 at v3) and the extras (the host's that the target's level allows).
// Throws on a value neither flag accepts and on 512 below v4.
TargetIsa resolveTargetIsa(const std::string& isa, const std::string& vectorWidth, const CpuInfo& host);

// This process's TargetIsa, resolved from the flags and hostCpu() on the first call, which
// then freezes both flags.
const TargetIsa& targetIsa();

// The vector width `vector-width=auto` picks for a v4 CPU: 512 where the core runs 512-bit
// ops at full rate, 256 where it splits them or prefers 256 (the table in target_isa.cpp,
// each row with its source).
int autoVectorBits(const CpuInfo& cpu);

// The pmod name's target component (D4): nothing at v3 / 256 (the plain names), else
// "v<level>w<bits>e<extras, hex>." -- the level, the width and the extras set, so a forced
// level and a detected one with the same extras share a name.
std::string targetIsaNameComponent(const TargetIsa& isa);
