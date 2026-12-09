#pragma once

// ============================================================================
// General-memory read-modify-write fusion
// ============================================================================
//
//     movsxd t, dword [B + I*s + d]      ->   add dword [B + I*s + d], K
//     add    u, t, K
//     mov    dword [B + I*s + d], u
//
// Three instructions and TWO memory accesses become one instruction and one.
// `bins[k] = bins[k] + 1` is the shape (bench/kernels/indirect_mem.phorm:
// histogram_u8), and clang compiles it to a single `inc dword ptr [mem]` where
// the unfused code pays load + add + store.
//
// pipeline.cpp's fuseSlotRmw does the SPILL-SLOT half. General memory needs no
// alias proof when the two accesses are SYNTACTICALLY the same address:
// identical base, index, scale, displacement and width name one location
// whatever it resolves to, and with the three instructions adjacent nothing can
// write between them. No alias analysis is consulted at all.
//
// The fused op is ADD_MI / SUB_MI, not ADD_MR: going through a register would
// mean materialising the constant into one, the wrong trade in the
// pressure-tight loops this fires in.
//
// EFLAGS: the ALU wrote them at i+1 and the fused op writes the same flags at i,
// computing the same value. Nothing between the three reads them, and every
// later reader sees what it saw before.
//
// WIDTH: the load and store are required to agree, and the fused op inherits it.
// A sign-extending load is fine -- only the low `size` bytes are stored back,
// and add agrees with the wide computation on exactly those bytes. That is the
// same argument fuseSlotRmw records.

#include <transphorm/cfg/analysis.h>

class MemRmwFuse : public TransformBase {
public:
    const char* name() const override { return "MemRmwFuse"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};
