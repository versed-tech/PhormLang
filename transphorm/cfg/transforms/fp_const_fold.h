#pragma once

// ============================================================================
// fp_const_fold.h — fold FP-literal SSE arithmetic operands into immediates.
// ============================================================================
//
// IRGen materializes an FP literal into an XMM register via the GPR path
// `MOV_RI gpr, bits ; MOVQ_XR xmm, gpr` (a float: MOVD_XR), then uses it as a source of an SSE
// arithmetic op: `<SSE>_RR acc_new, acc_old, xmm_const`. Holding that
// constant in an XMM register across a loop is what pins the registers a
// reduction's accumulators need (the kern16+ over-spill vs clang).
//
// This pass recognizes a single-use constant source and rewrites the op to
// the `_RM` immediate form `<SSE>_RM acc_new, acc_old, imm=bits` — the
// constant rides in `imm`, costs ZERO registers (the JIT lowers it to a
// RIP-relative in-image constant `op xd, [Lc]`; the interpreter reads imm),
// and the now-dead `MOV_RI` and lift are NOPed. clang folds FP constants
// exactly this way.
//
// Commutative ADD/MUL fold a constant in either source; SUB/DIV (SD and SS) fold
// only the rs2 (subtrahend/divisor) — the constant must be the [mem] operand.
// Runs PRE-register-allocation (in SsaPipeline, before BeladySpiller) so the
// allocator never assigns the constant a register. Off-switch
// PHORM_FP_CONST_FOLD=0 (default ON). Returns the number of ops folded.

#include <transphorm/cfg/cfg.h>

#include <cstdint>


class AnalysisManager;

bool fpConstFoldEnabled();
// A constant materialized outside a loop folds into a use inside it only where that loop's
// XMM pressure exceeds the registers (fp-const-fold-pressure): otherwise the allocator keeps
// it resident, under pressure it rebuilt it on the back edge every iteration.
uint32_t foldFpConstOperands(CFG& cfg, AnalysisManager& am);

// An FP zero -- `MOV_RI gpr, 0 ; MOVQ_XR xmm, gpr` (or MOVD_XR), and a broadcast or unpack of
// zeros -- becomes the zero idiom, LLVM's V_SET0: a pure def of the register with no input,
// `XORPS_RR rd` (`VXORPS_ZERO_RR` in a function holding 32-byte values, where it must clear
// the upper half) with rs1 unset until RegRewrite names it rd. No GPR, no cross-domain move,
// and a remat root like the MOV_RI it replaces. Runs last before register allocation, after
// every pass that reads an FP constant's bits from its MOV_RI. Off-switch fp-zero-idiom.
// Returns the number of zeros made.
uint32_t fpZeroIdioms(CFG& cfg);

// Every other scalar FP constant still lifted from a GPR -- `MOV_RI gpr, bits ; MOVQ_XR xmm,
// gpr` (MOVD_XR for a float), the ones no op took as its memory operand (an FMA's second
// constant, a select's arm, a value kept across uses) -- becomes one load from the constant
// pool, VMOVSD_RC / VMOVSS_RC: a load-port uop and its own rematerialization, where the lift
// is two (one on the shuffle port), both rebuilt by the spiller every iteration. A lift a
// broadcast reads stays (the broadcast's folds read the chain). Runs after fpZeroIdioms, which
// takes the zeros. Off-switch fp-pool-loads. Returns the number of lifts made loads.
uint32_t fpPoolLoads(CFG& cfg);

// A vector of one constant rebuilt for one use (a VBROADCASTSD_RC or VBROADCASTSS_RC whose only
// reader follows it in its block, where the spiller rematerialized it) becomes that reader's
// memory operand: a 32-byte pool entry holding the broadcast's register image, read by the op
// itself (VADDPD_RC .. VPSUBQ_RC, FMA_PD_RCA / RCM, and the f32 / dword forms), LLVM's
// foldMemoryOperand on a rematerialized load. The same load, one instruction and one register
// fewer; a broadcast kept in a register for several uses, or one hoisted out of the loop that
// reads it, stays. Runs right after spilling, before colouring (fp-pool-operands). Returns the
// number folded.
uint32_t foldPoolBroadcasts(CFG& cfg);

