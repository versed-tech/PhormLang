#pragma once

// ============================================================================
// The vector instructions the vectorizers build: the loop vectorizer
// (loop_vectorize.cpp) and SLP (slp_vectorize.cpp) share these, so a scalar FP op
// has ONE packed form and a vector op one shape.
// ============================================================================

#include <inphorm/encoder_instruction.h>   // VReg

#include <cstdint>
#include <vector>

struct Instruction;
enum class Op;
class VRegMinter;

// A vector op `rd = rs1 op rs2` at `size` bytes, every operand an XMM register.
Instruction vop(Op op, VReg rd, VReg rs1, VReg rs2, uint8_t size);

// A compare of two vectors at `size` bytes into mask register `kd` (VPCMP[U]D / Q, VCMPPD / PS
// into k), predicate `pred` in the imm8.
Instruction vcmpk(Op op, VReg kd, VReg a, VReg b, uint8_t size, int64_t pred);

// `scalar` (an XMM value) in every lane of `rd`, at rd's width: doubles or floats.
Instruction broadcastInto(VReg rd, VReg scalar, bool f64);

// The packed shift by imm8 that scalar shift `scalarShift` (SHL_RI, SHR_RI or SAR_RI) is over
// `laneBytes`-byte lanes (2, 4 or 8): VPSLLW_RRI .. VPSRAD_RRI, the lane in the op and the vector
// width the instruction's `size`. OpRegistry::NOP for an arithmetic qword shift (AVX2 has none)
// or another op.
Op packedShiftImmOf(Op scalarShift, int laneBytes);

// Whether `op` is one of those packed shifts by imm8.
bool isPackedShiftImm(Op op);

// The packed integer max (`max`) or min of `laneBytes`-byte lanes (4 or 8), signed or
// `isUnsigned`: VPMAXSD .. VPMINUD, and at v4 their qword forms VPMAXSQ .. VPMINUQ (EVEX only).
// OpRegistry::NOP where the target has none: qword lanes below v4, any other lane.
Op packedMinMaxOf(int laneBytes, bool max, bool isUnsigned);

// A plain scalar FP load or store: the accesses that widen to a packed move. The other
// FP accesses are the folded load-op forms.
bool isPlainFpMove(Op op);

// The 256-bit unaligned move a plain FP access widens to.
Op packedMoveOf(Op op);

// The VEX load that reads a plain FP load's element into every lane: a uniform value
// stays out of legacy SSE inside a ymm region (the transition costs per execution).
Op broadcastLoadOf(Op op);

// The packed op a scalar FP op widens to (AVX, 256 bits), or OpRegistry::NOP. A select
// (if-conversion's compare to a mask and blend on it) widens lane for lane: the scalar
// blend already reads only the mask's sign bit.
Op packedOf(Op op);

// Whether a packed FP op's lanes are doubles (else floats). A lane-neutral op has no answer.
bool packedIsF64(Op packed);

// The transpose of a square block in registers: `rows` holds VF 256-bit vectors of VF lanes
// (f64 4, f32 8), and the result's vector j holds every row's lane j, in row order. f64:
// vunpcklpd / vunpckhpd, then vperm2f128 0x20 / 0x31 (8 shuffles); f32: vunpcklps / vunpckhps,
// vshufps 0x44 / 0xEE, vperm2f128 (24) -- OpenBLAS omatcopy_rt's 4x4-per-half network, its
// halves then exchanged.
std::vector<VReg> emitTranspose(const std::vector<VReg>& rows, bool f64, VRegMinter& minter,
                                std::vector<Instruction>& out);

// One 256-bit vector from VF scalar FP values (`lanes`, each an XMM value's low element),
// lane i from lanes[i]: pairs by vunpcklp*, f32 quads by vshufps 0x44, the halves joined by
// vinsertf128.
VReg emitAssembleLanes(const std::vector<VReg>& lanes, bool f64, VRegMinter& minter,
                       std::vector<Instruction>& out);

// Lane `lane` of 256-bit vector `v` in the low element of an XMM value (the high half by
// vextractf128, a lane past 0 within a half by vunpckhpd / vshufps), for a scalar store.
VReg emitExtractLane(VReg v, int lane, bool f64, VRegMinter& minter, std::vector<Instruction>& out);

// A packed bitwise op (and / or / xor): the same bits whatever the lanes hold, so it widens
// in an f64 or an f32 loop alike -- the scalar forms serve both widths (a float's sign mask
// is 32 bits, broadcast at the loop's element width).
bool packedIsLaneNeutral(Op packed);
