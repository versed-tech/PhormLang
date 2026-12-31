#pragma once

// ============================================================================
// The vector instructions the vectorizers build: the loop vectorizer
// (loop_vectorize.cpp) and SLP (slp_vectorize.cpp) share these, so a scalar FP op
// has ONE packed form and a vector op one shape.
// ============================================================================

#include <inphorm/encoder_instruction.h>   // VReg

#include <cstdint>
#include <functional>   // emitLaneFold's combine
#include <vector>

struct Instruction;
enum class Op : uint16_t;
class VRegMinter;

// A vector op `rd = rs1 op rs2` at `size` bytes, every operand an XMM register.
Instruction vop(Op op, VReg rd, VReg rs1, VReg rs2, uint8_t size);

// A compare of two vectors at `size` bytes into mask register `kd` (VPCMP[U]D / Q, VCMPPD / PS
// into k), predicate `pred` in the imm8.
Instruction vcmpk(Op op, VReg kd, VReg a, VReg b, uint8_t size, int64_t pred);

// `scalar` (an XMM value) in every lane of `rd`, at rd's width: doubles or floats.
Instruction broadcastInto(VReg rd, VReg scalar, bool f64);

// The packed form of integer op `rr` (ADD_RR, SUB_RR, IMUL_RR, AND_RR, OR_RR, XOR_RR) over
// `laneBytes`-byte lanes (1, 2, 4 or 8). OpRegistry::NOP for another op, and for a multiply of bytes
// or qwords (AVX2 has neither).
Op packedIntOf(Op rr, int laneBytes);

// The packed compares of `laneBytes`-byte integer lanes (1, 2, 4 or 8) into a vector of masks:
// equal, and signed greater.
Op packedCmpEqOf(int laneBytes);
Op packedCmpGtOf(int laneBytes);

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

// The transpose of a square block in registers: `rows` holds VF vectors of `width` bytes (32 or
// 64) and VF lanes (f64 4 / 8, f32 8 / 16), and the result's vector j holds every row's lane j, in
// row order. In every 128-bit lane first: vunpcklp* / vunpckhp*, and for f32 vshufps 0x44 / 0xEE
// (OpenBLAS omatcopy_rt's 4x4 network). Then the 128-bit lanes: at ymm vperm2f128 0x20 / 0x31
// (f64 8 shuffles, f32 24); at zmm two rounds of vshuff64x2, 0x44 / 0xEE then 0x88 / 0xDD
// (f64 24, f32 64).
std::vector<VReg> emitTranspose(const std::vector<VReg>& rows, bool f64, uint8_t width, VRegMinter& minter,
                                std::vector<Instruction>& out);

// One vector of `width` bytes from VF scalar FP values (`lanes`, each an XMM value's low
// element), lane i from lanes[i]: pairs by vunpcklp*, f32 quads by vshufps 0x44, the 128-bit
// parts joined by vinsertf128 (ymm) or vinsertf32x4 (zmm).
VReg emitAssembleLanes(const std::vector<VReg>& lanes, bool f64, uint8_t width, VRegMinter& minter,
                       std::vector<Instruction>& out);

// Lane `lane` of vector `v` of `width` bytes (16, 32 or 64) in the low element of an XMM value
// (its 128-bit part by vextractf128 / vextractf32x4, a lane past 0 within it by vunpckhpd /
// vshufps), for a scalar store or move. `f64` is the lane size (8 bytes, else 4): the shuffles
// move bits, so an integer lane takes the same ones.
VReg emitExtractLane(VReg v, int lane, bool f64, uint8_t width, VRegMinter& minter, std::vector<Instruction>& out);

// How many instructions emitExtractLane emits for that lane: none for lane 0, one for its
// 128-bit part past the first, one for a lane past 0 within the part.
int extractLaneOps(int lane, bool f64, uint8_t width);

// The lanes of the `width`-byte vector `v` folded pairwise toward lane 0 of an xmm, as a
// reduction leaves its accumulator: a zmm's high 256 bits onto its low 256 (VEXTRACTI64X4 /
// VEXTRACTF64X4 by `isInt`), the high 128 onto the low (VEXTRACTF128), and with 4-byte lanes the
// high 64 onto the low. `combine(rd, a, b, bytes)` emits one fold's lane op into `out`. The last
// fold is the caller's (a sum's start added, a min's NaN rule): lane 0 of combine(lo, up), whose
// `up` is `lo`'s next lane brought down (VUNPCKHPD, or VSHUFPS 1 with 4-byte lanes).
struct LaneFold {
    VReg lo;
    VReg up;
};
LaneFold emitLaneFold(VReg v, uint8_t width, bool isInt, bool fourByteLanes, VRegMinter& minter,
                      std::vector<Instruction>& out, const std::function<void(VReg, VReg, VReg, uint8_t)>& combine);

// Whether packed op `packed` has a 512-bit form: its EVEX encoding (VPAND has none, its zmm
// forms are VPANDD / VPANDQ). What keeps a loop, a nest or an SLP tree at 256 bits.
bool hasZmmForm(Op packed);

// Whether `op` computes each lane from that lane of its operands alone and takes its width from
// `size`: its low half at half the size is what the whole would leave there, so a body of such ops
// runs at a narrower width as it is. No shuffle, no conversion that changes the lane size, no
// immediate that names lanes; false for an op not listed.
bool packedRunsAtHalfWidth(Op op);

// A packed bitwise op (and / or / xor): the same bits whatever the lanes hold, so it widens
// in an f64 or an f32 loop alike -- the scalar forms serve both widths (a float's sign mask
// is 32 bits, broadcast at the loop's element width).
bool packedIsLaneNeutral(Op packed);
