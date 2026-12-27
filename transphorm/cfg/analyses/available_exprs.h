#pragma once

// ============================================================================
// Available Expressions Analysis for IRGen2 Register-Based IR
// ============================================================================
//
// Determines which expressions have been computed and are still valid
// at each program point. Uses forward dataflow with intersection.
//
// An expression is available at a point if:
// 1. It has been computed on ALL paths leading to that point
// 2. None of its operands have been redefined since
//
// Equations:
//   availIn[B] = Intersection(availOut[P]) for all predecessors P
//   availOut[B] = gen[B] | (availIn[B] - kill[B])
//
// Answers: availableAtEntry (availIn), killedInBlock (kill)
//
// Dependencies: ReachabilityAnalysis

#include <inphorm/vreg_map.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/bit_matrix.h>
#include <transphorm/cfg/cfg.h>

#include <vector>
#include <unordered_map>


// One integer instruction that costs no more than a register move: recomputing its value
// is as good as keeping it.
bool isCheapAsAMove(const Instruction& in);

// Represents an expression that can be available. Keyed on EVERYTHING that
// affects the computed value: op + up to two register operands + immediate +
// displacement + operand size + the value-affecting flags. Every field is
// load-bearing, so pure ops of ANY arity value-number correctly AND soundly:
//   - imm distinguishes `SHL_RI v,2` from `SHL_RI v,3`;
//   - disp distinguishes `LEA [A]` from `LEA [B]`;
//   - size distinguishes a 4-byte from an 8-byte result of the same op;
//   - flags distinguish e.g. a sign- from a zero-extend, or an FP- from a
//     GP-class result (MOVX / CVT variants share an op enum but carry the
//     width/signedness/class in size+flags). Omitting size/flags collides these
//     and CSE would merge two DIFFERENT values -> miscompile. Over-including is
//     at worst a missed CSE, never wrong, so the whole flags word is keyed.
struct Expression {
    size_t exprId;          // Unique ID for this expression
    Op op;                  // Operation type
    VReg leftOperand;       // Left operand register (NO_REG if none)
    VReg rightOperand;      // Right operand register (NO_REG for unary/nullary)
    int64_t imm;            // immediate (SHL_RI count, ADD_RI addend, ...); 0 if none
    int64_t disp;           // displacement (LEA / rip-relative address); 0 if none
    int8_t  scale;          // SIB index scale (LEA `[base + index*scale]`); 0 if none.
                            // MUST be keyed: the scaled-LEA strength reduction
                            // lowers x*3 / x*5 / x*9 to `lea rd,[x + x*2|4|8]`,
                            // three expressions identical in op/operands/imm/disp
                            // and differing ONLY here. Omitting it merges them,
                            // so `a*5` and `a*9` both silently become `a*3`.
    uint8_t size;           // operand/result size in bytes (1/2/4/8)
    uint32_t flags;         // value-affecting instruction flags (sign/zero-ext, FP class, ...)
    CFGBlock* block;        // Block where first computed
    size_t instrIndex;      // Instruction index
    VReg resultReg;         // Result register

    bool operator==(const Expression& other) const {
        return op == other.op &&
               leftOperand == other.leftOperand &&
               rightOperand == other.rightOperand &&
               imm == other.imm &&
               disp == other.disp &&
               scale == other.scale &&
               size == other.size &&
               flags == other.flags;
    }
};

struct ExpressionHash {
    size_t operator()(const Expression& e) const {
        size_t h = static_cast<size_t>(e.op);
        h ^= std::hash<uint8_t>()(e.size) << 6;
        h ^= std::hash<uint32_t>()(e.flags) << 7;
        h ^= std::hash<VReg>()(e.leftOperand) << 1;
        h ^= std::hash<VReg>()(e.rightOperand) << 2;
        h ^= std::hash<int64_t>()(e.imm) << 3;
        h ^= std::hash<int64_t>()(e.disp) << 5;
        h ^= std::hash<int8_t>()(e.scale) << 4;
        return h;
    }
};

class AvailableExprsAnalysis : public Analysis<void> {
public:
    const char* name() const override { return "AvailableExprs"; }

    static std::vector<DependencyRunner> dependencies();

    void run(CFG& cfg, AnalysisManager& am) override;

    const std::vector<Expression>& expressions() const { return allExprs_; }

    const Expression* getExpression(size_t exprId) const {
        if (exprId < allExprs_.size()) return &allExprs_[exprId];
        return nullptr;
    }

    const Expression* findExpression(Op op, VReg left, VReg right,
                                     int64_t imm, int64_t disp, int8_t scale,
                                     uint8_t size, uint32_t flags) const {
        Expression key{0, op, left, right, imm, disp, scale, size, flags, nullptr, 0, NO_REG};
        auto it = exprToId_.find(key);
        if (it != exprToId_.end()) return &allExprs_[it->second];
        return nullptr;
    }

    // Canonical CSE value-numbering key for an instruction. Returns true and
    // fills (op,left,right,imm,disp,scale,size,flags) iff `instr` is a PURE op that
    // defines a register and has 0, 1, or 2 register operands (arity > 2 is not
    // value-numbered). Nullary/unary ops carry NO_REG in the empty slots; every
    // key field comes straight off the instruction so immediate/displacement/
    // width/sign/class variants stay DISTINCT. Shared by collectExpressions,
    // computeGenKill, and CSE so the three never disagree on what is eligible.
    // (The extra "def is a virtual reg" guard that CSE needs is applied by CSE.)
    static bool exprKey(const Instruction& instr, const Function& fn, Op& op, VReg& left,
                        VReg& right, int64_t& imm, int64_t& disp, int8_t& scale,
                        uint8_t& size, uint32_t& flags);

    // Is the expression available at the block's entry? The block is one run() saw.
    bool availableAtEntry(const CFGBlock* block, size_t exprId) const;

    std::vector<const Expression*> getAvailableAtEntry(const CFGBlock* block) const {
        std::vector<const Expression*> result;
        for (size_t i = 0; i < allExprs_.size(); ++i) {
            if (availableAtEntry(block, i)) {
                result.push_back(&allExprs_[i]);
            }
        }
        return result;
    }

    // The expressions some instruction of the block kills, as run() found them.
    // PUBLIC because CSE needs the kill set, and needs THIS one.
    //
    // Availability says an expression's VALUE is computed on every path reaching
    // a block. It does not say WHICH REGISTER holds it, and CSE hands out one
    // register -- so CSE separately has to know whether the def it recorded still
    // holds the current value there, which is exactly "was this expression killed
    // between that def and here". Deriving that from operand defs inside CSE
    // would be a second answer to a question this routine already answers, and
    // the two would drift apart; the note on exprKey above exists for the same
    // reason.
    BitVectorView killedInBlock(const CFGBlock* block) const;

    // The kill rule itself, per INSTRUCTION: an expression dies when an
    // instruction defines a register it reads. computeGenKill builds its block
    // kill sets from this, and CSE asks it directly to place a kill relative to
    // a particular def -- gcse.cc's COMP ("computed, and would hold the same
    // value if moved to the end of the block") is a property of an OCCURRENCE,
    // so it cannot be read off a block-level kill bit. Extracted rather than
    // re-derived, for the reason the paragraph above already gives.
    bool killsExpr(const Instruction& instr, size_t exprId) const;

    // The ids of every expression naming `v` as an operand -- the CANDIDATES a def
    // of `v` might kill. Empty when `v` names none.
    //
    // Exposed so CSE's per-instruction kill sweep asks this index instead of
    // walking its entire live expression->register map at every defining
    // instruction -- the same O(instructions x expressions) shape the index
    // removes from computeGenKill. One index, two consumers, one authority.
    const std::vector<uint32_t>& exprsUsingOperand(VReg v) const {
        static const std::vector<uint32_t> kNone;
        auto it = exprsByOperand_.find(v);
        return it == exprsByOperand_.end() ? kNone : it->second;
    }

    // The ids of every expression a CALL kills: the frame-slot LEAs, and the cheap
    // computations (isCheapAsAMove) of at most one register. Their value survives a call,
    // but one instruction after it is cheaper than holding the result in a callee-saved
    // register across it (a push and a pop, and a register taken). Two registers would have
    // to be held for the recompute where the result is one. The same index role as
    // exprsUsingOperand: killsExpr renders the verdict, this says whom to ask.
    const std::vector<uint32_t>& exprsKilledByCall() const { return callKilled_; }

private:
    // The function the current expression table belongs to. Needed because an ASM_BLOCK's set of
    // written registers lives in its payload on the Function, while `InstrAccess::getDef` -- what
    // the kill rule is otherwise built on -- can express only a SINGLE def. Set by run().
    const Function* fn_ = nullptr;

    std::vector<Expression> allExprs_;
    std::unordered_map<Expression, size_t, ExpressionHash> exprToId_;

    // vreg -> ids of every expression naming it as an operand: the CANDIDATE set
    // for "what does a def of this vreg kill".
    //
    // WITHOUT IT computeGenKill IS O(instructions x expressions): asking killsExpr
    // about EVERY expression for EVERY register-defining instruction, when it
    // answers `left == def || right == def`, almost always gets no. On a 4,310-line
    // straight-line function that is tens of millions of calls, 80% of a 4,550 ms
    // compile, and doubling the program quadruples it.
    //
    // Inverting the relation changes no answer. killsExpr REMAINS THE AUTHORITY and
    // is still asked about each candidate -- the index only narrows WHO it is asked
    // about -- so CSE and these block sets never disagree about a kill.
    VRegMap<std::vector<uint32_t>> exprsByOperand_;

    // exprsKilledByCall's list, and the same fact per expression id for killsExpr.
    std::vector<uint32_t> callKilled_;
    std::vector<bool> isCallKilled_;

    // By block id, a bit per expression.
    BitMatrix availIn_;
    BitMatrix kill_;

    void collectExpressions(CFG& cfg);
    void buildOperandIndex();
    // Adds the block's gen and kill to its rows of `gen` and kill_.
    void computeGenKill(const CFGBlock& block, BitMatrix& gen);
};

