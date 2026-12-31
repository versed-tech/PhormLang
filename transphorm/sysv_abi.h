// =============================================================================
// sysv_abi.h -- System V AMD64 aggregate classification.
// =============================================================================
//
// Phorm's own convention for an aggregate is "by pointer, always": a value
// larger than 8 bytes is passed as an address and returned through a hidden
// pointer prepended to the argument list. That is self-consistent, so every
// Phorm-to-Phorm call agrees with itself.
//
// It is also the WINDOWS x64 rule, and it is wrong the moment a call crosses
// into foreign code. SysV returns an aggregate of 16 bytes or less in
// registers (RAX:RDX, XMM0:XMM1, or one of each) and passes one in registers
// the same way, spilling to the stack only above 16 bytes. A hidden pointer
// the callee never expects shifts every real argument right by one.
//
// This header is the classification half, kept free of codegen so it can be
// tested and read on its own. It is header-only deliberately: no .cpp means no
// edit to the .vcxproj AND the CMakeLists, so neither build can drift.
//
// SCOPE: the classifier is compiled on both platforms (it is ordinary code and
// Windows builds must not rot it), but only CONSULTED on SysV.
//
// Reference: System V AMD64 psABI 1.0, sec 3.2.3 "Parameter Passing".
// =============================================================================

#pragma once

#include <inphorm/x64_regs.h>   // return-register numbers for returnRegisters()

#include <transphorm/callable_registry.h>   // CallableInfo::ImplKind for calleeUsesSysvArgs
#include <transphorm/type_info.h>
#include <transphorm/type_registry.h>

#include <cstddef>
#include <cstdint>
#include <vector>   // allEightbytesSse's per-eightbyte classes

namespace sysv {

// Does this callee read its ARGUMENTS by the SysV convention?
//
// ONE convention, for Phorm and C alike: a Phorm function and an extern C
// function are called the same way, so a binding
// needs no adapter and `reference/ch06-functions.tex` holds for both --
// "POD types (primitives, simple structs/enums): Passed by value", "Complex
// types ... Passed by reference". The needsCleanup exclusions in the predicates
// below ARE that second clause; everything else is by value, which is exactly
// what SysV classification implements.
//
// A Phorm FUNCTION reassembles what the registers and stack carry in its
// prologue, and a real EXTERN C function follows SysV natively. A null callee
// is an INDIRECT call -- through a closure or a function_ptr -- and both ends
// of one of those are covered by this same rule, which matters because the
// whole raylib binding is reached that way: it exports its entry points as
// `function_ptr` globals (`export function_ptr(Font, int, ...) -> void
// DrawTextCodepoint = _DrawTextCodepoint;`), so every raylib call is indirect.
//
// An INTRINSIC or NATIVE handler is the one exception: it is C++ pulling
// arguments straight out of the interpreter's register file by Phorm's own
// by-pointer convention, so an aggregate must stay a pointer for it.
//
// One place to ask, because three sites do -- splitAggregateArgs,
// stageMemoryArgs and cc_lowering's call classification -- and a disagreement
// between them is a miscompile (e.g. cc_lowering skipping the store of a
// pointer IRGen never staged).
inline bool calleeUsesSysvArgs(const CallableInfo* callee) {
    if (!callee) return true;   // indirect: closure, or a raylib function_ptr
    return callee->kind == CallableInfo::ImplKind::FUNCTION ||
           callee->kind == CallableInfo::ImplKind::EXTERN;
}

// The subset of the psABI's classes that can survive classification here.
// NO_CLASS/X87/COMPLEX_X87 are absent on purpose: Phorm has no long double and
// no complex type, so the only merges that occur are INTEGER-with-SSE.
enum class Cls : uint8_t {
    NONE = 0,    // this eightbyte does not exist
    INTEGER,     // RAX/RDX on return, next free GPR as an argument
    SSE,         // XMM0/XMM1 on return, next free XMM as an argument
    MEMORY,      // too large (or unaligned): stack for args, hidden pointer for returns
};

// How one aggregate is passed or returned.
struct Aggregate {
    Cls eightbyte[2] = { Cls::NONE, Cls::NONE };
    int count = 0;             // 0, 1 or 2 eightbytes; 0 with memory=true
    bool memory = false;       // MEMORY class: stack (arg) / hidden pointer (return)

    [[nodiscard]] bool inRegisters() const { return !memory && count > 0; }
    [[nodiscard]] int numInteger() const {
        int n = 0;
        for (int i = 0; i < count; ++i) if (eightbyte[i] == Cls::INTEGER) ++n;
        return n;
    }
    [[nodiscard]] int numSse() const {
        int n = 0;
        for (int i = 0; i < count; ++i) if (eightbyte[i] == Cls::SSE) ++n;
        return n;
    }
};

// Merge two classes for the same eightbyte (psABI 3.2.3 step 4, reduced).
//
// The rule that matters: INTEGER wins over SSE. An eightbyte is only SSE when
// EVERY field overlapping it is floating point -- which is why `Rectangle`
// (four floats) goes in two XMMs while a `{float, int}` pair goes in one GPR.
// Getting this backwards is silent: the value arrives in the wrong register
// file and reads as garbage rather than as an error.
inline Cls mergeCls(Cls a, Cls b) {
    if (a == b) return a;
    if (a == Cls::NONE) return b;
    if (b == Cls::NONE) return a;
    if (a == Cls::MEMORY || b == Cls::MEMORY) return Cls::MEMORY;
    return Cls::INTEGER;
}

// Classify the bytes [base, base+size) of `t` into `out`, which covers the first
// `nOut` eightbytes of the enclosing aggregate (two for argument passing; every one
// for allEightbytesSse). Recurses through nested structs and
// buffers so a struct of structs classifies by its LEAF fields, as the psABI
// requires -- `{ Vector2, Vector2 }` is four floats and belongs in two XMMs,
// not in two GPRs because its immediate members happen to be structs.
inline void classifyInto(const TypeRegistry& types, TypeInfo::ConstPointer t,
                         size_t base, Cls* out, size_t nOut) {
    if (!t || t->size == 0) return;
    if (t->isConst() && t->base) { classifyInto(types, t->base, base, out, nOut); return; }

    if (t->kind == TypeInfo::Kind::STRUCT && t->fields.size() > 0) {
        for (size_t i = 0; i < t->fields.size(); ++i) {
            classifyInto(types, t->fields.types[i],
                         base + t->fields.offsets[i], out, nOut);
        }
        return;
    }
    if (t->kind == TypeInfo::Kind::BUFFER && t->base && t->base->size > 0) {
        // T<N>: N elements of one type, with no field list to walk.
        const size_t n = t->size / t->base->size;
        for (size_t i = 0; i < n; ++i) {
            classifyInto(types, t->base, base + i * t->base->size, out, nOut);
        }
        return;
    }

    // A leaf. float/double are SSE; everything else -- integers, pointers,
    // bools, chars, enum tags -- is INTEGER. Asking the registry rather than
    // matching on Kind because floats are PRIMITIVE like every other scalar;
    // FLOATING_POINT is a trait bit whose position is assigned at runtime, so
    // the registry is the only thing that can answer.
    const Cls leaf = types.isFloatingPoint(t) ? Cls::SSE : Cls::INTEGER;

    // A leaf can straddle an eightbyte boundary only if it is misaligned, which
    // the psABI classifies MEMORY outright. Mark every eightbyte it touches.
    const size_t first = base / 8;
    const size_t last = (base + t->size - 1) / 8;
    for (size_t e = first; e <= last && e < nOut; ++e) {
        out[e] = mergeCls(out[e], leaf);
    }
}

// Classify an aggregate for argument passing or return.
//
// Scalars are NOT this function's business -- the existing per-argument isFP
// classification already handles them correctly on both platforms, and routing
// them through here would be a second answer to a settled question. Callers
// test `isAggregate()` first.
inline Aggregate classify(const TypeRegistry& types, TypeInfo::ConstPointer t) {
    Aggregate a;
    if (!t) return a;

    // Above 16 bytes is MEMORY without inspecting the fields. Note this is the
    // ONE case where SysV and Windows agree for returns (both use a hidden
    // pointer) and still DISAGREE for arguments: SysV pushes a copy onto the
    // stack, Windows passes an address.
    if (t->size > 16) {
        a.memory = true;
        return a;
    }
    if (t->size == 0) return a;

    a.count = static_cast<int>((t->size + 7) / 8);
    classifyInto(types, t, 0, a.eightbyte, 2);

    // Post-merge cleanup (psABI 3.2.3 step 5): if either eightbyte came out
    // MEMORY the whole thing is MEMORY.
    for (int i = 0; i < a.count; ++i) {
        if (a.eightbyte[i] == Cls::MEMORY) {
            a.memory = true;
            a.count = 0;
            return a;
        }
        if (a.eightbyte[i] == Cls::NONE) a.eightbyte[i] = Cls::INTEGER;
    }
    return a;
}

// Does this type need SysV aggregate treatment at all? A scalar (including a
// pointer) does not, and neither does a type Phorm already passes by address
// for its own reasons.
inline bool isAggregate(TypeInfo::ConstPointer t) {
    if (!t) return false;
    // Through a top-level const, whose layout is its base's (registerConst copies size and
    // alignment; classifyInto recurses through it): a `const string_view` argument is the
    // register-pair aggregate its callee's `string_view` parameter is. Missed, the caller passed
    // the view's ADDRESS in the pair's first register and the callee read it as the view's pointer.
    if (t->isConst() && t->base) t = t->base;
    return t->kind == TypeInfo::Kind::STRUCT || t->kind == TypeInfo::Kind::BUFFER;
}

// =============================================================================
// The two questions codegen actually asks
// =============================================================================
//
// Both the caller (cc_lowering's lowerCall, off the serialized
// `callReturnType`) and the callee (lowerReturn / lowerParameters, off
// `func->returnType`) derive their behaviour from THESE, so the two sides of a
// call cannot disagree. That is why there is no IR flag for any of it: a flag
// is a second copy of the answer, and a second copy is what drifts.
//
// Both compile to `false` on Windows, so the Win64 path is untouched. They and the
// questions built on them also answer `false` for a registry whose code passes
// aggregates by address on every host (TypeRegistry::aggregatesByAddress).

// Is this an aggregate returned in REGISTERS under SysV?
//
// Two distinct cases, which fail differently when missed:
//
//   9..16 bytes -- a hidden pointer the callee never expects shifts every
//   argument right by one.
//
//   <=8 bytes, all floating point -- reading RAX where SysV returned XMM0
//   gives no crash, just a wrong number (`Vector2 GetMousePosition()`). Win64
//   returns any <=8-byte aggregate in RAX regardless of field types, which is
//   why this half has no Windows counterpart at all.
inline bool returnsInRegisters(const TypeRegistry& types, TypeInfo::ConstPointer t) {
#ifdef _WIN32
    (void)types; (void)t;
    return false;
#else
    return !types.aggregatesByAddress && isAggregate(t) && classify(types, t).inRegisters();
#endif
}

// Whether every eightbyte of `t` holds only floating-point leaves, the size a whole
// number of eightbytes. Such an object's words can move as doubles: none is a pointer,
// so moving them as values hides nothing from the #run freeze barrier that a MEM_COPY
// exists to inform (IRGen::stageMemoryArgs).
inline bool allEightbytesSse(const TypeRegistry& types, TypeInfo::ConstPointer t) {
    if (!t || t->size == 0 || t->size % 8 != 0) return false;
    const size_t n = t->size / 8;
    std::vector<Cls> cls(n, Cls::NONE);
    classifyInto(types, t, 0, cls.data(), n);
    for (Cls c : cls)
        if (c != Cls::SSE) return false;
    return true;
}

// An aggregate of 8 bytes or less whose single eightbyte is ALL FLOATING POINT
// travels in an XMM register, not a GPR.
//
// Phorm passes and returns such a type by VALUE in a general-purpose register,
// which is what Win64 does for ANY <=8-byte aggregate regardless of its fields.
// SysV looks at the fields: `Vector2 {float x, y}` goes in XMM0. Nothing is
// split here -- it is one register either way -- so this is purely a question
// of WHICH register file, and the value crosses with a MOVQ bitcast rather
// than a load.
//
// Buffers are excluded for the same reason as in argInRegisterPair: `T<N>` is
// passed by address.
inline bool inXmmAsWholeValue(const TypeRegistry& types, TypeInfo::ConstPointer t) {
#ifdef _WIN32
    (void)types; (void)t;
    return false;
#else
    if (types.aggregatesByAddress || !isAggregate(t) || !t->size || t->size > 8) return false;
    if (t->kind == TypeInfo::Kind::BUFFER) return false;
    const Aggregate a = classify(types, t);
    return a.count == 1 && a.eightbyte[0] == Cls::SSE;
#endif
}

// THE predicate for "this return uses the register-pair convention": an
// aggregate of 9..16 bytes.
//
// The `size > 8` half is part of the question, not a separate condition callers
// add for themselves: a site that omits it gives every 8-byte struct a return
// slot on the callee side while its callers still expect a value in a
// register, a def-less vreg that only surfaces at RegRewrite.
//
// An aggregate of 8 bytes or less is deliberately NOT included: it already
// returns its value in a register under both ABIs. (Whether that register
// should be XMM0 rather than RAX for an all-float one -- Vector2 -- is a
// separate question about WHICH register, inXmmAsWholeValue's.)
inline bool returnsInRegisterPair(const TypeRegistry& types, TypeInfo::ConstPointer t) {
    if (!t || t->size <= 8 || !returnsInRegisters(types, t)) return false;
    // NOT for a type that needs cleanup -- the exact twin of the exclusion in
    // argInRegisterPair below, for the same reason: Phorm's convention for an
    // ownership-bearing aggregate is that it lives in MEMORY, and on the return
    // side that convention is NRVO -- the callee constructs directly into the
    // caller's slot. Returning it in a register pair discards construct-in-
    // place and makes the value a byte copy of something the callee built in
    // its own frame.
    //
    // That is observable, not just a missed optimisation. The #run freeze
    // barrier records provenance from the typed stores the copy ctor makes
    // into the destination: a pointer store into the arena becomes a class-1
    // reloc, and SSO character bytes are written as chars and ignored. A
    // register-pair return replaces both with two raw eightbyte blits, so an
    // SSO string's inline characters ("hello" -> 0x6f6c6c6568, far above the
    // barrier's 64KB pointer floor) get classified as a borrowed pointer and a
    // legal `string s = #run { return "hello"; }` is rejected.
    //
    // Phorm controls BOTH sides of a Phorm-to-Phorm call, so this asymmetry
    // costs nothing there. SysV conformance is only required where C can see
    // the signature, and the consequence is the same one stated below: a Phorm
    // function returning an owning aggregate by value is not callable from C
    // with that signature. Plain data -- Vector2, Rectangle, a POD struct --
    // has no ownership semantics and still returns in registers, which is what
    // FFI actually needs.
    return !types.needsCleanup(t);
}

// One eightbyte of a register-returned aggregate: which return register carries
// it, and at what offset in the aggregate.
struct RetSlot {
    int8_t reg;      // RAX/RDX or XMM0/XMM1
    bool isSse;      // which register FILE, hence which move to emit
    int32_t offset;  // byte offset of this eightbyte within the aggregate
};

// Fill `out` (capacity 2) with the return-register assignment, returning the
// count.
//
// Extracted because the callee's loads and the caller's stores are the same
// walk in opposite directions, and the subtle part is shared: an eightbyte's
// class picks the register FILE, and its index WITHIN that file is how many
// eightbytes of the same class preceded it -- NOT its own index. A {SSE,
// INTEGER} pair is XMM0 + RAX, not XMM1 + RAX. Written twice, that is two
// chances to write `sseRet[i]` instead of `sseRet[nextSse]`, and the resulting
// wrong-register read is silent.
inline int returnRegisters(const TypeRegistry& types, TypeInfo::ConstPointer t,
                           RetSlot* out) {
    const Aggregate a = classify(types, t);
    const int8_t intRet[2] = { x64::RAX, x64::RDX };
    const int8_t sseRet[2] = { x64::XMM0, x64::XMM1 };
    int nextInt = 0, nextSse = 0;
    for (int i = 0; i < a.count; ++i) {
        const bool isSse = a.eightbyte[i] == Cls::SSE;
        out[i].isSse = isSse;
        out[i].reg = isSse ? sseRet[nextSse++] : intRet[nextInt++];
        out[i].offset = static_cast<int32_t>(i * 8);
    }
    return a.count;
}

// Is this an aggregate ARGUMENT that must be split across registers?
//
// 9..16 bytes only, exactly mirroring returnsInRegisterPair -- and the bound is
// part of the question for the same reason it is there.
//
// Below 9 bytes Phorm already passes the aggregate BY VALUE in one register,
// which is what SysV wants for an INTEGER eightbyte. Treating those as
// pointer-passed and loading through them reads the value as an address.
// (An all-float <=8-byte aggregate does want XMM rather than a GPR; that is the
// same Vector2 case as on the return side, inXmmAsWholeValue, and is about
// WHICH register, not about splitting.)
//
// Above 16 bytes SysV passes a COPY on the stack; that is argInMemory below.
inline bool argInRegisterPair(const TypeRegistry& types, TypeInfo::ConstPointer t) {
#ifdef _WIN32
    (void)types; (void)t;
    return false;
#else
    if (types.aggregatesByAddress || !isAggregate(t) || t->size <= 8 || t->size > 16) return false;
    // NOT a buffer. `T<N>` is Phorm's array-like type and is passed BY ADDRESS
    // regardless of size -- the caller materialises it in memory and hands over
    // a pointer, the same decay C gives an array parameter. Splitting one into
    // eightbytes hands the callee the contents where it expects the address.
    if (t->kind == TypeInfo::Kind::BUFFER) return false;
    // NOT for a type that needs cleanup.
    //
    // Phorm passes such an aggregate by pointer, and that is not only an ABI
    // choice -- it is how a parameter BORROWS. Splitting it into registers
    // copies the bytes, so caller and callee both hold a pointer to the same
    // heap buffer and both eventually free it.
    //
    // The consequence: a Phorm function taking an owning
    // aggregate by value is not callable from C with that signature. That is a
    // language semantic, not an ABI gap, and closing it would mean changing
    // what by-value means -- caller copies, callee owns and drops -- which is a
    // language decision rather than a codegen one. Plain data (Rectangle,
    // Vector2, a POD struct) has no such semantics and passes in registers,
    // which is what FFI actually needs.
    return !types.needsCleanup(t);
#endif
}

// Does this argument travel BY VALUE ON THE STACK -- the psABI's MEMORY class?
//
// Above 16 bytes there is no register form: the caller copies the object into
// the outgoing argument area and the callee reads it there. Phorm's own form is
// a pointer to a caller-made copy, which already gives correct by-value
// semantics; what it does NOT give is the layout a C callee reads: a C
// function taking a 48-byte struct by value would read an address where it
// expects the 48 bytes.
//
// The two exclusions are the same ones argInRegisterPair carries, for the same
// reasons: a `T<N>` buffer is array-like and passes by address the way C decays
// an array parameter, and an ownership-bearing aggregate passes by pointer
// because that is how a parameter BORROWS -- copying the bytes would leave
// caller and callee both owning one heap buffer.
inline bool argInMemory(const TypeRegistry& types, TypeInfo::ConstPointer t) {
#ifdef _WIN32
    (void)types; (void)t;
    return false;
#else
    if (types.aggregatesByAddress || !isAggregate(t) || t->size <= 16) return false;
    if (t->kind == TypeInfo::Kind::BUFFER) return false;
    return !types.needsCleanup(t);
#endif
}

// A MEMORY-class argument's footprint in 8-byte stack slots. The psABI rounds
// the object up to whole eightbytes, so a 20-byte struct occupies three.
inline uint32_t memoryArgSlots(TypeInfo::ConstPointer t) {
    if (!t) return 0;
    return static_cast<uint32_t>((t->size + 7u) / 8u);
}

// Build ONE argument's descriptor for x64::abiClassifyArgs.
//
// Every consumer goes through here -- the call site in cc_lowering, the
// parameter list in cc_lowering, and IRGen when it stages a MEMORY argument
// into the outgoing area -- so the three cannot disagree about where an
// argument lands. They must agree exactly: IRGen writes the bytes at the
// ordinal cc_lowering later skips, and a divergence would put the copy at one
// offset and the callee's read at another.
inline void fillArgClass(const TypeRegistry& types, TypeInfo::ConstPointer at,
                         const CallableInfo* callee, x64::AbiArgClass& out) {
    out.isFP = at && types.isFloatingPoint(at);
    // A callee that does not use the SysV argument convention takes every
    // aggregate as the pointer Phorm already has -- no split, no stack copy.
    if (!calleeUsesSysvArgs(callee)) return;
    // Vector2-shaped: one XMM register, as the double the split sites turn it into.
    if (inXmmAsWholeValue(types, at)) {
        out.isFP = true;
        return;
    }
    if (argInRegisterPair(types, at)) {
        const Aggregate a = classify(types, at);
        if (a.inRegisters()) {
            out.eightbytes = static_cast<uint8_t>(a.count);
            for (int e = 0; e < a.count; ++e)
                out.ebIsFP[e] = (a.eightbyte[e] == Cls::SSE);
        }
        return;
    }
    if (argInMemory(types, at)) out.memSlots = memoryArgSlots(at);
}

// Where each of the `n` arguments `argTypes` of a call to `callee` lands, classified as the
// WHOLE list (`hasSret`: a hidden struct-return pointer precedes them).
//
// The whole list, because a register-pair aggregate's placement depends on what came before
// it: it takes its two registers only if both are free, and otherwise travels BY VALUE on the
// stack exactly as a MEMORY-class one does (psABI 3.2.3, all-or-nothing) -- never one half in
// a register and one in memory. So `loc[i].stackSlots > 0` is THE test for "the object itself
// is in the argument area", whichever reason put it there.
//
// Both split sites (IRGen::splitAggregateArgs, IRGen::setupParams) ask it of the UNSPLIT list
// and split only the aggregates it placed in registers. Splitting first and classifying the
// halves as independent scalars would put `Mix{i64, double}` after six integers half on the stack
// and half in XMM0, where C puts all of it on the stack and the next double in XMM0.
inline void classifyArgList(const TypeRegistry& types, const TypeInfo::ConstPointer* argTypes,
                            size_t n, const CallableInfo* callee, bool hasSret,
                            x64::AbiArgClass* cls, x64::AbiArgPlacement* loc) {
    for (size_t i = 0; i < n; ++i) fillArgClass(types, argTypes[i], callee, cls[i]);
    x64::abiClassifyArgs(cls, n, hasSret, loc);
}

} // namespace sysv
