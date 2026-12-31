#include <transphorm/aot_image.h>

#include <inphorm/encode_dispatch.h>   // emit_synth: an export's thunk
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>       // Flag: aot-lib-dir
#include <platphorm/flat_map.h>
#include <platphorm/image_run.h>
#include <platphorm/jit_unwind.h>          // buildWin64UnwindInfo / buildSysvEhFrame
#include <platphorm/phorm_asan.h>          // PHORM_ASAN_BUILD: an ASan compiler's images need its DLL

#include <objphorm/codeview.h>         // addCodeViewSymbols: --flag aot-debug
#include <objphorm/object_file.h>

#include <transphorm/actor_charging.h>   // isChargingName: a charging member holds those only
#include <transphorm/aot_c_header.h>         // writeAotCHeader: beside a shared library
#include <transphorm/compile_context.h>
#include <transphorm/executable_path.h>
#include <transphorm/fixup.h>
#include <transphorm/intrinsic_natives.h>
#include <transphorm/ir_core.h>
#include <transphorm/jit_compiler.h>
#include <transphorm/jit_emit_context.h>
#include <transphorm/jit_emitter_self.h>
#include <transphorm/module_format.h>       // FN_OPERATOR / FN_SYNTHESIZED: what a shared library skips
#include <transphorm/module_reader.h>       // ModuleInterface::staticLibrary
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>
#include <transphorm/program_image.h>
#include <transphorm/symbols.h>
#include <transphorm/sysv_abi.h>            // fillArgClass: where C places an export's arguments
#include <transphorm/target_isa.h>          // targetIsa().level: the level the image records
#include <transphorm/type_registry.h>

#include <algorithm>
#include <cstddef>
#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#pragma comment(lib, "advapi32.lib")   // RegGetValueW: finding the Visual Studio linker
#else
#include <cerrno>
#include <cstdlib>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace {

constexpr uint8_t kInt3          = 0xCC;

// Each function starts on the function-base boundary the emitter assumed when it padded
// the function's loops: those pads are offsets from the function's start, so a start
// off that boundary moves every aligned loop with it. The section is aligned at least
// as strictly (kCodeSectionAlign), or a boundary inside it is no boundary in the image.
size_t functionAlign() {
    static const size_t align = static_cast<size_t>(kFuncBaseAlignFlag.asInt());
    if (align > kCodeSectionAlign)
        throw std::runtime_error("aot: func-base-align=" + std::to_string(align) +
                                 " exceeds the code section's alignment (" +
                                 std::to_string(kCodeSectionAlign) + ")");
    return align;
}

// The program's main is `phorm_main`: the C `main` is the runtime's (platphorm/image_main.cpp),
// which reaches it through the entries table.
std::string aotSymbolName(const IR& ir, const Function& f) {
    return &f == ir.mainFunction ? std::string("phorm_main") : std::string(f.name.c_str());
}

// One function's bytes in the object's code section, and the fixups they still carry.
struct Emitted {
    const Function*    func;
    uint32_t           at;
    uint32_t           size;   // its code bytes
    std::vector<Fixup> fixups;
};
using EmittedVec = std::vector<Emitted>;

struct Unwind {
    uint32_t             symbol;      // the function's
    uint32_t             size;        // its code bytes
    std::vector<uint8_t> info;        // its UNWIND_INFO (Win64) / CIE+FDE pair (SysV)
    size_t               pcBeginAt;   // SysV: the FDE's PC-begin field in `info`
};
using UnwindVec = std::vector<Unwind>;

// How a function's symbol is named and whether the linker sees it.
struct FunctionSymbol {
    std::string name;
    bool        external;
};

// One function's code, emitted but not yet placed in an object: its bytes, the fixups they
// carry, and its unwind description. What a function references is its fixups, so this is what
// a library prunes on before anything is placed.
struct EmittedCode {
    Function*            func;
    std::vector<uint8_t> bytes;
    std::vector<Fixup>   fixups;
    bool                 described;   // false: no unwind info (the unwinder treats it as a leaf)
    std::vector<uint8_t> unwind;      // its UNWIND_INFO (Win64) / CIE+FDE pair (SysV)
    size_t               pcBeginAt;   // SysV: the FDE's PC-begin field in `unwind`
};
using EmittedCodeVec = std::vector<EmittedCode>;

EmittedCodeVec emitCode(const std::vector<Function*>& fns, JitEmitContext& emitCtx) {
    EmittedCodeVec out;
    out.reserve(fns.size());
    for (Function* f : fns) {
        JitSelfEmitResult res = emitFunction(*f, emitCtx);
        if (!res.ok)
            throw std::runtime_error("aot: emitting '" + std::string(f->name.c_str()) +
                                     "' failed: " + res.bailReason);
        EmittedCode c{f, std::vector<uint8_t>(res.bytes.data(), res.bytes.data() + res.bytes.size()),
                      std::move(res.fixups), false, {}, 0};
        // Its unwind description, as a JIT run registers it, so an exception (a panic) unwinds
        // through this frame. A frame the builder does not model gets none, as in a JIT run:
        // the unwinder then treats it as a leaf.
#ifdef _WIN32
        c.described = buildWin64UnwindInfo(c.bytes.data(), c.bytes.size(),
                                           describeFunctionFrame(*f).desc(), f->name.c_str(),
                                           c.unwind);
#else
        c.described = buildSysvEhFrame(0, c.bytes.size(), describeFunctionFrame(*f).desc(),
                                       c.unwind, &c.pcBeginAt);
#endif
        out.push_back(std::move(c));
    }
    return out;
}

// Keeps of `own` and `codes` (one entry each, in step) only what the roots reach: a compile
// builds a local copy of every lifecycle function a std type asked for, reachable or not, and
// an unreached one can name runtime the rest never uses. Reach follows
// the emitted code's fixups -- what each function references by id -- from `roots` and
// `rootIds`; a reached actor or coroutine body brings its frame destructor, and a reached
// function its charging version, which actor code's indirect calls reach through the image's
// actor-id table rather than a fixup.
void keepReachable(std::vector<Function*>& own, EmittedCodeVec& codes,
                   const std::vector<const Function*>& roots, const std::vector<uint32_t>& rootIds,
                   const CallableRegistry& callables) {
    FlatMap<const Function*, size_t> codeOf;
    for (size_t i = 0; i < codes.size(); ++i) codeOf[codes[i].func] = i;
    FlatMap<uint32_t, const Function*> ownById;
    FlatMap<const Function*, const Function*> dtorOfBody;
    for (const Function* f : own) {
        if (f->funcId != UINT32_MAX) ownById[f->funcId] = f;
        if (const Function* body = frameDtorBodyOf(*f, callables)) dtorOfBody[body] = f;
    }
    FlatSet<const Function*> reached;
    std::vector<const Function*> work;
    auto reach = [&](const Function* f) {
        if (f && codeOf.count(f) && reached.insert(f).second) work.push_back(f);
    };
    auto reachId = [&](uint32_t funcId) {
        if (auto it = ownById.find(funcId); it != ownById.end()) reach(it->second);
    };
    for (const Function* f : roots) reach(f);
    for (uint32_t id : rootIds) reachId(id);
    while (!work.empty()) {
        const Function* f = work.back();
        work.pop_back();
        if (auto d = dtorOfBody.find(f); d != dtorOfBody.end()) reach(d->second);
        if (f->callable && f->callable->actorCharging) reach(linkedFunction(f->callable->actorCharging));
        for (const Fixup& fx : codes[codeOf.at(f)].fixups) {
            if (const RelocCallee* c = std::get_if<RelocCallee>(&fx.target)) reachId(c->funcId);
            else if (const OpndTableEntry* t = std::get_if<OpndTableEntry>(&fx.target)) reachId(t->funcId);
            else if (const OpndFuncId* id = std::get_if<OpndFuncId>(&fx.target)) reachId(id->funcId);
        }
    }
    EmittedCodeVec kept;
    std::vector<Function*> keptFns;
    for (EmittedCode& c : codes)
        if (reached.count(c.func)) {
            keptFns.push_back(c.func);
            kept.push_back(std::move(c));
        }
    codes = std::move(kept);
    own = std::move(keptFns);
}

// `fns` in the canonical order an object places them in: by dispatch id, which the link barrier
// assigned by module and name, then a function without one (a module hook) by its name. Names
// are unique, so the order is total.
void sortCanonically(std::vector<Function*>& fns) {
    std::sort(fns.begin(), fns.end(), [](const Function* a, const Function* b) {
        if (a->funcId != b->funcId) return a->funcId < b->funcId;
        return std::strcmp(a->name.c_str(), b->name.c_str()) < 0;
    });
}

// Appends `code` to `text` on a function-base boundary, padded with int3. Returns where it
// starts.
uint32_t appendCode(ObjectFile& obj, size_t text, const std::vector<uint8_t>& code) {
    std::vector<uint8_t>& bytes = obj.sectionBytes(text);
    const size_t align = functionAlign();
    while (bytes.size() % align != 0) bytes.push_back(kInt3);
    if (bytes.size() + code.size() > 0x7FFFFFFFu)
        throw std::runtime_error("aot: .text exceeds 2 GB");
    const uint32_t at = static_cast<uint32_t>(bytes.size());
    bytes.insert(bytes.end(), code.begin(), code.end());
    return at;
}

// Places each of `codes` into `text`: its bytes function-base aligned, a symbol `symbolFor` names, and its
// unwind description. `symbolOfFn` gets each function's symbol.
void placeCode(ObjectFile& obj, size_t text, EmittedCodeVec& codes,
               const std::function<FunctionSymbol(const Function&)>& symbolFor,
               EmittedVec& emitted, UnwindVec& unwinds,
               FlatMap<const Function*, uint32_t>& symbolOfFn) {
    for (EmittedCode& c : codes) {
        const uint32_t at = appendCode(obj, text, c.bytes);
        const FunctionSymbol sym = symbolFor(*c.func);
        const uint32_t symbol = obj.defineSymbol(sym.name, text, at, sym.external, true);
        symbolOfFn[c.func] = symbol;
        if (c.described)
            unwinds.push_back({symbol, static_cast<uint32_t>(c.bytes.size()), std::move(c.unwind),
                               c.pcBeginAt});
        emitted.push_back({c.func, at, static_cast<uint32_t>(c.bytes.size()), std::move(c.fixups)});
    }
}

// --flag aot-debug, Windows: every placed function as a CodeView procedure (codeview.h), so the
// PDB link /DEBUG writes names it. The symbols themselves stay file-local, which a PDB does not
// carry. ELF needs nothing: its local symbols are in the image's .symtab already.
void addDebugProcs(ObjectFile& obj, const EmittedVec& emitted,
                   const FlatMap<const Function*, uint32_t>& symbolOfFn) {
#ifdef _WIN32
    if (!kAotDebug.asBool()) return;
    std::vector<CodeViewProc> procs;
    procs.reserve(emitted.size());
    for (const Emitted& e : emitted) procs.push_back({symbolOfFn.at(e.func), e.size});
    addCodeViewSymbols(obj, "phorm", procs);
#else
    static_cast<void>(obj);
    static_cast<void>(emitted);
    static_cast<void>(symbolOfFn);
#endif
}

// Win64: .xdata holds each function's UNWIND_INFO (4-byte aligned); .pdata the
// RUNTIME_FUNCTION entries pointing at the function and its info, as RVAs. Functions are
// emitted in address order, so the entries are sorted as the exception directory requires.
//
// SysV: the CIE+FDE pairs a JIT run registers, each FDE's absolute PC begin relocated to its
// function, then the zero terminator, in ordinary data the image registers at startup
// (PhormImageEntries::ehFrames) as a JIT run does -- not as the linker's own .eh_frame,
// which it would parse and rewrite. `ehFramesName` names that data's symbol, which is returned
// (UINT32_MAX on Win64, or when no function has unwind data).
uint32_t writeUnwind(ObjectFile& obj, const UnwindVec& unwinds, const std::string& ehFramesName,
                     bool ehFramesExternal) {
    uint32_t ehFramesSym = UINT32_MAX;
    if (unwinds.empty()) return ehFramesSym;
#ifdef _WIN32
    static_cast<void>(ehFramesName);
    static_cast<void>(ehFramesExternal);
    const size_t xdata = obj.addSection(SectionKind::UnwindInfo);
    const uint32_t xdataSym = obj.defineSymbol("phorm_xdata", xdata, 0, false, false);
    const size_t pdata = obj.addSection(SectionKind::UnwindTable);
    for (const Unwind& u : unwinds) {
        std::vector<uint8_t>& x = obj.sectionBytes(xdata);
        while (x.size() % 4 != 0) x.push_back(0);
        const uint32_t infoAt = static_cast<uint32_t>(x.size());
        x.insert(x.end(), u.info.begin(), u.info.end());
        std::vector<uint8_t>& p = obj.sectionBytes(pdata);
        const uint32_t entry = static_cast<uint32_t>(p.size());
        const uint32_t fields[3] = {0, u.size, infoAt};   // the image-relative addends
        const auto* raw = reinterpret_cast<const uint8_t*>(fields);
        p.insert(p.end(), raw, raw + sizeof(fields));
        obj.addReloc(pdata, entry + 0, u.symbol, RelocKind::ImageRel32);   // BeginAddress
        obj.addReloc(pdata, entry + 4, u.symbol, RelocKind::ImageRel32);   // EndAddress
        obj.addReloc(pdata, entry + 8, xdataSym, RelocKind::ImageRel32);   // UnwindData
    }
#else
    const size_t eh = obj.addSection(SectionKind::ReadOnlyData);
    ehFramesSym = obj.defineSymbol(ehFramesName, eh, 0, ehFramesExternal, false);
    for (const Unwind& u : unwinds) {
        std::vector<uint8_t>& e = obj.sectionBytes(eh);
        const uint32_t at = static_cast<uint32_t>(e.size());
        e.insert(e.end(), u.info.begin(), u.info.end());
        obj.addReloc(eh, at + static_cast<uint32_t>(u.pcBeginAt), u.symbol, RelocKind::Abs64);
    }
    obj.sectionBytes(eh).resize(obj.sectionBytes(eh).size() + 4, 0);   // the terminator
#endif
    return ehFramesSym;
}

// A data address is a RIP-relative disp32 (makeAddr's image form) the linker fills with the
// distance to the block's address plus the offset the field holds. An absolute one would make
// the image's code carry a load-time relocation, which a position-independent image must not,
// so it is refused rather than linked.
void relocateAddress(ObjectFile& obj, size_t text, const Emitted& e, const Fixup& fx,
                     uint32_t blockSym, int64_t offset, const CallableRegistry& callables) {
    if (!fx.pcRel || fx.width != 4)
        throw std::runtime_error("aot: a data address in '" + std::string(e.func->name.c_str()) +
                                 "' is not RIP-relative: " + fixupTargetText(fx.target, &callables));
    if (offset < INT32_MIN || offset > INT32_MAX)
        throw std::runtime_error("aot: " + fixupTargetText(fx.target, &callables) +
                                 " is past 2 GB into its block");
    const int32_t addend = static_cast<int32_t>(offset);
    std::memcpy(obj.sectionBytes(text).data() + e.at + fx.field, &addend, 4);
    obj.addReloc(text, e.at + fx.field, blockSym, RelocKind::PcRel32);
}

// Every fixup of `emitted`, the cases a program image and a static library place alike
// resolved here: a rodata address (`rodataSym`, the one block), the TLS slot displacement (the
// runtime's absolute symbol), and a direct call -- a rel32 to `calleeSymbol(e, funcId)`. Any
// other fixup goes to `other(e, fx, addressOf)`, true when it placed it, where
// addressOf(blockSym, offset) relocates the field to that block plus offset; one it did not
// place is an error naming `unplaced` (what the form does not place).
template <typename Other, typename CalleeSymbol>
void resolveFixups(ObjectFile& obj, size_t text, const EmittedVec& emitted,
                   const CallableRegistry& callables, uint32_t rodataSym, const char* unplaced,
                   Other&& other, CalleeSymbol&& calleeSymbol) {
    for (const Emitted& e : emitted) {
        for (const Fixup& fx : e.fixups) {
            auto addressOf = [&](uint32_t blockSym, int64_t offset) {
                relocateAddress(obj, text, e, fx, blockSym, offset, callables);
            };
            if (const OpndRodata* r = std::get_if<OpndRodata>(&fx.target)) {
                addressOf(rodataSym, r->offset);
                continue;
            }
            if (const OpndTlsDisp* d = std::get_if<OpndTlsDisp>(&fx.target)) {
                if (d->preempt < 0) addressOf(obj.undefinedSymbol("phorm_tls_slot_disp_value"), 0);
                else addressOf(obj.undefinedSymbol("phorm_preempt_slot_disp_value"), 8 * d->preempt);
                continue;
            }
            if (other(e, fx, addressOf)) continue;
            const RelocCallee* callee = std::get_if<RelocCallee>(&fx.target);
            if (!callee)
                throw std::runtime_error("aot: '" + std::string(e.func->name.c_str()) +
                                         "' addresses " + fixupTargetText(fx.target, &callables) +
                                         ", which " + unplaced);
            if (!fx.pcRel || fx.width != 4)
                throw std::runtime_error("aot: a direct-call fixup in '" +
                                         std::string(e.func->name.c_str()) + "' is not a rel32");
            const uint32_t symbol = calleeSymbol(e, callee->funcId);
            // A PcRel32 field holds A = 0 and lands as S + A - (P + 4) with the field at P: the
            // fixup's target - (field + width).
            obj.addReloc(text, e.at + fx.field, symbol, RelocKind::PcRel32);
        }
    }
}

// ---- A shared library's C entry points ----

// Why a value of `t` cannot cross a C boundary, or empty when it can. A struct's field may be a
// fixed array (a C array member); a parameter or a return may not.
std::string whyNotCType(const TypeRegistry& types, TypeInfo::ConstPointer t, bool field) {
    if (!t) return "has no type";
    const TypeInfo* u = t->unwrap();
    switch (u->kind) {
    case TypeInfo::Kind::PRIMITIVE:
        return u->name == sym::TYPE_VOID ? "is void" : "";
    case TypeInfo::Kind::POINTER:
        return "";
    case TypeInfo::Kind::STRUCT:
        if (types.needsCleanup(u)) return "owns what it frees (it has a destructor), which C cannot";
        for (size_t i = 0; i < u->fields.size(); ++i) {
            const std::string why = whyNotCType(types, u->fields.types[i], true);
            if (!why.empty())
                return "has a field '" + std::string(u->fields.names[i].c_str()) + "' that " + why;
        }
        return "";
    case TypeInfo::Kind::BUFFER:
        if (!field) return "is a fixed array: pass a pointer to its first element";
        return whyNotCType(types, u->base, true);
    case TypeInfo::Kind::ENUM:
        // A payload-free enum crosses as its tag integer, values 0, 1,
        // 2... in declaration order; the callee canonicalizes it at the tag's width
        // (narrowIntCanonWidth) as it does any narrow integer.
        if (!u->base) return "is a union: pass a pointer to it";
        if (u->hasPayload()) return "is an enum with payloads, which C has no form for";
        return "";
    case TypeInfo::Kind::FUNCTION_PTR:
        // Crosses as a C function pointer, converted by the export's thunk:
        // Phorm's is a dispatch id, not an address. A field would need the same conversion
        // inside the struct, which the thunk does not reach.
        if (field) return "is a function pointer field: pass it as a parameter of its own";
        return "";
    case TypeInfo::Kind::LAMBDA:
    case TypeInfo::Kind::CLOSURE:
        return "carries what it captured";
    case TypeInfo::Kind::COROUTINE:
    case TypeInfo::Kind::ACTOR:
    case TypeInfo::Kind::EXECUTABLE_RESULT:
        return "is a handle the runtime owns";
    case TypeInfo::Kind::RVALUEREF:
        return "is a `T&&`";
    case TypeInfo::Kind::CONST_:
    case TypeInfo::Kind::TYPE_PARAM:
    case TypeInfo::Kind::SCOPED_TYPE_ALIAS:
    case TypeInfo::Kind::VALUE_CONST:
    case TypeInfo::Kind::VALUE_PARAM:
    case TypeInfo::Kind::ALIAS_APPLY:
        return "is not a concrete type";
    }
    throw std::logic_error("aot: unhandled TypeInfo::Kind");
}

// Why a parameter or return of `t` cannot cross from C, or empty. A C type in a place the two
// conventions disagree on crosses through the export's thunk (win64ByAddressOnlyInC).
std::string whyNotCallableFromC(const TypeRegistry& types, TypeInfo::ConstPointer t) {
    const std::string why = whyNotCType(types, t, false);
    if (!why.empty()) return why;
    const TypeInfo* u = t->unwrap();
    if (u->kind == TypeInfo::Kind::STRUCT && u->size == 0) return "is an empty struct, which C does not have";
    return "";
}

std::string libraryInitName(ISymbol module) { return std::string(module.c_str()) + "_init"; }
std::string libraryShutdownName(ISymbol module) { return std::string(module.c_str()) + "_shutdown"; }

// Hand-assembled code whose relocated fields the linker fills. A rel32 field holds its addend:
// -1 when an imm8 follows it, since RIP is then one byte further on.
struct StubCode {
    struct Field {
        uint32_t  at;
        uint32_t  symbol;
        RelocKind kind;
    };
    std::vector<uint8_t> bytes;
    std::vector<Field>   fields;

    void put(std::initializer_list<uint8_t> b) { bytes.insert(bytes.end(), b); }
    void rel32(uint32_t symbol, int32_t addend) { field(symbol, RelocKind::PcRel32, addend); }
    // A 4-byte field relocated as `kind`, holding `addend`.
    void field(uint32_t symbol, RelocKind kind, int32_t addend) {
        fields.push_back({static_cast<uint32_t>(bytes.size()), symbol, kind});
        const auto* raw = reinterpret_cast<const uint8_t*>(&addend);
        bytes.insert(bytes.end(), raw, raw + 4);
    }
    // A relocation of `kind` at the next instruction's first byte, with no field of its own.
    void mark(uint32_t symbol, RelocKind kind) {
        fields.push_back({static_cast<uint32_t>(bytes.size()), symbol, kind});
    }
};

// Places `code` in `text` under `name`. Returns its symbol, and `at` its offset.
uint32_t placeStub(ObjectFile& obj, size_t text, const StubCode& code, const std::string& name,
                   bool external, uint32_t* at) {
    *at = appendCode(obj, text, code.bytes);
    for (const StubCode::Field& f : code.fields) obj.addReloc(text, *at + f.at, f.symbol, f.kind);
    return obj.defineSymbol(name, text, *at, external, true);
}

// synth's register arguments are register numbers; NO_REG travels as -1.
constexpr int kSynthNone = -1;

// Appends one instruction, encoded by the JIT's own encoder.
void synth(StubCode& code, Op op, int rd, int rs1, int64_t imm, int64_t disp, uint8_t size) {
    MachBuffer mb;
    // The XMM operand of each XMM-moving op this file emits is built in the vector file.
    const bool rdVec = op == Op::MOVAPS_RM || op == Op::MOVAPS_RR || op == Op::MOVSD_RM;
    const bool rs1Vec = op == Op::MOVAPS_MR || op == Op::MOVAPS_RR;
    auto reg = [](int n, bool vec) {
        if (n == kSynthNone) return NO_REG;
        return vec ? physVec(n) : physGpr(n);
    };
    if (!emit_synth(op, reg(rd, rdVec), reg(rs1, rs1Vec), NO_REG, imm, disp, size, mb))
        throw std::logic_error("aot: stub: the encoder has no row for an instruction it needs");
    mb.finalize();
    code.bytes.insert(code.bytes.end(), mb.data(), mb.data() + mb.size());
}

// Records the unwind description of `code`, placed as `symbol`, whose prologue `frame`
// describes, built as a JIT function's is.
void describeStub(const StubCode& code, uint32_t symbol, const JitFrameDesc& frame,
                  const std::string& name, UnwindVec& unwinds) {
    std::vector<uint8_t> info;
    size_t pcBeginAt = 0;
#ifdef _WIN32
    const bool built = buildWin64UnwindInfo(code.bytes.data(), code.bytes.size(), frame,
                                            name.c_str(), info);
#else
    const bool built = buildSysvEhFrame(0, code.bytes.size(), frame, info, &pcBeginAt);
#endif
    if (!built)
        throw std::logic_error("aot: the unwind description of '" + name +
                               "' does not match its prologue");
    unwinds.push_back({symbol, static_cast<uint32_t>(code.bytes.size()), std::move(info), pcBeginAt});
}

// The guard stubs' slow path, entered by a jmp with the function in RAX (no argument register
// on either convention) and the caller's frame untouched: it saves the argument registers,
// calls phorm_library_enter, restores them and jumps to RAX. The pushes and the allocation
// keep RSP 16-aligned at the call, with Win64's 32-byte shadow space below the XMM saves.
uint32_t placeSlowPath(ObjectFile& obj, size_t text, UnwindVec& unwinds) {
#ifdef _WIN32
    const int8_t saved[] = {x64::RAX, x64::RCX, x64::RDX, x64::R8, x64::R9};
    constexpr int xmmArgs = 4;
    constexpr int shadow = 32;
#else
    const int8_t saved[] = {x64::RAX, x64::RDI, x64::RSI, x64::RDX, x64::RCX, x64::R8, x64::R9};
    constexpr int xmmArgs = 8;
    constexpr int shadow = 0;
#endif
    constexpr size_t pushes = sizeof(saved) / sizeof(saved[0]);
    // The return address and the pushes, then the allocation, end 16-aligned.
    size_t alloc = shadow + 16 * xmmArgs;
    while ((8 + 8 * pushes + alloc) % 16 != 0) alloc += 8;

    StubCode slow;
    for (int8_t r : saved) synth(slow, Op::PUSH_R, r, kSynthNone, 0, 0, 8);
    synth(slow, Op::SUB_RI, x64::RSP, kSynthNone, static_cast<int64_t>(alloc), 0, 8);
    for (int x = 0; x < xmmArgs; ++x)
        synth(slow, Op::MOVAPS_MR, x64::RSP, x, 0, shadow + 16 * x, 8);
    slow.put({0xE8});   // call phorm_library_enter
    slow.rel32(obj.undefinedSymbol("phorm_library_enter"), 0);
    for (int x = 0; x < xmmArgs; ++x)
        synth(slow, Op::MOVAPS_RM, x, x64::RSP, 0, shadow + 16 * x, 8);
    synth(slow, Op::ADD_RI, x64::RSP, kSynthNone, static_cast<int64_t>(alloc), 0, 8);
    for (size_t i = pushes; i-- > 0;) synth(slow, Op::POP_R, saved[i], kSynthNone, 0, 0, 8);
    slow.put({0xFF, 0xE0});   // jmp rax

    uint32_t at = 0;
    const uint32_t symbol = placeStub(obj, text, slow, "phorm_library_slow", false, &at);
    // The frameless shape: the pushes, then sub rsp, stackSize + 8.
    std::vector<JitGprSave> pushed;
    for (int8_t r : saved) pushed.push_back({r, 0});
    JitFrameDesc frame;
    frame.stackSize = alloc - 8;
    frame.frameless = true;
    frame.gprSaves = pushed.data();
    frame.numGprSaves = pushed.size();
    describeStub(slow, symbol, frame, "phorm_library_slow", unwinds);
    return symbol;
}

#ifdef _WIN32
// A shared library's TLS entries (OpndTlsBlockFn), answering in RAX with every other register
// preserved (the flags are not). The slots are the library's own thread-locals
// (tls_runtime.cpp), reached as MSVC reaches a thread_local: the thread's TLS array at
// gs:[0x58], this module's block at its _tls_index, the variable at its offset in the .tls
// section (SECREL). A host may have no TlsAlloc slot below 64 left for the TEB form. No stack is
// touched, so the entries need no unwind data:
//   mov eax, [rip + _tls_index] ; shl rax, 3 ; add rax, gs:[0x58] ; mov rax, [rax] ; `tail` ; ret
// where `tail` takes the variable `tls` from RAX, its block, with a [rax + SECREL] operand.
uint32_t placeTlsModuleEntry(ObjectFile& obj, size_t text, const char* name, const char* tls,
                             std::initializer_list<uint8_t> tail) {
    StubCode code;
    code.put({0x8B, 0x05});                                     // mov eax, [rip + _tls_index]
    code.rel32(obj.undefinedSymbol("_tls_index"), 0);
    code.put({0x48, 0xC1, 0xE0, 0x03});                         // shl rax, 3
    code.put({0x65, 0x48, 0x03, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00});   // add rax, gs:[0x58]
    code.put({0x48, 0x8B, 0x00});                               // mov rax, [rax]
    code.put(tail);                                             // ... [rax + disp32]
    code.field(obj.undefinedSymbol(tls), RelocKind::SectionRel32, 0);
    code.put({0xC3});                                           // ret
    uint32_t at = 0;
    return placeStub(obj, text, code, name, false, &at);
}

uint32_t placeTlsBlockEntry(ObjectFile& obj, size_t text, UnwindVec&) {
    return placeTlsModuleEntry(obj, text, "phorm_library_tls_block", "phorm_tls_block_slot",
                               {0x48, 0x8B, 0x80});   // mov rax, [rax + slot]: the block it holds
}

uint32_t placePreemptSlotsEntry(ObjectFile& obj, size_t text, UnwindVec&) {
    return placeTlsModuleEntry(obj, text, "phorm_library_preempt_slots", "phorm_preempt_slots",
                               {0x48, 0x8D, 0x80});   // lea rax, [rax + slots]: their address
}
#else
// A SysV shared library's TLS block entry (OpndTlsBlockFn): this thread's per-thread block in
// RAX, every other register preserved. The TCB slot may sit in dynamic TLS, so its offset from
// the thread pointer comes from its TLS descriptor, whose call
// preserves every register but RAX and wants RSP 16-aligned -- realigned here, since a
// threadlocal access may sit in a function with no frame. An RBP frame, so the unwinder follows
// RBP across the realignment.
//
// One shape for both such entries, `name`, reaching the thread-local `tls` and ending in `tail`
// (RAX holding its offset from the thread pointer):
//   - the TLS block entry (OpndTlsBlockFn): `mov rax, fs:[rax]`, the block the slot holds;
//   - the preemption slots entry (OpndTlsBlockFn::preemptSlots): `add rax, fs:[0]`, the slots'
//     ADDRESS (fs:[0] is the TLS ABI's self slot), for an inline preemption check, which charges
//     [rax] and compares RSP against [rax + 8] (lower_preempt_check).
uint32_t placeTlsDescEntry(ObjectFile& obj, size_t text, UnwindVec& unwinds, const char* name,
                           const char* tls, std::initializer_list<uint8_t> tail) {
    constexpr int64_t kFrame = 16;
    StubCode code;
    synth(code, Op::PUSH_R, x64::RBP, kSynthNone, 0, 0, 8);
    synth(code, Op::SUB_RI, x64::RSP, kSynthNone, kFrame, 0, 8);
    synth(code, Op::LEA_R, x64::RBP, x64::RSP, 0, kFrame, 8);
    synth(code, Op::AND_RI, x64::RSP, kSynthNone, -16, 0, 8);
    const uint32_t slot = obj.undefinedThreadLocal(tls);
    code.put({0x48, 0x8D, 0x05});   // lea rax, [rip + slot@TLSDESC]
    code.field(slot, RelocKind::TlsDescLea, 0);
    code.mark(slot, RelocKind::TlsDescCall);
    code.put({0xFF, 0x10});         // call [rax]: rax = the slot's offset from the thread pointer
    code.put(tail);
    synth(code, Op::LEA_R, x64::RSP, x64::RBP, 0, 0, 8);   // rsp = rbp: the frame's RSP after the push
    synth(code, Op::POP_R, x64::RBP, kSynthNone, 0, 0, 8);
    synth(code, Op::X86_RET, kSynthNone, kSynthNone, 0, 0, 8);

    uint32_t at = 0;
    const uint32_t symbol = placeStub(obj, text, code, name, false, &at);
    JitFrameDesc frame;
    frame.stackSize = kFrame;
    describeStub(code, symbol, frame, name, unwinds);
    return symbol;
}

uint32_t placeTlsBlockEntry(ObjectFile& obj, size_t text, UnwindVec& unwinds) {
    return placeTlsDescEntry(obj, text, unwinds, "phorm_library_tls_block", "phorm_tls_block_slot",
                             {0x64, 0x48, 0x8B, 0x00});   // mov rax, fs:[rax]
}

uint32_t placePreemptSlotsEntry(ObjectFile& obj, size_t text, UnwindVec& unwinds) {
    return placeTlsDescEntry(obj, text, unwinds, "phorm_library_preempt_slots", "phorm_preempt_slots",
                             {0x64, 0x48, 0x03, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00});   // add rax, fs:[0]
}
#endif

// ---- An export's function-pointer thunk (both conventions) ----
//
// Phorm's function_ptr is a dispatch id; C's is an address. A function_ptr parameter arrives as
// a C address and is bound as an `F(addr)` cast binds one -- phorm_bind_foreign_ptr into a site
// reserved for it -- before the function sees it; a function_ptr result leaves as `c_callback`
// makes one -- phorm_c_callback, the dispatch entry, which follows the platform ABI.

// Whether C returns `t` through a hidden pointer it passes first, so that every argument sits
// one place later: Win64, a struct of any size but 1, 2, 4 or 8 bytes; SysV, a MEMORY-class one.
bool cReturnsByHiddenPointer(const TypeRegistry& types, TypeInfo::ConstPointer t) {
    const TypeInfo* u = t->unwrap();
    if (u->kind != TypeInfo::Kind::STRUCT) return false;
#ifdef _WIN32
    static_cast<void>(types);
    return !(u->size == 1 || u->size == 2 || u->size == 4 || u->size == 8);
#else
    return !sysv::returnsInRegisters(types, t);
#endif
}

bool isFunctionPtr(TypeInfo::ConstPointer t) {
    return t && t->unwrap()->kind == TypeInfo::Kind::FUNCTION_PTR;
}

// An export's function_ptr parameters and result.
struct FnPtrShape {
    std::vector<size_t> params;   // indices of function_ptr parameters
    bool                ret;      // returns a function_ptr
};

FnPtrShape fnPtrShape(const TypeInfo::Signature& sig) {
    FnPtrShape s{{}, isFunctionPtr(sig[0])};
    const bool nullary = sig.size() == 2 && sig[1] && sig[1]->name == sym::TYPE_VOID;
    for (size_t i = 1; !nullary && i < sig.size(); ++i)
        if (isFunctionPtr(sig[i])) s.params.push_back(i - 1);
    return s;
}

// The thunk converting an export's function pointers, which jumps to (or, to convert a result,
// calls) `target`: the function, or its Win64 struct thunk. Each parameter is bound through its
// own site (`sites`, one per entry of shape.params), registered as an `F(addr)` cast registers
// one, so the image reserves its dispatch slot. Its frame (sub rsp, `*frameAlloc`) holds the
// callee's shadow space and, when it calls `target`, a copy of the caller's stack arguments
// beneath the saved argument registers; RSP is 16-aligned at every call.
StubCode fnPtrThunk(ObjectFile& obj, const TypeRegistry& types, const TypeInfo::Signature& sig,
                    const FnPtrShape& shape, const std::vector<uint32_t>& sites, uint32_t target,
                    size_t* frameAlloc) {
    // Where C places each argument: a function pointer is a pointer, everything else as the C
    // side of the boundary has it (sysv::fillArgClass), after a hidden result pointer if any.
    const bool nullary = sig.size() == 2 && sig[1] && sig[1]->name == sym::TYPE_VOID;
    const size_t n = nullary ? 0 : sig.size() - 1;
    if (n > 64) throw std::runtime_error("aot: an export with more than 64 parameters");
    x64::AbiArgClass cls[64];
    x64::AbiArgPlacement loc[64];
    for (size_t i = 0; i < n; ++i)
        if (!isFunctionPtr(sig[i + 1])) sysv::fillArgClass(types, sig[i + 1], nullptr, cls[i]);
    x64::abiClassifyArgs(cls, n, cReturnsByHiddenPointer(types, sig[0]), loc);
    size_t stackSlots = 0;
    for (size_t i = 0; i < n; ++i)
        if (loc[i].reg < 0) stackSlots += loc[i].stackSlots > 1 ? loc[i].stackSlots : 1u;

    const size_t shadow = x64::SHADOW_SPACE_SIZE;
    const size_t out = shadow + (shape.ret ? 8 * stackSlots : 0);
    const size_t gprAt = out;
    const size_t xmmAt = (gprAt + 8 * x64::NUM_PARAM_REGS + 15) / 16 * 16;
    size_t alloc = xmmAt + 16 * x64::NUM_XMM_PARAM_REGS;
    while (alloc % 16 != 8) alloc += 8;   // entry RSP is 8 off a 16 boundary
    // A caller's stack argument `s`, from this frame.
    auto callerStackArg = [&](size_t s) { return static_cast<int64_t>(alloc + 8 + shadow + 8 * s); };

    StubCode code;
    synth(code, Op::SUB_RI, x64::RSP, kSynthNone, static_cast<int64_t>(alloc), 0, 8);
    for (size_t k = 0; k < x64::NUM_PARAM_REGS; ++k)
        synth(code, Op::MOV_MR, x64::RSP, x64::PARAM_REG[k], 0, static_cast<int64_t>(gprAt + 8 * k), 8);
    for (size_t x = 0; x < x64::NUM_XMM_PARAM_REGS; ++x)
        synth(code, Op::MOVAPS_MR, x64::RSP, x64::XMM_PARAM_REG[x], 0, static_cast<int64_t>(xmmAt + 16 * x), 8);

    // Each pointer becomes its dispatch id where it arrived: a saved register or the caller's
    // stack slot, which the callee owns.
    const uint32_t bind = obj.undefinedSymbol("phorm_bind_foreign_ptr");
    for (size_t j = 0; j < shape.params.size(); ++j) {
        const x64::AbiArgPlacement& p = loc[shape.params[j]];
        int64_t at = 0;
        if (p.reg >= 0) {
            size_t k = 0;
            while (k < x64::NUM_PARAM_REGS && x64::PARAM_REG[k] != p.reg) ++k;
            if (k == x64::NUM_PARAM_REGS) throw std::logic_error("aot: a function pointer in no argument register");
            at = static_cast<int64_t>(gprAt + 8 * k);
        } else {
            at = callerStackArg(p.stackOrd);
        }
        synth(code, Op::MOV_RI, x64::PARAM_REG[0], kSynthNone, static_cast<int64_t>(sites[j]), 0, 8);
        synth(code, Op::MOV_RM, x64::PARAM_REG[1], x64::RSP, 0, at, 8);
        code.put({0xE8});   // call phorm_bind_foreign_ptr
        code.rel32(bind, 0);
        synth(code, Op::MOV_MR, x64::RSP, x64::RAX, 0, at, 8);
    }

    // The caller's stack arguments, where `target` will look for them below this frame.
    if (shape.ret)
        for (size_t s = 0; s < stackSlots; ++s) {
            synth(code, Op::MOV_RM, x64::RAX, x64::RSP, 0, callerStackArg(s), 8);
            synth(code, Op::MOV_MR, x64::RSP, x64::RAX, 0, static_cast<int64_t>(shadow + 8 * s), 8);
        }
    for (size_t x = 0; x < x64::NUM_XMM_PARAM_REGS; ++x)
        synth(code, Op::MOVAPS_RM, x64::XMM_PARAM_REG[x], x64::RSP, 0, static_cast<int64_t>(xmmAt + 16 * x), 8);
    for (size_t k = 0; k < x64::NUM_PARAM_REGS; ++k)
        synth(code, Op::MOV_RM, x64::PARAM_REG[k], x64::RSP, 0, static_cast<int64_t>(gprAt + 8 * k), 8);

    if (!shape.ret) {
        synth(code, Op::ADD_RI, x64::RSP, kSynthNone, static_cast<int64_t>(alloc), 0, 8);
        code.put({0xE9});   // jmp target
        code.rel32(target, 0);
    } else {
        code.put({0xE8});   // call target
        code.rel32(target, 0);
        synth(code, Op::MOV_RR, x64::PARAM_REG[0], x64::RAX, 0, 0, 8);
        code.put({0xE8});   // call phorm_c_callback: the dispatch id's C-callable address
        code.rel32(obj.undefinedSymbol("phorm_c_callback"), 0);
        synth(code, Op::ADD_RI, x64::RSP, kSynthNone, static_cast<int64_t>(alloc), 0, 8);
        synth(code, Op::X86_RET, kSynthNone, kSynthNone, 0, 0, 8);
    }
    *frameAlloc = alloc;
    return code;
}

#ifdef _WIN32
// ---- An export's thunk: where C and Phorm place a value differently (Win64) ----
//
// Win64 C passes and returns a struct of 1, 2, 4 or 8 bytes in a register and every other size
// by address; Phorm keeps up to 8 bytes in a register (passByPointer, returnByAddress). So a
// struct of 3, 5, 6 or 7 bytes is the one shape they disagree on: as a parameter C passes a
// pointer to its copy, and as a result C passes a hidden pointer first and expects it back in
// RAX. The thunk converts C's placement to Phorm's; an export with none goes straight to its code.

// The bytes of a struct C places by address and Phorm in a register, or 0.
size_t win64ByAddressOnlyInC(TypeInfo::ConstPointer t) {
    const TypeInfo* u = t->unwrap();
    if (u->kind != TypeInfo::Kind::STRUCT) return 0;
    const size_t bytes = u->size;
    return bytes == 3 || bytes == 5 || bytes == 6 || bytes == 7 ? bytes : 0;
}

// What an export's thunk converts.
struct ThunkShape {
    std::vector<bool>   isFp;          // per parameter: in an XMM register's position
    std::vector<size_t> byAddress;     // per parameter: win64ByAddressOnlyInC
    size_t              retByAddress;  // the result's: C's hidden pointer
};

ThunkShape thunkShape(const TypeRegistry& types, const TypeInfo::Signature& sig) {
    ThunkShape s{{}, {}, 0};
    const TypeInfo* ret = sig[0]->unwrap();
    if (!(ret->kind == TypeInfo::Kind::PRIMITIVE && ret->name == sym::TYPE_VOID))
        s.retByAddress = win64ByAddressOnlyInC(sig[0]);
    const bool nullary = sig.size() == 2 && sig[1] && sig[1]->name == sym::TYPE_VOID;
    for (size_t i = 1; !nullary && i < sig.size(); ++i) {
        s.isFp.push_back(types.isFloatingPoint(sig[i]));
        s.byAddress.push_back(win64ByAddressOnlyInC(sig[i]));
    }
    return s;
}

bool thunkNeeded(const ThunkShape& s) {
    return s.retByAddress != 0 ||
           std::any_of(s.byAddress.begin(), s.byAddress.end(), [](size_t b) { return b != 0; });
}

// The width of each of the two overlapping accesses that move `bytes` (3, 5, 6 or 7) without
// touching a byte past them: the low `w` bytes, and the `w` bytes ending at the last one.
uint8_t pieceWidth(size_t bytes) { return bytes == 3 ? 2 : 4; }

// dst = the `bytes` at [base], zero-extended. Clobbers RAX; dst may be base.
void loadStruct(StubCode& code, int dst, int base, size_t bytes) {
    const uint8_t w = pieceWidth(bytes);
    synth(code, Op::MOVX_RM, x64::RAX, base, 0, static_cast<int64_t>(bytes - w), w);
    synth(code, Op::SHL_RI, x64::RAX, kSynthNone, static_cast<int64_t>(8 * (bytes - w)), 0, 8);
    synth(code, Op::MOVX_RM, dst, base, 0, 0, w);
    synth(code, Op::OR_RR, dst, x64::RAX, 0, 0, 8);
}

// Replaces the pointer C passed at Win64 position `pos` -- a register, or the stack slot at
// [rsp + slotDisp] -- with the `bytes` it points at. Clobbers RAX and R10.
void loadStructInPlace(StubCode& code, size_t pos, int32_t slotDisp, size_t bytes) {
    if (pos < 4) {
        loadStruct(code, x64::PARAM_REG[pos], x64::PARAM_REG[pos], bytes);
        return;
    }
    synth(code, Op::MOV_RM, x64::R10, x64::RSP, 0, slotDisp, 8);
    loadStruct(code, x64::R10, x64::R10, bytes);
    synth(code, Op::MOV_MR, x64::RSP, x64::R10, 0, slotDisp, 8);
}

// The thunk for an export of `shape`, which jumps to or calls `function`. `framed` says whether
// it has a frame (push rbx; sub rsp, `frameAlloc`), which then needs unwind info.
StubCode win64Thunk(const ThunkShape& shape, uint32_t function, bool* framed, size_t* frameAlloc) {
    StubCode code;
    const size_t n = shape.isFp.size();
    if (!shape.retByAddress) {
        // Parameters only: each pointer becomes its value where it arrived (the callee owns its
        // stack arguments), then on to the function with the frame untouched.
        for (size_t i = 0; i < n; ++i)
            if (shape.byAddress[i])
                loadStructInPlace(code, i, static_cast<int32_t>(8 + 8 * i), shape.byAddress[i]);
        code.put({0xE9});   // jmp function
        code.rel32(function, 0);
        *framed = false;
        *frameAlloc = 0;
        return code;
    }
    // The result: C's hidden pointer arrives first, so every argument sits one position later
    // than Phorm's function expects it. Move each down a position into an outgoing area, call,
    // and store the result through the pointer, which C expects back in RAX.
    const size_t stackArgs = n > 4 ? n - 4 : 0;
    const size_t alloc = (32 + 8 * stackArgs + 15) / 16 * 16;   // RSP 16-aligned at the call
    const int32_t entryArgs = static_cast<int32_t>(alloc + 16);  // [rsp + this + 8p]: C's position p
    synth(code, Op::PUSH_R, x64::RBX, kSynthNone, 0, 0, 8);
    synth(code, Op::SUB_RI, x64::RSP, kSynthNone, static_cast<int64_t>(alloc), 0, 8);
    synth(code, Op::MOV_RR, x64::RBX, x64::RCX, 0, 0, 8);
    // In position order: position k is read by the move into k - 1 before the move into k.
    for (size_t k = 0; k < n; ++k) {
        const size_t p = k + 1;
        const int32_t from = entryArgs + static_cast<int32_t>(8 * p);
        const int32_t to = static_cast<int32_t>(8 * k);
        if (k >= 4) {
            synth(code, Op::MOV_RM, x64::R10, x64::RSP, 0, from, 8);
            synth(code, Op::MOV_MR, x64::RSP, x64::R10, 0, to, 8);
        } else if (shape.isFp[k]) {
            if (p < 4) synth(code, Op::MOVAPS_RR, static_cast<int>(k), static_cast<int>(p), 0, 0, 16);
            else       synth(code, Op::MOVSD_RM, static_cast<int>(k), x64::RSP, 0, from, 8);
        } else {
            if (p < 4) synth(code, Op::MOV_RR, x64::PARAM_REG[k], x64::PARAM_REG[p], 0, 0, 8);
            else       synth(code, Op::MOV_RM, x64::PARAM_REG[k], x64::RSP, 0, from, 8);
        }
    }
    for (size_t k = 0; k < n; ++k)
        if (shape.byAddress[k])
            loadStructInPlace(code, k, static_cast<int32_t>(8 * k), shape.byAddress[k]);
    code.put({0xE8});   // call function
    code.rel32(function, 0);
    const size_t bytes = shape.retByAddress;
    const uint8_t w = pieceWidth(bytes);
    synth(code, Op::MOV_MR, x64::RBX, x64::RAX, 0, 0, w);
    synth(code, Op::SHR_RI, x64::RAX, kSynthNone, static_cast<int64_t>(8 * (bytes - w)), 0, 8);
    synth(code, Op::MOV_MR, x64::RBX, x64::RAX, 0, static_cast<int64_t>(bytes - w), w);
    synth(code, Op::MOV_RR, x64::RAX, x64::RBX, 0, 0, 8);
    synth(code, Op::ADD_RI, x64::RSP, kSynthNone, static_cast<int64_t>(alloc), 0, 8);
    synth(code, Op::POP_R, x64::RBX, kSynthNone, 0, 0, 8);
    synth(code, Op::X86_RET, kSynthNone, kSynthNone, 0, 0, 8);
    *framed = true;
    *frameAlloc = alloc;
    return code;
}
#endif

// Where an export's C name goes: the function, or (Win64) its struct thunk when C places a
// value differently -- placed here, with its unwind description.
uint32_t placeStructThunk(ObjectFile& obj, size_t text, const AotExport& ex, uint32_t function,
                          const TypeRegistry& types, UnwindVec& unwinds) {
#ifdef _WIN32
    const ThunkShape shape = thunkShape(types, ex.callable->signature);
    if (!thunkNeeded(shape)) return function;
    bool framed = false;
    size_t frameAlloc = 0;
    uint32_t at = 0;
    const StubCode thunk = win64Thunk(shape, function, &framed, &frameAlloc);
    const uint32_t target = placeStub(obj, text, thunk, "phorm_thunk$" + ex.name, false, &at);
    if (framed) {
        // The frameless shape: push rbx, then sub rsp, stackSize + 8.
        const JitGprSave rbx{x64::RBX, 0};
        JitFrameDesc frame;
        frame.stackSize = frameAlloc - 8;
        frame.frameless = true;
        frame.gprSaves = &rbx;
        frame.numGprSaves = 1;
        describeStub(thunk, target, frame, ex.name + "'s thunk", unwinds);
    }
    return target;
#else
    static_cast<void>(obj);
    static_cast<void>(text);
    static_cast<void>(ex);
    static_cast<void>(types);
    static_cast<void>(unwinds);
    return function;   // SysV C and Phorm place structs alike
#endif
}

// Whether a shared library needs nothing of the runtime: its
// code addresses only its own functions, rodata and globals -- never the dispatch table -- and it
// has no hooks, threadlocals, static libraries, F(addr) sites, function-pointer globals or
// function-pointer exports (whose thunk binds through the runtime).
bool libraryNeedsNoRuntime(IR& ir, const ImageEntryFunctions& entries, bool staticLibraries,
                           const std::vector<Function*>& own, const EmittedVec& emitted,
                           const std::vector<AotExport>& exports) {
    if (staticLibraries || ir.ctx.tlsTotalSize() != 0 || !ir.callables.allForeignBindSites().empty())
        return false;
    for (const std::vector<Function*>* hooks : {&entries.init, &entries.thaw, &entries.entry,
                                                &entries.exit, &entries.fini})
        if (!hooks->empty()) return false;
    for (const AotExport& ex : exports) {
        const FnPtrShape s = fnPtrShape(ex.callable->signature);
        if (!s.params.empty() || s.ret) return false;
    }
    FlatSet<uint32_t> ownIds;
    for (const Function* f : own)
        if (f->funcId != UINT32_MAX) ownIds.insert(f->funcId);
    for (const Emitted& e : emitted)
        for (const Fixup& fx : e.fixups) {
            if (const RelocCallee* callee = std::get_if<RelocCallee>(&fx.target)) {
                if (!ownIds.count(callee->funcId)) return false;
            } else if (!std::holds_alternative<OpndRodata>(fx.target) &&
                       !std::holds_alternative<OpndGlobal>(fx.target)) {
                return false;
            }
        }
    // A function-pointer global holds a dispatch id, which only the dispatch table resolves.
    bool pointers = false;
    GlobalBlock scratch = initialGlobalBlock(ir);
    stampFunctionPointerGlobals(ir, scratch, 0, [&](const CallableInfo&) { pointers = true; });
    return !pointers;
}

// The C entry points of a runtime-free shared library: each export's C name is its
// function (or struct thunk) itself, with no guard, and `<module>_init` / `<module>_shutdown`
// are kept, doing nothing, so callers and the C header do not change. Returns the exported names.
std::vector<std::string> placeRuntimeFreeEntries(ObjectFile& obj, size_t text, ISymbol module,
                                                 const std::vector<AotExport>& exports,
                                                 const FlatMap<const Function*, uint32_t>& symbolOfFn,
                                                 const TypeRegistry& types, UnwindVec& unwinds) {
    std::vector<std::string> names;
    uint32_t at = 0;
    StubCode init;
    init.put({0x31, 0xC0, 0xC3});   // xor eax, eax ; ret -- initialized, nothing to do
    placeStub(obj, text, init, libraryInitName(module), true, &at);
    names.push_back(libraryInitName(module));
    StubCode shutdown;
    shutdown.put({0xC3});           // ret
    placeStub(obj, text, shutdown, libraryShutdownName(module), true, &at);
    names.push_back(libraryShutdownName(module));
    for (const AotExport& ex : exports) {
        const Function* f = ex.callable->function;
        auto fn = f ? symbolOfFn.find(f) : symbolOfFn.end();
        if (fn == symbolOfFn.end())
            throw std::runtime_error("aot: export '" + ex.name + "' has no body in the library");
        const uint32_t target = placeStructThunk(obj, text, ex, fn->second, types, unwinds);
        obj.defineSymbol(ex.name, text, obj.symbols[target].value, true, true);
        names.push_back(ex.name);
    }
    return names;
}

// The C entry points of a shared library, after every function: `<module>_init` and
// `<module>_shutdown` (tail jumps into image_library.cpp), and a guard stub per export under
// its C name, which goes straight to the function (or its thunk) once the library is
// initialized -- and, with `threadlocals`, once this thread has its per-thread block -- and
// otherwise through the slow path, which calls phorm_library_enter with the caller's arguments
// saved. `tlsBlockEntry` is the library's TLS block entry (placeTlsBlockEntry). Returns the
// exported names.
std::vector<std::string> placeLibraryEntries(ObjectFile& obj, size_t text, ISymbol module,
                                             const std::vector<AotExport>& exports,
                                             const FlatMap<const Function*, uint32_t>& symbolOfFn,
                                             const TypeRegistry& types, CallableRegistry& callables,
                                             bool threadlocals, uint32_t tlsBlockEntry,
                                             UnwindVec& unwinds) {
    uint32_t at = 0;
    const uint32_t slowSym = placeSlowPath(obj, text, unwinds);

    std::vector<std::string> names;
    auto tailJump = [&](const std::string& name, const char* target) {
        StubCode jump;
        jump.put({0xE9});
        jump.rel32(obj.undefinedSymbol(target), 0);
        placeStub(obj, text, jump, name, true, &at);
        names.push_back(name);
    };
    tailJump(libraryInitName(module), "phorm_library_init");
    tailJump(libraryShutdownName(module), "phorm_library_shutdown");

    const uint32_t readySym = obj.undefinedSymbol("phorm_library_ready");
    if (threadlocals && tlsBlockEntry == UINT32_MAX)
        throw std::logic_error("aot: a library with threadlocals and no TLS block entry");
    for (const AotExport& ex : exports) {
        const Function* f = ex.callable->function;
        auto fn = f ? symbolOfFn.find(f) : symbolOfFn.end();
        if (fn == symbolOfFn.end())
            throw std::runtime_error("aot: export '" + ex.name + "' has no body in the library");
        // Where the guard goes: the function, or (Win64) its thunk when C places a value
        // differently.
        uint32_t target = placeStructThunk(obj, text, ex, fn->second, types, unwinds);
        // Function pointers, in front of whatever the guard reached so far. (SysV C and Phorm
        // place structs alike, so this is SysV's only thunk.)
        const FnPtrShape fps = fnPtrShape(ex.callable->signature);
        if (!fps.params.empty() || fps.ret) {
            std::vector<uint32_t> sites;
            for (const CallableInfo* site : aotExportFnPtrSites(callables, ex)) sites.push_back(site->funcId);
            size_t frameAlloc = 0;
            const StubCode thunk = fnPtrThunk(obj, types, ex.callable->signature, fps, sites,
                                              target, &frameAlloc);
            target = placeStub(obj, text, thunk, "phorm_fnptr_thunk$" + ex.name, false, &at);
            JitFrameDesc frame;   // frameless: sub rsp, stackSize + 8
            frame.stackSize = frameAlloc - 8;
            frame.frameless = true;
            describeStub(thunk, target, frame, ex.name + "'s function-pointer thunk", unwinds);
        }
        StubCode guard;
        guard.put({0x80, 0x3D});                     // cmp byte [rip+ready], 0
        guard.rel32(readySym, -1);
        guard.put({0x00});
        if (threadlocals) {
            guard.put({0x74, 0x0F});                 // je slow
            guard.put({0xE8});                       // call phorm_library_tls_block
            guard.rel32(tlsBlockEntry, 0);
            guard.put({0x48, 0x85, 0xC0});           // test rax, rax
        }
        guard.put({0x74, 0x05});                     // je slow
        guard.put({0xE9});                           // jmp target
        guard.rel32(target, 0);
        guard.put({0x48, 0x8D, 0x05});               // slow: lea rax, [rip+target]
        guard.rel32(target, 0);
        guard.put({0xE9});                           // jmp phorm_library_slow
        guard.rel32(slowSym, 0);
        placeStub(obj, text, guard, ex.name, true, &at);
        names.push_back(ex.name);
    }
    return names;
}

}  // namespace

std::string aotWhyNotCType(const TypeRegistry& types, const TypeInfo* t, bool field) {
    return whyNotCType(types, t, field);
}

std::vector<const std::string*> aotLibraryTableNames(const AotLibraryManifest& m, bool charging) {
    std::vector<const std::string*> names;
    auto add = [&](const std::vector<std::string>& list) {
        for (const std::string& name : list) names.push_back(&name);
    };
    add(m.ids);
    add(m.slots);
    if (charging) {
        add(m.charging.ids);
        add(m.charging.slots);
    }
    for (const auto& [body, dtor] : m.frames) {
        names.push_back(&body);
        names.push_back(&dtor);
    }
    return names;
}

std::vector<CallableInfo*> aotExportFnPtrSites(CallableRegistry& callables, const AotExport& ex) {
    std::vector<CallableInfo*> sites;
    for (size_t i : fnPtrShape(ex.callable->signature).params) {
        // A late-bound native with the parameter's signature, as an F(addr) cast registers
        // one: the image reserves its slot as a foreign site.
        const ISymbol name = ISymbol::intern("__cexport_" + ex.name + "_" + std::to_string(i));
        const TypeInfo::Signature& sig = ex.callable->signature[i + 1]->unwrap()->fields.types;
        CallableInfo* site = callables.get(CallableRegistry::mangleName(name, sig), sym::NO_MODULE);
        if (!site) {
            site = callables.registerLateBoundNative(name, sig, sym::NO_MODULE);
            site->isForeignBindSite = true;
        } else if (!site->isForeignBindSite) {
            throw std::runtime_error("aot: '" + std::string(name.c_str()) +
                                     "' is already a callable that is not an F(addr) site");
        }
        sites.push_back(site);
    }
    return sites;
}

std::vector<AotExport> aotSharedExports(const IR& ir, ISymbol module) {
    const ModuleInterface* iface = ir.ctx.importedInterface(module);
    if (!iface)
        throw std::runtime_error("aot: no module '" + std::string(module.c_str()) +
                                 "' to build a shared library of");
    std::vector<std::string> refused;
    auto refuse = [&](const std::string& name, const std::string& why) {
        refused.push_back("'" + name + "' " + why);
    };
    std::vector<AotExport> exports;
    std::unordered_map<std::string, int> named;
    for (const ModuleInterface::FunctionSig& fn : iface->functions) {
        // Reached through syntax, not by name: an operator, a destructor, and the lifecycle
        // members the compiler writes.
        // A private declaration is in the interface for the module's own generics, not exported.
        if ((fn.flags & (FN_OPERATOR | FN_SYNTHESIZED | FN_PRIVATE)) || fn.name == sym::KW_DESTRUCTOR) continue;
        const std::string name = fn.name.c_str();
        const CallableInfo* ci = ir.callables.get(fn.mangledName, module);
        if (!ci)
            throw std::runtime_error("aot: export '" + name + "' of module '" +
                                     std::string(module.c_str()) + "' has no callable");
        if (ci->kind != CallableInfo::ImplKind::FUNCTION) {
            refuse(name, "is not a Phorm function");
            continue;
        }
        ++named[name];
        const TypeInfo::Signature& sig = ci->signature;
        const bool returnsVoid = sig[0] && sig[0]->unwrap()->kind == TypeInfo::Kind::PRIMITIVE &&
                                 sig[0]->unwrap()->name == sym::TYPE_VOID;
        bool callable = true;
        if (!returnsVoid) {
            const std::string why = whyNotCallableFromC(ir.types, sig[0]);
            if (!why.empty()) {
                refuse(name, "returns " + CallableRegistry::renderTypeName(sig[0]) + ", which " + why);
                callable = false;
            }
        }
        const bool nullary = sig.size() == 2 && sig[1] && sig[1]->name == sym::TYPE_VOID;
        for (size_t i = 1; !nullary && i < sig.size(); ++i) {
            const std::string why = whyNotCallableFromC(ir.types, sig[i]);
            if (!why.empty()) {
                refuse(name, "takes " + CallableRegistry::renderTypeName(sig[i]) + " (parameter " +
                             std::to_string(i) + "), which " + why);
                callable = false;
            }
        }
        if (callable) {
            std::vector<ISymbol> paramNames;
            for (const auto& param : fn.params) paramNames.push_back(param.first);
            exports.push_back({name, ci, std::move(paramNames)});
        }
    }
    // A generic is not in the interface's functions; its template is a callable.
    for (const auto& ci : ir.callables.allCallables())
        if (ci && ci->module == module && ci->kind == CallableInfo::ImplKind::GENERIC &&
            !ci->privateToModule && !ci->operatorFlag && ci->name != sym::KW_DESTRUCTOR)
            refuse(ci->name.c_str(), "is generic: a C entry point needs concrete types");
    for (const ModuleInterface::ActorSig& actor : iface->actors)
        refuse(actor.name.c_str(), "is an actor, not a function C can call");
    for (const auto& [name, count] : named)
        if (count > 1)
            refuse(name, "is overloaded (" + std::to_string(count) + " exports): a C name is one "
                         "function");
    for (const std::string& own : {libraryInitName(module), libraryShutdownName(module)})
        if (named.count(own)) refuse(own, "is the name of the library's own entry point");
    if (!refused.empty()) {
        std::sort(refused.begin(), refused.end());
        std::string msg = "aot: the shared library '" + std::string(module.c_str()) +
                          "' cannot export, as C entry points:";
        for (const std::string& r : refused) msg += "\n  " + r;
        throw std::runtime_error(msg);
    }
    std::sort(exports.begin(), exports.end(),
              [](const AotExport& a, const AotExport& b) { return a.name < b.name; });
    return exports;
}

// buildAotObject's state: the program's libraries and functions, the object being built, and
// the symbols and sections its phases hand on.
struct AotImageBuild {
    IR& ir;
    const ISymbol sharedModule;
    const bool shared;
    const ImageEntryFunctions entries;
    const std::vector<AotExport> exports;

    std::vector<std::pair<ISymbol, const AotLibraryManifest*>> libraryList{};
    FlatMap<ISymbol, const AotLibraryManifest*> libraries{};
    // What a library calls and does not own: the image defines it, and must let it be seen.
    std::unordered_set<std::string> requiredByLibrary{};
    std::vector<Function*> own{};
    std::vector<const Function*> fromLibrary{};
    FlatSet<uint32_t> directCallIds{};   // callees reached by `call rel32`
    std::vector<const CallableInfo*> libraryOnly{};
    FlatMap<uint32_t, const char*> nativeSymbolOf{};   // funcId -> linker symbol
    // The natives the COMPILER defines (the compiler as a library, comptime reflection): an
    // image that reaches one links transphorm too.
    FlatSet<uint32_t> compilerNatives{};
    ObjectFile obj{};
    // A compiler native's symbol is what puts transphorm on the link line.
    bool linksCompiler{};
    size_t text{};
    EmittedVec emitted{};
    UnwindVec unwinds{};
    FlatMap<const Function*, uint32_t> symbolOfFn{}; // every emitted function's symbol
    bool runtimeFree{};
    uint32_t tlsBlockEntry = UINT32_MAX;
    uint32_t preemptSlotsEntry = UINT32_MAX;
    std::vector<std::string> exportedNames{};
    FlatMap<uint32_t, uint32_t> symbolOf{};          // funcId -> symbol index
    std::vector<std::pair<uint32_t, uint32_t>> symbolOrder{};   // (funcId, symbol), emitted order
    uint32_t ehFramesSym{};
    uint32_t rodataSym{};
    uint32_t globalsSym{};
    std::vector<uint32_t> pointedAt{};   // funcIds a function-pointer global holds
    std::vector<std::string> unregistered{};   // first-seen order: reproducible ids
    std::unordered_map<std::string, uint32_t> unregisteredId{};
    uint32_t numIds{};
    std::vector<CallableInfo*> foreignSites{};
    uint32_t capacity{};
    size_t dispatch{};
    uint32_t dispatchSym{};
    uint32_t actorIdsSym{};
    FlatSet<uint32_t> tableEntry{};   // funcIds the table gives an address
    std::vector<std::pair<uint32_t, ExternFuncInfo*>> externs{};
    size_t rdata{};
    uint32_t tableSym{};

    void gatherLibraries();
    // A library whose charging member this program links (its actors reach it): the image then
    // provides what that member needs as well.
    bool linksCharging(ISymbol lib) const { return ir.ctx.chargingLibraries.count(lib) != 0; }
    bool libraryOwns(const Function& f) const;
    void collectFunctions();
    void emitAndPlace();
    void bindCallSymbols();
    void layoutData();
    uint32_t nativeSymbol(uint32_t funcId, const char* symbol);
    void fillEntry(uint32_t funcId, uint32_t symbol);
    bool reachThroughTable(uint32_t funcId);
    void requireImageId(uint32_t funcId, const std::string& what) const;
    void buildDispatch();
    uint32_t libraryTableId(ISymbol lib, const std::string& name);
    void defineLibraryIdsAndSlots();
    template <class AddressOf>
    bool placeImageFixup(const Emitted& e, const Fixup& fx, AddressOf& addressOf);
    uint32_t imageCallee(const Emitted& e, uint32_t funcId);
    uint32_t symbolFor(const Function* f);
    uint32_t hookSymbol(const Function* f, std::string AotLibraryManifest::*kind);
    void hookList(const std::vector<Function*>& fns, std::string AotLibraryManifest::*kind,
                  size_t listField, size_t countField);
    void pointHere(size_t field, uint64_t offset);
    void putCount(size_t field, uint64_t count);
    uint64_t appendString(const char* s);
    void alignRdata();
    void writeEntryHooks();
    void writeEntryArrays();
    AotObject finish();
};

// The static libraries the program imports, in module-name order so
// the link line and the object are reproducible. A library owns its module's functions, its
// hooks and its global block; the image provides what its manifest asks for.
void AotImageBuild::gatherLibraries() {
    for (const auto& [mod, iface] : ir.ctx.importedInterfaces)
        if (iface && iface->staticLibrary) libraryList.push_back({mod, &*iface->staticLibrary});
    std::sort(libraryList.begin(), libraryList.end(), [](const auto& a, const auto& b) {
        return std::strcmp(a.first.c_str(), b.first.c_str()) < 0;
    });
    libraries.insert(libraryList.begin(), libraryList.end());
    // A library built on another goes on the link line before it, the order a single-pass
    // archive search needs: dependents first, by what each was built against.
    {
        std::vector<std::pair<ISymbol, const AotLibraryManifest*>> ordered;
        std::vector<ISymbol> post;   // every library after those it is built on
        FlatSet<ISymbol> visited;
        std::function<void(ISymbol)> visit = [&](ISymbol lib) {
            if (!visited.insert(lib).second) return;
            for (const auto& [dep, hash] : libraries.at(lib)->builtAgainst) {
                const ISymbol d = ISymbol::intern(dep);
                if (libraries.count(d)) visit(d);
            }
            post.push_back(lib);
        };
        for (const auto& [mod, manifest] : libraryList) visit(mod);
        // Reversed: dependents first.
        for (auto it = post.rbegin(); it != post.rend(); ++it) ordered.push_back({*it, libraries.at(*it)});
        libraryList = std::move(ordered);
    }
    // A library's code baked in what it was compiled against; this program must have compiled
    // against exactly that, or the library's view of a struct or a global offset is wrong.
    for (const auto& [mod, manifest] : libraryList) {
        const std::string lib = mod.c_str();
        if (manifest->compilerHash != getCompilerHash())
            throw std::runtime_error("aot: static library '" + lib + "' was built by a different "
                                     "compiler; rebuild it (phorm --aot-static) with this one");
        for (const auto& [dep, hash] : manifest->builtAgainst) {
            auto it = ir.ctx.importedInterfaces.find(ISymbol::intern(dep));
            if (it == ir.ctx.importedInterfaces.end() || !it->second)
                throw std::runtime_error("aot: static library '" + lib + "' was built against "
                                         "module '" + dep + "', which this program does not import");
            if (it->second->sourceHash != hash)
                throw std::runtime_error("aot: static library '" + lib + "' was built against a "
                                         "different version of module '" + dep + "'; rebuild it "
                                         "(phorm --aot-static) against this program's modules");
        }
    }
#ifndef _WIN32
    // A static library's code reads its TCB slot at the process-constant offset, which a SysV
    // shared library does not have (its slot may sit in dynamic TLS).
    if (shared)
        for (const auto& [mod, manifest] : libraryList)
            if (!manifest->tls.empty())
                throw std::runtime_error("aot: static library '" + std::string(mod.c_str()) +
                                         "' uses threadlocals, which a shared library on this "
                                         "platform cannot link");
#endif
}

// Whether a library has `f`: a function its module wrote, or one of its served hooks.
bool AotImageBuild::libraryOwns(const Function& f) const {
    if (auto h = ir.depHookModule.find(&f); h != ir.depHookModule.end())
        return libraries.count(h->second) != 0;
    return f.homeSource && libraries.count(f.module) != 0;
}

// What the libraries require, the functions the image emits and the ones it reaches in a
// library, and the natives it links by symbol.
void AotImageBuild::collectFunctions() {
    for (const auto& [mod, manifest] : libraryList) {
        requiredByLibrary.insert(manifest->required.begin(), manifest->required.end());
        if (linksCharging(mod))
            requiredByLibrary.insert(manifest->charging.required.begin(),
                                     manifest->charging.required.end());
    }

    // Every function the program runs, an imported module's included: the image is the
    // whole program, as a JIT run's complete image is -- except what a static library owns,
    // which the program reaches by the library's symbol.
    for (const auto& f : ir.functions) {
        if (!f) continue;
        // No funcId: nothing calls it by one (a module's __phorm_init, reached only through
        // the entries table).
        if (f->funcId != UINT32_MAX) directCallIds.insert(f->funcId);
        if (libraryOwns(*f)) {
            fromLibrary.push_back(f.get());
            continue;
        }
        if (!JitCompiler::isEligible(*f, ir.types))
            throw std::runtime_error("aot: function '" + std::string(f->name.c_str()) +
                                     "' cannot be self-emitted");
        own.push_back(f.get());
    }
    // Placed in the ids' canonical order (the link barrier numbered them by module and name), a
    // function without an id by its name: the IR holds functions in the order the compile made
    // them, and a module served from its pmod makes its specializations at other points than a
    // fresh compile of it does.
    sortCanonically(own);
    // A library function the program has no body for -- its pmod dropped the IR -- is
    // called directly all the same, by the archive's symbol.
    for (const auto& ci : ir.callables.allCallables())
        if (ci && ci->inStaticLibrary && ci->funcId != UINT32_MAX && !ci->function) {
            libraryOnly.push_back(ci.get());
            directCallIds.insert(ci->funcId);
        }

    // An intrinsic's native function is linked by its symbol, by the rule the JIT's dispatch
    // table uses to find its address (buildFromIR). A foreign native not bound yet gets the
    // trap a JIT run installs. Any other has no table entry, and a reference to it throws below.
    for (const auto& info : ir.callables.getIntrinsicDispatchInfo()) {
        if (info.nativeFn) {
            // Registered by address (a handle type's lifecycle): its symbol is the one that
            // address is registered under. Reached through the table, never called directly.
            if (const IntrinsicNative* native = findIntrinsicNativeByAddress(info.nativeFn)) {
                nativeSymbolOf[info.funcId] = native->symbol;
                if (native->inCompiler) compilerNatives.insert(info.funcId);
            }
            continue;
        }
        if (const IntrinsicNative* native = findIntrinsicNative(info.mangledName, info.shortName)) {
            if (native->inCompiler) compilerNatives.insert(info.funcId);
            nativeSymbolOf[info.funcId] = native->symbol;
            directCallIds.insert(info.funcId);
        } else if (info.isNative) {
            nativeSymbolOf[info.funcId] = "phorm_unbound_foreign_trap";
        }
    }
}

// The program's code, emitted, cut to what it reaches and placed in `.text`; then the shared
// library's entry points.
void AotImageBuild::emitAndPlace() {
    // Every call into the link -- the object's own functions and the natives above -- is a
    // direct `call rel32` (RelocCallee) and becomes a REL32 against the callee's symbol.
    // Every other address the code holds is a fixup the first image has no section for, and
    // throws below.
    JitEmitContext emitCtx;
    emitCtx.callables = &ir.callables;
    emitCtx.jitDirectCallFuncIds = &directCallIds;
    emitCtx.imageCode = true;
    // A threadlocal's offset in the per-thread block is baked as a JIT run bakes it.
    emitCtx.tlsBlockBase = &ir.ctx.tlsBase;
    emitCtx.ownTlsBase = ir.ctx.importedTlsTotalSize;
    emitCtx.tlsThroughEntry = shared;

    text = obj.addSection(SectionKind::Code);
    // File-local: nothing outside the object names a Phorm function (calls and the entries
    // table are relocations in it), and a script's bare `free` must not meet the CRT's. The one
    // exception is a function a static library calls, which its archive names; a module
    // function's name carries its module, so it cannot meet a C symbol.
    EmittedCodeVec codes = emitCode(own, emitCtx);
    // Only what the program reaches goes in the image (keepReachable): from main or the exports,
    // the module hooks, the threadlocal destructors, the function-pointer globals' targets, and
    // whatever a static library names -- by symbol, or by id, slot or frame in its manifest.
    {
        std::vector<const Function*> roots;
        if (entries.main) roots.push_back(entries.main);
        for (const std::vector<Function*>* hooks : {&entries.init, &entries.thaw, &entries.entry,
                                                    &entries.exit, &entries.fini})
            roots.insert(roots.end(), hooks->begin(), hooks->end());
        for (const AotExport& ex : exports) roots.push_back(ex.callable->function);
        std::unordered_set<std::string> namedByLibrary;
        for (const auto& [mod, manifest] : libraryList) {
            auto name = [&](const std::vector<std::string>& names) {
                namedByLibrary.insert(names.begin(), names.end());
            };
            name(manifest->ids);
            name(manifest->slots);
            if (linksCharging(mod)) {
                name(manifest->charging.ids);
                name(manifest->charging.slots);
            }
            for (const auto& [body, dtor] : manifest->frames) {
                namedByLibrary.insert(body);
                namedByLibrary.insert(dtor);
            }
        }
        for (const Function* f : own)
            if (requiredByLibrary.count(aotSymbolName(ir, *f)) || namedByLibrary.count(f->name.c_str()))
                roots.push_back(f);
        std::vector<uint32_t> rootIds;
        for (const TlsDestructor& d : tlsDestructors(ir)) rootIds.push_back(d.funcId);
        GlobalBlock scratch = initialGlobalBlock(ir);
        stampFunctionPointerGlobals(ir, scratch, 0, [&](const CallableInfo& target) {
            if (target.funcId != UINT32_MAX) rootIds.push_back(target.funcId);
        });
        keepReachable(own, codes, roots, rootIds, ir.callables);
    }
    placeCode(obj, text, codes,
              [&](const Function& f) {
                  const std::string name = aotSymbolName(ir, f);
                  return FunctionSymbol{name, requiredByLibrary.count(name) != 0};
              },
              emitted, unwinds, symbolOfFn);
    // A shared library that needs nothing of the runtime links none of it.
    runtimeFree =
        shared && libraryNeedsNoRuntime(ir, entries, !libraryList.empty(), own, emitted, exports);
    // A shared library's TLS block entry: what its threadlocal accesses call (OpndTlsBlockFn) and
    // its guards ask.
    if (shared && !runtimeFree) {
        tlsBlockEntry = placeTlsBlockEntry(obj, text, unwinds);
        // And what its inline preemption checks call (OpndTlsBlockFn::preemptSlots).
        preemptSlotsEntry = placePreemptSlotsEntry(obj, text, unwinds);
    }
    if (runtimeFree)
        exportedNames = placeRuntimeFreeEntries(obj, text, sharedModule, exports, symbolOfFn,
                                                ir.types, unwinds);
    else if (shared)
        exportedNames = placeLibraryEntries(obj, text, sharedModule, exports, symbolOfFn, ir.types,
                                            ir.callables, ir.ctx.tlsTotalSize() != 0,
                                            tlsBlockEntry, unwinds);
}

// Each callee's symbol by funcId -- the object's own, a library's by its archive's -- and the
// unwind frames.
void AotImageBuild::bindCallSymbols() {
    // In emission order, not the map's, so the relocations and so the object are reproducible.
    for (const Emitted& e : emitted)
        if (e.func->funcId != UINT32_MAX) {
            symbolOf[e.func->funcId] = symbolOfFn.at(e.func);
            symbolOrder.push_back({e.func->funcId, symbolOfFn.at(e.func)});
        }
    // A library's function is its archive's symbol, under the same call name -- with a body
    // here or without one. Only one something reaches: the program's calls and what the
    // archive names are live at the link barrier, and the rest needs no entry (a call the
    // program folded away, a library function nothing here uses).
    const uint32_t live = ir.callables.liveFuncIds();
    for (const Function* f : fromLibrary)
        if (f->funcId < live && !ir.depHookModule.count(f)) {
            const uint32_t symbol = obj.undefinedSymbol(f->name.c_str());
            symbolOf[f->funcId] = symbol;
            symbolOrder.push_back({f->funcId, symbol});
        }
    for (const CallableInfo* ci : libraryOnly)
        if (ci->funcId < live && !symbolOf.count(ci->funcId)) {
            const uint32_t symbol = obj.undefinedSymbol(qualifiedCallName(ci).c_str());
            symbolOf[ci->funcId] = symbol;
            symbolOrder.push_back({ci->funcId, symbol});
        }

    ehFramesSym = writeUnwind(obj, unwinds, "phorm_eh_frames", false);
}

// The data the code addresses, laid out as a JIT run lays it out: the rodata block, and
// the global block (imported modules' blocks at their bases, then the program's own).
// The rodata block is WRITABLE, as a JIT run's is: __phorm_thaw relocates each frozen
// #run image in place at startup (generateThawFunction).
void AotImageBuild::layoutData() {
    const size_t rodata = obj.addSection(SectionKind::Data);
    obj.sectionBytes(rodata).assign(ir.rodata.data.begin(), ir.rodata.data.end());
    rodataSym = obj.defineSymbol("phorm_rodata", rodata, 0, false, false);
    const size_t data = obj.addSection(SectionKind::Data);
    GlobalBlock globals = initialGlobalBlock(ir);
    stampFunctionPointerGlobals(ir, globals, 0, [&](const CallableInfo& target) {
        if (target.funcId != UINT32_MAX) pointedAt.push_back(target.funcId);
    });
    obj.sectionBytes(data).assign(globals.begin(), globals.end());
    globalsSym = obj.defineSymbol("phorm_globals", data, 0, false, false);
    // A library's threadlocal accesses add a module's base in the per-thread block, which this
    // image lays out.
    std::unordered_set<std::string> tlsDefined;
    for (const auto& [mod, manifest] : libraryList)
        for (const std::string& t : manifest->tls)
            if (tlsDefined.insert(t).second) {
                auto it = ir.ctx.tlsBase.find(ISymbol::intern(t));
                if (it == ir.ctx.tlsBase.end())
                    throw std::runtime_error("aot: static library '" + std::string(mod.c_str()) +
                                             "' uses threadlocals of module '" + t + "', which has "
                                             "no slice of this program's per-thread block");
                obj.defineAbsoluteSymbol("phorm_tlsbase$" + t, static_cast<uint32_t>(it->second));
            }
    // A library addresses another module's globals by that module's block symbol, which sits
    // at the module's base in this block.
    // Another library's block is its own archive's.
    std::unordered_set<std::string> blocksDefined;
    for (const auto& [mod, manifest] : libraryList)
        for (const std::string& g : manifest->globals)
            if (!libraries.count(ISymbol::intern(g)) && blocksDefined.insert(g).second) {
                const size_t base = globalBlockBase(&ir.ctx.importBase, ir.ctx.importedTotalSize,
                                                    ISymbol::intern(g));
                obj.defineSymbol("phorm_globals$" + g, data, static_cast<uint32_t>(base), true, false);
            }
}

// A native's symbol, wherever the code references one; a compiler native's is what puts
// transphorm on the link line.
uint32_t AotImageBuild::nativeSymbol(uint32_t funcId, const char* symbol) {
    if (compilerNatives.count(funcId)) linksCompiler = true;
    return obj.undefinedSymbol(symbol);
}

void AotImageBuild::fillEntry(uint32_t funcId, uint32_t symbol) {
    requireImageId(funcId, "a dispatch-table entry");
    obj.addReloc(dispatch, funcId * 8, symbol, RelocKind::Abs64);
    tableEntry.insert(funcId);
}

// True when `funcId` has (or now gets) a table entry.
// An id the image holds is one its table has: below numIds. Past it is a callable the link
// barrier did not find live (programLiveCallables), which this image would call into nothing.
void AotImageBuild::requireImageId(uint32_t funcId, const std::string& what) const {
    if (funcId < numIds) return;
    const CallableInfo* ci = ir.callables.getByFuncId(funcId);
    throw std::runtime_error("aot: " + what + " holds funcId " + std::to_string(funcId) + " (" +
                             (ci ? std::string(qualifiedCallName(ci).c_str()) : std::string("no callable")) +
                             "), past the image's " + std::to_string(numIds) +
                             " (a callable the link barrier did not count live)");
}

bool AotImageBuild::reachThroughTable(uint32_t funcId) {
    if (tableEntry.count(funcId)) return true;
    auto native = nativeSymbolOf.find(funcId);
    if (native == nativeSymbolOf.end()) return false;
    fillEntry(funcId, nativeSymbol(funcId, native->second));
    return true;
}

void AotImageBuild::buildDispatch() {
    // The dispatch table (funcId -> entry) the image publishes at startup: what an indirect
    // call, a function-pointer global and the runtime's own funcId calls (closures, frame
    // destructors) go through. The linker fills the object's functions; the externs are bound
    // at startup (PhormImageExtern); a native gets its entry only when something reaches it
    // through the table, since naming every native would link the compiler-API ones
    // (phorm_compile, phorm_decl_*), which live in transphorm. Every other entry stays 0.
    //
    // A program with `F(addr)` casts gets spare slots past the registry's ids: a further
    // DISTINCT address bound through one site mints a slot (foreign_bind.h), and the table
    // cannot move to grow, since the code bakes its base. Running out is a fatal diagnostic.
    // A library function whose id or slot its library needs but which this program never
    // registered -- a private one nothing in the program names, with no body here since its pmod
    // dropped it -- is numbered after the registry's ids, its slot the archive's symbol.
    // The registry's live ids (liveFuncIds): what the program reaches is numbered first, so the
    // table neither holds nor depends on the rest. What a linked library names is among them
    // (the link barrier counts it live), so its unregistered names, numbered past them, cannot
    // meet a registered id.
    const uint32_t registryIds = ir.callables.liveFuncIds();
    for (const auto& [mod, manifest] : libraryList) {
        // What the library defines: its own functions, and its local copies, which it names
        // `<module>$...` (buildAotLibraryObject) -- a specialization, a frame destructor.
        std::unordered_set<std::string> owned;
        for (const AotLibraryManifest::Owned& o : manifest->owned) owned.insert(o.name);
        if (linksCharging(mod))
            for (const AotLibraryManifest::Owned& o : manifest->charging.owned) owned.insert(o.name);
        const std::string localPrefix = std::string(mod.c_str()) + "$";
        auto number = [&](const std::string& name) {
            if (unregisteredId.count(name)) return;
            if (!owned.count(name) && name.compare(0, localPrefix.size(), localPrefix) != 0) return;
            if (ir.callables.resolveCallName(ISymbol::intern(name))) return;
            unregisteredId[name] = registryIds + static_cast<uint32_t>(unregistered.size());
            unregistered.push_back(name);
        };
        for (const std::string* name : aotLibraryTableNames(*manifest, linksCharging(mod))) number(*name);
    }
    numIds = registryIds + static_cast<uint32_t>(unregistered.size());
    // Every F(addr) site: the link barrier counts each one live (programLiveCallables).
    foreignSites = ir.callables.allForeignBindSites();
    constexpr uint32_t kSpareForeignSlots = 256;
    // A runtime-free library's code never reaches the table, so it has none.
    capacity =
        runtimeFree ? 0 : numIds + (foreignSites.empty() ? 0 : kSpareForeignSlots);
    dispatch = obj.addSection(SectionKind::Data);
    obj.sectionBytes(dispatch).assign(size_t(capacity) * 8, 0);
    // A static library's indirect calls address the table by this name.
    dispatchSym = obj.defineSymbol("phorm_dispatch", dispatch, 0,
                                   !libraryList.empty(), false);
    // Actor code's indirect calls map a funcId to its charging version's first: every slot of
    // the table's capacity, itself unless the function has one.
    const size_t actorIdData = obj.addSection(SectionKind::Data);
    {
        std::vector<uint64_t> ids(capacity);
        for (uint32_t id = 0; id < capacity; ++id) ids[id] = id;
        // Below numIds: an id past it is no function of this image (a spare foreign slot is
        // minted at run time and has no charging version).
        for (const auto& ci : ir.callables.allCallables())
            if (ci && ci->actorCharging && ci->funcId < numIds && ci->actorCharging->funcId < numIds)
                ids[ci->funcId] = ci->actorCharging->funcId;
        const auto* raw = reinterpret_cast<const uint8_t*>(ids.data());
        obj.sectionBytes(actorIdData).assign(raw, raw + ids.size() * sizeof(uint64_t));
    }
    actorIdsSym = obj.defineSymbol("phorm_actor_ids", actorIdData, 0,
                                   !libraryList.empty(), false);
    if (!runtimeFree)
        for (const auto& [funcId, symbol] : symbolOrder) fillEntry(funcId, symbol);
    for (const std::string& name : unregistered) fillEntry(unregisteredId.at(name), obj.undefinedSymbol(name));
    // The program's externs: a live one's id is below numIds; one past it is a declaration the
    // program never reaches (a cached module's), which the image neither binds nor loads.
    for (const auto& [funcId, ext] : ir.callables.externsByFuncId())
        if (funcId < numIds) {
            externs.push_back({funcId, ext});
            tableEntry.insert(funcId);
        }
    for (uint32_t funcId : pointedAt)
        if (!reachThroughTable(funcId))
            throw std::runtime_error("aot: a function-pointer global holds funcId " +
                                     std::to_string(funcId) + ", which has no address in the image");
}

// What the libraries' code takes by id or by slot (their manifests): `phorm_fid$<name>`, an
// absolute symbol holding the id, and `phorm_slot$<name>` at its entry, which must hold the
// function -- a library's own by its archive's symbol, any other as the image places it.
uint32_t AotImageBuild::libraryTableId(ISymbol lib, const std::string& name) {
    if (auto it = unregisteredId.find(name); it != unregisteredId.end()) return it->second;
    const CallableInfo* ci = ir.callables.resolveCallName(ISymbol::intern(name));
    if (!ci || ci->funcId == UINT32_MAX)
        throw std::runtime_error("aot: static library '" + std::string(lib.c_str()) +
                                 "' takes the id of '" + name + "', which names no function here");
    if (!reachThroughTable(ci->funcId)) {
        if (!libraries.count(ci->module))
            throw std::runtime_error("aot: static library '" + std::string(lib.c_str()) +
                                     "' takes the id of '" + name + "', which has no address "
                                     "in the image");
        fillEntry(ci->funcId, obj.undefinedSymbol(name));
    }
    return ci->funcId;
}

void AotImageBuild::defineLibraryIdsAndSlots() {
    std::unordered_set<std::string> idDefined, slotDefined;
    auto defineIdsAndSlots = [&](ISymbol mod, const std::vector<std::string>& ids,
                                 const std::vector<std::string>& slots) {
        for (const std::string& name : ids)
            if (idDefined.insert(name).second)
                obj.defineAbsoluteSymbol("phorm_fid$" + name, libraryTableId(mod, name));
        for (const std::string& name : slots)
            if (slotDefined.insert(name).second)
                obj.defineSymbol("phorm_slot$" + name, dispatch, libraryTableId(mod, name) * 8,
                                 true, false);
    };
    for (const auto& [mod, manifest] : libraryList) {
        defineIdsAndSlots(mod, manifest->ids, manifest->slots);
        if (linksCharging(mod)) defineIdsAndSlots(mod, manifest->charging.ids, manifest->charging.slots);
    }
}

template <class AddressOf>
bool AotImageBuild::placeImageFixup(const Emitted& e, const Fixup& fx, AddressOf& addressOf) {
    if (const OpndGlobal* g = std::get_if<OpndGlobal>(&fx.target)) {
        // A static library's globals live in its own block: the program's copy of that
        // module's block is never initialized, the library's init runs on its own.
        if (libraries.count(g->module)) {
            addressOf(obj.undefinedSymbol(std::string("phorm_globals$") + g->module.c_str()),
                      g->offset);
            return true;
        }
        const size_t base =
            globalBlockBase(&ir.ctx.importBase, ir.ctx.importedTotalSize, g->module);
        addressOf(globalsSym, static_cast<int64_t>(base) + g->offset);
        return true;
    }
    if (const OpndTableEntry* t = std::get_if<OpndTableEntry>(&fx.target)) {
        if (!reachThroughTable(t->funcId))
            throw std::runtime_error("aot: '" + std::string(e.func->name.c_str()) +
                                     "' calls " + fixupTargetText(fx.target, &ir.callables) +
                                     ", which has no address in the image");
        addressOf(dispatchSym, static_cast<int64_t>(t->funcId) * 8);
        return true;
    }
    if (std::holds_alternative<OpndTableBase>(fx.target)) {
        addressOf(dispatchSym, 0);
        return true;
    }
    if (std::holds_alternative<OpndActorIds>(fx.target)) {
        addressOf(actorIdsSym, 0);
        return true;
    }
    if (const OpndTlsBlockFn* fn = std::get_if<OpndTlsBlockFn>(&fx.target)) {
        const uint32_t entry = fn->preemptSlots ? preemptSlotsEntry : tlsBlockEntry;
        if (entry == UINT32_MAX)
            throw std::logic_error("aot: '" + std::string(e.func->name.c_str()) +
                                   "' asks a TLS entry only a shared library has");
        addressOf(entry, 0);
        return true;
    }
    // The image numbers every id itself (its dispatch table is this registry's).
    if (const OpndFuncId* id = std::get_if<OpndFuncId>(&fx.target)) {
        if (fx.pcRel || fx.width != 4)
            throw std::runtime_error("aot: a funcId fixup in '" +
                                     std::string(e.func->name.c_str()) + "' is not an imm32");
        requireImageId(id->funcId, "a funcId fixup in '" + std::string(e.func->name.c_str()) + "'");
        std::memcpy(obj.sectionBytes(text).data() + e.at + fx.field, &id->funcId, 4);
        return true;
    }
    return false;
}

uint32_t AotImageBuild::imageCallee(const Emitted& e, uint32_t funcId) {
    if (auto ownSym = symbolOf.find(funcId); ownSym != symbolOf.end())
        return ownSym->second;
    if (auto native = nativeSymbolOf.find(funcId); native != nativeSymbolOf.end())
        return nativeSymbol(funcId, native->second);
    throw std::runtime_error("aot: '" + std::string(e.func->name.c_str()) +
                             "' calls funcId " + std::to_string(funcId) +
                             " directly, but it is neither in the object nor a native");
}

uint32_t AotImageBuild::symbolFor(const Function* f) {
    auto it = symbolOfFn.find(f);
    if (it == symbolOfFn.end())
        throw std::runtime_error("aot: entry function '" + std::string(f->name.c_str()) +
                                 "' is not among the object's functions");
    return it->second;
}

// A static library's served hook is its archive's, named by `kind` in its manifest, in the
// module's place in the dependency order.
uint32_t AotImageBuild::hookSymbol(const Function* f, std::string AotLibraryManifest::*kind) {
    if (auto h = ir.depHookModule.find(f); h != ir.depHookModule.end())
        if (auto lib = libraries.find(h->second); lib != libraries.end()) {
            const std::string& name = lib->second->*kind;
            if (name.empty())
                throw std::runtime_error("aot: static library '" + std::string(h->second.c_str()) +
                                         "' has a hook '" + f->name.c_str() + "' its manifest "
                                         "does not name");
            return obj.undefinedSymbol(name);
        }
    return symbolFor(f);
}

void AotImageBuild::hookList(const std::vector<Function*>& fns, std::string AotLibraryManifest::*kind,
                             size_t listField, size_t countField) {
    const uint64_t count = fns.size();
    std::memcpy(obj.sectionBytes(rdata).data() + countField, &count, 8);
    if (fns.empty()) return;
    const uint64_t at = obj.sectionBytes(rdata).size();
    obj.sectionBytes(rdata).resize(at + 8 * fns.size(), 0);
    for (size_t i = 0; i < fns.size(); ++i)
        obj.addReloc(rdata, static_cast<uint32_t>(at + 8 * i), hookSymbol(fns[i], kind),
                     RelocKind::Abs64);
    std::memcpy(obj.sectionBytes(rdata).data() + listField, &at, 8);   // the table's own address + at
    obj.addReloc(rdata, static_cast<uint32_t>(listField), tableSym, RelocKind::Abs64);
}

// A field of the table that points at `offset` in this same section.
void AotImageBuild::pointHere(size_t field, uint64_t offset) {
    std::memcpy(obj.sectionBytes(rdata).data() + field, &offset, 8);
    obj.addReloc(rdata, static_cast<uint32_t>(field), tableSym, RelocKind::Abs64);
}

void AotImageBuild::putCount(size_t field, uint64_t count) {
    std::memcpy(obj.sectionBytes(rdata).data() + field, &count, 8);
}

uint64_t AotImageBuild::appendString(const char* s) {
    const uint64_t at = obj.sectionBytes(rdata).size();
    const size_t n = std::strlen(s) + 1;
    obj.sectionBytes(rdata).insert(obj.sectionBytes(rdata).end(), s, s + n);
    return at;
}

void AotImageBuild::alignRdata() {
    while (obj.sectionBytes(rdata).size() % 8 != 0) obj.sectionBytes(rdata).push_back(0);
}

// The table image_main.cpp hands to phorm_run_image: main, and each hook list as an array
// of function addresses after the table, in the order imageEntryFunctions gives.
void AotImageBuild::writeEntryHooks() {
    rdata = obj.addSection(SectionKind::ReadOnlyData);
    tableSym = obj.defineSymbol("phorm_image_entries", rdata, 0, true, false);
    std::vector<uint8_t>& table = obj.sectionBytes(rdata);
    table.assign(sizeof(PhormImageEntries), 0);
    if (entries.main) {
        table[offsetof(PhormImageEntries, mainAcceptsArgs)] = entries.mainAcceptsArgs ? 1 : 0;
        obj.addReloc(rdata, offsetof(PhormImageEntries, main), symbolFor(entries.main), RelocKind::Abs64);
    }
    hookList(entries.init, &AotLibraryManifest::init, offsetof(PhormImageEntries, init),
             offsetof(PhormImageEntries, initCount));
    hookList(entries.thaw, &AotLibraryManifest::thaw, offsetof(PhormImageEntries, thaw),
             offsetof(PhormImageEntries, thawCount));
    hookList(entries.entry, &AotLibraryManifest::entry, offsetof(PhormImageEntries, entry),
             offsetof(PhormImageEntries, entryCount));
    hookList(entries.exit, &AotLibraryManifest::exit, offsetof(PhormImageEntries, exit),
             offsetof(PhormImageEntries, exitCount));
    hookList(entries.fini, &AotLibraryManifest::fini, offsetof(PhormImageEntries, fini),
             offsetof(PhormImageEntries, finiCount));
}

// The rest of the entries table: the dispatch table, and the arrays after it -- the externs,
// the frame and threadlocal destructors, the F(addr) sites, the unwind frames, the flag hashes.
void AotImageBuild::writeEntryArrays() {
    obj.addReloc(rdata, offsetof(PhormImageEntries, dispatch), dispatchSym, RelocKind::Abs64);
    putCount(offsetof(PhormImageEntries, dispatchCount), numIds);

    // The externs: (funcId, library, symbol), the strings after the array.
    if (!externs.empty()) {
        alignRdata();
        const uint64_t array = obj.sectionBytes(rdata).size();
        obj.sectionBytes(rdata).resize(array + sizeof(PhormImageExtern) * externs.size(), 0);
        for (size_t i = 0; i < externs.size(); ++i) {
            const auto& [funcId, ext] = externs[i];
            const size_t entry = array + sizeof(PhormImageExtern) * i;
            const uint64_t id = funcId;
            std::memcpy(obj.sectionBytes(rdata).data() + entry + offsetof(PhormImageExtern, funcId), &id, 8);
            pointHere(entry + offsetof(PhormImageExtern, library), appendString(ext->libraryPath.c_str()));
            pointHere(entry + offsetof(PhormImageExtern, symbol), appendString(ext->symbolName.c_str()));
        }
        pointHere(offsetof(PhormImageEntries, externs), array);
        // Binding them is a step only an image with externs names, so only it links the
        // library loader.
        obj.addReloc(rdata, offsetof(PhormImageEntries, bindExterns),
                     obj.undefinedSymbol("phorm_image_bind_externs"), RelocKind::Abs64);
    }
    putCount(offsetof(PhormImageEntries, externCount), externs.size());

    // The frame destructors, for actor and coroutine teardown: what buildFromIR registers.
    std::vector<PhormImageFrameDtor> frameDtors;
    for (const Function* f : own) {
        if (f->funcId == UINT32_MAX) continue;
        const Function* body = frameDtorBodyOf(*f, ir.callables);
        if (body && body->funcId != UINT32_MAX) {
            requireImageId(body->funcId, "the frame destructor table");
            requireImageId(f->funcId, "the frame destructor table");
            frameDtors.push_back({body->funcId, f->funcId});
        }
    }
    // A library's, by the ids this image gives them.
    for (const auto& [mod, manifest] : libraryList)
        for (const auto& [body, dtor] : manifest->frames)
            frameDtors.push_back({libraryTableId(mod, body), libraryTableId(mod, dtor)});
    if (!frameDtors.empty()) {
        alignRdata();
        const uint64_t array = obj.sectionBytes(rdata).size();
        const auto* bytes = reinterpret_cast<const uint8_t*>(frameDtors.data());
        obj.sectionBytes(rdata).insert(obj.sectionBytes(rdata).end(), bytes,
                                       bytes + sizeof(PhormImageFrameDtor) * frameDtors.size());
        pointHere(offsetof(PhormImageEntries, frameDtors), array);
    }
    putCount(offsetof(PhormImageEntries, frameDtorCount), frameDtors.size());

    // The per-thread block and each module's destructor, as the interpreter registers them.
    putCount(offsetof(PhormImageEntries, tlsBlockSize), ir.ctx.tlsTotalSize());
    std::vector<PhormImageTlsDtor> tlsDtors;
    if (ir.ctx.tlsTotalSize() != 0)
        for (const TlsDestructor& d : tlsDestructors(ir)) {
            requireImageId(d.funcId, "the threadlocal destructor table");
            tlsDtors.push_back({d.funcId, d.base});
        }
    if (!tlsDtors.empty()) {
        alignRdata();
        const uint64_t array = obj.sectionBytes(rdata).size();
        const auto* bytes = reinterpret_cast<const uint8_t*>(tlsDtors.data());
        obj.sectionBytes(rdata).insert(obj.sectionBytes(rdata).end(), bytes,
                                       bytes + sizeof(PhormImageTlsDtor) * tlsDtors.size());
        pointHere(offsetof(PhormImageEntries, tlsDtors), array);
    }
    putCount(offsetof(PhormImageEntries, tlsDtorCount), tlsDtors.size());

    // The F(addr) sites, which startup sets to trap until the program binds them.
    putCount(offsetof(PhormImageEntries, dispatchCapacity), capacity);
    if (!foreignSites.empty()) {
        alignRdata();
        const uint64_t array = obj.sectionBytes(rdata).size();
        for (const CallableInfo* site : foreignSites) {
            if (site->funcId >= numIds)
                throw std::runtime_error("aot: F(addr) site '" + std::string(site->name.c_str()) +
                                         "' has no funcId in the registry");
            const uint64_t id = site->funcId;
            const auto* bytes = reinterpret_cast<const uint8_t*>(&id);
            obj.sectionBytes(rdata).insert(obj.sectionBytes(rdata).end(), bytes, bytes + 8);
        }
        pointHere(offsetof(PhormImageEntries, foreignSites), array);
        obj.addReloc(rdata, offsetof(PhormImageEntries, bindForeignSites),
                     obj.undefinedSymbol("phorm_image_bind_foreign_sites"), RelocKind::Abs64);
    }
    putCount(offsetof(PhormImageEntries, foreignSiteCount), foreignSites.size());

    // The unwind frames to register: the image's own, then each library's.
    std::vector<uint32_t> frameBlobs;
    if (ehFramesSym != UINT32_MAX) frameBlobs.push_back(ehFramesSym);
    for (const auto& [mod, manifest] : libraryList) {
        if (!manifest->ehFrames.empty()) frameBlobs.push_back(obj.undefinedSymbol(manifest->ehFrames));
        if (linksCharging(mod) && !manifest->charging.ehFrames.empty())
            frameBlobs.push_back(obj.undefinedSymbol(manifest->charging.ehFrames));
    }
    if (!frameBlobs.empty()) {
        alignRdata();
        const uint64_t array = obj.sectionBytes(rdata).size();
        obj.sectionBytes(rdata).resize(array + 8 * frameBlobs.size(), 0);
        for (size_t i = 0; i < frameBlobs.size(); ++i)
            obj.addReloc(rdata, static_cast<uint32_t>(array + 8 * i), frameBlobs[i], RelocKind::Abs64);
        pointHere(offsetof(PhormImageEntries, ehFrames), array);
    }
    putCount(offsetof(PhormImageEntries, ehFrameCount), frameBlobs.size());

    // Every flag this compiler knows, as sorted name hashes: the image links only the runtime's
    // (runtime_flags.h), and these let it skip the compiler's in PHORM_FLAGS or a config file
    // instead of reporting each as unknown (FlagRegistry::setForeignFlagNames).
    std::vector<uint64_t> flagHashes;
    for (const Flag* f : FlagRegistry::instance().flags()) flagHashes.push_back(flagNameHash(f->canonical()));
    std::sort(flagHashes.begin(), flagHashes.end());
    if (!flagHashes.empty()) {
        alignRdata();
        const uint64_t hashes = obj.sectionBytes(rdata).size();
        const auto* bytes = reinterpret_cast<const uint8_t*>(flagHashes.data());
        obj.sectionBytes(rdata).insert(obj.sectionBytes(rdata).end(), bytes,
                                       bytes + 8 * flagHashes.size());
        pointHere(offsetof(PhormImageEntries, flagNameHashes), hashes);
    }
    putCount(offsetof(PhormImageEntries, flagNameHashCount), flagHashes.size());
    if (shared) pointHere(offsetof(PhormImageEntries, libraryName), appendString(sharedModule.c_str()));

    // The image's own functions, ascending by where they start, for the diagnostics' symbol
    // lookup (PhormImageFunction): each start relocated against the function's own symbol, its
    // name after the array. Without them a tracker report from a deployed image read
    // `free from 0x10fd0e4`, its Phorm code invisible to dladdr (its symbols are file-local).
    std::vector<const Emitted*> placed;
    for (const Emitted& e : emitted) placed.push_back(&e);
    std::sort(placed.begin(), placed.end(), [](const Emitted* a, const Emitted* b) { return a->at < b->at; });
    if (!placed.empty()) {
        alignRdata();
        const uint64_t array = obj.sectionBytes(rdata).size();
        obj.sectionBytes(rdata).resize(array + sizeof(PhormImageFunction) * placed.size(), 0);
        for (size_t i = 0; i < placed.size(); ++i) {
            const size_t entry = array + sizeof(PhormImageFunction) * i;
            const uint64_t size = placed[i]->size;
            std::memcpy(obj.sectionBytes(rdata).data() + entry + offsetof(PhormImageFunction, size), &size, 8);
            obj.addReloc(rdata, static_cast<uint32_t>(entry + offsetof(PhormImageFunction, start)),
                         symbolOfFn.at(placed[i]->func), RelocKind::Abs64);
            pointHere(entry + offsetof(PhormImageFunction, name), appendString(placed[i]->func->name.c_str()));
        }
        pointHere(offsetof(PhormImageEntries, functions), array);
    }
    putCount(offsetof(PhormImageEntries, functionCount), placed.size());
    putCount(offsetof(PhormImageEntries, isaLevel), static_cast<uint64_t>(targetIsa().level));
}

AotObject AotImageBuild::finish() {
    resolveFixups(obj, text, emitted, ir.callables, rodataSym,
                  "the image does not place yet",
                  [&](const Emitted& e, const Fixup& fx, auto& addressOf) {
                      return placeImageFixup(e, fx, addressOf);
                  },
                  [&](const Emitted& e, uint32_t funcId) { return imageCallee(e, funcId); });

    // A runtime-free library has no entries table: nothing starts it. It links the C runtime
    // only if its code calls into it (a symbol still undefined), else nothing at all.
    if (runtimeFree) {
        bool undefined = false;
        for (const ObjectFile::Symbol& s : obj.symbols)
            if (s.section == kUndefinedSection) undefined = true;
        return AotObject{std::move(obj), false, {}, exportedNames,
                         undefined ? AotRuntime::CrtOnly : AotRuntime::None};
    }
    writeEntryHooks();
    writeEntryArrays();
    // The allocation tracker is linked only on request: a reference to one of its symbols
    // brings its object, which installs itself into the heap before main.
    if (kAotTrackAllocs.asBool()) obj.undefinedSymbol("phorm_alloc_tracker_enabled");
    AotObject out{std::move(obj), linksCompiler, {}, exportedNames};
    for (const auto& [mod, manifest] : libraryList) {
        out.archives.push_back(manifest->archive);
        out.linksCompiler = out.linksCompiler || manifest->linksCompiler;
    }
    return out;
}

AotObject buildAotObject(IR& ir, ISymbol sharedModule) {
    const bool shared = !sharedModule.empty();
    const ImageEntryFunctions entries = imageEntryFunctions(ir);
    if (!shared && !entries.main) throw std::runtime_error("aot: the program has no main");
    if (shared && entries.main)
        throw std::runtime_error("aot: a shared library has no main; its program only imports '" +
                                 std::string(sharedModule.c_str()) + "'");
    AotImageBuild b{ir, sharedModule, shared, entries,
                    shared ? aotSharedExports(ir, sharedModule) : std::vector<AotExport>{}};
    // The source the object names (ObjectFile::fileName): the shared library's module, or the
    // program, whose source may be a string with no file behind it.
    b.obj.fileName = shared ? std::string(sharedModule.c_str()) + ".phorm" : std::string("program.phorm");
    b.gatherLibraries();
    b.collectFunctions();
    b.emitAndPlace();
    b.bindCallSymbols();
    b.layoutData();
    b.buildDispatch();
    b.defineLibraryIdsAndSlots();
    addDebugProcs(b.obj, b.emitted, b.symbolOfFn);
    return b.finish();
}

// buildAotLibraryObject's state: the library's functions, the object being built, and the
// names and sections its phases hand on.
struct AotLibraryBuild {
    IR& ir;
    const ISymbol module;
    const bool charging;
    AotLibraryManifest& m;
    const std::string mod;
    // Where this object's needs go: the charging member's are kept apart, so an image that never
    // links it never has to provide them.
    std::vector<std::string>& required;
    std::vector<std::string>& ids;
    std::vector<std::string>& slots;
    std::vector<AotLibraryManifest::Owned>& ownedOut;
    std::string& ehFramesOut;

    ObjectFile obj{};
    std::vector<Function*> own{};
    FlatSet<const Function*> comptimeIr{};
    FlatSet<const Function*> hooks{};
    FlatMap<uint32_t, const Function*> ownById{};
    FlatSet<uint32_t> directCallIds{};
    FlatMap<uint32_t, const char*> nativeSymbolOf{};
    FlatSet<uint32_t> compilerNatives{};
    size_t text{};
    EmittedVec emitted{};
    UnwindVec unwinds{};
    FlatMap<const Function*, uint32_t> symbolOfFn{};
    uint32_t rodataSym{};
    uint32_t globalsSym = UINT32_MAX;
    size_t data{};

    void collectOwn();
    void collectComptimeClosure();
    void collectHooksAndOwnIds();
    std::string linkName(const Function& f) const;
    std::string nameOfId(uint32_t funcId) const;
    static void note(std::vector<std::string>& list, const std::string& name);
    void collectCallTargets();
    void emitAndPlace();
    void defineData();
    template <typename AddressOf>
    bool placeLibraryFixup(const Emitted& e, const Fixup& fx, AddressOf& addressOf);
    uint32_t libraryCallee(const Emitted&, uint32_t funcId);
    void resolveLibraryFixups();
    void recordOwned();
    void recordFrames();
    void recordManifest();
};

// What the library owns is everything its compile built that has no home elsewhere: an
// `imported` body is another module's (its pmod holds it), so the final image defines it.
// A charging build's object owns only the charging versions; the rest is the module object's.
void AotLibraryBuild::collectOwn() {
    for (const auto& f : ir.functions) {
        if (!f || f->imported) continue;
        if (charging && !isChargingName(f->name)) continue;
        if (!JitCompiler::isEligible(*f, ir.types))
            throw std::runtime_error("aot: function '" + std::string(f->name.c_str()) +
                                     "' cannot be self-emitted");
        own.push_back(f.get());
    }
    sortCanonically(own);   // as an image's (collectFunctions)
}

// THE COMPILE-TIME CLOSURE. A `#literal` handler runs inside the compile of whatever uses
// it, so it -- and every function of this module it reaches -- keeps its IR in the pmod; the
// archive still has them all for run time. Walked over the IR's call targets. What no
// library compile can know is which other exported function a program's `#run` calls; those
// are refused there by name.
void AotLibraryBuild::collectComptimeClosure() {
    if (!charging) {
        std::vector<const Function*> work;
        auto keep = [&](const Function* f) {
            if (f && f->module == module && comptimeIr.insert(f).second) work.push_back(f);
        };
        for (const CallableRegistry::LiteralReg& lit : ir.callables.getRegisteredLiterals()) {
            if (lit.sourceModule != module) continue;
            for (const CallableInfo* ci : ir.callables.getOverloads(lit.handlerName))
                if (ci && ci->module == module) keep(linkedFunction(ci));
        }
        while (!work.empty()) {
            const Function* f = work.back();
            work.pop_back();
            std::vector<const CallableInfo*> callees;
            for (const auto& blk : f->blocks)
                for (const Instruction& in : blk->instructions) {
                    callees.clear();
                    namedCallees(*f, in, ir.callables, callees);
                    for (const CallableInfo* t : callees) keep(linkedFunction(t));
                }
        }
    }
}

// A hook is called by the final image, and a function the module wrote from its own source
// by any code that imports it: both keep their call names. Everything else the library built
// -- specializations and inline copies, which the final image may build again for itself --
// is prefixed with the module, so the two copies are distinct symbols.
void AotLibraryBuild::collectHooksAndOwnIds() {
    if (!charging)
        for (Function* h : {ir.initFunction, ir.thawFunction, ir.entryFunction, ir.exitFunction,
                            ir.finiFunction})
            if (h) hooks.insert(h);
    for (const Function* f : own)
        if (f->funcId != UINT32_MAX) ownById[f->funcId] = f;
}

std::string AotLibraryBuild::linkName(const Function& f) const {
    if (f.module == module && (f.homeSource || hooks.count(&f))) return std::string(f.name.c_str());
    return mod + "$" + f.name.c_str();
}

// A function by id, as the final image names it: the library's own by its link name, any
// other by its call name.
std::string AotLibraryBuild::nameOfId(uint32_t funcId) const {
    if (auto it = ownById.find(funcId); it != ownById.end()) return linkName(*it->second);
    const CallableInfo* ci = ir.callables.getByFuncId(funcId);
    if (!ci) throw std::runtime_error("aot: funcId " + std::to_string(funcId) + " names no callable");
    return std::string(qualifiedCallName(ci).c_str());
}

void AotLibraryBuild::note(std::vector<std::string>& list, const std::string& name) {
    if (std::find(list.begin(), list.end(), name) == list.end()) list.push_back(name);
}

// Every Phorm function is called directly, by its symbol -- the library's own, or the one
// its owner defines -- and a native by its symbol, as in an image.
void AotLibraryBuild::collectCallTargets() {
    for (const auto& ci : ir.callables.allCallables())
        if (ci && ci->kind == CallableInfo::ImplKind::FUNCTION && ci->funcId != UINT32_MAX)
            directCallIds.insert(ci->funcId);
    for (const auto& info : ir.callables.getIntrinsicDispatchInfo()) {
        if (info.nativeFn) continue;   // reached through the table only (an image's rule)
        if (const IntrinsicNative* native = findIntrinsicNative(info.mangledName, info.shortName)) {
            if (native->inCompiler) compilerNatives.insert(info.funcId);
            nativeSymbolOf[info.funcId] = native->symbol;
            directCallIds.insert(info.funcId);
        }
    }
}

void AotLibraryBuild::emitAndPlace() {
    JitEmitContext emitCtx;
    emitCtx.callables = &ir.callables;
    emitCtx.jitDirectCallFuncIds = &directCallIds;
    emitCtx.imageCode = true;
    emitCtx.libraryCode = true;
    emitCtx.tlsBlockBase = &ir.ctx.tlsBase;
    emitCtx.ownTlsBase = ir.ctx.importedTlsTotalSize;

    // Only what its own code reaches goes in the archive (keepReachable): from its own
    // functions, its hooks and its function-pointer globals' targets.
    EmittedCodeVec codes = emitCode(own, emitCtx);
    {
        std::vector<const Function*> roots;
        for (const Function* f : own)
            if ((f->module == module && f->homeSource) || hooks.count(f)) roots.push_back(f);
        std::vector<uint32_t> rootIds;
        if (!charging)   // the block, and so its function pointers, is the module object's
            for (const GlobalVariable& gv : ir.globals.variables)
                if (!gv.externInitName.empty() && gv.type && ir.types.isCallable(gv.type))
                    if (const CallableInfo* t = ir.callables.resolveCallName(gv.externInitName))
                        rootIds.push_back(t->funcId);
        keepReachable(own, codes, roots, rootIds, ir.callables);
    }
    text = obj.addSection(SectionKind::Code);
    placeCode(obj, text, codes, [&](const Function& f) { return FunctionSymbol{linkName(f), true}; },
              emitted, unwinds, symbolOfFn);
    const std::string ehFramesName = "phorm_eh_frames$" + mod + (charging ? "$actor" : "");
    const uint32_t ehFramesSym = writeUnwind(obj, unwinds, ehFramesName, true);
    if (ehFramesSym != UINT32_MAX) ehFramesOut = ehFramesName;
}

// Its rodata, file-local, and its own global block, which code in other objects addresses
// by name. The charging member addresses the module object's block.
void AotLibraryBuild::defineData() {
    const size_t rodata = obj.addSection(SectionKind::Data);
    obj.sectionBytes(rodata).assign(ir.rodata.data.begin(), ir.rodata.data.end());
    rodataSym = obj.defineSymbol("phorm_rodata$" + mod, rodata, 0, false, false);
    if (charging) {
        globalsSym = obj.undefinedSymbol("phorm_globals$" + mod);
    } else {
        data = obj.addSection(SectionKind::Data);
        obj.sectionBytes(data).assign(ir.globals.totalSize, 0);
        if (!ir.globals.initialData.empty())
            std::memcpy(obj.sectionBytes(data).data(), ir.globals.initialData.data(),
                        (std::min)(ir.globals.totalSize, ir.globals.initialData.size()));
        globalsSym = obj.defineSymbol("phorm_globals$" + mod, data, 0, true, false);
    }
    // A function-pointer global holds its target's id, which is the final image's: the 64-bit
    // field is relocated against the target's `phorm_fid$`, an absolute symbol -- a link-time
    // constant to both linkers, PIE or not (measured: neither rebases it). The charging member
    // has no block of its own, so none of them.
    for (const GlobalVariable& gv : ir.globals.variables) {
        if (charging) break;
        if (gv.externInitName.empty() || !gv.type || !ir.types.isCallable(gv.type)) continue;
        const CallableInfo* target = ir.callables.resolveCallName(gv.externInitName);
        if (!target || target->funcId == UINT32_MAX)
            throw std::runtime_error("aot: function-pointer global '" + std::string(gv.name.c_str()) +
                                     "' is initialized from '" + gv.externInitName.c_str() +
                                     "', which has no id");
        if (gv.offset + 8 > obj.sectionBytes(data).size())
            throw std::runtime_error("aot: function-pointer global '" + std::string(gv.name.c_str()) +
                                     "' is past its module's block");
        const std::string name = nameOfId(target->funcId);
        note(m.ids, name);
        std::memset(obj.sectionBytes(data).data() + gv.offset, 0, 8);   // the addend
        obj.addReloc(data, static_cast<uint32_t>(gv.offset), obj.undefinedSymbol("phorm_fid$" + name),
                     RelocKind::Abs64);
    }
}

template <typename AddressOf>
bool AotLibraryBuild::placeLibraryFixup(const Emitted& e, const Fixup& fx, AddressOf& addressOf) {
    // A global's offset is within its module's block; a
    // module this compile imported has its block elsewhere.
    if (const OpndGlobal* g = std::get_if<OpndGlobal>(&fx.target)) {
        if (!ir.ctx.importBase.count(g->module)) {
            addressOf(globalsSym, g->offset);
        } else {
            const std::string block = std::string("phorm_globals$") + g->module.c_str();
            note(m.globals, g->module.c_str());
            addressOf(obj.undefinedSymbol(block), g->offset);
        }
        return true;
    }
    if (const OpndTableEntry* t = std::get_if<OpndTableEntry>(&fx.target)) {
        const std::string name = nameOfId(t->funcId);
        note(slots, name);
        addressOf(obj.undefinedSymbol("phorm_slot$" + name), 0);
        return true;
    }
    if (std::holds_alternative<OpndTableBase>(fx.target)) {
        addressOf(obj.undefinedSymbol("phorm_dispatch"), 0);
        return true;
    }
    if (std::holds_alternative<OpndActorIds>(fx.target)) {
        addressOf(obj.undefinedSymbol("phorm_actor_ids"), 0);
        return true;
    }
    if (std::holds_alternative<OpndTlsBlockFn>(fx.target))
        throw std::logic_error("aot: a static library's code asks a TLS block entry, which "
                               "only a shared library has");
    // A module's base in the per-thread block is the final image's: an absolute symbol,
    // the offset its addend (COFF), or loaded through the GOT (ELF, lower_tls_addr).
    if (const OpndTls* t = std::get_if<OpndTls>(&fx.target)) {
        const std::string tlsModule =
            ir.ctx.tlsBase.count(t->module) ? std::string(t->module.c_str()) : mod;
        note(m.tls, tlsModule);
        const uint32_t symbol = obj.undefinedSymbol("phorm_tlsbase$" + tlsModule);
        if (fx.width != 4)
            throw std::runtime_error("aot: a TLS base fixup in '" +
                                     std::string(e.func->name.c_str()) + "' is not 4 bytes");
        if (!fx.pcRel) {
            const int32_t addend = t->offset;
            std::memcpy(obj.sectionBytes(text).data() + e.at + fx.field, &addend, 4);
        }
        obj.addReloc(text, e.at + fx.field, symbol,
                     fx.pcRel ? RelocKind::GotLoad32 : RelocKind::Abs32);
        return true;
    }
    // An id is the final image's: an absolute symbol it defines. COFF takes it as the
    // immediate; ELF code loads it through the GOT, which the linker relaxes into the
    // same immediate (lower_func_id_imm32).
    if (const OpndFuncId* id = std::get_if<OpndFuncId>(&fx.target)) {
        const std::string name = nameOfId(id->funcId);
        note(ids, name);
        const uint32_t symbol = obj.undefinedSymbol("phorm_fid$" + name);
        if (fx.width != 4)
            throw std::runtime_error("aot: a funcId fixup in '" +
                                     std::string(e.func->name.c_str()) + "' is not 4 bytes");
        obj.addReloc(text, e.at + fx.field, symbol,
                     fx.pcRel ? RelocKind::GotLoad32 : RelocKind::Abs32);
        return true;
    }
    return false;
}

uint32_t AotLibraryBuild::libraryCallee(const Emitted&, uint32_t funcId) {
    if (auto it = ownById.find(funcId); it != ownById.end()) return symbolOfFn.at(it->second);
    if (auto native = nativeSymbolOf.find(funcId); native != nativeSymbolOf.end()) {
        if (compilerNatives.count(funcId)) m.linksCompiler = true;
        return obj.undefinedSymbol(native->second);
    }
    const std::string name = nameOfId(funcId);
    note(required, name);
    return obj.undefinedSymbol(name);
}

void AotLibraryBuild::resolveLibraryFixups() {
    resolveFixups(obj, text, emitted, ir.callables, rodataSym, "a static library does not place",
                  [&](const Emitted& e, const Fixup& fx, auto& addressOf) -> bool {
                      return placeLibraryFixup(e, fx, addressOf);
                  },
                  [&](const Emitted& e, uint32_t funcId) -> uint32_t {
                      return libraryCallee(e, funcId);
                  });
}

// What only the archive has (its pmod drops their IR), with the facts a caller's compile
// reads from a body: the module's own-source functions, hooks aside (served for their place).
void AotLibraryBuild::recordOwned() {
    for (const Function* f : own)
        if (f->module == module && f->homeSource && !hooks.count(f) && !comptimeIr.count(f))
            ownedOut.push_back({linkName(*f), f->has(Function::ActorFact::PipelinedMaySuspend),
                                f->has(Function::ActorFact::PipelinedMaySuspendInActor)});
}

// Its actor / coroutine bodies' frame destructors, which the image registers by id.
void AotLibraryBuild::recordFrames() {
    for (const Function* f : own)
        if (const Function* body = frameDtorBodyOf(*f, ir.callables)) {
            if (std::find(own.begin(), own.end(), body) == own.end())
                throw std::runtime_error("aot: frame destructor '" + std::string(f->name.c_str()) +
                                         "' is for '" + body->name.c_str() + "', which this "
                                         "library does not own");
            m.frames.push_back({linkName(*body), linkName(*f)});
        }
}

void AotLibraryBuild::recordManifest() {
    m.compilerHash = getCompilerHash();
    for (const auto& [dep, iface] : ir.ctx.importedInterfaces)
        if (iface) m.builtAgainst.push_back({dep.c_str(), iface->sourceHash});
    std::sort(m.builtAgainst.begin(), m.builtAgainst.end());
    if (ir.initFunction)  m.init  = linkName(*ir.initFunction);
    if (ir.thawFunction)  m.thaw  = linkName(*ir.thawFunction);
    if (ir.entryFunction) m.entry = linkName(*ir.entryFunction);
    if (ir.exitFunction)  m.exit  = linkName(*ir.exitFunction);
    if (ir.finiFunction)  m.fini  = linkName(*ir.finiFunction);
}

ObjectFile buildAotLibraryObject(IR& ir, ISymbol module, bool charging, AotLibraryManifest& m) {
    if (ir.mainFunction)
        throw std::runtime_error("aot: '" + std::string(module.c_str()) + "' has a main; a static "
                                 "library is a module");
    AotLibraryBuild b{ir, module, charging, m, module.c_str(),
                      charging ? m.charging.required : m.required,
                      charging ? m.charging.ids : m.ids,
                      charging ? m.charging.slots : m.slots,
                      charging ? m.charging.owned : m.owned,
                      charging ? m.charging.ehFrames : m.ehFrames};
    b.obj.fileName = b.mod + ".phorm";
    b.collectOwn();
    b.collectComptimeClosure();
    b.collectHooksAndOwnIds();
    b.collectCallTargets();
    b.emitAndPlace();
    b.defineData();
    b.resolveLibraryFixups();
    b.recordOwned();
    addDebugProcs(b.obj, b.emitted, b.symbolOfFn);
    // The charging member is its versions alone: the frames, the hooks and what the module was
    // built against are the module object's.
    if (charging) return std::move(b.obj);
    b.recordFrames();
    b.recordManifest();
    return std::move(b.obj);
}

namespace {

#if PHORM_AOT_MSVC_TOOLCHAIN || !defined(_WIN32)
// A tool's one-line answer without its whitespace (vswhere's, a driver's -print-file-name).
std::string trimmed(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}
#endif

// A path as UTF-8 text, for a command line, and back.
std::string pathUtf8(const std::filesystem::path& p) {
    const std::u8string s = p.u8string();
    return std::string(reinterpret_cast<const char*>(s.data()), s.size());
}
std::filesystem::path pathFromUtf8(const std::string& s) {
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

// `argv` as one line, for an error message.
std::string joined(const std::vector<std::string>& argv) {
    std::string line;
    for (const std::string& a : argv) {
        if (!line.empty()) line += ' ';
        line += a;
    }
    return line;
}

#ifdef _WIN32
#if PHORM_AOT_MSVC_TOOLCHAIN
// The CRT this compiler was built against, and so the one platphorm.lib beside it needs.
#if defined(_DLL) && defined(_DEBUG)
constexpr const char* kCrtLib = "msvcrtd.lib";
#elif defined(_DLL)
constexpr const char* kCrtLib = "msvcrt.lib";
#elif defined(_DEBUG)
constexpr const char* kCrtLib = "libcmtd.lib";
#else
constexpr const char* kCrtLib = "libcmt.lib";
#endif

// The Windows SDK's registry path as UTF-8, for an error message.
std::string utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0,
                                nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr,
                        nullptr);
    return s;
}
#endif

// The Windows command line for `argv`: every argument quoted, as CommandLineToArgvW parses it.
// A quote inside one has no spelling we need, so it is refused; backslashes before the closing
// quote are doubled so that quote still closes.
std::wstring commandLine(const std::vector<std::string>& argv) {
    std::wstring line;
    for (const std::string& a : argv) {
        if (a.find('"') != std::string::npos)
            throw std::runtime_error("aot: an argument contains a quote: " + a);
        const std::wstring w = pathFromUtf8(a).wstring();
        size_t trailing = 0;
        while (trailing < w.size() && w[w.size() - 1 - trailing] == L'\\') ++trailing;
        if (!line.empty()) line += L' ';
        line += L'"' + w + std::wstring(trailing, L'\\') + L'"';
    }
    return line;
}
#endif

}  // namespace

#ifdef _WIN32
int runProcess(const std::vector<std::string>& argv, std::string* captured, bool alsoStderr) {
    if (argv.empty()) throw std::runtime_error("aot: runProcess with no program");
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE readEnd = nullptr, writeEnd = nullptr;
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    if (captured) {
        if (!CreatePipe(&readEnd, &writeEnd, &sa, 0))
            throw std::runtime_error("aot: CreatePipe failed (error " +
                                     std::to_string(GetLastError()) + ")");
        SetHandleInformation(readEnd, HANDLE_FLAG_INHERIT, 0);
        si.hStdOutput = writeEnd;
        if (alsoStderr) si.hStdError = writeEnd;
    }
    PROCESS_INFORMATION pi{};
    std::wstring cmd = commandLine(argv);   // CreateProcessW may write into it
    const BOOL started = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr,
                                        nullptr, &si, &pi);
    const DWORD startError = started ? 0 : GetLastError();
    if (writeEnd) CloseHandle(writeEnd);
    if (!started) {
        if (readEnd) CloseHandle(readEnd);
        throw std::runtime_error("aot: could not start " + joined(argv) + " (error " +
                                 std::to_string(startError) + ")");
    }
    if (captured) {
        char buf[4096];
        DWORD n = 0;
        while (ReadFile(readEnd, buf, sizeof(buf), &n, nullptr) && n > 0) captured->append(buf, n);
        CloseHandle(readEnd);
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
}
#else
int runProcess(const std::vector<std::string>& argv, std::string* captured, bool alsoStderr) {
    if (argv.empty()) throw std::runtime_error("aot: runProcess with no program");
    int pipeFds[2] = {-1, -1};
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (captured) {
        if (pipe(pipeFds) != 0) {
            posix_spawn_file_actions_destroy(&actions);
            throw std::runtime_error("aot: pipe failed (errno " + std::to_string(errno) + ")");
        }
        posix_spawn_file_actions_adddup2(&actions, pipeFds[1], STDOUT_FILENO);
        if (alsoStderr) posix_spawn_file_actions_adddup2(&actions, pipeFds[1], STDERR_FILENO);
        posix_spawn_file_actions_addclose(&actions, pipeFds[0]);
        posix_spawn_file_actions_addclose(&actions, pipeFds[1]);
    }
    std::vector<char*> args;
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    pid_t pid = 0;
    const int spawnError = posix_spawnp(&pid, args[0], &actions, nullptr, args.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (captured) close(pipeFds[1]);
    if (spawnError != 0) {
        if (captured) close(pipeFds[0]);
        throw std::runtime_error("aot: could not start " + joined(argv) + " (errno " +
                                 std::to_string(spawnError) + ")");
    }
    if (captured) {
        char buf[4096];
        ssize_t n = 0;
        while ((n = read(pipeFds[0], buf, sizeof(buf))) > 0) captured->append(buf, size_t(n));
        close(pipeFds[0]);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR)
            throw std::runtime_error("aot: waitpid failed (errno " + std::to_string(errno) + ")");
    // A signal reads as the shell reports it: 128 + its number.
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
#endif

namespace {

std::vector<std::filesystem::path> pathDirectories() {
    std::vector<std::filesystem::path> dirs;
#ifdef _WIN32
    DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    if (n == 0) return dirs;
    std::wstring path(n, L'\0');
    path.resize(GetEnvironmentVariableW(L"PATH", path.data(), n));
    constexpr wchar_t kSeparator = L';';
#else
    const char* env = std::getenv("PATH");
    if (!env) return dirs;
    const std::string path = env;
    constexpr char kSeparator = ':';
#endif
    size_t start = 0;
    while (start <= path.size()) {
        size_t end = path.find(kSeparator, start);
        if (end == path.npos) end = path.size();
        if (end > start) dirs.emplace_back(path.substr(start, end - start));
        start = end + 1;
    }
    return dirs;
}

// `name` in the first PATH directory that has it and satisfies `accept` (on Windows with `.exe`
// added when it has no extension); empty when none does.
template <typename Accept>
std::filesystem::path findOnPath(std::filesystem::path name, Accept accept) {
#ifdef _WIN32
    if (!name.has_extension()) name += ".exe";
#endif
    for (const std::filesystem::path& dir : pathDirectories()) {
        std::filesystem::path candidate = dir / name;
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec) && accept(candidate)) return candidate;
    }
    return {};
}

struct Linker {
    std::filesystem::path exe;
    std::vector<std::filesystem::path> libPaths;   // empty: the linker's own LIB search
    std::vector<std::string> leadingArgs;          // what every command line starts with
};

// Whitespace-separated words: --flag linker-args, and a list CMake passes into a definition.
std::vector<std::string> words(const std::string& all) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at < all.size()) {
        const size_t start = all.find_first_not_of(" \t", at);
        if (start == std::string::npos) break;
        size_t end = all.find_first_of(" \t", start);
        if (end == std::string::npos) end = all.size();
        out.push_back(all.substr(start, end - start));
        at = end;
    }
    return out;
}

#if PHORM_AOT_MSVC_TOOLCHAIN
// The highest Windows 10+ SDK version under `kitsRoot`\Lib that has the x64 import libraries.
std::filesystem::path windowsSdkLib(const std::filesystem::path& kitsRoot) {
    std::filesystem::path best;
    std::vector<int> bestVersion;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(kitsRoot / "Lib", ec)) {
        if (!std::filesystem::is_regular_file(entry.path() / "um" / "x64" / "kernel32.lib", ec))
            continue;
        std::vector<int> version;
        std::string name = entry.path().filename().string();
        size_t at = 0;
        while (at < name.size()) {
            size_t dot = name.find('.', at);
            if (dot == std::string::npos) dot = name.size();
            version.push_back(std::atoi(name.substr(at, dot - at).c_str()));
            at = dot + 1;
        }
        if (best.empty() || version > bestVersion) {
            best = entry.path();
            bestVersion = version;
        }
    }
    return best;
}

// The Visual Studio install vswhere reports, with the
// library directories a shell outside a developer prompt has not put on LIB.
Linker visualStudioLinker() {
    wchar_t pf86[MAX_PATH];
    DWORD n = GetEnvironmentVariableW(L"ProgramFiles(x86)", pf86, MAX_PATH);
    if (n == 0 || n >= MAX_PATH)
        throw std::runtime_error("aot: no linker: none given (--flag linker), no MSVC link.exe "
                                 "on PATH, and ProgramFiles(x86) is not set to find vswhere");
    const std::filesystem::path vswhere =
        std::filesystem::path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe";
    if (!std::filesystem::is_regular_file(vswhere))
        throw std::runtime_error("aot: no linker: none given (--flag linker), no MSVC link.exe "
                                 "on PATH, and no vswhere at " + vswhere.string());
    std::string out;
    int rc = runProcess({pathUtf8(vswhere), "-latest", "-products", "*", "-requires",
                         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                         "-property", "installationPath", "-utf8"}, &out, /*alsoStderr=*/false);
    const std::string install = trimmed(out);
    if (rc != 0 || install.empty())
        throw std::runtime_error("aot: vswhere found no Visual Studio install with the x64 C++ "
                                 "tools (exit " + std::to_string(rc) + ")");
    const std::filesystem::path vc = pathFromUtf8(install) / "VC";

    std::ifstream versionFile(vc / "Auxiliary" / "Build" / "Microsoft.VCToolsVersion.default.txt");
    std::string version;
    std::getline(versionFile, version);
    version = trimmed(version);
    if (version.empty())
        throw std::runtime_error("aot: no MSVC tools version under " + vc.string());
    const std::filesystem::path tools = vc / "Tools" / "MSVC" / version;
    Linker l;
    l.exe = tools / "bin" / "Hostx64" / "x64" / "link.exe";
    if (!std::filesystem::is_regular_file(l.exe))
        throw std::runtime_error("aot: no link.exe at " + l.exe.string());

    wchar_t kits[MAX_PATH];
    DWORD kitsBytes = sizeof(kits);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows Kits\\Installed Roots",
                     L"KitsRoot10", RRF_RT_REG_SZ, nullptr, kits, &kitsBytes) != ERROR_SUCCESS)
        throw std::runtime_error("aot: no Windows SDK (KitsRoot10 is not in the registry)");
    const std::filesystem::path sdkLib = windowsSdkLib(kits);
    if (sdkLib.empty())
        throw std::runtime_error("aot: no Windows SDK with x64 import libraries under " +
                                 utf8(kits));
    l.libPaths = {tools / "lib" / "x64", sdkLib / "ucrt" / "x64", sdkLib / "um" / "x64"};
    return l;
}

#endif

// The linker: the flag, else the toolchain's default -- MSVC's link.exe on PATH, else vswhere;
// under MinGW the driver that built this compiler; on Linux the C compiler driver `cc` on PATH. A
// driver knows the C startup objects and the system's library paths a raw `ld` would have to be
// told.
Linker resolveLinker() {
    const std::string flag = kLinker.asStr();
    if (!flag.empty()) {
        const std::filesystem::path p = pathFromUtf8(flag);
        if (p.is_absolute()) {
            if (!std::filesystem::is_regular_file(p))
                throw std::runtime_error("aot: --flag linker=" + flag + ": no such file");
            return {p, {}, {}};
        }
        if (p.has_parent_path())
            throw std::runtime_error("aot: --flag linker=" + flag +
                                     ": give an absolute path or a bare name searched on PATH");
        std::filesystem::path found = findOnPath(p, [](const std::filesystem::path&) { return true; });
        if (found.empty())
            throw std::runtime_error("aot: --flag linker=" + flag + ": not found on PATH");
        return {found, {}, {}};
    }
#if PHORM_AOT_MSVC_TOOLCHAIN
    // MSVC's link.exe sits beside cl.exe. The check matters: Git for Windows puts coreutils'
    // `link.exe` (hard links) on PATH, and a shell started from Git Bash finds it first.
    std::filesystem::path onPath = findOnPath("link.exe", [](const std::filesystem::path& c) {
        std::error_code ec;
        return std::filesystem::is_regular_file(c.parent_path() / "cl.exe", ec);
    });
    if (!onPath.empty()) return {onPath, {}, {}};
    return visualStudioLinker();
#elif defined(_WIN32)
    // The driver that built this compiler, recorded by CMakeLists.txt: the runtime's archives are
    // its toolchain's, down to the thread library (a gcc built for MCF threads cannot link
    // archives against a POSIX-threads gcc's runtime). One of its name on PATH when this
    // compiler was moved off the machine that built it.
    Linker l;
    l.exe = pathFromUtf8(PHORM_AOT_DRIVER);
    if (!std::filesystem::is_regular_file(l.exe)) {
        const std::filesystem::path name = l.exe.filename();
        l.exe = findOnPath(name, [](const std::filesystem::path&) { return true; });
        if (l.exe.empty())
            throw std::runtime_error("aot: no linker: none given (--flag linker), no " +
                                     std::string(PHORM_AOT_DRIVER) + " (the compiler that built "
                                     "this one), and no " + pathUtf8(name) + " on PATH");
    }
    l.leadingArgs = words(PHORM_AOT_DRIVER_ARGS);
    return l;
#else
    std::filesystem::path cc = findOnPath("cc", [](const std::filesystem::path&) { return true; });
    if (cc.empty())
        throw std::runtime_error("aot: no linker: none given (--flag linker), and no `cc` on PATH; "
                                 "install a C toolchain (build-essential, gcc, or clang)");
    return {cc, {}, {}};
#endif
}

// --flag linker-args: whitespace-separated, appended to the link line as given.
std::vector<std::string> extraLinkerArgs() {
    return words(kLinkerArgs.asStr());
}

#ifndef _WIN32
// Whether the driver finds `file` on its library path: `-print-file-name` answers a path when it
// does and the bare name when it does not (gcc and clang alike).
bool driverFinds(const Linker& linker, const char* file) {
    std::string out;
    const int rc = runProcess({pathUtf8(linker.exe), std::string("-print-file-name=") + file}, &out,
                              /*alsoStderr=*/false);
    return rc == 0 && trimmed(out) != file;
}

// The runtime's part of a Linux link line: the archives -- static libraries, platphorm, the
// compiler's -- and the C++ runtime they need.
void linkLinuxRuntime(const Linker& linker, const std::vector<std::string>& archives,
                      const std::vector<std::string>& libPaths, std::vector<std::string>& argv) {
#ifdef PHORM_ASAN_BUILD
    // An ASan compiler's libraries are ASan-instrumented, so an image linking them needs ASan's
    // runtime, which the driver puts first in the link, as it must be.
    argv.push_back("-fsanitize=address");
#endif
    // Every C++ throw runs the fiber frame cleanup first (cxa_throw_wrap.cpp): wrapped rather than
    // interposed, since a static libstdc++ brings its own __cxa_throw into the link. The archives
    // are mutually dependent, hence the group.
    argv.insert(argv.end(), {"-Wl,--wrap=__cxa_throw", "-Wl,--start-group"});
    argv.insert(argv.end(), archives.begin(), archives.end());
    argv.insert(argv.end(), libPaths.begin(), libPaths.end());
    argv.push_back("-Wl,--end-group");
    // libstdc++, libgcc (its unwinder registers the image's frames) and libatomic. Linked
    // statically by default, so the exe needs only glibc where it runs; a distro without the
    // static archives can link them dynamically instead.
    if (kAotStaticCxxRuntime.asBool()) {
        for (const char* archive : {"libstdc++.a", "libatomic.a"})
            if (!driverFinds(linker, archive))
                throw std::runtime_error(
                    std::string("aot: the static C++ runtime is not installed: ") +
                    pathUtf8(linker.exe) + " finds no " + archive + ". Install it (Debian/Ubuntu: "
                    "g++ / libstdc++-dev; Fedora/RHEL: libstdc++-static, libatomic-static), or "
                    "link it dynamically with --flag aot-static-cxx-runtime=0, and the exe then "
                    "needs libstdc++ where it runs");
        argv.insert(argv.end(), {"-static-libgcc", "-Wl,-Bstatic", "-lstdc++", "-latomic",
                                 "-Wl,-Bdynamic"});
    } else {
        argv.insert(argv.end(), {"-lstdc++", "-latomic"});
    }
    argv.insert(argv.end(), {"-lm", "-lpthread", "-ldl"});
}
#endif

#if !PHORM_AOT_MSVC_TOOLCHAIN && defined(_WIN32)
// The runtime's part of a MinGW link line: the archives -- static libraries, platphorm, the
// compiler's -- then the Windows libraries they call, the lists CMakeLists.txt links this
// compiler's own executables with (an MSVC-built platphorm.lib names its own through `#pragma
// comment(lib)`, which MinGW's tools ignore), and the toolchain's runtime -- libstdc++, libgcc,
// the thread library -- linked statically, as the compiler's own executables are, so the image
// needs only Windows' DLLs. No --wrap=__cxa_throw: the vectored handler sees a throw on Windows.
void linkMingwRuntime(const std::vector<std::string>& archives,
                      const std::vector<std::string>& libPaths, bool linksCompiler,
                      std::vector<std::string>& argv) {
    argv.push_back("-Wl,--start-group");
    argv.insert(argv.end(), archives.begin(), archives.end());
    argv.insert(argv.end(), libPaths.begin(), libPaths.end());
    argv.push_back("-Wl,--end-group");
    for (const std::string& lib : words(PHORM_AOT_RUNTIME_LIBS)) argv.push_back("-l" + lib);
    if (linksCompiler)
        for (const std::string& lib : words(PHORM_AOT_COMPILER_LIBS)) argv.push_back("-l" + lib);
    // libatomic backs the 16-byte atomics gcc does not inline (the JitStackPool's tagged
    // pointer), as on Linux; clang inlines them, and the archive is then simply unused.
    argv.insert(argv.end(), {"-latomic", "-static", "-pthread"});
}
#endif

#ifdef _WIN32
// The image's application manifest: UTF-8 as the process's code page. A Phorm string is UTF-8, and
// so are then argv, the environment and every path or text an `...A` Windows function takes. The
// resource is part of the object, so any linker carries it and none needs a resource compiler.
// phorm.exe declares the same (phorm/utf8.manifest), so a program sees the same text either way.
void addUtf8Manifest(ObjectFile& object) {
    static const std::string kManifest =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<assembly xmlns=\"urn:schemas-microsoft-com:asm.v1\" manifestVersion=\"1.0\">\n"
        "  <application>\n"
        "    <windowsSettings>\n"
        "      <activeCodePage xmlns=\"http://schemas.microsoft.com/SMI/2019/WindowsSettings\">UTF-8</activeCodePage>\n"
        "    </windowsSettings>\n"
        "  </application>\n"
        "</assembly>\n";
    constexpr uint32_t kRtManifest = 24;
    constexpr uint32_t kProcessManifestId = 1;    // CREATEPROCESS_MANIFEST_RESOURCE_ID
    // US English: GNU ld drops a language-neutral manifest as a default one.
    constexpr uint32_t kLanguage = 0x0409;
    constexpr uint32_t kSubdirectory = 0x80000000;

    // Three nested directories of one entry each -- type, name, language -- then the data entry.
    const size_t section = object.addSection(SectionKind::Resources);
    std::vector<uint8_t> bytes;
    const auto put = [&bytes](uint32_t v) {
        for (int shift = 0; shift < 32; shift += 8) bytes.push_back(static_cast<uint8_t>(v >> shift));
    };
    const auto directory = [&put](uint32_t id, uint32_t target) {
        put(0);            // characteristics
        put(0);            // timestamp
        put(0);            // version
        put(1u << 16);     // no named entries, one by id
        put(id);
        put(target);
    };
    constexpr uint32_t kDirectorySize = 24;
    constexpr uint32_t kDataEntry = 3 * kDirectorySize;
    constexpr uint32_t kData = kDataEntry + 16;
    directory(kRtManifest, kSubdirectory | kDirectorySize);
    directory(kProcessManifestId, kSubdirectory | (2 * kDirectorySize));
    directory(kLanguage, kDataEntry);
    put(0);                // the data's RVA: the relocation below
    put(static_cast<uint32_t>(kManifest.size()));
    put(0);                // code page
    put(0);
    bytes.insert(bytes.end(), kManifest.begin(), kManifest.end());
    while (bytes.size() % 4 != 0) bytes.push_back(0);
    object.sectionBytes(section) = std::move(bytes);
    const uint32_t data = object.defineSymbol("phorm_manifest", section, kData, false, false);
    object.addReloc(section, kDataEntry, data, RelocKind::ImageRel32);
}
#endif

}  // namespace

#if !PHORM_AOT_MSVC_TOOLCHAIN
std::vector<std::string> aotDriverCommand() {
    const Linker linker = resolveLinker();
    std::vector<std::string> argv = {pathUtf8(linker.exe)};
    argv.insert(argv.end(), linker.leadingArgs.begin(), linker.leadingArgs.end());
    return argv;
}
#endif

void writeAotImage(IR& ir, const std::filesystem::path& exe, AotSubsystem subsystem) {
    AotObject object = buildAotObject(ir, ISymbol{});
#ifdef _WIN32
    addUtf8Manifest(object.object);
#endif
    linkAotObject(object.object, object.linksCompiler, object.archives, object.exports, exe,
                  AotOutputKind::Executable, subsystem, object.runtime);
}

void writeAotSharedLibrary(IR& ir, ISymbol module, const std::filesystem::path& library) {
    const AotObject object = buildAotObject(ir, module);
    linkAotObject(object.object, object.linksCompiler, object.archives, object.exports, library,
                  AotOutputKind::SharedLibrary, AotSubsystem::Console, object.runtime);
    // What a C caller includes, beside the library (aot_c_header.h).
    writeAotCHeader(ir.types, module, aotSharedExports(ir, module), pathUtf8(library.filename()),
                    library.parent_path() / (std::string(module.c_str()) + ".h"));
}

static Flag kAotLibDir{"aot-lib-dir", FlagTier::Stable, CacheImpact::RuntimeOnly, "",
    "where an AOT link takes Phorm's static libraries from (default: beside the compiler)"};

void linkAotObject(const ObjectFile& object, bool linksCompiler,
                   const std::vector<std::string>& archives,
                   const std::vector<std::string>& exports, const std::filesystem::path& exe,
                   AotOutputKind kind, AotSubsystem subsystem, AotRuntime runtime) {
    if (kind == AotOutputKind::Executable && !exports.empty())
        throw std::logic_error("aot: an executable exports nothing");
    if (runtime != AotRuntime::Full && (kind != AotOutputKind::SharedLibrary || linksCompiler ||
                                        !archives.empty()))
        throw std::logic_error("aot: only a shared library of its own code links less than the runtime");
    const std::vector<uint8_t> bytes = serializeHostObject(object);
    std::filesystem::path objPath = exe;
#ifdef _WIN32
    objPath.replace_extension(".obj");
#else
    // An executable's name has no extension here: what follows a dot in it (`prog.O2`) is part of
    // the name, and two such images side by side need an object each.
    if (kind == AotOutputKind::Executable) objPath += ".o";
    else objPath.replace_extension(".o");
#endif
    {
        std::ofstream out(objPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!out) throw std::runtime_error("aot: could not write " + objPath.string());
    }

    // The libraries sit beside the compiler: the runtime unless the image needs none of it,
    // and the compiler itself (with the encoder, object writer
    // and shared tables it links) for a program that calls it at run time. In the CMake build
    // (Linux, MinGW) the instruction table is part of inphorm.
#if PHORM_AOT_MSVC_TOOLCHAIN
    std::vector<const char*> libs;
    if (runtime == AotRuntime::Full) libs.push_back("platphorm.lib");
    if (linksCompiler) {
        libs.push_back("transphorm.lib");
        libs.push_back("inphorm.lib");
        libs.push_back("objphorm.lib");
        libs.push_back("cophorm.lib");   // the instruction table inphorm reads
    }
#else
    std::vector<const char*> libs;
    if (runtime == AotRuntime::Full) libs.push_back("libplatphorm.a");
    if (linksCompiler) {
        libs.push_back("libtransphorm.a");
        libs.push_back("libinphorm.a");
        libs.push_back("libobjphorm.a");
    }
#endif
    const std::string libDirSet = kAotLibDir.asStr();
    const std::filesystem::path libDir = libDirSet.empty() ? executablePath().parent_path()
                                                           : std::filesystem::path(libDirSet);
    std::vector<std::string> libPaths;
    for (const char* lib : libs) {
        const std::filesystem::path path = libDir / lib;
        if (!std::filesystem::is_regular_file(path))
            throw std::runtime_error("aot: no " + std::string(lib) + " at " + path.string() +
                                     (libDirSet.empty() ? " (beside the compiler)" : " (aot-lib-dir)"));
        libPaths.push_back(pathUtf8(path));
    }

    const Linker linker = resolveLinker();
    std::vector<std::string> argv = {pathUtf8(linker.exe)};
    argv.insert(argv.end(), linker.leadingArgs.begin(), linker.leadingArgs.end());
#if PHORM_AOT_MSVC_TOOLCHAIN
    switch (kind) {
    case AotOutputKind::Executable:
        // Entry is the C runtime's mainCRTStartup under BOTH subsystems: it builds argc/argv
        // either way and calls the runtime's C main (image_main.cpp). The windowed default would
        // be WinMainCRTStartup, which needs a WinMain the image does not have.
        switch (subsystem) {
        case AotSubsystem::Console: argv.push_back("/SUBSYSTEM:CONSOLE"); break;
        case AotSubsystem::Windows: argv.insert(argv.end(), {"/SUBSYSTEM:WINDOWS", "/ENTRY:mainCRTStartup"}); break;
        default: throw std::logic_error("aot: unhandled AotSubsystem");
        }
        break;
    case AotOutputKind::SharedLibrary:
        // The C runtime's own DLL entry, which runs nothing Phorm (image_library.cpp). The
        // import library lands beside the DLL, for a C caller's link. An image that refers to
        // nothing outside itself has no entry at all and no default library.
        argv.push_back("/DLL");
        if (runtime == AotRuntime::None) argv.insert(argv.end(), {"/NOENTRY", "/NODEFAULTLIB"});
        for (const std::string& name : exports) argv.push_back("/EXPORT:" + name);
        break;
    default: throw std::logic_error("aot: unhandled AotOutputKind");
    }
    // /Brepro: the PE header's TimeDateStamp (and a PDB's signature) a hash of the content, not the
    // link's time, so one object links to one image byte for byte.
    argv.insert(argv.end(), {"/NOLOGO", "/Brepro", "/OUT:" + pathUtf8(exe), pathUtf8(objPath)});
    // The PDB beside the image. /DEBUG alone turns on incremental linking and /OPT:NOREF, which
    // pad and keep code the plain link does not: these restore the plain link's image, so a
    // profile of the debug build measures the same code.
    if (kAotDebug.asBool()) argv.insert(argv.end(), {"/DEBUG", "/INCREMENTAL:NO", "/OPT:REF", "/OPT:ICF"});
    argv.insert(argv.end(), archives.begin(), archives.end());
    argv.insert(argv.end(), libPaths.begin(), libPaths.end());
    if (runtime != AotRuntime::None) argv.push_back(kCrtLib);
    argv.push_back("/LIBPATH:" + pathUtf8(libDir));
    for (const std::filesystem::path& dir : linker.libPaths) argv.push_back("/LIBPATH:" + pathUtf8(dir));
#elif defined(_WIN32)
    // MinGW. A PDB is link.exe's (or lld's) alone, and GNU ld cannot write one.
    if (kAotDebug.asBool())
        throw std::runtime_error("aot: --flag aot-debug writes a PDB, which needs MSVC's linker; "
                                 "this compiler was built with MinGW");
    switch (kind) {
    case AotOutputKind::Executable:
        // The C runtime's startup calls the runtime's C main (image_main.cpp) under both
        // subsystems; -mwindows marks the image windowed, so it opens no console.
        switch (subsystem) {
        case AotSubsystem::Console: break;
        case AotSubsystem::Windows: argv.push_back("-mwindows"); break;
        default: throw std::logic_error("aot: unhandled AotSubsystem");
        }
        break;
    case AotOutputKind::SharedLibrary: {
        // The C entry points are its exports, named in a module-definition file (ld and lld both
        // read one); nothing else is exported. The import library lands beside the DLL as
        // `<name>.dll.a`, for a C caller's link (`-l<name>` finds it; lld cannot link the DLL
        // itself). An image that refers to nothing outside itself links no C runtime and has no
        // entry.
        std::filesystem::path def = exe;
        def.replace_extension(".def");
        {
            std::ofstream out(def, std::ios::trunc);
            out << "EXPORTS\n";
            for (const std::string& name : exports) out << "    " << name << "\n";
            if (!out) throw std::runtime_error("aot: could not write " + def.string());
        }
        std::filesystem::path importLib = exe;
        importLib.replace_extension(".dll.a");
        argv.insert(argv.end(), {"-shared", pathUtf8(def), "-Wl,--out-implib," + pathUtf8(importLib)});
        // An empty entry name is "no entry" to both GNU ld and lld's MinGW driver (link.exe's
        // /NOENTRY): lld otherwise adds DllMainCRTStartup, which -nostdlib leaves undefined.
        if (runtime == AotRuntime::None) argv.insert(argv.end(), {"-nostdlib", "-Wl,--entry="});
        break;
    }
    default: throw std::logic_error("aot: unhandled AotOutputKind");
    }
    // --no-insert-timestamp: the PE header's TimeDateStamp 0 rather than the link's time, so one
    // object links to one image byte for byte (link.exe's /Brepro). --gc-sections keeps of each
    // runtime member only the sections the image reaches -- platphorm is built with a section per
    // function and object -- as link.exe's /OPT:REF does by default.
    argv.insert(argv.end(), {"-Wl,--no-insert-timestamp", "-Wl,--gc-sections", "-o", pathUtf8(exe),
                             pathUtf8(objPath)});
    if (runtime == AotRuntime::Full) linkMingwRuntime(archives, libPaths, linksCompiler, argv);
    else if (runtime == AotRuntime::CrtOnly) argv.push_back("-static");
#else
    static_cast<void>(subsystem);   // no ELF field: both subsystems are one image (aot_image.h)
    switch (kind) {
    case AotOutputKind::Executable:
        // Position-independent: the image's code addresses its data
        // RIP-relative, so the loader can place it anywhere.
        argv.push_back("-pie");
        break;
    case AotOutputKind::SharedLibrary: {
        // The C entry points are its whole dynamic interface: a version script exports them and
        // makes every other symbol local -- the runtime's, and the static C++ runtime's, which
        // must not meet the host's -- so the linker also binds the library's own references to
        // them locally. The soname is the file's name, what a C caller's link records.
        std::filesystem::path script = exe;
        script.replace_extension(".exports");
        {
            std::ofstream out(script, std::ios::trunc);
            out << "{\n  global:\n";
            for (const std::string& name : exports) out << "    " << name << ";\n";
            out << "  local: *;\n};\n";
            if (!out) throw std::runtime_error("aot: could not write " + script.string());
        }
        argv.insert(argv.end(), {"-shared", "-Wl,--version-script=" + pathUtf8(script),
                                 "-Wl,-soname," + pathUtf8(exe.filename()), "-Wl,-z,defs"});
        break;
    }
    default: throw std::logic_error("aot: unhandled AotOutputKind");
    }
    // `-z text` makes any absolute address left in code a link error rather than a load-time
    // patch of the text. `--gc-sections` keeps of each runtime member only the sections the image
    // reaches -- platphorm is built with a section per function and object -- as link.exe's
    // /OPT:REF does by default.
    argv.insert(argv.end(), {"-Wl,-z,text", "-Wl,--gc-sections", "-o", pathUtf8(exe), pathUtf8(objPath)});
    // An image of its own code alone links no platphorm and no
    // C++ runtime, and with nothing undefined, not even the C library.
    if (runtime == AotRuntime::None) argv.push_back("-nostdlib");
    if (runtime == AotRuntime::Full) linkLinuxRuntime(linker, archives, libPaths, argv);
#endif
    for (std::string& a : extraLinkerArgs()) argv.push_back(std::move(a));

    // The linker's report is the failure's reason, so it goes in the error.
    std::string report;
    const int rc = runProcess(argv, &report, /*alsoStderr=*/true);
    if (rc != 0)
        throw std::runtime_error("aot: the link failed (exit " + std::to_string(rc) + "): " +
                                 joined(argv) + "\n" + report);
#if defined(_WIN32) && defined(PHORM_ASAN_BUILD)
    // An ASan COMPILER's libraries are ASan-instrumented, so an image linking them imports
    // ASan's runtime DLL -- which Windows finds beside the compiler, not beside an image written
    // anywhere else (0xC0000135 at load). It goes beside the image, as for any program built
    // with /fsanitize=address. A normal build's images are untouched.
    if (runtime != AotRuntime::None || linksCompiler) {
        const char* kAsanDll = "clang_rt.asan_dynamic-x86_64.dll";
        const std::filesystem::path from = libDir / kAsanDll;
        const std::filesystem::path to = exe.parent_path() / kAsanDll;
        if (!std::filesystem::is_regular_file(from))
            throw std::runtime_error("aot: an ASan compiler without " + std::string(kAsanDll) +
                                     " beside it at " + from.string());
        std::error_code same;
        if (!std::filesystem::equivalent(from, to, same)) {
            std::error_code ec;
            std::filesystem::copy_file(from, to, std::filesystem::copy_options::update_existing, ec);
            if (ec)
                throw std::runtime_error("aot: could not copy " + std::string(kAsanDll) + " beside " +
                                         exe.string() + ": " + ec.message());
        }
    }
#endif
}

AotLibraryManifest writeAotLibrary(IR& ir, IR* chargingIr, ISymbol module,
                                   const std::filesystem::path& archive) {
    AotLibraryManifest manifest;
    manifest.archive = pathUtf8(archive.filename());
    // Each member beside the archive: `<stem>.obj`, and the charging versions' `<stem>.actor.obj`.
    auto writeMember = [&](const ObjectFile& object, const char* suffix) {
        const std::vector<uint8_t> bytes = serializeHostObject(object);
        std::filesystem::path objPath = archive;
#ifdef _WIN32
        objPath.replace_extension(std::string(suffix) + ".obj");
#else
        objPath.replace_extension(std::string(suffix) + ".o");
#endif
        std::ofstream out(objPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        if (!out) throw std::runtime_error("aot: could not write " + objPath.string());
        return pathUtf8(objPath);
    };
    std::vector<std::string> members = {
        writeMember(buildAotLibraryObject(ir, module, false, manifest), "")};
    // A separate member, so an image whose actors never reach the library never pulls it in, and
    // never needs what it calls.
    if (chargingIr) {
        manifest.hasCharging = true;
        members.push_back(writeMember(buildAotLibraryObject(*chargingIr, module, true, manifest),
                                      ".actor"));
    }
    // An archive is rewritten whole, not added to: a stale member from an earlier build would
    // otherwise survive beside the new one.
    std::error_code ec;
    std::filesystem::remove(archive, ec);

    // The librarian: link.exe's /LIB mode for MSVC's toolchain (the linker resolved as for an
    // image, so --flag linker names it too); `ar` otherwise, the archiver every GNU-style
    // toolchain has, MinGW's included.
#if PHORM_AOT_MSVC_TOOLCHAIN
    const Linker linker = resolveLinker();
    std::vector<std::string> argv = {pathUtf8(linker.exe), "/LIB", "/NOLOGO",
                                     "/OUT:" + pathUtf8(archive)};
#else
    std::filesystem::path ar;
#if defined(_WIN32)
    // MinGW: the linker's toolchain's own archiver, beside it (resolveLinker: the compiler that
    // built this one), so a machine whose PATH has no binutils still archives -- and with the
    // toolchain the runtime's archives came from.
    if (const std::filesystem::path beside = resolveLinker().exe.parent_path() / "ar.exe";
        std::filesystem::is_regular_file(beside))
        ar = beside;
#endif
    if (ar.empty()) ar = findOnPath("ar", [](const std::filesystem::path&) { return true; });
    if (ar.empty())
        throw std::runtime_error("aot: no `ar` on PATH to archive a static library; install "
                                 "binutils");
    std::vector<std::string> argv = {pathUtf8(ar), "rcs", pathUtf8(archive)};
#endif
    argv.insert(argv.end(), members.begin(), members.end());
    std::string report;
    const int rc = runProcess(argv, &report, /*alsoStderr=*/true);
    if (rc != 0)
        throw std::runtime_error("aot: archiving failed (exit " + std::to_string(rc) + "): " +
                                 joined(argv) + "\n" + report);
    return manifest;
}
