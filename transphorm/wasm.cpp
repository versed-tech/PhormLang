#include <transphorm/wasm.h>

#include <inphorm/avx_predicate.h>
#include <inphorm/encoder_instruction.h>
#include <inphorm/ir_ops.h>
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>
#include <platphorm/runtime_flags.h>
#include <platphorm/runtime_helpers.h>

#include <transphorm/ast.h>
#include <transphorm/basic_block.h>
#include <transphorm/callable_registry.h>
#include <transphorm/comptime_defines.h>
#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/irgen.h>
#include <transphorm/ISymbol.h>
#include <transphorm/module_loader.h>
#include <transphorm/op_registry.h>
#include <transphorm/opt_level.h>
#include <transphorm/parallel_compiler.h>
#include <transphorm/phorm_flags.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/pmod_file.h>
#include <transphorm/type_checker.h>
#include <transphorm/type_info.h>
#include <transphorm/type_registry.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/frame_layout.h>
#include <transphorm/cfg/transforms/cfg_edit.h>
#include <transphorm/cfg/transforms/cfg_simplify.h>
#include <transphorm/cfg/transforms/const_prop.h>
#include <transphorm/cfg/transforms/copy_prop.h>
#include <transphorm/cfg/transforms/dce.h>
#include <transphorm/cfg/transforms/drop_elaboration.h>
#include <transphorm/cfg/transforms/kill_unwind.h>
#include <transphorm/cfg/transforms/licm.h>
#include <transphorm/cfg/transforms/promote_locals.h>
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace {

Flag kWasmLicm{"wasm-licm", FlagTier::Internal, CacheImpact::ModuleOutput, false,
               "try pre-SSA loop-invariant code motion on Wasm bodies at O2"};
Flag kWasmConstProp{"wasm-const-prop", FlagTier::Internal, CacheImpact::ModuleOutput, false,
                    "try pre-SSA constant propagation and branch folding on Wasm bodies at O2"};
Flag kWasmPromoteLocals{"wasm-promote-locals", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                        "keep the fields of a Wasm body's structs in registers at O2 instead of the frame"};

// Wasm consumes the virtual registers directly, without an SSA exit.
struct WasmLicm final : LoopInvariantCodeMotion {
    WasmLicm() { allowStorePromotion = false; }
};

void foldWasmConstants(CFG& cfg, AnalysisManager& analyses) {
    // An inlined layout test can become a constant SETcc followed by a
    // branch. Dropping an arm can expose another constant at the join.
    for (int round = 0; round < 3; ++round) {
        analyses.runTransform<ConstantPropagation>(cfg);
        if (!foldConstantCondBranch(cfg, analyses)) break;
        analyses.invalidate(ChangeKind::Cfg);
    }
    // Collapse the surviving arms and forward their copies. Wasm emits
    // compares with their consumers, so DCE must also remove comparisons
    // left without a reader when a SETcc or jump folded away. A pass that
    // removes the reader leaves the comparison to the next one.
    if (mergeBlockIntoPredecessor(cfg)) analyses.invalidate(ChangeKind::Cfg);
    if (!kSkipCopyProp) analyses.runTransform<CopyPropagation>(cfg);
    while (analyses.runTransform<DeadCodeElimination>(cfg)) {}
}

constexpr uint8_t I32 = 0x7f;
constexpr uint8_t I64 = 0x7e;
constexpr uint8_t F32 = 0x7d;
constexpr uint8_t F64 = 0x7c;
constexpr uint8_t Void = 0x40;
Flag kWasmStackPages{"wasm-stack-pages", FlagTier::Tuning, CacheImpact::ModuleOutput, 1,
                     "reserve this many 64 KiB pages for the Wasm linear-memory stack"};
constexpr int64_t lowGuard = 1024;

uint8_t scalar(const TypeRegistry& types, const TypeInfo* t) {
    const auto& b = types.builtins();
    t = t->unwrap();
    if (t == b.t_int || t == b.t_i32 || t == b.t_u32 || t == b.t_uint) return I32;
    if (t == b.t_i64 || t == b.t_u64 || t == b.t_size_t) return I64;
    if (t == b.t_float || t == b.t_f32) return F32;
    if (t == b.t_double || t == b.t_f64) return F64;
    return 0;
}

bool plainElement(const TypeRegistry& types, const TypeInfo* element) {
    element = element->unwrap();
    const auto& b = types.builtins();
    if (scalar(types, element) || element == b.t_char || element == b.t_i8 || element == b.t_u8 ||
        element == b.t_i16 || element == b.t_u16) return true;
    if (!element->isStruct() || types.needsCleanup(element) || !types.isCopyable(element)) return false;
    for (auto* field : element->fields.types)
        if (!field || !plainElement(types, field)) return false;
    return true;
}

uint8_t publicParameter(const TypeRegistry& types, const TypeInfo* t) {
    t = t->unwrap();
    if (!t->isPointer()) return scalar(types, t);
    return plainElement(types, t->base) ? I64 : 0;
}

bool narrowValue(const TypeRegistry& types, const TypeInfo* t) {
    const auto& b = types.builtins();
    t = t->unwrap();
    return t == b.t_bool || t == b.t_char || t == b.t_u8 || t == b.t_i8 ||
           t == b.t_u16 || t == b.t_i16;
}

uint8_t parameter(const TypeRegistry& types, const TypeInfo* t) {
    if (narrowValue(types, t)) return I32;
    if (t->unwrap()->isPointer() || t->isCallable() || types.passByPointer(t)) return I64;
    // Empty dispatch tags still occupy an argument slot before inlining.
    // Preserve the raw register bits of small aggregates internally.
    if (t->isStruct() || (t->isEnum() && t->hasPayload())) return I64;
    if (t->isEnum()) return t->size > 4 ? I64 : I32;
    return scalar(types, t);
}

size_t argumentCount(const Function& f) {
    return f.params.size() + (f.hiddenRetPtrVReg != NO_REG ? 1 : 0);
}

uint8_t callResultType(const TypeRegistry& types, const TypeInfo* t, bool hidden) {
    if (narrowValue(types, t)) return I32;
    if (hidden || t->unwrap()->isPointer() || t->isCallable()) return I64;
    // An uninlined helper can return the same tag-only enum it takes.
    if (t->isEnum() && !t->hasPayload()) return t->size > 4 ? I64 : I32;
    // Small internal aggregates return their raw register contents even
    // when the value owns resources or contains pointers.
    if ((t->isStruct() || t->isEnum()) && !t->returnByAddress()) return I64;
    if (t == types.builtins().t_void) return Void;
    return scalar(types, t);
}

uint8_t resultType(const TypeRegistry& types, const Function& f) {
    return callResultType(types, f.returnType, f.hiddenRetPtrVReg != NO_REG);
}

// Sections and function bodies are length-prefixed. Build each before
// appending it so no patching or host-endian writes are necessary.
struct Bytes {
    std::vector<uint8_t> data;

    void byte(uint8_t x) { data.push_back(x); }

    void count(size_t n) {
        if (n > UINT32_MAX) throw std::runtime_error("Wasm section or index too large");
        while (n >= 128) {
            byte(uint8_t(n | 128));
            n >>= 7;
        }
        byte(uint8_t(n));
    }

    void literal(int64_t n) {
        for (;;) {
            uint8_t low = uint8_t(n & 127);
            n >>= 7;
            if (n == ((low & 64) ? -1 : 0)) {
                byte(low);
                return;
            }
            byte(low | 128);
        }
    }

    void name(const std::string& s) {
        count(s.size());
        data.insert(data.end(), s.begin(), s.end());
    }

    void append(const Bytes& b) { data.insert(data.end(), b.data.begin(), b.data.end()); }
    void sized(const Bytes& b) { count(b.data.size()); append(b); }
    void section(uint8_t id, const Bytes& b) { byte(id); sized(b); }
    void local(uint8_t op, size_t id) { byte(op); count(id); }
    void constant(int32_t n) { byte(0x41); literal(n); }
};

using Indices = std::map<const Function*, size_t>;

enum class ClosureOp { None, Create, Copy, Drop };

// Only address-taken functions get a slot. Slot zero remains null, even
// when the first function in the module is itself used as a callback.
struct Callbacks {
    std::map<ClosureOp, size_t> closures;
    Indices slots;
    std::vector<size_t> targets;
    std::map<std::vector<uint8_t>, size_t> signatures;
    Bytes types;
    size_t firstType = 0;

    size_t intern(const Bytes& signature) {
        auto [it, fresh] = signatures.emplace(signature.data, firstType + signatures.size());
        if (fresh) types.append(signature);
        return it->second;
    }

    void table(Bytes& module) const {
        if (targets.empty() && signatures.empty()) return;
        Bytes table;
        table.count(1); table.byte(0x70); table.byte(0); // private funcref table
        table.count(targets.size() + 1);
        module.section(4, table);
    }

    void elements(Bytes& module) const {
        if (targets.empty()) return;
        Bytes entries;
        entries.count(1); entries.byte(0); // active segment in table zero
        entries.constant(1); entries.byte(0x0b);
        entries.count(targets.size());
        for (auto id : targets) entries.count(id);
        module.section(9, entries);
    }
};

std::string location(const std::filesystem::path& path, const Node* node) {
    auto text = path.string();
    if (node && node->line > 0) {
        text += ":" + std::to_string(node->line);
        if (node->column > 0) text += ":" + std::to_string(node->column);
    }
    return text + ": ";
}

// An imported declaration is typed in the caller's registry. Its body is
// typed in its own registry. Only the qualified symbol crosses that boundary.
struct Sources {
    struct Constructor {
        ISymbol type, typeModule, name, module, mangled;
        bool move;
    };
    std::map<ISymbol, std::vector<Constructor>> constructors;
    std::map<const Function*, IR*> owner;
    std::map<ISymbol, Function*> definitions;
    std::map<ISymbol, std::filesystem::path> paths;
    std::map<ISymbol, const GlobalDataSegment*> globals;
    std::vector<ISymbol> globalCallbacks;
    std::vector<Function*> initializers;
    std::vector<Function*> thaws;
    std::vector<Function*> entries;
    std::vector<Function*> exits;
    std::vector<Function*> finalizers;
    std::map<const Function*, ISymbol> lifecycleModules;

    void add(Runtime::ModuleCompileState& unit, const std::filesystem::path& path) {
        paths.emplace(unit.moduleNameSym, path);
        globals.emplace(unit.moduleNameSym, &unit.ir->globals);
        for (const auto& gv : unit.ir->globals.variables)
            if (gv.module.empty() && !gv.externInitName.empty()) globalCallbacks.push_back(gv.externInitName);
        // Sources arrive leaves first, once per module. Retain the
        // synthetic bodies in their defining IR even without a callable.
        auto retain = [&](Function* fn, std::vector<Function*>& list, const char* role) {
            if (!fn) return;
            fn = unit.gen->earlyBody(fn);
            if (!fn->entryBlock || fn->isPipelined() || !fn->params.empty() ||
                resultType(unit.ir->types, *fn) != Void)
                throw std::runtime_error(path.string() + ": unsupported Wasm " + role);
            owner.emplace(fn, unit.ir.get());
            list.push_back(fn);
            lifecycleModules.emplace(fn, unit.moduleNameSym);
        };
        retain(unit.ir->initFunction, initializers, "initializer");
        retain(unit.ir->thawFunction, thaws, "thaw");
        retain(unit.ir->entryFunction, entries, "entry hook");
        retain(unit.ir->exitFunction, exits, "exit hook");
        retain(unit.ir->finiFunction, finalizers, "finalizer");
        for (const auto& body : unit.ir->functions) {
            auto* f = unit.gen->earlyBody(body.get());
            if (lifecycleModules.count(f)) continue;
            if (!f->callable || f->isPipelined()) continue;
            owner.emplace(f, unit.ir.get());
            // A dependency can instantiate a foreign generic before the
            // caller. Preserve the template's qualified identity while
            // lowering its body against the instantiating unit's registry.
            definitions.emplace(qualifiedCallName(f->callable), f);
            const auto* ci = f->callable;
            if (!ci->synthesized || ci->signature.size() != 2) continue;
            const auto* t = ci->signature[0];
            if (t && t->isStruct() && !t->genericTypeArgs.empty() &&
                (ci == t->moveCtor || ci == t->copyCtor))
                constructors[unit.moduleNameSym].push_back(
                    {t->name, t->module, ci->name, ci->module, ci->mangledName, ci == t->moveCtor});
        }
    }

    // A source interface can carry a specialization's constructor traits
    // without the callable. Recreate only signatures with a known synthesized
    // target body. A user-defined generic constructor must retain precedence.
    void importConstructors(Runtime& rt, ISymbol dep) const {
        auto it = constructors.find(dep);
        if (it == constructors.end()) return;
        for (const auto& ctor : it->second) {
            const auto* t = rt.types.findInterned(ctor.type, ctor.typeModule);
            if (!t || !t->isStruct() || (ctor.move ? t->moveCtor : t->copyCtor)) continue;
            const auto* arg = ctor.move ? rt.types.registerRvalueRef(t)
                                        : rt.types.registerPointer(rt.types.registerConst(t));
            auto* local = rt.callables.registerFunction(ctor.name, {t, arg}, ctor.module, ctor.mangled);
            t->cacheLifecycle(ctor.move ? TypeInfo::LifecycleSlot::MoveCtor : TypeInfo::LifecycleSlot::CopyCtor,
                              local);
        }
    }

    Function* resolve(IR& ir, const Instruction& in) const {
        auto* ci = callTargetOf(in, ir.callables);
        if (ci && ci->kind == CallableInfo::ImplKind::EXTERN) return nullptr;
        // A generic body can be instantiated in the consumer.
        if (ci && ci->kind == CallableInfo::ImplKind::FUNCTION && ci->function &&
            owner.count(ci->function)) return ci->function;
        ISymbol name = ci ? qualifiedCallName(ci) : in.funcName();
        auto found = definitions.find(name);
        return found == definitions.end() ? nullptr : found->second;
    }

    Function* callee(IR& ir, const Instruction& in) const {
        if (auto* f = resolve(ir, in)) return f;
        auto* ci = callTargetOf(in, ir.callables);
        ISymbol name = ci ? qualifiedCallName(ci) : in.funcName();
        if (ci && ci->kind == CallableInfo::ImplKind::EXTERN)
            throw std::runtime_error("Wasm cannot call external function " + std::string(name.c_str()));
        throw std::runtime_error("Wasm needs a source body for " + std::string(name.c_str()));
    }
};

uint8_t setComparison(Op op) {
    switch (op) {
    case Op::SETE_R:  return 0x46;
    case Op::SETNE_R: return 0x47;
    case Op::SETL_R:  return 0x48;
    case Op::SETB_R:  return 0x49;
    case Op::SETG_R:  return 0x4a;
    case Op::SETA_R:  return 0x4b;
    case Op::SETLE_R: return 0x4c;
    case Op::SETBE_R: return 0x4d;
    case Op::SETGE_R: return 0x4e;
    case Op::SETAE_R: return 0x4f;
    default: return 0;
    }
}

uint8_t comparison(Op op) {
    switch (op) {
    case Op::X86_JE:  return 0x46;
    case Op::X86_JNE: return 0x47;
    case Op::X86_JL:  return 0x48;
    case Op::X86_JB:  return 0x49;
    case Op::X86_JG:  return 0x4a;
    case Op::X86_JA:  return 0x4b;
    case Op::X86_JLE: return 0x4c;
    case Op::X86_JBE: return 0x4d;
    case Op::X86_JGE: return 0x4e;
    case Op::X86_JAE: return 0x4f;
    default: return 0;
    }
}

// Reverse postorder puts the targets of non-back edges after their sources.
// A loop spans its header through its last back edge. A forward destination
// needs a block ending just before it, opened at its first branch or before:
// exits holds, for each position, the targets of the blocks opened there.
struct Control {
    std::vector<const BasicBlock*> order;
    std::map<const BasicBlock*, size_t> index;
    std::vector<size_t> loopEnd;
    std::vector<std::vector<size_t>> exits;

    // Reverse postorder can put blocks a loop leaves to between the loop's own
    // blocks, and then a later loop crosses its last back edge. Bring each
    // loop's blocks together behind its header, outer loops first, all else in
    // the order it had. No edge turns around: one into a loop's middle from
    // outside would make its source a member. Such a loop is left alone, for
    // plan() to find.
    void groupLoops() {
        const size_t n = order.size();
        std::vector<std::vector<size_t>> sources(n);
        std::vector<char> header(n, 0);
        for (size_t i = 0; i < n; ++i) {
            for (const auto& in : order[i]->instructions) {
                if (in.op != Op::X86_JMP && !comparison(in.op)) continue;
                const size_t target = index.at(in.targetBlock());
                sources[target].push_back(i);
                if (target <= i) header[target] = 1;
            }
        }
        std::vector<size_t> sequence(n);
        std::iota(sequence.begin(), sequence.end(), size_t(0));
        for (size_t h = 0; h < n; ++h) {
            if (!header[h]) continue;
            // The blocks that reach a back edge to h without passing h.
            std::vector<char> member(n, 0);
            std::vector<size_t> work;
            member[h] = 1;
            for (size_t s : sources[h])
                if (s >= h && !member[s]) { member[s] = 1; work.push_back(s); }
            bool entered = false;
            while (!work.empty() && !entered) {
                const size_t b = work.back();
                work.pop_back();
                for (size_t s : sources[b]) {
                    if (s < h) entered = true;
                    if (!member[s]) { member[s] = 1; work.push_back(s); }
                }
            }
            if (entered) continue;
            const auto behind = std::next(std::find(sequence.begin(), sequence.end(), h));
            std::stable_partition(behind, sequence.end(), [&](size_t b) { return member[b] != 0; });
        }
        std::vector<const BasicBlock*> grouped;
        for (size_t b : sequence) grouped.push_back(order[b]);
        order = std::move(grouped);
        for (size_t i = 0; i < n; ++i) index[order[i]] = i;
    }

    bool plan(const Function& fn, const std::map<const BasicBlock*, int32_t>& members) {
        // Large inlined loops can have thousands of blocks but shallow nesting.
        // Keep the DFS off the C++ stack and preserve successor visit order.
        std::vector<std::pair<const BasicBlock*, bool>> work{{fn.entryOrFirst(), false}};
        while (!work.empty()) {
            auto [b, done] = work.back();
            work.pop_back();
            if (done) {
                order.push_back(b);
                continue;
            }
            if (!members.count(b)) throw std::runtime_error("Wasm branch outside function");
            if (!index.emplace(b, 0).second) continue;
            work.emplace_back(b, true);
            for (auto it = b->instructions.rbegin(); it != b->instructions.rend(); ++it)
                if (it->op == Op::X86_JMP || comparison(it->op)) work.emplace_back(it->targetBlock(), false);
        }
        std::reverse(order.begin(), order.end());
        const size_t n = order.size();
        loopEnd.resize(n);
        exits.resize(n + 1);
        std::vector<size_t> first(n, n);
        for (size_t i = 0; i < n; ++i) index[order[i]] = i;
        groupLoops();
        for (size_t i = 0; i < n; ++i) {
            for (const auto& in : order[i]->instructions) {
                if (in.op != Op::X86_JMP && !comparison(in.op)) continue;
                size_t target = index.at(in.targetBlock());
                if (target <= i) loopEnd[target] = i + 1;
                else if (target != i + 1 || in.op != Op::X86_JMP)
                    first[target] = std::min(first[target], i);
            }
        }
        std::vector<std::vector<size_t>> closing(n + 1);
        for (size_t i = n; i-- > 0;)
            if (loopEnd[i]) closing[loopEnd[i]].push_back(i);
        // The outermost scopes closed so far, side by side, as start and end.
        // A block opens at its first branch, or further out where it would cut
        // across a scope. A loop's start is fixed: one that cuts across a
        // scope is entered in the middle, which needs the dispatcher.
        std::vector<std::pair<size_t, size_t>> closed;
        for (size_t i = 0; i <= n; ++i) {
            for (size_t h : closing[i]) {
                while (!closed.empty() && closed.back().first >= h) closed.pop_back();
                if (!closed.empty() && closed.back().second > h) return false;
                closed.emplace_back(h, i);
            }
            if (i == n || first[i] == n) continue;
            size_t start = first[i];
            while (!closed.empty() && closed.back().second > start) {
                start = std::min(start, closed.back().first);
                closed.pop_back();
            }
            closed.emplace_back(start, i);
            exits[start].push_back(i);
        }
        // Bound the labels open at one time.
        std::vector<size_t> ending(n + 1, 0);
        size_t depth = 0;
        for (size_t i = 0; i < n; ++i) {
            depth -= ending[i];
            depth += exits[i].size() + (loopEnd[i] ? 1 : 0);
            for (size_t target : exits[i]) ++ending[target];
            if (loopEnd[i]) ++ending[loopEnd[i]];
            if (depth > 512) return false;
        }
        return true;
    }
};

// Lay out only referenced entries, in emission order. Each source module
// numbers its own literals from zero. Preserve identity within a segment
// and rebase interior references relative to their containing entry.
struct StaticData {
    explicit StaticData(int64_t firstByte) : base(firstByte) {}

    // Keep the producer's layout intact, including padding and interior
    // addresses. An inlined caller may refer to another module's storage.
    int64_t globalAddress(const Sources& sources, const OpndGlobal& ref, const Indices& slots) {
        const auto found = sources.globals.find(ref.module);
        if (found == sources.globals.end() || ref.offset < 0 ||
            !found->second->containing(size_t(ref.offset)))
            throw std::runtime_error("Wasm unresolved global in " + std::string(ref.module.c_str()));
        const auto& segment = *found->second;
        auto [it, inserted] = globalBases.emplace(ref.module, 0);
        if (inserted) {
            while (bytes.data.size() % 64) bytes.byte(0);
            it->second = base + int64_t(bytes.data.size());
            const auto& data = segment.initialData;
            const auto start = bytes.data.size();
            bytes.data.insert(bytes.data.end(), data.begin(), data.end());
            // A named initializer has no FUNC_ADDR instruction. Relocate
            // its slot before the instance runs any module initializer.
            for (const auto& gv : segment.variables) {
                if (!gv.module.empty() || gv.externInitName.empty()) continue;
                if (gv.size != 8 || gv.offset > data.size() || data.size() - gv.offset < 8)
                    throw std::runtime_error("Wasm invalid global callback storage");
                uint64_t slot = slots.at(sources.definitions.at(gv.externInitName));
                for (size_t j = 0; j < 8; ++j)
                    bytes.data[start + gv.offset + j] = uint8_t(slot >> (8 * j));
            }
        }
        return it->second + ref.offset;
    }

    int64_t address(const RodataSegment& segment, int32_t offset) {
        const auto* entry = offset < 0 ? nullptr : segment.entryContaining(uint32_t(offset));
        if (!entry || entry->mutableBytes || !entry->size || entry->offset > segment.data.size() ||
            entry->size > segment.data.size() - entry->offset)
            throw std::runtime_error("Wasm needs a fixed literal with valid storage");
        auto [it, inserted] = offsets.emplace(entry, 0);
        if (inserted) {
            while (bytes.data.size() % 8) bytes.byte(0);
            it->second = base + int64_t(bytes.data.size());
            const auto start = segment.data.begin() + entry->offset;
            bytes.data.insert(bytes.data.end(), start, start + entry->size);
        }
        return it->second + (int64_t(offset) - int64_t(entry->offset));
    }

    int64_t variantMessage() {
        if (!variantOffset) {
            variantOffset = base + int64_t(bytes.data.size());
            for (char c : "Enum variant access error: attempted to access payload of wrong variant")
                bytes.byte(uint8_t(c));
        }
        return variantOffset;
    }

    int64_t end() const {
        return base + ((int64_t(bytes.data.size()) + 15) & ~int64_t(15));
    }

    void appendTo(Bytes& module) const {
        if (bytes.data.empty()) return;
        Bytes segment{{1, 0, 0x42}}; // one active segment in memory zero, i64.const
        segment.literal(base);
        segment.byte(0x0b);
        segment.sized(bytes);
        module.section(11, segment);
    }

    const int64_t base;
    Bytes bytes;
    std::map<const RodataEntry*, int64_t> offsets;
    std::map<ISymbol, int64_t> globalBases;
    int64_t variantOffset = 0;
};

enum class HeapOp { None, Alloc, Malloc, Resize, Free, LiveCount };
// The optional counter follows buffer_start, buffer_end and the heap frontier.
constexpr size_t liveCountGlobal = 3;

HeapOp heapCall(IR& ir, const Instruction& in) {
    const auto* callee = callTargetOf(in, ir.callables);
    if (!callee) return HeapOp::None;
    const auto& b = ir.callables.builtins();
    if (callee == b.mem_heap_alloc || callee == b.env_alloc) return HeapOp::Alloc;
    if (callee == b.mem_alloc) return HeapOp::Malloc;
    if (callee == b.mem_realloc) return HeapOp::Resize;
    if (callee == b.mem_free) return HeapOp::Free;
    if (callee->kind == CallableInfo::ImplKind::INTRINSIC && callee->name == ISYM("alloc_live_count"))
        return HeapOp::LiveCount;
    return HeapOp::None;
}

ClosureOp closureCall(IR& ir, const Instruction& in) {
    if (in.op != OpRegistry::CALL) return ClosureOp::None;
    const auto* target = callTargetOf(in, ir.callables);
    if (!target) return ClosureOp::None;
    const auto& b = ir.callables.builtins();
    if (target == b.closure_create) return ClosureOp::Create;
    if (target == b.destroy_closure) return ClosureOp::Drop;
    // Each concrete closure type gets its own registered constructor and
    // destructor. Match the implementation, never the source spelling.
    if (target->kind == CallableInfo::ImplKind::NATIVE) {
        if (target->nativeFunc == reinterpret_cast<void*>(&phorm_copy_closure)) return ClosureOp::Copy;
        if (target->nativeFunc == reinterpret_cast<void*>(&phorm_destroy_closure)) return ClosureOp::Drop;
    }
    return ClosureOp::None;
}

// Match the five words loaded by IRGen. The two optional lifecycle
// callbacks are table slots, just like the closure's entry point.
struct ClosureCode : Bytes {
    enum Field { Entry, Env, Size, Drop, Copy };
    static_assert(CLOSURE_WORDS == 5);
    void get(size_t n) { local(0x20, n); }
    void set(size_t n) { local(0x21, n); }
    void number(int64_t n) { byte(0x42); literal(n); }
    void load(size_t src, size_t field) { get(src); byte(0x29); byte(3); count(field * 8); }
    void store(size_t field) { byte(0x37); byte(3); count(field * 8); }
    void when() { byte(0x04); byte(Void); }
    void end() { byte(0x0b); }
    void copyBytes() { byte(0xfc); byte(10); byte(0); byte(0); }

    ClosureCode(ClosureOp op, size_t heap, bool stack, Callbacks& callbacks, size_t pending) {
        auto allocate = [&] { constant(int32_t(HeapOp::Alloc)); byte(0x10); count(heap); };
        auto release = [&](size_t p) {
            get(p); number(0); constant(int32_t(HeapOp::Free)); byte(0x10); count(heap); byte(0x1a);
        };
        if (op == ClosureOp::Create) {
            const size_t dest = CLOSURE_WORDS;
            byte(1); byte(1); byte(I64);
            number(0); number(CLOSURE_SIZE); allocate(); set(dest);
            for (size_t i = 0; i < CLOSURE_WORDS; ++i) { get(dest); get(i); store(i); }
            get(dest); end();
            return;
        }

        // Copy and drop take a pointer to the handle. Only the generated
        // environment helpers use the caller's remaining stack.
        const bool copy = op == ClosureOp::Copy;
        const size_t src = stack ? 2 : 1, env = src + 1, helper = env + 1, dest = helper + 1;
        byte(1); byte(4); byte(I64);
        auto returnIfNull = [&](size_t p) {
            get(p); byte(0x50); when();
            if (copy) number(0);
            byte(0x0f); end();
        };
        returnIfNull(0);
        load(0, 0); set(src);
        returnIfNull(src);
        load(src, Env); set(env);
        load(src, copy ? Copy : Drop); set(helper);
        get(env); byte(0x50); byte(0x45); when();
        get(helper); byte(0x50); when();
        if (copy) {
            number(0); load(src, Size); allocate(); set(dest);
            get(dest); get(env); load(src, Size); copyBytes();
            get(dest); set(env);
        }
        byte(0x05); // else: a generated helper knows how to handle owning fields
        Bytes sig;
        sig.byte(0x60); sig.count(stack ? 2 : 1); sig.byte(I64);
        if (stack) sig.byte(I64);
        sig.count(copy ? 1 : 0);
        if (copy) sig.byte(I64);
        if (pending) { byte(0x23); count(pending); set(dest); }
        get(helper); number(UINT32_MAX); byte(0x56); when(); byte(0x00); end();
        get(env);
        if (stack) get(1);
        get(helper); byte(0xa7); byte(0x11); count(callbacks.intern(sig)); byte(0);
        if (copy) set(env);
        if (pending) {
            get(dest); byte(0x23); count(pending); byte(0x52); when();
            if (copy) { number(0); byte(0x0f); }
            else byte(0x00); // panic at a destructor boundary
            end();
        }
        end();
        if (!copy) release(env);
        end();
        if (copy) {
            number(0); number(CLOSURE_SIZE); allocate(); set(dest);
            get(dest); get(src); number(CLOSURE_SIZE); copyBytes();
            get(dest); get(env); store(Env);
            get(dest);
        } else release(src);
        end();
    }
};

// Private Wasm helper (old pointer, requested bytes, operation) -> pointer.
// The heap is a run of blocks. A block starts with a 16-byte header: its span, header
// included, then the bytes asked for. A span is a multiple of 16, and its low bits say
// whether the block is free and whether the one before it is. A free block holds the links
// of its list instead, and its span again in its last word, where its successor finds it.
//
// Free blocks never touch each other or the end of the heap: a release merges them or moves
// the end back. So neither an allocation nor a release has to visit a live block to find
// a free one.
//
// The free lists are by span: one for each multiple of 16 below 512, then four for each
// power of two. Their array lies below buffer_start. No block has a span of 0 or 16, and
// those two words are the bitmap of the lists that hold a block.
// Global 1 is the host buffer limit and global 2 the end of the heap.
struct HeapCode : Bytes {
    enum Local { Old, Size, Action, Pos, Need, Span, Next, List, Left, Right, Tries };
    enum Field { Head = 0, Asked = 8, LeftLink = 8, RightLink = 16 };
    static constexpr int64_t Free = 1, LeftFree = 2, minSpan = 32;
    static constexpr int64_t lastList = 126; // a search looks at the word of the one after
    static constexpr int64_t listBytes = 1024;
    const int64_t lists;

    void get(Local n) { local(0x20, n); }
    void set(Local n) { local(0x21, n); }
    void number(int64_t n) { byte(0x42); literal(n); }
    void add() { byte(0x7c); }
    void sub() { byte(0x7d); }
    void both() { byte(0x83); }
    void either() { byte(0x84); }
    void shiftLeft() { byte(0x86); }
    void shiftRight() { byte(0x88); }
    void isZero() { byte(0x50); }
    void isSet() { isZero(); byte(0x45); }
    void equal() { byte(0x51); }
    void below() { byte(0x54); }
    void above() { byte(0x56); }
    void notAbove() { byte(0x58); }
    void notBelow() { byte(0x5a); }
    void plus(int64_t n) { number(n); add(); }
    void load(int64_t offset) { byte(0x29); byte(3); count(size_t(offset)); }
    void store(int64_t offset) { byte(0x37); byte(3); count(size_t(offset)); }
    void read(Local base, Field f) { get(base); load(f); }
    void span(Local base) { read(base, Head); number(-16); both(); }
    void hasFlag(Local base, int64_t flag) { read(base, Head); number(flag); both(); isSet(); }
    void addFlag(Local base, int64_t flag) {
        get(base); read(base, Head); number(flag); either(); store(Head);
    }
    void frontier() { byte(0x23); byte(2); }
    void setFrontier() { byte(0x24); byte(2); }
    void block() { byte(0x02); byte(Void); }
    void when() { byte(0x04); byte(Void); }
    void otherwise() { byte(0x05); }
    void end() { byte(0x0b); }
    void leave(uint8_t blocks) { byte(0x0c); byte(blocks); }
    void leaveIf(uint8_t blocks) { byte(0x0d); byte(blocks); }
    void answer() { byte(0x0f); }
    void trapIf() { when(); byte(0x00); end(); }
    void is(HeapOp op) { get(Action); constant(int32_t(op)); byte(0x46); }
    void listSlot() { get(List); number(3); shiftLeft(); }

    void checkSpan(Local base) {
        span(base); number(minSpan); below(); trapIf();
        hasFlag(base, 12); trapIf();
        span(base); frontier(); get(base); sub(); above(); trapIf();
    }

    void changeCount(int delta) {
        byte(0x23); count(liveCountGlobal); plus(delta);
        byte(0x24); count(liveCountGlobal);
    }

    void chooseList(Local size) {
        get(size); number(4); shiftRight(); set(List);
        get(List); number(32); notBelow(); when();
            number(63); get(size); byte(0x79); sub(); set(List); // its power of two, 9 or more
            get(size); get(List); plus(-2); shiftRight(); number(3); both();
            get(List); number(2); shiftLeft(); add(); plus(32 - 9 * 4); set(List);
            get(List); number(lastList); above(); when(); number(lastList); set(List); end();
        end();
    }

    // The list became empty, or stopped being it.
    void flipOccupied() {
        get(List); number(6); shiftRight(); number(3); shiftLeft(); set(Right);
        get(Right);
        get(Right); load(lists); number(1); get(List); shiftLeft(); byte(0x85);
        store(lists);
    }

    void unlink(Local base, Local size) {
        chooseList(size);
        read(base, LeftLink); set(Left);
        read(base, RightLink); set(Right);
        get(Right); isSet(); when(); get(Right); get(Left); store(LeftLink); end();
        get(Left); isSet(); when();
            get(Left); get(Right); store(RightLink);
        otherwise();
            listSlot(); get(Right); store(lists);
            get(Right); isZero(); when(); flipOccupied(); end();
        end();
    }

    // Both neighbours are live.
    void link(Local base, Local size) {
        get(base); get(size); number(Free); either(); store(Head);
        get(base); get(size); add(); set(Left);
        get(Left); plus(-8); get(size); store(0);
        addFlag(Left, LeftFree);
        chooseList(size);
        listSlot(); load(lists); set(Right);
        get(base); number(0); store(LeftLink);
        get(base); get(Right); store(RightLink);
        listSlot(); get(base); store(lists);
        get(Right); isSet(); when();
            get(Right); get(base); store(LeftLink);
        otherwise();
            flipOccupied();
        end();
    }

    void checkOld() {
        get(Old); number(15); both(); isSet(); trapIf();
        get(Old); byte(0x23); byte(1); plus(16); below(); trapIf(); // below heap
        get(Old); frontier(); notBelow(); trapIf();
        get(Old); plus(-16); set(Old);
        checkSpan(Old);
        hasFlag(Old, Free); trapIf();
        read(Old, Asked); span(Old); plus(-16); above(); trapIf();
    }

    void append() {
        frontier(); set(Pos);
        get(Pos); get(Need); add(); set(Span);
        get(Span); get(Pos); below(); trapIf();
        get(Span); plus(-1); number(16); shiftRight(); plus(1); set(Next);
        get(Next); byte(0x3f); byte(0); above(); when();
            get(Next); byte(0x3f); byte(0); sub();
            byte(0x40); byte(0); number(-1); equal(); trapIf();
        end();
        // Publish the new end only after growth succeeds.
        get(Span); setFrontier();
        get(Pos); get(Need); store(Head);
    }

    // Leaves the block around it with a free block that fits in Pos, or falls through.
    void search() {
        chooseList(Need);
        // Below 512 every block of the list fits. Above, some may be short: try a few.
        listSlot(); load(lists); set(Pos);
        number(8); set(Tries);
        block(); byte(0x03); byte(Void);
            get(Pos); isZero(); leaveIf(1);
            span(Pos); get(Need); notBelow(); leaveIf(2);
            read(Pos, RightLink); set(Pos);
            get(Tries); plus(-1); set(Tries);
            get(Tries); isSet(); leaveIf(0);
        end(); end();
        // Any block of a later list fits. Take the first list that has one.
        get(List); plus(1); set(Next);
        get(Next); number(6); shiftRight(); set(List);
        listSlot(); load(lists); number(-1); get(Next); shiftLeft(); both(); set(Left);
        get(Left); get(List); either(); isZero(); when();
            number(1); set(List);
            number(0); load(lists + 8); set(Left);
        end();
        get(Left); isSet(); when();
            get(List); number(6); shiftLeft(); get(Left); byte(0x7a); add(); set(List);
            listSlot(); load(lists); set(Pos);
            leave(1);
        end();
    }

    void reuse() {
        checkSpan(Pos);
        span(Pos); set(Span);
        unlink(Pos, Span);
        get(Pos); get(Need); add(); set(Next);
        get(Span); get(Need); sub(); set(Span); // what is left over
        get(Span); number(minSpan); notBelow(); when();
            get(Pos); get(Need); store(Head);
            link(Next, Span);
        otherwise();
            get(Pos); get(Need); get(Span); add(); store(Head);
            get(Next); get(Span); add(); set(Next);
            get(Next); read(Next, Head); number(~LeftFree); both(); store(Head);
        end();
    }

    void release() {
        // A block that is merged leaves its header behind. Mark it for a second release.
        addFlag(Old, Free);
        span(Old); set(Span);
        get(Old); get(Span); add(); set(Next);
        get(Next); frontier(); below(); when();
            checkSpan(Next);
            hasFlag(Next, Free); when();
                span(Next); set(Need);
                unlink(Next, Need);
                get(Span); get(Need); add(); set(Span);
            end();
        end();
        hasFlag(Old, LeftFree); when();
            get(Old); plus(-8); load(0); set(Need);
            get(Old); get(Need); sub(); set(Next);
            read(Next, Head); get(Need); number(Free); either(); equal(); byte(0x45); trapIf();
            unlink(Next, Need);
            get(Next); set(Old);
            get(Span); get(Need); add(); set(Span);
        end();
        get(Old); get(Span); add(); frontier(); equal(); when();
            get(Old); setFrontier();
        otherwise();
            link(Old, Span);
        end();
    }

    HeapCode(bool track, int64_t listAddress) : lists(listAddress) {
        byte(1); byte(Tries - Action); byte(I64);
        const int mb = kAllocLimitMb.asInt();
        get(Size); number(mb > 0 ? int64_t(mb) << 20 : int64_t(1) << 32); above(); trapIf();
        get(Size); plus(31); number(-16); both(); set(Need);
        get(Size); isZero(); when(); number(minSpan); set(Need); end();
        get(Old); isSet(); when();
            checkOld();
        otherwise();
            is(HeapOp::Free); when(); number(0); answer(); end(); // free(null)
        end();
        // An old pointer and no bytes is a release, which answers Pos, still null.
        get(Old); isZero(); get(Size); isSet(); byte(0x72); when();
            get(Old); isSet(); when();
                get(Need); span(Old); notAbove(); when(); // fits in place
                    get(Old); get(Size); store(Asked);
                    get(Old); plus(16); answer();
                end();
            end();
            block(); block();
                search();
                append();
                leave(1);
            end();
                reuse();
            end();
            get(Pos); get(Size); store(Asked);
            get(Pos); plus(16); set(Pos);
            is(HeapOp::Alloc); when();
                get(Pos); constant(0); get(Size); byte(0xfc); byte(11); byte(0);
            end();
            get(Old); isZero(); when();
                if (track) changeCount(1);
                get(Pos); answer();
            end();
            get(Pos); get(Old); plus(16); read(Old, Asked);
            byte(0xfc); byte(10); byte(0); byte(0);
        otherwise();
            if (track) changeCount(-1);
        end();
        release();
        get(Pos); end();
    }
};

// (left, right, count) -> signed difference of the first unequal bytes.
struct CompareCode : Bytes {
    CompareCode() {
        byte(1); byte(1); byte(I32); // difference
        byte(0x03); byte(Void); // loop
        local(0x20, 2); byte(0x50); byte(0x04); byte(Void);
        constant(0); byte(0x0f); byte(0x0b);
        for (int p = 0; p < 2; ++p) {
            local(0x20, p); byte(0x50); byte(0x04); byte(Void); byte(0x00); byte(0x0b);
            local(0x20, p); byte(0x2d); byte(0); byte(0); // i32.load8_u
        }
        byte(0x6b); local(0x22, 3); byte(0x04); byte(Void);
        local(0x20, 3); byte(0x0f); byte(0x0b);
        for (int p = 0; p < 3; ++p) {
            local(0x20, p); byte(0x42); literal(p == 2 ? -1 : 1); byte(0x7c); local(0x21, p);
        }
        byte(0x0c); byte(0); byte(0x0b); byte(0x00); byte(0x0b);
    }
};

bool panicCall(IR& ir, const Instruction& in) {
    if (in.op != OpRegistry::CALL) return false;
    const auto* callee = callTargetOf(in, ir.callables);
    return callee && callee->kind == CallableInfo::ImplKind::INTRINSIC &&
        (callee->name == ISYM("panic") || callee->name == ISYM("__enum_wrong_variant"));
}

bool noReturnCall(IR& ir, const Instruction& in) {
    if (in.op != OpRegistry::CALL) return false;
    const auto* target = callTargetOf(in, ir.callables);
    return target && target->noReturn;
}

// Follow ordinary calls before drop elaboration. A recursive component
// needs checks if any member can reach a Phorm panic. Raw engine traps
// cannot take these edges.
struct PanicPaths {
    struct Frame {
        VReg entered = NO_REG;
        VReg pending = NO_REG;
    };
    std::map<const Function*, Frame> frames;

    PanicPaths(const Sources& sources, const Indices& globalSlots) {
        std::map<const Function*, std::vector<const Function*>> callers;
        std::vector<const Function*> indirect;
        std::set<const Function*> addressed;
        for (const auto& entry : globalSlots) addressed.insert(entry.first);
        std::vector<const Function*> work;
        for (auto [fn, ir] : sources.owner) {
            for (const auto& b : fn->blocks) {
                for (const auto& in : b->instructions) {
                    if (in.op == OpRegistry::CALL_INDIRECT || closureCall(*ir, in) == ClosureOp::Copy)
                        indirect.push_back(fn);
                    if (in.op == OpRegistry::FUNC_ADDR) addressed.insert(sources.resolve(*ir, in));
                    if (in.op != OpRegistry::CALL) continue;
                    if (panicCall(*ir, in)) work.push_back(fn);
                    else if (auto* target = sources.resolve(*ir, in)) callers[target].push_back(fn);
                }
            }
        }
        while (!work.empty()) {
            auto* fn = work.back();
            work.pop_back();
            if (!frames.try_emplace(fn).second) continue;
            // Conservatively propagate a possible callback panic to all
            // indirect callers, including calls through a stored pointer.
            if (addressed.count(fn)) {
                work.insert(work.end(), indirect.begin(), indirect.end());
                indirect.clear();
            }
            for (auto* caller : callers[fn]) work.push_back(caller);
        }
    }

    // Like actor kill edges, close the active scopes before collecting
    // allocations. The shared pass decides what each exit still owns.
    void prepare(const Sources& sources, CFG& cfg) {
        auto* fn = cfg.function;
        IR& ir = *sources.owner.at(fn);
        // A panic raised by a destructor is fatal at the drop boundary.
        // Keep that boundary visible for these templates. Ordinary drops
        // may still inline, including those on the new exits.
        for (auto it = fn->dropTemplates.begin(); it != fn->dropTemplates.end();) {
            bool canPanic = false;
            for (const auto& b : it->second.blocks) {
                if (!b) continue;
                for (const auto& in : b->instructions) {
                    if (in.op == OpRegistry::CALL_INDIRECT) canPanic = true;
                    if (in.op == OpRegistry::CALL &&
                        (panicCall(ir, in) || frames.count(sources.resolve(ir, in)))) canPanic = true;
                }
            }
            if (canPanic) it = fn->dropTemplates.erase(it);
            else ++it;
        }
        if (!frames.count(fn)) return;
        VRegMinter minter(cfg);
        Frame& frame = frames.at(fn);
        frame.entered = minter.mint(8, false);
        frame.pending = minter.mint(8, false);
        auto result = killUnwindReturnValue(*fn, ir.types, minter);
        if (result.empty() && resultType(ir.types, *fn) != Void && fn->hiddenRetPtrVReg == NO_REG) {
            // The caller branches before using this value, but Wasm
            // requires every return to satisfy the function signature.
            auto zero = minter.mint(8, false);
            result.push_back(Instr::mov_ri(zero, 0));
            result.push_back(Instr::copy(physGpr(x64::RAX), zero));
        }
        using Scopes = std::vector<int64_t>;
        struct Site { BasicBlock* bb; size_t cut; Scopes open; bool terminal; };
        std::vector<Site> sites;
        std::map<CFGBlock*, Scopes> entries;
        std::vector<CFGBlock*> work{cfg.entry};
        entries[cfg.entry] = {};
        while (!work.empty()) {
            auto* block = work.back();
            work.pop_back();
            Scopes open = entries.at(block);
            auto& ins = block->irBlock->instructions;
            for (size_t j = 0; j < ins.size(); ++j) {
                const auto& in = ins[j];
                if (in.op == OpRegistry::SCOPE_BEGIN) open.push_back(in.imm);
                if (in.op == OpRegistry::SCOPE_END) {
                    auto it = std::find(open.rbegin(), open.rend(), in.imm);
                    if (it != open.rend()) open.erase(std::next(it).base());
                }
                if (in.op != OpRegistry::CALL_INDIRECT && closureCall(ir, in) != ClosureOp::Copy &&
                    (in.op != OpRegistry::CALL || (!panicCall(ir, in) && !frames.count(sources.resolve(ir, in))))) continue;
                size_t cut = j + 1;
                // A returned owner is already in caller storage. Include
                // its layout marker, but never execute the next expression.
                if (in.callReturnType() && cut < ins.size() && ins[cut].op == OpRegistry::STACK_ALLOC &&
                    ir.types.needsCleanup(in.callReturnType())) ++cut;
                sites.push_back({block->irBlock, cut, open, noReturnCall(ir, in)});
                if (sites.back().terminal) break;
            }
            for (auto* succ : block->successors)
                if (entries.emplace(succ, open).second) work.push_back(succ);
        }
        // Early IR has no phis. Split from the end to keep indices valid.
        while (!sites.empty()) {
            auto& site = sites.back();
            const auto n = std::to_string(sites.size());
            auto* exit = cfgMakeBlock(cfg, ("panic.exit." + n).c_str()).ir;
            auto& out = exit->instructions;
            for (auto it = site.open.rbegin(); it != site.open.rend(); ++it)
                out.push_back(Instr::scope_end(*it));
            out.insert(out.end(), result.begin(), result.end());
            out.push_back(Instr::ret());
            auto& ins = site.bb->instructions;
            if (site.terminal) {
                ins.resize(site.cut);
                ins.push_back(Instr::jmp(exit));
            } else {
                auto* cont = cfgMakeBlock(cfg, ("panic.cont." + n).c_str()).ir;
                cont->instructions.assign(ins.begin() + site.cut, ins.end());
                ins.resize(site.cut);
                ins.push_back(Instr::cmp_rr(frame.pending, frame.entered));
                ins.push_back(Instr::jne(exit));
                ins.push_back(Instr::jmp(cont));
            }
            sites.pop_back();
        }
        killUnwindZeroNrvoAtEntry(cfg, ir.types, minter);
        cfg.rebuildEdges();
    }
};

// Save the NUL-terminated text before cleanup can free or overwrite it.
// The private offset owns the copy. The host sees only a diagnostic view.
struct SavePanic : Bytes {
    SavePanic(size_t heapIndex, size_t pending, size_t message) {
        byte(1); byte(2); byte(I64); // src=0, count=1, copy=2
        byte(0x23); count(pending); byte(0x50); byte(0x45);
        byte(0x04); byte(Void); byte(0x00); byte(0x0b); // double panic
        byte(0x03); byte(Void);
        local(0x20, 0); local(0x20, 1); byte(0x7c);
        byte(0x2d); byte(0); byte(0);
        local(0x20, 1); byte(0x42); literal(1); byte(0x7c); local(0x21, 1);
        byte(0x0d); byte(0); byte(0x0b);
        byte(0x42); literal(0); local(0x20, 1); constant(int32_t(HeapOp::Malloc));
        byte(0x10); count(heapIndex); local(0x22, 2);
        local(0x20, 0); local(0x20, 1);
        byte(0xfc); byte(10); byte(0); byte(0);
        local(0x20, 2); byte(0x24); count(pending);
        local(0x20, 2); byte(0x24); count(message);
        byte(0x0b);
    }
};

enum class BulkOp { None, Copy, Fill, Compare };

BulkOp bulkCall(IR& ir, const Instruction& in) {
    const auto* callee = callTargetOf(in, ir.callables);
    if (!callee) return BulkOp::None;
    const auto& builtins = ir.callables.builtins();
    if (callee == builtins.mem_copy || callee == builtins.mem_move) return BulkOp::Copy;
    if (callee == builtins.mem_set) return BulkOp::Fill;
    if (callee->kind == CallableInfo::ImplKind::INTRINSIC && callee->name == ISYM("memcmp"))
        return BulkOp::Compare;
    return BulkOp::None;
}

// Only the exact u64 -> u64 declarations in wasm:bits are instructions.
// Unrecognized names and signatures follow the external-call diagnostic.
uint8_t bitInstruction(IR& ir, const Instruction& in) {
    if (in.callArgs.size() != 1) return 0;
    const auto* ci = callTargetOf(in, ir.callables);
    if (!ci || ci->kind != CallableInfo::ImplKind::EXTERN) return 0;
    const auto& ext = *ci->externFunc;
    const auto* u64 = ir.types.builtins().t_u64;
    if (ext.isVariadic || std::string(ext.libraryPath.c_str()) != "wasm:bits" ||
        ci->signature.size() != 2 || ci->signature[0] != u64 || ci->signature[1] != u64) return 0;
    if (ext.symbolName == ISYM("i64_clz")) return 0x79;
    if (ext.symbolName == ISYM("i64_ctz")) return 0x7a;
    if (ext.symbolName == ISYM("i64_popcnt")) return 0x7b;
    return 0;
}

enum class SumKind { None, F32x1, F32x2, F32x3, F32x4, F64x1, F64x2 };

bool doubleSum(SumKind kind) {
    return kind == SumKind::F64x1 || kind == SumKind::F64x2;
}

// Only these exact declarations in the reserved Wasm namespace are intrinsics.
// Leave every other external call on the normal rejection path.
SumKind weightedSum(IR& ir, const Instruction& in) {
    const auto* ci = callTargetOf(in, ir.callables);
    if (!ci || ci->kind != CallableInfo::ImplKind::EXTERN) return SumKind::None;
    const auto& ext = *ci->externFunc;
    if (ext.isVariadic || std::string(ext.libraryPath.c_str()) != "wasm:simd128") return SumKind::None;
    SumKind kind;
    if (ext.symbolName == ISYM("f32x4_weighted_sum")) kind = SumKind::F32x4;
    else if (ext.symbolName == ISYM("f32x3_weighted_sum")) kind = SumKind::F32x3;
    else if (ext.symbolName == ISYM("f32x2_weighted_sum")) kind = SumKind::F32x2;
    else if (ext.symbolName == ISYM("f32x1_weighted_sum")) kind = SumKind::F32x1;
    else if (ext.symbolName == ISYM("f64x2_weighted_sum")) kind = SumKind::F64x2;
    else if (ext.symbolName == ISYM("f64x1_weighted_sum")) kind = SumKind::F64x1;
    else return SumKind::None;
    const auto type = doubleSum(kind) ? F64 : F32;
    const auto& s = ci->signature;
    const auto& b = ir.types.builtins();
    if (s.size() != 7 || s[0] != b.t_void || s[3] != b.t_i64 ||
        s[5] != b.t_i64 || s[6] != b.t_i64 || in.callArgs.size() != 6) return SumKind::None;
    for (int i : {1, 2, 4}) {
        const auto* t = s[i]->unwrap();
        if (!t->isPointer() || t->base->isConst() != (i != 1) ||
            scalar(ir.types, t->base) != type) return SumKind::None;
    }
    return kind;
}

// dst = sum_i weights[i * sw] * rows[i * sr .. i * sr + lanes).
// Strides count elements. Accumulate in one v128 local, then store once.
struct WeightedSumCode : Bytes {
    enum Local { Dst, Weights, SW, Rows, SR, N, Sum };
    void get(Local x) { local(0x20, x); }
    void simd(size_t op) { byte(0xfd); count(op); }
    void memory(size_t op) { simd(op); byte(0); byte(0); } // unaligned, offset zero
    void nonnull(Local x) {
        get(x); byte(0x50); byte(0x04); byte(Void); byte(0x00); byte(0x0b);
    }
    void advance(Local p, Local stride) {
        get(p); get(stride); byte(0x7c); local(0x21, p);
    }
    // A short row may end at the last byte of linear memory. Load and
    // store just its live lanes, even when the discarded lanes are zero.
    void row(SumKind kind) {
        if (kind == SumKind::F32x3) get(Rows);
        get(Rows);
        if (kind == SumKind::F32x4 || kind == SumKind::F64x2) memory(0);
        else if (kind == SumKind::F32x1) memory(0x5c); // load32_zero
        else memory(0x5d); // load64_zero
        if (kind == SumKind::F32x3) {
            simd(0x56); byte(0); byte(8); byte(2); // load32_lane at +8 into lane 2
        }
    }
    explicit WeightedSumCode(SumKind kind) {
        const bool wide = doubleSum(kind);
        byte(1); byte(1); byte(0x7b); // zero-initialized v128
        nonnull(Dst);
        get(N); byte(0x42); literal(0); byte(0x55); // i64.gt_s
        byte(0x04); byte(Void);
            for (Local stride : {SW, SR}) {
                get(stride); byte(0x42); literal(wide ? 3 : 2);
                byte(0x86); local(0x21, stride);
            }
            byte(0x03); byte(Void);
                nonnull(Weights); nonnull(Rows);
                get(Sum);
                get(Weights); memory(wide ? 10 : 9); // load64_splat or load32_splat
                row(kind);
                simd(wide ? 0xf2 : 0xe6); // mul
                simd(wide ? 0xf0 : 0xe4); // add
                local(0x21, Sum);
                advance(Weights, SW); advance(Rows, SR);
                get(N); byte(0x42); literal(1); byte(0x7d); local(0x22, N);
                byte(0x50); byte(0x45); byte(0x0d); byte(0);
            byte(0x0b);
        byte(0x0b);
        get(Dst); get(Sum);
        if (kind == SumKind::F32x4 || kind == SumKind::F64x2) memory(11);
        else {
            memory(kind == SumKind::F32x1 ? 0x5a : 0x5b); byte(0); // store lane 0
            if (kind == SumKind::F32x3) {
                get(Dst); get(Sum);
                simd(0x5a); byte(0); byte(8); byte(2); // store32_lane at +8
            }
        }
        byte(0x0b);
    }
};

// #from "wasm:host/v1/<module>" opts into the scalar and memory64
// import ABI. Native library declarations must never create host imports.
struct HostImports {
    struct Entry {
        std::string module;
        std::string field;
        std::vector<uint8_t> params;
        uint8_t result;
    };
    std::vector<Entry> entries;
    std::map<const CallableInfo*, size_t> sites;
    size_t busy = 0;

    bool discover(IR& ir, const Instruction& in) {
        const auto* ci = callTargetOf(in, ir.callables);
        if (!ci) return false;
        std::string module, field;
        if (ci->kind == CallableInfo::ImplKind::INTRINSIC &&
            (ci->name == ISYM("timer_start") || ci->name == ISYM("timer_elapsed_us") ||
             ci->name == ISYM("timer_elapsed_ms") || ci->name == ISYM("sleep_ms"))) {
            module = "phorm_clock_v1";
            field = ci->name.c_str();
        } else {
            if (ci->kind != CallableInfo::ImplKind::EXTERN) return false;
            const auto& ext = *ci->externFunc;
            const std::string path(ext.libraryPath.c_str());
            const std::string prefix = "wasm:host/v1/";
            if (path.compare(0, prefix.size(), prefix) != 0) return false;
            module = path.substr(prefix.size());
            field = ext.symbolName.c_str();
            if (ext.isVariadic)
                throw std::runtime_error("Wasm host import " + module + "." + field + ": variadic calls are unsupported");
        }
        const std::string label = "Wasm host import " + module + "." + field;
        if (module.empty() || module.find_first_not_of(
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-") != std::string::npos)
            throw std::runtime_error(label + ": invalid module name");
        if (in.callArgs.size() != size_t(ci->arity()))
            throw std::runtime_error(label + ": unsupported argument ABI");
        if (sites.count(ci)) return true;
        const auto* ret = ci->signature[0];
        const auto result = ret == ir.types.builtins().t_void ? Void : scalar(ir.types, ret);
        if (!result) throw std::runtime_error(label + ": unsupported result type");
        std::vector<uint8_t> params;
        for (size_t i = 0; i < in.callArgs.size(); ++i) {
            const auto* arg = ci->signature[i + 1]->unwrap();
            auto type = publicParameter(ir.types, arg);
            // A plain one-word integer handle crosses by value. Never
            // reinterpret an indirect aggregate's address as its contents.
            if (!type && arg->isStruct() && arg->size == 8 && !ir.types.passByPointer(arg) &&
                arg->fields.types.size() == 1 && arg->fields.offsets[0] == 0 &&
                scalar(ir.types, arg->fields.types[0]) == I64 && plainElement(ir.types, arg))
                type = I64;
            if (!type) throw std::runtime_error(label + ": unsupported parameter " + std::to_string(i + 1));
            params.push_back(type);
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (e.module != module || e.field != field) continue;
            if (e.params != params || e.result != result)
                throw std::runtime_error(label + ": conflicting signatures");
            sites.emplace(ci, i);
            return true;
        }
        sites.emplace(ci, entries.size());
        entries.push_back({module, field, std::move(params), result});
        return true;
    }

    void emit(Bytes& types, Bytes& imports) const {
        imports.count(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            types.byte(0x60); types.count(e.params.size());
            for (auto param : e.params) types.byte(param);
            types.count(e.result == Void ? 0 : 1);
            if (e.result != Void) types.byte(e.result);
            imports.name(e.module); imports.name(e.field);
            imports.byte(0); imports.count(i);
        }
    }

    void guard(Bytes& entry) const {
        if (entries.empty()) return;
        // Reentry would start a second frame at stackTop. If the host
        // throws through Wasm, leave this instance unavailable.
        entry.byte(0x23); entry.count(busy);
        entry.byte(0x04); entry.byte(Void); entry.byte(0x00); entry.byte(0x0b);
    }
};

struct Body {
    IR& ir;
    const Function& fn;
    const Indices& indices;
    Callbacks& callbacks;
    const HostImports& host;
    const Sources& sources;
    StaticData& storage;
    Bytes code;
    std::map<VReg, size_t> locals;
    std::map<const BasicBlock*, int32_t> blocks;
    size_t pc;
    bool stack;
    size_t compareIndex = 0;
    size_t panicGlobal = 0;
    size_t savePanic = 0;
    const std::map<SumKind, size_t>& sums;
    PanicPaths::Frame frame;
    bool structured = false;
    std::vector<const BasicBlock*> labels;
    const BasicBlock* next = nullptr;

    Body(const Sources& units, const Function& f, const Indices& ids, bool withStack, StaticData& data,
         const std::map<SumKind, size_t>& sumIndices, Callbacks& dispatch, const HostImports& imports)
        : ir(*units.owner.at(&f)), fn(f), indices(ids), callbacks(dispatch), host(imports), sources(units), storage(data),
          pc(argumentCount(f) + (withStack ? 1 : 0)), stack(withStack), sums(sumIndices) {}

    [[noreturn]] void fail(const std::string& reason) const {
        throw std::runtime_error("Wasm " + std::string(fn.name.c_str()) + ": " + reason);
    }

    size_t slot(VReg r) {
        if (r == NO_REG || r.num() < kFirstVirtualNum || fn.isMask(r))
            fail("expected a virtual scalar register");
        // Keep register bits in i64 locals. An in-place MOVX can widen an
        // index without changing its register number.
        return locals.emplace(r, pc + (structured ? 0 : 1) + locals.size()).first->second;
    }

    // The registers used most get the lowest local numbers: one past 127
    // takes a second byte at every use.
    void numberLocals(const Control& flow) {
        std::map<VReg, size_t> uses;
        VRegList read;
        auto count = [&](VReg r) {
            if (x64::isVirtualReg(r) && r != frame.pending) ++uses[r];
        };
        for (const BasicBlock* b : flow.order) {
            for (const auto& in : b->instructions) {
                read.clear();
                InstrAccess::getUses(in, read);
                for (VReg r : read) count(r);
                count(InstrAccess::getDef(in));
            }
        }
        std::vector<std::pair<VReg, size_t>> order(uses.begin(), uses.end());
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        for (const auto& [r, n] : order) slot(r);
    }

    void get(VReg r, bool wide) {
        if (r != NO_REG && r == frame.pending) {
            if (panicGlobal) { code.byte(0x23); code.count(panicGlobal); }
            else { code.byte(0x42); code.literal(0); } // only unreachable targets could panic
        } else code.local(0x20, slot(r));
        if (!wide) code.byte(0xa7); // i32.wrap_i64
    }

    void put(VReg r, bool wide) {
        if (!wide) code.byte(0xad); // i64.extend_i32_u
        code.local(0x21, slot(r));
    }

    // Bit casts preserve negative zero and NaN payloads on moves. The
    // arithmetic operations themselves use the original float precision.
    void readValue(VReg r, uint8_t type) {
        get(r, type == I64 || type == F64);
        if (type == F32) code.byte(0xbe);
        if (type == F64) code.byte(0xbf);
    }

    void writeValue(VReg r, uint8_t type) {
        if (type == F32) code.byte(0xbc);
        if (type == F64) code.byte(0xbd);
        put(r, type == I64 || type == F64);
    }

    void frameAddress(int64_t offset) {
        code.local(0x20, argumentCount(fn));
        if (offset) {
            code.byte(0x42); code.literal(offset);
            code.byte(0x7c);
        }
    }

    void checkPointer(VReg base) {
        get(base, true);
        code.byte(0x50); // i64.eqz
        code.byte(0x04); code.byte(Void); code.byte(0x00); code.byte(0x0b);
    }

    void address(const Instruction& in, VReg base, int bytes) {
        if (auto* local = in.operandIf<OpndSlot>()) {
            if (!local->slot.valid() || frameSlotKind(local->slot) != FrameSlotKind::Local ||
                base != NO_REG || in.rs2 != NO_REG) fail("unsupported frame operand");
            // Local ids are distances in bytes below the incoming frame top.
            int64_t offset = int64_t(local->offset) - frameSlotIndex(local->slot);
            if (offset < -int64_t(fn.stackSize) || offset + bytes > 0) fail("local outside frame");
            // A zero-sized dispatch tag can take the address of Local#0
            // even when no frame is allocated. The bounds above allow
            // only its address, never a load or store in a zero-byte frame.
            if (stack) frameAddress(offset);
            else { code.byte(0x42); code.literal(lowGuard); }
            return;
        }
        auto* addr = in.operandIf<OpndAddr>();
        if (!addr || addr->seg || addr->scale || in.rs2 != NO_REG)
            fail("unsupported memory operand");
        if (bytes) checkPointer(base);
        get(base, true);
        if (addr->disp) {
            code.byte(0x42); code.literal(addr->disp);
            code.byte(0x7c); // i64.add
        }
    }

    void memory(const Instruction& in, bool store, int bytes) {
        address(in, store ? in.rd : in.rs1, bytes);
        // Integer transfers also carry the raw bits of float and double.
        // Use extending i64 loads so narrow signed elements keep their sign.
        const bool sign = in.op == Op::MOVX_RM && in.hasFlag(FLAG_SIGNED);
        if (store) get(in.rs1, true);
        switch (bytes) {
        case 1: code.byte(store ? 0x3c : sign ? 0x30 : 0x31); code.byte(0); break;
        case 2: code.byte(store ? 0x3d : sign ? 0x32 : 0x33); code.byte(1); break;
        case 4: code.byte(store ? 0x3e : sign ? 0x34 : 0x35); code.byte(2); break;
        case 8: code.byte(store ? 0x37 : 0x29); code.byte(3); break;
        default: fail("unsupported memory width");
        }
        code.byte(0); // displacement already applied
        if (!store) put(in.rd, true);
    }

    void unary(const Instruction& in, uint8_t from, uint8_t to, uint8_t opcode) {
        readValue(in.rs1, from);
        code.byte(opcode);
        writeValue(in.rd, to);
    }

    void floating(const Instruction& in, uint8_t type, uint8_t opcode) {
        readValue(in.rs1, type);
        readValue(in.rs2, type);
        code.byte(opcode);
        writeValue(in.rd, type);
    }

    void truncateToInt(const Instruction& in, uint8_t from, uint8_t to) {
        // CVTT returns the signed minimum on overflow or NaN. Wasm
        // trunc_s traps instead. The minimum itself (and values just
        // below it that truncate to it) can take the fallback too.
        const bool wide = to == I64;
        const bool dbl = from == F64;
        auto minimum = [&] {
            code.byte(wide ? 0x42 : 0x41);
            code.literal(wide ? INT64_MIN : INT32_MIN);
        };
        readValue(in.rs1, from);
        code.byte(dbl ? 0x99 : 0x8b); // abs
        minimum();
        // Unsigned conversion of the sign bit gives exactly 2^31 or 2^63.
        code.byte(dbl ? (wide ? 0xba : 0xb8) : (wide ? 0xb5 : 0xb3));
        code.byte(dbl ? 0x63 : 0x5d); // ordered less than
        code.byte(0x04); code.byte(to);
        readValue(in.rs1, from);
        code.byte(wide ? (dbl ? 0xb0 : 0xae) : (dbl ? 0xaa : 0xa8));
        code.byte(0x05);
        minimum();
        code.byte(0x0b);
        writeValue(in.rd, to);
    }

    void extend(const Instruction& in) {
        const bool sign = in.hasFlag(FLAG_SIGNED);
        get(in.rs1, false);
        switch (in.extendSourceBytes()) {
        case 1: case 2:
            if (sign) code.byte(in.size == 1 ? 0xc0 : 0xc1); // i32.extend8_s / extend16_s
            else {
                code.constant(in.size == 1 ? 0xff : 0xffff);
                code.byte(0x71); // i32.and
            }
            break;
        case 4: break;
        default: fail("unsupported extension");
        }
        code.byte(sign ? 0xac : 0xad);
        put(in.rd, true);
    }

    void jump(const Instruction& in, bool conditional) {
        if (structured) {
            if (!conditional && in.targetBlock() == next) return;
            auto dest = std::find(labels.rbegin(), labels.rend(), in.targetBlock());
            if (dest == labels.rend()) fail("missing structured branch label");
            code.byte(conditional ? 0x0d : 0x0c);
            code.count(size_t(dest - labels.rbegin()));
            return;
        }
        if (!blocks.count(in.targetBlock())) fail("branch outside function");
        if (conditional) { code.byte(0x04); code.byte(Void); }
        code.constant(blocks.at(in.targetBlock()));
        code.local(0x21, pc);
        code.byte(0x0c);
        code.byte(conditional ? 2 : 1);
        if (conditional) code.byte(0x0b);
    }

    void bulk(BulkOp op, VReg dst, VReg srcOrValue, VReg count, int64_t size) {
        const bool copy = op == BulkOp::Copy;
        if (count != NO_REG) {
            // No bytes means no pointer access, even for a null buffer.
            get(count, true);
            code.byte(0x50); code.byte(0x45); // i64.eqz, i32.eqz
            code.byte(0x04); code.byte(Void);
        } else if (!size) {
            return;
        }
        checkPointer(dst);
        if (copy) checkPointer(srcOrValue);
        get(dst, true);
        if (srcOrValue == NO_REG) code.constant(0);
        else get(srcOrValue, copy); // memory.fill takes the low byte of an i32
        if (count != NO_REG) get(count, true);
        else { code.byte(0x42); code.literal(size); }
        code.byte(0xfc);
        code.byte(copy ? 10 : 11); // memory.copy handles overlapping ranges
        code.byte(0);
        if (copy) code.byte(0);
        if (count != NO_REG) code.byte(0x0b);
    }

    void emit(const Instruction& in) {
        const Op op = in.op;
        if (op == OpRegistry::GLOBAL_ADDR ||
            (op == Op::MOV_RI && in.holdsOperand<OpndGlobal>())) {
            const auto* ref = in.operandIf<OpndGlobal>();
            if (!ref) fail("missing global offset");
            code.byte(0x42);
            code.literal(storage.globalAddress(sources, *ref, callbacks.slots));
            put(in.rd, true);
            return;
        }
        if (op == OpRegistry::RODATA_ADDR ||
            (op == Op::MOV_RI && in.holdsOperand<OpndRodata>())) {
            const auto* ref = in.operandIf<OpndRodata>();
            if (!ref) fail("missing literal offset");
            code.byte(0x42);
            code.literal(storage.address(ir.rodata, ref->offset));
            put(in.rd, true);
            return;
        }
        if (op == OpRegistry::MEM_ZERO || op == OpRegistry::MEM_COPY) {
            if (in.imm < 0) fail("invalid memory transfer size");
            const bool copy = op == OpRegistry::MEM_COPY;
            return bulk(copy ? BulkOp::Copy : BulkOp::Fill, in.rs1,
                        copy ? in.rs2 : NO_REG, NO_REG, in.imm);
        }
        if (op == OpRegistry::STACK_ALLOC) {
            if (in.callArgTypes().empty() || !in.callArgTypes()[0]) fail("missing local type");
            return; // layout marker only, storage already included in stackSize
        }
        if (op == OpRegistry::SCOPE_BEGIN || op == OpRegistry::SCOPE_END ||
            (op == OpRegistry::ALLOC_LOCALS && (!in.imm || in.imm == int64_t(fn.stackSize)))) return;
        // Frame scaffolding emitted even for a function with no stack slots.
        const auto d = in.rd.num(), s = in.rs1.num();
        if ((op == Op::PUSH_R && s == x64::RBP) ||
            (op == Op::POP_R && d == x64::RBP) ||
            (op == Op::SUB_RI && d == x64::RSP && s == x64::RSP && in.imm == int64_t(fn.stackSize)) ||
            (op == Op::LEA_R && d == x64::RBP && s == x64::RSP) ||
            (op == Op::MOV_RR && d == x64::RSP && s == x64::RBP)) return;
        if (op == OpRegistry::FUNC_ADDR) {
            code.byte(0x42); code.literal(callbacks.slots.at(sources.callee(ir, in)));
            put(in.rd, true);
            return;
        }
        if (op == OpRegistry::CALL_INDIRECT) {
            // Nullary signatures end in void. Hidden result and environment
            // arguments precede that marker and still occupy real slots.
            size_t nargs = in.callArgTypes().size();
            if (nargs && in.callArgTypes().back() == ir.types.builtins().t_void) --nargs;
            if (!in.callReturnType() || nargs != in.callArgs.size())
                fail("missing indirect call signature");
            Bytes signature;
            signature.byte(0x60);
            signature.count(in.callArgs.size() + (stack ? 1 : 0));
            for (size_t i = 0; i < in.callArgs.size(); ++i) {
                auto* arg = in.callArgTypes()[i];
                if (!arg) fail("missing indirect parameter type");
                auto type = parameter(ir.types, arg);
                if (!type) fail("unsupported indirect parameter type");
                signature.byte(type);
                readValue(in.callArgs[i], type);
            }
            if (stack) {
                signature.byte(I64);
                frameAddress(-int64_t(fn.stackSize));
            }
            const auto* ret = in.callReturnType();
            auto result = callResultType(ir.types, ret, ret->returnByAddress());
            if (!result) fail("unsupported indirect result type");
            signature.count(result == Void ? 0 : 1);
            if (result != Void) signature.byte(result);
            // Do not let a corrupt 64-bit handle alias a valid 32-bit index.
            get(in.rs1, true); code.byte(0x42); code.literal(UINT32_MAX); code.byte(0x56);
            code.byte(0x04); code.byte(Void); code.byte(0x00); code.byte(0x0b);
            get(in.rs1, false);
            code.byte(0x11); code.count(callbacks.intern(signature)); code.byte(0);
            if (result != Void) {
                if (in.callResult() == NO_REG) code.byte(0x1a);
                else writeValue(in.callResult(), result);
            }
            return;
        }
        if (op == OpRegistry::CALL) {
            if (const auto opcode = bitInstruction(ir, in)) {
                if (in.callResult() != NO_REG) {
                    get(in.callArgs[0], true);
                    code.byte(opcode);
                    put(in.callResult(), true);
                }
                return;
            }
            if (auto it = host.sites.find(callTargetOf(in, ir.callables)); it != host.sites.end()) {
                const auto& entry = host.entries[it->second];
                for (size_t i = 0; i < entry.params.size(); ++i) readValue(in.callArgs[i], entry.params[i]);
                code.constant(1); code.byte(0x24); code.count(host.busy);
                code.byte(0x10); code.count(it->second);
                code.constant(0); code.byte(0x24); code.count(host.busy);
                if (entry.result != Void) {
                    if (in.callResult() == NO_REG) code.byte(0x1a);
                    else writeValue(in.callResult(), entry.result);
                }
                return;
            }
            if (auto kind = weightedSum(ir, in); kind != SumKind::None) {
                for (auto arg : in.callArgs) get(arg, true);
                code.byte(0x10); code.count(sums.at(kind));
                return;
            }
            if (auto kind = closureCall(ir, in); kind != ClosureOp::None) {
                if (in.callArgs.size() != (kind == ClosureOp::Create ? CLOSURE_WORDS : 1))
                    fail("invalid closure call ABI");
                for (auto r : in.callArgs) get(r, true);
                if (stack && kind != ClosureOp::Create) frameAddress(-int64_t(fn.stackSize));
                code.byte(0x10); code.count(callbacks.closures.at(kind));
                if (kind != ClosureOp::Drop) {
                    if (in.callResult() == NO_REG) code.byte(0x1a);
                    else put(in.callResult(), true);
                }
                return;
            }
            const auto heap = heapCall(ir, in);
            if (heap == HeapOp::LiveCount) {
                if (!in.callArgs.empty()) fail("invalid alloc_live_count call");
                if (in.callResult() != NO_REG) {
                    code.byte(0x23); code.count(liveCountGlobal);
                    put(in.callResult(), true);
                }
                return;
            }
            if (heap != HeapOp::None) {
                const bool resize = heap == HeapOp::Resize;
                if (in.callArgs.size() != (resize ? 2u : 1u)) fail("invalid heap call");
                if (resize || heap == HeapOp::Free) get(in.callArgs[0], true);
                else { code.byte(0x42); code.literal(0); }
                if (heap == HeapOp::Free) { code.byte(0x42); code.literal(0); }
                else get(in.callArgs[resize ? 1 : 0], true);
                code.constant(int32_t(heap));
                code.byte(0x10); code.count(host.entries.size() + indices.size()); // first synthetic function
                if (heap == HeapOp::Free || in.callResult() == NO_REG) code.byte(0x1a);
                else put(in.callResult(), true);
                return;
            }
            const auto operation = bulkCall(ir, in);
            if (operation != BulkOp::None) {
                if (in.callArgs.size() != 3) fail("invalid bulk memory call");
                if (operation == BulkOp::Compare) {
                    for (auto arg : in.callArgs) get(arg, true);
                    code.byte(0x10); code.count(compareIndex);
                    if (in.callResult() == NO_REG) code.byte(0x1a);
                    else put(in.callResult(), false);
                    return;
                }
                return bulk(operation, in.callArgs[0], in.callArgs[1], in.callArgs[2], 0);
            }
            auto* target = sources.callee(ir, in);
            auto& types = sources.owner.at(target)->types;
            const bool drop = panicGlobal && in.hasFlag(FLAG_DROP_CALL);
            if (drop) { code.byte(0x23); code.count(panicGlobal); }
            if (in.callArgs.size() != argumentCount(*target)) fail("unsupported call ABI");
            size_t arg = 0;
            if (target->hiddenRetPtrVReg != NO_REG) get(in.callArgs[arg++], true);
            for (const auto& p : target->params)
                readValue(in.callArgs[arg++], parameter(types, p.second));
            if (stack) frameAddress(-int64_t(fn.stackSize));
            code.byte(0x10);
            code.count(indices.at(target));
            uint8_t type = resultType(types, *target);
            if (type != Void) {
                if (in.callResult() == NO_REG) code.byte(0x1a);
                else writeValue(in.callResult(), type);
            }
            if (drop) {
                // A destructor returning during an existing panic is fine.
                // A newly raised panic must not resume the interrupted code.
                code.byte(0x23); code.count(panicGlobal); code.byte(0x52);
                code.byte(0x04); code.byte(Void); code.byte(0x00); code.byte(0x0b);
            }
            return;
        }
        switch (op) {
        case Op::LEA_R:
            address(in, in.rs1, 0);
            put(in.rd, true);
            return;
        case Op::MOV_RI:
            if (!in.holdsOperand<OpndAddr>()) fail("relocatable literal");
            code.byte(0x42); code.literal(in.imm);
            put(in.rd, true);
            return;
        case Op::MOVD_XR: case Op::MOVD_RX:
            get(in.rs1, false);
            put(in.rd, false);
            return;
        case Op::ANDPD_RR: case Op::ANDPS_RR: case Op::ORPD_RR:
        case Op::XORPD_RR: case Op::XORPS_RR: case Op::VXORPS_ZERO_RR:
            // Scalar negation, absolute value and copysign use sign masks.
            if (in.rs1 == NO_REG && in.rs2 == NO_REG &&
                (op == Op::XORPS_RR || op == Op::VXORPS_ZERO_RR)) {
                code.byte(0x42); code.literal(0);
            } else {
                get(in.rs1, true);
                get(in.rs2, true);
                if (op == Op::ORPD_RR) code.byte(0x84);
                else code.byte(op == Op::ANDPD_RR || op == Op::ANDPS_RR ? 0x83 : 0x85);
            }
            put(in.rd, true);
            return;
        case Op::MOVQ_XR: case Op::MOVQ_RX:
        case Op::MOVSS_RR: case Op::MOVSD_RR:
        case Op::MOV_RR: case Op::COPY:
            if (d == x64::RAX) fail("unexpected result move");
            get(in.rs1, true);
            put(in.rd, true);
            return;
        case Op::MOVX_RR: return extend(in);
        case Op::MOVX_RM: case Op::MOV_RM: return memory(in, false, in.size);
        case Op::MOV_MR: return memory(in, true, in.size);
        case Op::MOVSS_RM: return memory(in, false, 4);
        case Op::MOVSS_MR: return memory(in, true, 4);
        case Op::MOVSD_RM: return memory(in, false, 8);
        case Op::MOVSD_MR: return memory(in, true, 8);
        case Op::VCMPSS_RRRI: case Op::VCMPSD_RRRI: {
            const bool wide = op == Op::VCMPSD_RRRI;
            readValue(in.rs1, wide ? F64 : F32);
            readValue(in.rs2, wide ? F64 : F32);
            // IRGen tests the low lane as an all-ones mask.
            if (in.imm == int(AvxPred::EQ_OQ)) code.byte(wide ? 0x61 : 0x5b);
            else if (in.imm == int(AvxPred::NEQ_UQ)) code.byte(wide ? 0x62 : 0x5c);
            else fail("unsupported floating predicate");
            code.constant(-1);
            code.byte(0x6c);
            if (wide) code.byte(0xac);
            put(in.rd, wide);
            return;
        }
        case Op::CVTTSS2SI_R32_RR: return truncateToInt(in, F32, I32);
        case Op::CVTTSD2SI_R32_RR: return truncateToInt(in, F64, I32);
        case Op::CVTTSS2SI_RR: return truncateToInt(in, F32, I64);
        case Op::CVTTSD2SI_RR: return truncateToInt(in, F64, I64);
        case Op::CVTSI2SS_R32_RR: return unary(in, I32, F32, 0xb2);
        case Op::CVTSI2SS_RR: return unary(in, I64, F32, 0xb4);
        case Op::CVTSD2SS_RR: return unary(in, F64, F32, 0xb6);
        case Op::CVTSI2SD_R32_RR: return unary(in, I32, F64, 0xb7);
        case Op::CVTSI2SD_RR: return unary(in, I64, F64, 0xb9);
        case Op::CVTSS2SD_RR: return unary(in, F32, F64, 0xbb);
        case Op::ROUNDSS_RRI: case Op::ROUNDSD_RRI: {
            // IRGen sets bit 3 to suppress precision exceptions. A mode
            // selected by the native control register has no Wasm analogue.
            if (in.imm & ~11) fail("unsupported floating rounding mode");
            const bool dbl = op == Op::ROUNDSD_RRI;
            const uint8_t type = dbl ? F64 : F32;
            // nearest-even, floor, ceil, trunc
            constexpr uint8_t modes[] = {0x90, 0x8e, 0x8d, 0x8f};
            return unary(in, type, type, uint8_t(modes[in.imm & 3] + (dbl ? 0x0e : 0)));
        }
        case Op::SQRTSS_RR: return unary(in, F32, F32, 0x91);
        case Op::SQRTSD_RR: return unary(in, F64, F64, 0x9f);
        case Op::ADDSS_RR: return floating(in, F32, 0x92);
        case Op::SUBSS_RR: return floating(in, F32, 0x93);
        case Op::MULSS_RR: return floating(in, F32, 0x94);
        case Op::DIVSS_RR: return floating(in, F32, 0x95);
        case Op::ADDSD_RR: return floating(in, F64, 0xa0);
        case Op::SUBSD_RR: return floating(in, F64, 0xa1);
        case Op::MULSD_RR: return floating(in, F64, 0xa2);
        case Op::DIVSD_RR: return floating(in, F64, 0xa3);
        case Op::NOT_R: {
            if (in.size != 1 && in.size != 2 && in.size != 4 && in.size != 8)
                fail("unsupported bitwise complement width");
            const bool wide = in.size == 8;
            get(in.rs1, wide);
            code.byte(wide ? 0x42 : 0x41);
            code.literal(-1);
            code.byte(wide ? 0x85 : 0x73); // xor with all ones
            if (in.size < 4) { code.constant(in.size == 1 ? 255 : 65535); code.byte(0x71); }
            put(in.rd, wide);
            return;
        }
        case Op::NEG_R: {
            if (in.size != 1 && in.size != 2 && in.size != 4 && in.size != 8)
                fail("unsupported negation width");
            const bool wide = in.size == 8;
            code.byte(wide ? 0x42 : 0x41);
            code.literal(0);
            get(in.rs1, wide);
            code.byte(wide ? 0x7d : 0x6b); // 0 - value, wrapping at operand width
            if (in.size < 4) { code.constant(in.size == 1 ? 255 : 65535); code.byte(0x71); }
            put(in.rd, wide);
            return;
        }
        case Op::IDIV_RR: case Op::IMOD_RR:
        case Op::UDIV_RR: case Op::UMOD_RR: {
            if (in.size != 4 && in.size != 8) fail("unsupported division width");
            const bool wide = in.size == 8;
            get(in.rs1, wide);
            get(in.rs2, wide);
            const uint8_t base = op == Op::IDIV_RR ? 0x6d : op == Op::UDIV_RR ? 0x6e :
                                 op == Op::IMOD_RR ? 0x6f : 0x70;
            code.byte(uint8_t(base + (wide ? 0x12 : 0)));
            put(in.rd, wide);
            return;
        }
        case Op::ROL_RI: case Op::ROL_RR: case Op::ROR_RI: case Op::ROR_RR: {
            if (in.size != 4 && in.size != 8) fail("unsupported rotation width");
            const bool wide = in.size == 8;
            get(in.rs1, wide);
            if (op == Op::ROL_RR || op == Op::ROR_RR) get(in.rs2, wide);
            else if (wide) { code.byte(0x42); code.literal(in.imm); }
            else code.constant(int32_t(in.imm));
            if (op == Op::ROL_RR || op == Op::ROL_RI) code.byte(wide ? 0x89 : 0x77);
            else code.byte(wide ? 0x8a : 0x78);
            put(in.rd, wide);
            return;
        }
        case Op::SHL_RR: case Op::SHR_RR: case Op::SHR_RI:
        case Op::SAR_RR: case Op::SAR_RI: {
            if (in.size != 1 && in.size != 2 && in.size != 4 && in.size != 8) fail("unsupported shift width");
            const bool wide = in.size == 8;
            get(in.rs1, wide);
            // Narrow registers can contain unrelated high bits. Extend before
            // shifting right, retaining Wasm's usual five-bit i32 count mask.
            if (in.size < 4) {
                if (op == Op::SAR_RR || op == Op::SAR_RI) code.byte(in.size == 1 ? 0xc0 : 0xc1);
                else if (op != Op::SHL_RR) { code.constant(in.size == 1 ? 255 : 65535); code.byte(0x71); }
            }
            if (op != Op::SHR_RI && op != Op::SAR_RI) get(in.rs2, wide);
            else if (wide) { code.byte(0x42); code.literal(in.imm); }
            else code.constant(int32_t(in.imm));
            if (op == Op::SHL_RR) code.byte(wide ? 0x86 : 0x74);
            else if (op == Op::SAR_RR || op == Op::SAR_RI) code.byte(wide ? 0x87 : 0x75);
            else code.byte(wide ? 0x88 : 0x76);
            if (in.size < 4 && op == Op::SHL_RR) { code.constant(in.size == 1 ? 255 : 65535); code.byte(0x71); }
            put(in.rd, wide);
            return;
        }
        case Op::AND_RR: case Op::AND_RI: case Op::OR_RR: case Op::OR_RI:
        case Op::XOR_RR: case Op::XOR_RI:
        case Op::ADD_RR: case Op::SUB_RR: case Op::IMUL_RR:
        case Op::ADD_RI: case Op::SUB_RI: case Op::IMUL_RI: case Op::SHL_RI: {
            if (in.size != 1 && in.size != 2 && in.size != 4 && in.size != 8) fail("unsupported arithmetic width");
            bool wide = in.size == 8;
            get(in.rs1, wide);
            if (op == Op::ADD_RR || op == Op::SUB_RR || op == Op::IMUL_RR ||
                op == Op::AND_RR || op == Op::OR_RR || op == Op::XOR_RR)
                get(in.rs2, wide);
            else if (wide) { code.byte(0x42); code.literal(in.imm); }
            else code.constant(int32_t(in.imm));
            uint8_t base = (op == Op::ADD_RR || op == Op::ADD_RI) ? 0x6a :
                           (op == Op::SUB_RR || op == Op::SUB_RI) ? 0x6b :
                           (op == Op::AND_RR || op == Op::AND_RI) ? 0x71 :
                           (op == Op::OR_RR || op == Op::OR_RI) ? 0x72 :
                           (op == Op::XOR_RR || op == Op::XOR_RI) ? 0x73 :
                           op == Op::SHL_RI ? 0x74 : 0x6c;
            code.byte(uint8_t(base + (wide ? 0x12 : 0)));
            if (in.size < 4) { code.constant(in.size == 1 ? 255 : 65535); code.byte(0x71); }
            put(in.rd, wide);
            return;
        }
        default: fail(std::string("unsupported instruction ") + opToString(op));
        }
    }

    void block(const BasicBlock& b) {
        VReg result = NO_REG;
        const Instruction* cmp = nullptr;
        bool done = false;
        for (const auto& in : b.instructions) {
            if (done) fail("instruction after terminator in " + std::string(b.label.c_str()) +
                           ": " + renderInstr(in));
            if (cmp) {
                const auto set = setComparison(in.op);
                const auto test = set ? set : comparison(in.op);
                if (cmp->op == Op::UCOMISD_RR || cmp->op == Op::UCOMISS_RR) {
                    const auto type = cmp->op == Op::UCOMISD_RR ? F64 : F32;
                    readValue(cmp->rs1, type);
                    readValue(cmp->rs2, type);
                    // Above and above-or-equal both exclude unordered.
                    // Invert the result for their complements, including NaN.
                    if (test == 0x4b || test == 0x4d) code.byte(type == F64 ? 0x64 : 0x5e);
                    else if (test == 0x4f || test == 0x49) code.byte(type == F64 ? 0x66 : 0x60);
                    else fail("unsupported floating condition");
                    if (test == 0x4d || test == 0x49) code.byte(0x45);
                    if (set) put(in.rd, false);
                    else jump(in, true);
                    cmp = nullptr;
                    continue;
                }
                if (!test || (cmp->size != 1 && cmp->size != 2 && cmp->size != 4 && cmp->size != 8))
                    fail("unsupported comparison at " + renderInstr(*cmp) + " then " + renderInstr(in));
                bool wide = cmp->size == 8;
                auto narrow = [&] {
                    if (cmp->size >= 4) return;
                    if (test >= 0x48 && !(test & 1)) code.byte(cmp->size == 1 ? 0xc0 : 0xc1);
                    else { code.constant(cmp->size == 1 ? 255 : 65535); code.byte(0x71); }
                };
                get(cmp->rs1, wide);
                narrow();
                if (cmp->op == Op::CMP_RR || cmp->op == Op::TEST_RR) get(cmp->rs2, wide);
                else if (wide) { code.byte(0x42); code.literal(cmp->imm); }
                else code.constant(int32_t(cmp->imm));
                narrow();
                if (cmp->op == Op::TEST_RR || cmp->op == Op::TEST_RI) {
                    if (test > 0x47) fail("unsupported bit test condition");
                    code.byte(wide ? 0x83 : 0x71);
                    if (wide) { code.byte(0x42); code.literal(0); }
                    else code.constant(0);
                }
                code.byte(uint8_t(test + (wide ? 0x0b : 0)));
                if (set) put(in.rd, false);
                else jump(in, true);
                cmp = nullptr;
            } else if (in.op == Op::CMP_RR || in.op == Op::CMP_RI ||
                       in.op == Op::TEST_RR || in.op == Op::TEST_RI ||
                       in.op == Op::UCOMISD_RR || in.op == Op::UCOMISS_RR) {
                cmp = &in;
            } else if (in.op == Op::X86_JMP) {
                jump(in, false);
                done = true;
            } else if ((in.op == Op::COPY || in.op == Op::MOV_RR) &&
                       (in.rd == physGpr(x64::RAX) || in.rd == physVec(x64::XMM_RET_REG))) {
                result = in.rs1;
            } else if (panicCall(ir, in)) {
                if (!panicGlobal) fail("invalid panic call");
                if (callTargetOf(in, ir.callables)->name == ISYM("__enum_wrong_variant")) {
                    code.byte(0x42); code.literal(storage.variantMessage());
                } else {
                    if (in.callArgs.size() != 1) fail("invalid panic call");
                    get(in.callArgs[0], true);
                }
                code.byte(0x10); code.count(savePanic);
                if (frame.pending == NO_REG) { code.byte(0x00); done = true; }
            } else if (in.op == Op::X86_RET) {
                const auto type = resultType(ir.types, fn);
                if (fn.hiddenRetPtrVReg != NO_REG) get(fn.hiddenRetPtrVReg, true);
                else if (type != Void) readValue(result, type);
                code.byte(0x0f);
                done = true;
            } else {
                try {
                    emit(in);
                    // A diverging helper can be followed by a synthetic
                    // frame exit with no return value. Wasm call signatures
                    // cannot express divergence, so terminate explicitly.
                    if (frame.pending == NO_REG && noReturnCall(ir, in)) {
                        code.byte(0x00);
                        done = true;
                    }
                } catch (const std::runtime_error& e) {
                    throw std::runtime_error(std::string(e.what()) + " in " + b.label.c_str() +
                                             " at " + renderInstr(in));
                }
            }
        }
        if (!done) fail("missing control flow terminator");
    }

    void dispatch(const Control& flow) {
        // A loop containing one if per block. Each taken edge writes the next
        // block number and branches to the loop head. No fall-through edges.
        // Only the blocks an edge reaches: the one after `while (true)` is empty,
        // with no way out of it to emit.
        code.constant(blocks.at(fn.entryOrFirst()));
        code.local(0x21, pc);
        code.byte(0x03); code.byte(0x40);
        for (const BasicBlock* b : flow.order) {
            code.local(0x20, pc);
            code.constant(blocks.at(b));
            code.byte(0x46);
            code.byte(0x04); code.byte(0x40);
            block(*b);
            code.byte(0x0b);
        }
        code.byte(0x0b);
        code.byte(0x00); // invalid pc
    }

    void sequence(const Control& flow) {
        std::vector<size_t> ends;
        auto open = [&](uint8_t opcode, size_t label, size_t end) {
            code.byte(opcode); code.byte(Void);
            labels.push_back(flow.order[label]);
            ends.push_back(end);
        };
        for (size_t i = 0; i <= flow.order.size(); ++i) {
            while (!ends.empty() && ends.back() == i) {
                ends.pop_back();
                labels.pop_back();
                code.byte(0x0b);
            }
            if (i == flow.order.size()) break;
            // The furthest target first. A block past the loop's end goes around the loop.
            const auto& targets = flow.exits[i];
            auto target = targets.rbegin();
            for (; target != targets.rend() && *target >= flow.loopEnd[i]; ++target) open(0x02, *target, *target);
            if (flow.loopEnd[i]) open(0x03, i, flow.loopEnd[i]);
            for (; target != targets.rend(); ++target) open(0x02, *target, *target);
            next = i + 1 < flow.order.size() ? flow.order[i + 1] : nullptr;
            block(*flow.order[i]);
        }
        if (!labels.empty()) fail("unbalanced control scopes");
        if (flow.loopEnd.end() != std::find(flow.loopEnd.begin(), flow.loopEnd.end(), flow.order.size()))
            code.byte(0x00); // no reachable fall-through after a terminal loop
    }

    Bytes lower() {
        if (fn.params.size() != fn.paramVirtRegs.size()) fail("unsupported parameter ABI");
        for (const auto& b : fn.blocks) blocks.emplace(b.get(), int32_t(blocks.size()));
        if (!blocks.count(fn.entryOrFirst())) fail("missing entry");
        Control flow;
        structured = flow.plan(fn, blocks);
        numberLocals(flow);
        if (frame.pending != NO_REG) {
            get(frame.pending, true);
            put(frame.entered, true);
        }
        if (fn.stackSize) {
            if (fn.stackSize > size_t(storage.base - lowGuard))
                fail("frame exceeds Wasm stack, increase --flag wasm-stack-pages");
            frameAddress(0);
            code.byte(0x42); code.literal(int64_t(fn.stackSize) + lowGuard);
            code.byte(0x54); // i64.lt_u
            code.byte(0x04); code.byte(Void); code.byte(0x00); code.byte(0x0b);
        }
        size_t arg = 0;
        if (fn.hiddenRetPtrVReg != NO_REG) {
            code.local(0x20, arg++);
            put(fn.hiddenRetPtrVReg, true);
        }
        for (size_t j = 0; j < fn.params.size(); ++j) {
            code.local(0x20, arg++);
            writeValue(fn.paramVirtRegs[j], parameter(ir.types, fn.params[j].second));
        }
        if (structured) sequence(flow);
        else dispatch(flow);
        code.byte(0x0b);
        Bytes body;
        body.count((structured ? 0 : 1) + (locals.empty() ? 0 : 1));
        if (!structured) { body.count(1); body.byte(I32); }
        if (!locals.empty()) { body.count(locals.size()); body.byte(I64); }
        body.append(code);
        return body;
    }
};

Bytes encode(const Sources& sources, const Runtime::ModuleCompileState& root, OptLevel level,
             const std::function<const CallableInfo*(bool)>& fmaHelper) {
    const auto& checker = *root.checker;
    std::map<std::string, Function*> exports;
    for (auto& body : root.ir->functions) {
        auto* f = root.gen->earlyBody(body.get());
        if (!f->callable || f->callable->module != root.moduleNameSym ||
            !checker.getExports().callables.count(f->declaredName)) continue;
        if (!sources.owner.count(f)) throw std::runtime_error("Wasm export requires early IR");
        if (f->returnType->unwrap()->isPointer() || f->returnType->isCallable() || f->returnType->isStruct() ||
            f->hiddenRetPtrVReg != NO_REG ||
            narrowValue(root.ir->types, f->returnType))
            throw std::runtime_error("Wasm unsupported return type");
        for (const auto& p : f->params)
            if (!publicParameter(root.ir->types, p.second)) throw std::runtime_error("Wasm unsupported parameter type");
        std::string name = f->declaredName.c_str();
        if (name == "memory" || name == "buffer_start" || !exports.emplace(name, f).second)
            throw std::runtime_error("Wasm reserved or overloaded export: " + name);
    }
    if (exports.empty() || exports.size() != checker.getExports().callables.size())
        throw std::runtime_error("Wasm requires concrete exported functions");
    Indices ids;
    Callbacks callbacks;
    HostImports host;
    std::vector<Function*> funcs;
    // Include destructors even if no exported function reads their globals.
    std::vector<size_t> callers;
    auto add = [&](Function* f, size_t caller) {
        if (ids.emplace(f, funcs.size()).second) {
            funcs.push_back(f);
            callers.push_back(caller);
        }
    };
    for (auto& e : exports) add(e.second, funcs.size());
    for (auto* init : sources.initializers) add(init, funcs.size());
    for (auto* thaw : sources.thaws) add(thaw, funcs.size());
    for (auto* entry : sources.entries) add(entry, funcs.size());
    for (auto* exit : sources.exits) add(exit, funcs.size());
    for (auto* fini : sources.finalizers) add(fini, funcs.size());
    auto addressTaken = [&](Function* target, size_t caller) {
        add(target, caller);
        if (callbacks.slots.emplace(target, callbacks.targets.size() + 1).second)
            callbacks.targets.push_back(ids.at(target));
    };
    for (auto name : sources.globalCallbacks) {
        auto it = sources.definitions.find(name);
        if (it == sources.definitions.end())
            throw std::runtime_error("Wasm needs a source body for global callback " + std::string(name.c_str()));
        addressTaken(it->second, funcs.size());
    }
    auto diagnostic = [&](size_t i, const std::runtime_error& error) {
        const auto* ci = funcs[i]->callable;
        const auto role = sources.lifecycleModules.find(funcs[i]);
        const auto path = sources.paths.find(role == sources.lifecycleModules.end() ? ci->module : role->second);
        std::string message;
        if (path != sources.paths.end()) message = location(path->second, ci ? ci->declAst : nullptr);
        message += error.what();
        std::vector<size_t> chain;
        for (;;) {
            chain.push_back(i);
            if (callers[i] == i) break;
            i = callers[i];
        }
        if (sources.lifecycleModules.count(funcs[i])) {
            const auto* ir = sources.owner.at(funcs[i]);
            if (ir->entryFunction == funcs[i]) message += "\n  from entry hook ";
            else if (ir->thawFunction == funcs[i]) message += "\n  from thaw ";
            else if (ir->exitFunction == funcs[i]) message += "\n  from exit hook ";
            else if (ir->finiFunction == funcs[i]) message += "\n  from finalizer ";
            else message += "\n  from initializer ";
        } else if (i >= exports.size()) message += "\n  from global callback ";
        else message += "\n  from export ";
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            if (it != chain.rbegin()) message += " -> ";
            const auto module = sources.lifecycleModules.find(funcs[*it]);
            if (module != sources.lifecycleModules.end()) message += module->second.c_str();
            else message += qualifiedCallName(funcs[*it]->callable).c_str();
        }
        return std::runtime_error(message);
    };
    bool heap = false;
    bool trackHeap = false;
    bool compare = false;
    std::map<SumKind, size_t> sums;
    bool panic = false;
    PanicPaths paths(sources, callbacks.slots);
    for (size_t i = 0; i < funcs.size(); ++i) {
        IR& ir = *sources.owner.at(funcs[i]);
        // Discover calls only after the shared lifetime passes have added
        // destructors. Keep the early IR calling convention for Wasm.
        try {
            auto cfg = CFG::build(*funcs[i]);
            if (!cfg) throw std::runtime_error("Wasm cannot build cleanup CFG");
            AnalysisManager analyses(sources.owner.at(funcs[i])->callables);
            cfg->rebuildEdges();
            const size_t originalFrame = funcs[i]->stackSize;
            paths.prepare(sources, *cfg);
            if (level == OptLevel::O2 && kWasmConstProp && !kSkipConstProp && !kSkipDce && kDceDeadCompares)
                foldWasmConstants(*cfg, analyses);
            if (level == OptLevel::O2 && kWasmLicm && !kSkipLicm) {
                // Use the real panic exits for dominance. As in the native
                // pipeline, refresh reachability before elaborating drops.
                analyses.runTransform<WasmLicm>(*cfg);
                cfg->rebuildEdges();
                analyses.invalidate(ChangeKind::Cfg);
            }
            analyses.runTransform<DropElaboration>(*cfg);
            expandDropsToCalls(*cfg, analyses);
            // Handle drops can add a slot after IRGen finalized the frame.
            // Wasm skips the native register allocator's prologue update.
            const size_t frame = funcs[i]->stackSize;
            if (frame != originalFrame)
                FrameLayout::patchPrologue(*funcs[i], int64_t(frame), int32_t(frame), true);
            if (level == OptLevel::O2 && kWasmPromoteLocals && !kSkipDce && kDceDeadCompares)
                promoteFrameLocals(*cfg, analyses);
            if (kDumpIr.asBool()) {
                std::fprintf(stderr, "Wasm IR after cleanup: %s\n", funcs[i]->name.c_str());
                for (const auto& block : funcs[i]->blocks) {
                    std::fprintf(stderr, "  %s:\n", block->label.c_str());
                    for (const auto& ins : block->instructions)
                        std::fprintf(stderr, "    %s\n", renderInstr(ins).c_str());
                }
            }
        } catch (const std::runtime_error& e) {
            throw diagnostic(i, e);
        }
        for (auto& b : funcs[i]->blocks) {
            // Match CFG::rebuildEdges before discovering callees or ordering
            // blocks. IRGen can append a join jump after a break or continue.
            auto& ins = b->instructions;
            // Surface all switch edges to the ordinary structured branch
            // planner. Keep the scrutinee width for negative case values.
            if (!ins.empty() && ins.back().op == OpRegistry::SWITCH_BR) {
                auto branch = std::move(ins.back());
                ins.pop_back();
                for (const auto& c : branch.switchCases()) {
                    auto cmp = Instr::cmp_ri(branch.rs1, c.caseValue);
                    cmp.size = branch.size;
                    ins.push_back(cmp);
                    ins.push_back(Instr::je(c.target));
                }
                ins.push_back(Instr::jmp(branch.targetBlock()));
            }
            for (size_t j = 0; j < ins.size(); ++j) {
                auto& in = ins[j];
                if (in.op == Op::FMA_SD_RRR || in.op == Op::FMA_SS_RRR) {
                    // IRGen stores c,a,b for a*b+c. Lower only reachable
                    // sites, before ordinary call discovery assigns indices.
                    const bool dbl = in.op == Op::FMA_SD_RRR;
                    const auto* t = dbl ? ir.types.builtins().t_double : ir.types.builtins().t_float;
                    try {
                        in = Instr::call(fmaHelper(dbl), {in.rs2, in.rs3, in.rs1},
                                         {t, t, t}, in.rd, true, in.allocScopeId(), t);
                    } catch (const std::runtime_error& e) {
                        throw diagnostic(i, e);
                    }
                }
                if (in.op == Op::ASM_BLOCK)
                    throw diagnostic(i, std::runtime_error("Wasm cannot emit inline assembly"));
                if (in.op == OpRegistry::FUNC_ADDR) {
                    try {
                        addressTaken(sources.callee(ir, in), i);
                    } catch (const std::runtime_error& e) {
                        throw diagnostic(i, e);
                    }
                }
                if (in.op == OpRegistry::CALL) {
                    if (panicCall(ir, in)) {
                        panic = true;
                        if (paths.frames.count(funcs[i])) continue;
                        ins.erase(ins.begin() + (j + 1), ins.end());
                        break;
                    }
                    if (bitInstruction(ir, in)) continue;
                    const auto bulk = bulkCall(ir, in);
                    if (auto kind = weightedSum(ir, in); kind != SumKind::None) sums.emplace(kind, 0);
                    else if (auto op = closureCall(ir, in); op != ClosureOp::None) {
                        heap = true;
                        callbacks.closures.emplace(op, 0);
                    } else if (auto action = heapCall(ir, in); action != HeapOp::None) {
                        heap = true;
                        if (action == HeapOp::LiveCount) trackHeap = true;
                    }
                    else if (bulk == BulkOp::Compare) compare = true;
                    else if (bulk == BulkOp::None) {
                        try {
                            if (!host.discover(ir, in)) add(sources.callee(ir, in), i);
                        } catch (const std::runtime_error& e) {
                            throw diagnostic(i, e);
                        }
                    }
                }
                if (endsBlockUnconditionally(in.op) || (!paths.frames.count(funcs[i]) && noReturnCall(ir, in))) {
                    ins.erase(ins.begin() + (j + 1), ins.end());
                    break;
                }
            }
        }
    }

    // Function imports occupy the first indices. Rebase definitions and
    // table elements once, leaving callback handles and caller ordinals intact.
    const size_t imported = host.entries.size();
    for (auto& entry : ids) entry.second += imported;
    for (auto& target : callbacks.targets) target += imported;
    const size_t heapIndex = imported + funcs.size();
    Bytes types, imports, functions, bodies;
    host.emit(types, imports);
    const bool stack = std::any_of(funcs.begin(), funcs.end(), [](auto* f) { return f->stackSize != 0; });
    constexpr int64_t page = 65536;
    const int stackPages = kWasmStackPages.asInt();
    if (stackPages < 1) throw std::runtime_error("wasm-stack-pages must be positive");
    const int64_t stackTop = page * stackPages;
    StaticData storage(stack ? stackTop : lowGuard);
    const bool needsStart = !sources.initializers.empty() || !sources.thaws.empty() || !sources.entries.empty();
    const bool shutdown = !sources.finalizers.empty() || !sources.exits.empty();
    if (shutdown && exports.count("phorm_shutdown"))
        throw std::runtime_error("Wasm reserved export: phorm_shutdown");
    if (panic) heap = true;
    if (heap && exports.count("buffer_end")) throw std::runtime_error("Wasm reserved export: buffer_end");
    if (panic && exports.count("panic_message")) throw std::runtime_error("Wasm reserved export: panic_message");
    const size_t baseGlobals = trackHeap ? liveCountGlobal + 1 : (heap ? 3 : 1);
    const size_t closed = baseGlobals + (panic ? 2 : 0);
    host.busy = closed + (shutdown ? 1 : 0);
    const bool wrap = stack || panic || shutdown || imported;
    const size_t compareIndex = heapIndex + (heap ? 1 : 0);
    const size_t savePanicIndex = compareIndex + (compare ? 1 : 0);
    size_t count = savePanicIndex + (panic ? 1 : 0);
    for (auto& entry : sums) entry.second = count++;
    for (auto& entry : callbacks.closures) entry.second = count++;
    count += (wrap ? exports.size() : 0) + (needsStart ? 1 : 0) + (shutdown ? 1 : 0);
    callbacks.firstType = count;
    functions.count(count - imported);
    bodies.count(count - imported);
    auto signature = [&](const Function* f, bool internal) {
        Body body(sources, *f, ids, stack, storage, sums, callbacks, host);
        auto result = resultType(body.ir.types, *f);
        if (!result) body.fail("unsupported return type");
        types.byte(0x60);
        types.count(argumentCount(*f) + (internal ? 1 : 0));
        if (f->hiddenRetPtrVReg != NO_REG) types.byte(I64);
        for (auto& p : f->params) {
            auto type = parameter(body.ir.types, p.second);
            if (!type) body.fail("unsupported parameter type " + std::string(p.second->name.c_str()));
            types.byte(type);
        }
        if (internal) types.byte(I64);
        types.count(result == Void ? 0 : 1);
        if (result != Void) types.byte(result);
    };
    for (auto* f : funcs) {
        try {
            signature(f, stack);
            functions.count(ids.at(f));
            Body body(sources, *f, ids, stack, storage, sums, callbacks, host);
            body.compareIndex = compareIndex;
            body.panicGlobal = panic ? baseGlobals : 0;
            body.savePanic = savePanicIndex;
            if (paths.frames.count(f)) body.frame = paths.frames.at(f);
            bodies.sized(body.lower());
        } catch (const std::runtime_error& e) {
            throw diagnostic(ids.at(f) - imported, e);
        }
    }

    Bytes module{{0, 'a', 's', 'm', 1, 0, 0, 0}};
    const auto hostBytes = stack ? page : page - lowGuard;
    const int64_t heapLists = storage.end();
    const int64_t bufferStart = heapLists + (heap ? HeapCode::listBytes : 0);
    const auto pages = (bufferStart + hostBytes + page - 1) / page;
    Bytes globals;
    globals.count(host.busy + (imported ? 1 : 0));
    globals.byte(I64); globals.byte(0); globals.byte(0x42);
    globals.literal(bufferStart);
    globals.byte(0x0b);
    Bytes names;
    names.count(exports.size() + (heap ? 3 : 2) + (panic ? 1 : 0) + (shutdown ? 1 : 0));
    names.name("memory"); names.byte(2); names.count(0);
    names.name("buffer_start"); names.byte(3); names.count(0);
    size_t wrapper = heapIndex;
    if (heap) {
        types.byte(0x60); types.count(3); types.byte(I64); types.byte(I64); types.byte(I32);
        types.count(1); types.byte(I64);
        functions.count(wrapper++);
        bodies.sized(HeapCode(trackHeap, heapLists));
        for (uint8_t mut = 0; mut < 2; ++mut) {
            globals.byte(I64); globals.byte(mut); globals.byte(0x42);
            globals.literal(pages * page); globals.byte(0x0b);
        }
        names.name("buffer_end"); names.byte(3); names.count(1);
        if (trackHeap) {
            globals.byte(I64); globals.byte(1); globals.byte(0x42); globals.literal(0); globals.byte(0x0b);
        }
    }
    if (panic) {
        for (int i = 0; i < 2; ++i) {
            globals.byte(I64); globals.byte(1); globals.byte(0x42); globals.literal(0); globals.byte(0x0b);
        }
        names.name("panic_message"); names.byte(3); names.count(baseGlobals + 1);
    }
    if (compare) {
        types.byte(0x60); types.count(3); types.byte(I64); types.byte(I64); types.byte(I64);
        types.count(1); types.byte(I32);
        functions.count(wrapper++);
        bodies.sized(CompareCode());
    }
    if (panic) {
        types.byte(0x60); types.count(1); types.byte(I64); types.count(0);
        functions.count(wrapper++);
        bodies.sized(SavePanic(heapIndex, baseGlobals, baseGlobals + 1));
    }
    for (const auto& entry : sums) {
        types.byte(0x60); types.count(6);
        for (int j = 0; j < 6; ++j) types.byte(I64);
        types.count(0);
        functions.count(wrapper++);
        bodies.sized(WeightedSumCode(entry.first));
    }
    for (const auto& entry : callbacks.closures) {
        const auto op = entry.first;
        const size_t args = op == ClosureOp::Create ? CLOSURE_WORDS : (stack ? 2 : 1);
        types.byte(0x60); types.count(args);
        for (size_t j = 0; j < args; ++j) types.byte(I64);
        types.count(op == ClosureOp::Drop ? 0 : 1);
        if (op != ClosureOp::Drop) types.byte(I64);
        functions.count(wrapper++);
        bodies.sized(ClosureCode(op, heapIndex, stack, callbacks, panic ? baseGlobals : 0));
    }
    auto trapPending = [&](Bytes& entry) {
        if (!panic) return;
        entry.byte(0x23); entry.count(baseGlobals); entry.byte(0x50); entry.byte(0x45);
        entry.byte(0x04); entry.byte(Void); entry.byte(0x00); entry.byte(0x0b);
    };
    auto clearPanic = [&](Bytes& entry) {
        if (panic) {
            // Clear only at the host boundary so an unrelated trap cannot
            // be mistaken for the previous call's panic.
            entry.byte(0x23); entry.count(baseGlobals); entry.byte(0x50); entry.byte(0x45);
            entry.byte(0x04); entry.byte(Void);
            entry.byte(0x23); entry.count(baseGlobals);
            entry.byte(0x42); entry.literal(0); entry.constant(int32_t(HeapOp::Free));
            entry.byte(0x10); entry.count(heapIndex); entry.byte(0x1a);
            entry.byte(0x42); entry.literal(0); entry.byte(0x24); entry.count(baseGlobals);
            entry.byte(0x0b);
            entry.byte(0x42); entry.literal(0); entry.byte(0x24); entry.count(baseGlobals + 1);
        }
    };
    auto invoke = [&](Bytes& entry, size_t id) {
        if (stack) { entry.byte(0x42); entry.literal(stackTop); }
        entry.byte(0x10); entry.count(id);
        trapPending(entry);
    };
    for (auto& e : exports) {
        names.name(e.first);
        names.byte(0);
        const size_t id = ids.at(e.second);
        if (!wrap) {
            names.count(id);
            continue;
        }
        signature(e.second, false);
        names.count(wrapper);
        functions.count(wrapper++);
        Bytes entry;
        entry.count(0);
        host.guard(entry);
        if (shutdown) {
            entry.byte(0x23); entry.count(closed);
            entry.byte(0x04); entry.byte(Void); entry.byte(0x00); entry.byte(0x0b);
        }
        clearPanic(entry);
        for (size_t i = 0; i < e.second->params.size(); ++i) entry.local(0x20, i);
        invoke(entry, id);
        entry.byte(0x0b);
        bodies.sized(entry);
    }
    if (shutdown) {
        // Wasm has no instance destruction hook. Close before calling any
        // destructor so a trap cannot leave a reusable partial instance.
        globals.byte(I32); globals.byte(1); globals.constant(0); globals.byte(0x0b);
        names.name("phorm_shutdown"); names.byte(0); names.count(wrapper);
        types.byte(0x60); types.count(0); types.count(0);
        functions.count(wrapper++);
        Bytes entry;
        entry.count(0);
        entry.byte(0x23); entry.count(closed);
        entry.byte(0x04); entry.byte(Void); entry.byte(0x0f); entry.byte(0x0b);
        host.guard(entry);
        entry.constant(1); entry.byte(0x24); entry.count(closed);
        clearPanic(entry);
        // All exit hooks see live globals, including those of dependencies.
        for (auto it = sources.exits.rbegin(); it != sources.exits.rend(); ++it)
            invoke(entry, ids.at(*it));
        for (auto it = sources.finalizers.rbegin(); it != sources.finalizers.rend(); ++it)
            invoke(entry, ids.at(*it));
        entry.byte(0x0b);
        bodies.sized(entry);
    }
    if (imported) {
        globals.byte(I32); globals.byte(1); globals.constant(0); globals.byte(0x0b);
    }
    Bytes start;
    if (needsStart) {
        // A Wasm start function runs once per instance, after active data
        // segments are installed and before the host can call an export.
        types.byte(0x60); types.count(0); types.count(0);
        functions.count(wrapper);
        start.count(wrapper);
        Bytes entry;
        entry.count(0);
        for (auto* init : sources.initializers) invoke(entry, ids.at(init));
        // Rebase frozen #run data into this instance and copy owned roots
        // after global initialization, before user entry hooks observe them.
        for (auto* thaw : sources.thaws) invoke(entry, ids.at(thaw));
        for (auto* hook : sources.entries) invoke(entry, ids.at(hook));
        entry.byte(0x0b);
        bodies.sized(entry);
    }
    Bytes allTypes;
    allTypes.count(count + callbacks.signatures.size());
    allTypes.append(types);
    allTypes.append(callbacks.types);
    module.section(1, allTypes);
    if (imported) module.section(2, imports);
    module.section(3, functions);
    callbacks.table(module);
    Bytes memory{{1, 4}};
    // Leave at least as much host buffer space as a module without static data.
    memory.count(size_t(pages));
    module.section(5, memory);
    module.section(6, globals);
    module.section(7, names);
    if (needsStart) module.section(8, start);
    callbacks.elements(module);
    module.section(10, bodies);
    storage.appendTo(module);
    return module;
}

void checkSource(const Node& node, const std::filesystem::path& path) {
    if (node.kind == NodeKind::ASM_BLOCK)
        throw std::runtime_error(location(path, &node) + "Wasm cannot emit inline assembly");
    node.forEachChild([&](const Node& child) { checkSource(child, path); });
}

void finishSource(Runtime& rt, Sources& sources, bool root) {
    auto& state = *rt.compileState();
    if (!state.ir->freezeImages.empty() && !state.ir->thawFunction)
        throw std::runtime_error(rt.sourcePath.string() + ": Wasm frozen image has no thaw body");
    for (const auto& stmt : state.program->statements) {
        const auto& decl = stmt->kind == NodeKind::EXPORT_DECL ? stmt->exportDecl.declaration : stmt;
        // IRGen has already evaluated top-level assertions on the host.
        if (decl->kind == NodeKind::ASSERT_DIRECTIVE ||
            decl->kind == NodeKind::IMPORT_DECL || decl->kind == NodeKind::TYPESUFFIX_DECL ||
            decl->kind == NodeKind::EXTERN_DECL || decl->kind == NodeKind::ENUM_DECL) continue;
        if (decl->kind == NodeKind::BLOCK && std::all_of(decl->block.statements.begin(),
                decl->block.statements.end(), [](const auto& s) { return s->kind == NodeKind::EXTERN_DECL; }))
            continue;
        if (decl->kind == NodeKind::GLOBAL_VAR_DECL) {
            const auto& var = decl->globalVarDecl;
            auto reject = [&](const char* why) {
                throw std::runtime_error(location(rt.sourcePath, decl.get()) +
                    "Wasm global '" + var.name.c_str() + "': " + why);
            };
            if (var.isThreadlocal) reject("thread-local storage is unsupported");
            const auto* gv = state.ir->globals.find(var.name);
            if (!gv || !gv->module.empty()) reject("missing module storage");
            const bool literal = gv->type && gv->type->isPointer() && var.init &&
                var.init->kind == NodeKind::STRING_LITERAL && gv->needsRuntimeInit();
            // Aggregate fields may point into literals or other globals.
            // Only accept those addresses from the instance initializer,
            // never from a precomputed table of host pointers.
            const auto& data = state.ir->globals.initialData;
            const bool zeroStorage = gv->offset <= data.size() && gv->size <= data.size() - gv->offset &&
                std::all_of(data.begin() + gv->offset, data.begin() + gv->offset + gv->size,
                            [](char byte) { return byte == 0; });
            const bool aggregate = gv->type &&
                (gv->type->isBuffer() || gv->type->isStruct() || gv->type->isEnum()) &&
                (gv->needsRuntimeInit() || !var.init) && zeroStorage;
            const bool buffer = gv->type && gv->type->isBuffer() &&
                (plainElement(state.ir->types, gv->type->unwrap()->base) ||
                 narrowValue(state.ir->types, gv->type->unwrap()->base));
            const bool callback = gv->type && gv->type->isFunctionPtr();
            const bool owning = gv->type && state.ir->types.needsCleanup(gv->type) &&
                (gv->type->isStruct() || gv->type->isEnum() || gv->type->isClosure() ||
                 (gv->type->isBuffer() && zeroStorage));
            if (owning && !state.ir->finiFunction) reject("missing finalizer body");
            const bool numeric = gv->type && (narrowValue(state.ir->types, gv->type) ||
                                              plainElement(state.ir->types, gv->type));
            if (!callback && (!gv->type || (!literal && !aggregate && !buffer && !owning && !numeric) ||
                              !gv->externInitName.empty()))
                reject("expected numeric storage without pointers, a runtime aggregate, an owning value or a function pointer");
            if ((gv->initFromData || gv->needsRuntimeInit()) && (!gv->initNode || !state.ir->initFunction))
                reject("missing a supported initializer body");
            checkSource(*decl, rt.sourcePath);
            continue;
        }
        if (decl->kind == NodeKind::STRUCT_DECL) {
            checkSource(*decl, rt.sourcePath);
            continue;
        }
        if (decl->kind != NodeKind::FUNCTION_DECL)
            throw std::runtime_error(location(rt.sourcePath, decl.get()) +
                                     "unsupported Wasm declaration " + nodeKindName(decl->kind));
        if (root && stmt->kind == NodeKind::EXPORT_DECL &&
            (!decl->functionDecl->typeParams.empty() || !decl->functionDecl->valueParams.empty()))
            throw std::runtime_error(location(rt.sourcePath, decl.get()) +
                                     "Wasm requires concrete exports. Wrap the generic in a typed function");
        // Check assembly during reachable call discovery. An imported
        // library can also contain native-only functions that never run.
    }
    state.gen->settleDeferredSpecs(*state.ir);
    rt.synthesizeExportedLifecycle(state);
    sources.add(state, rt.sourcePath);
}

void loadInterface(Runtime& rt, ISymbol dep) {
    if (!ModuleLoader::importDependency(dep, rt.ctx))
        throw std::runtime_error("Wasm missing source interface for " + std::string(dep.c_str()));
}

bool frontEnd(Runtime& rt, OptLevel level, const std::function<void(const Program&)>& prepareHost) {
    // #run wrappers can call imported interpreter bodies. Splitting a
    // string_view into two SysV registers only on the receiving side
    // would interpret an address as the first half of the view.
    rt.ctx.types.aggregatesByAddress = true;
    // runFrontEnd owns its native output and removes it on a failed
    // compile. No file belongs to this front end, even on failure.
    rt.setCompileState(rt.compileModuleFrontEnd({}, level, prepareHost));
    return rt.compileState() != nullptr;
}

// A surrounding CompileSession (for example conphorm) can outlive this
// compilation. Interface-only entries must never look like finished native
// modules to the next compile. Retirement preserves existing consumers.
struct SourcePublications {
    std::vector<ISymbol> published;

    ~SourcePublications() {
        for (auto it = published.rbegin(); it != published.rend(); ++it)
            ModuleLoader::retireStoreEntry(*it);
    }
};

// The preamble scanner and parser consult the same process-wide registry.
// Install target defaults before either runs. Restore even on a failed
// compile so an embedding caller can subsequently compile native code.
struct WasmDefines {
    ComptimeDefineRegistry saved;

    WasmDefines() {
        saved.defineOne("ARCH=wasm64");
        saved.defineOne("PLATFORM=Wasm");
        for (const auto& spec : FlagRegistry::instance().rawDefines()) saved.defineOne(spec);
        std::swap(saved, ComptimeDefineRegistry::instance());
    }

    ~WasmDefines() { std::swap(saved, ComptimeDefineRegistry::instance()); }
};

// Create a sibling exclusively. A collision must never truncate a source
// file or another compiler's in-progress output. Close before publishing
// so even a deferred write failure leaves the previous artifact intact.
void publishModule(const std::filesystem::path& output, const Bytes& module) {
    std::filesystem::path temp;
    std::FILE* file = nullptr;
    for (unsigned i = 0; i < 128; ++i) {
        temp = output;
        temp += "." + std::to_string(i) + ".tmp";
#ifdef _WIN32
        const auto err = _wfopen_s(&file, temp.c_str(), L"wbx");
#else
        file = std::fopen(temp.c_str(), "wbx");
        const auto err = errno;
#endif
        if (file) break;
        if (err != EEXIST)
            throw std::system_error(err, std::generic_category(), "cannot create " + temp.string());
    }
    if (!file) throw std::runtime_error("cannot reserve temporary output for " + output.string());
    try {
        const auto written = std::fwrite(module.data.data(), 1, module.data.size(), file);
        if (std::fclose(file) != 0 || written != module.data.size())
            throw std::runtime_error("cannot write " + output.string());
        std::string why;
        if (!publishPmodFile(temp, output, why))
            throw std::runtime_error("cannot publish " + output.string() + ": " + why);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        throw;
    }
}

} // namespace

bool compileWasmFile(const std::filesystem::path& source, const std::filesystem::path& output,
                     OptLevel level) {
    auto protect = [&](const std::filesystem::path& path) {
        if (std::filesystem::exists(output) && std::filesystem::exists(path) &&
            std::filesystem::equivalent(path, output))
            throw std::runtime_error("--target wasm64: output would overwrite " + path.string());
    };
    protect(source);
    WasmDefines target;
    ModuleLoader::clear();
    CompileSession session;
    SourcePublications interfaces;
    Runtime rt;
    // Source directories belong to this compilation. Leaving them in
    // the thread's library paths can redirect a later intrinsic lookup.
    struct SourceSearchScope {
        std::vector<std::filesystem::path> libraries = ModuleLoader::searchPaths();
        ~SourceSearchScope() { ModuleLoader::swapSearchPaths(std::move(libraries)); }
    } search;
    rt.sourcePath = std::filesystem::absolute(source);
    rt.addModuleSearchPath(rt.sourcePath.parent_path());
    ModuleLoader::setOptLevel(static_cast<int>(level));
    Sources sources;
    // Only a unit with compile-time evaluation needs executable imports.
    // Keep the host IR and its registry separate from the original bodies.
    std::map<ISymbol, std::unique_ptr<Runtime>> hosts;
    ParallelCompiler graph;
    auto buildHost = [&](ISymbol name, const std::filesystem::path& path,
                         const std::vector<ISymbol>& imports) {
        auto& host = *(hosts[name] = std::make_unique<Runtime>());
        host.sourcePath = std::filesystem::absolute(path);
        host.addModuleSearchPath(host.sourcePath.parent_path());
        for (ISymbol child : imports) loadInterface(host, child);
        if (!frontEnd(host, level, {})) return false;
        host.synthesizeExportedLifecycle(*host.compileState());
        host.runPipeline(*host.compileState()->ir, level);
        return true;
    };
    auto prepareImports = [&](const std::vector<ISymbol>& imports) {
        for (ISymbol q : imports) {
            if (!hosts.count(q) && !buildHost(q, graph.sourceFile(q), graph.transitiveDepsLeavesFirst(q)))
                throw std::runtime_error("Wasm host compilation failed");
        }
    };
    // Sources with a generic whose body evaluates something at compile time. It does so in
    // each unit that instantiates it, so such a unit needs its own imports executable.
    std::set<std::filesystem::path> evaluatingGenerics;
    auto prepare = [&](const Program& program, const std::filesystem::path& unit,
                       const std::vector<ISymbol>& imports) {
        bool needed = false, inGeneric = false;
        std::function<void(const Node&)> scan = [&](const Node& n) {
            if (n.kind == NodeKind::GRAFT_DIRECTIVE || n.kind == NodeKind::DECORATOR_DECL ||
                n.kind == NodeKind::RUN_EXPR) {
                needed = true;
                if (inGeneric) evaluatingGenerics.insert(unit);
            }
            const bool outer = inGeneric;
            if (n.kind == NodeKind::FUNCTION_DECL && !n.functionDecl->typeParams.empty()) inGeneric = true;
            n.forEachChild(scan);
            inGeneric = outer;
        };
        for (const auto& stmt : program.statements) scan(*stmt);
        if (!needed)
            needed = std::any_of(imports.begin(), imports.end(), [&](ISymbol q) {
                return evaluatingGenerics.count(std::filesystem::absolute(graph.sourceFile(q))) != 0;
            });
        if (needed) prepareImports(imports);
    };
    auto sourceFrontEnd = [&](Runtime& target, const std::vector<ISymbol>& imports) {
        if (!frontEnd(target, level, [&](const Program& p) { prepare(p, target.sourcePath, imports); })) return false;
        const auto& state = *target.compileState();
        // Inspect expanded declarations too. An assertion can be generated
        // by a macro and can reach the module's own globals and functions.
        if (std::none_of(state.program->statements.begin(), state.program->statements.end(),
                         [](const auto& s) { return s->kind == NodeKind::ASSERT_DIRECTIVE; })) return true;
        prepareImports(imports);
        return buildHost(state.moduleNameSym, target.sourcePath, imports);
    };
    std::vector<ISymbol> imported;
    std::vector<std::pair<ISymbol, std::filesystem::path>> roots;
    for (ISymbol dep : ModuleLoader::scanSourceImports(rt.sourcePath)) {
        if (ModuleLoader::findSource(dep, rt.sourcePath).empty())
            throw std::runtime_error("--target wasm64 requires module source for " + std::string(dep.c_str()));
        roots.emplace_back(dep, rt.sourcePath);
    }
    if (!roots.empty()) {
        ModuleLoader::storeSeedBuiltinEntry();
        graph.discover(roots);
        for (const auto& [q, nominalPath] : graph.orderedSourceModules()) {
            const auto& path = graph.sourceFile(q);
            protect(path);
            protect(nominalPath);
            if (q == ISymbol::intern(rt.sourcePath.stem().string()))
                throw std::runtime_error("Wasm root imports itself: " + path.string());
            if (ModuleLoader::storeFullyBuilt(q)) ModuleLoader::retireStoreEntry(q);
            auto& dep = ModuleLoader::storeBirthRuntime(q);
            dep.sourcePath = std::filesystem::absolute(path);
            dep.addModuleSearchPath(dep.sourcePath.parent_path());
            // Only interface bytes enter the session store. Never run the
            // native backend or serialize target bodies to the pmod path.
            try {
                const auto children = graph.transitiveDepsLeavesFirst(q);
                for (ISymbol child : children) {
                    loadInterface(dep, child);
                    sources.importConstructors(dep, child);
                }
                if (!sourceFrontEnd(dep, children)) {
                    ModuleLoader::storeFrontEndFailed(q);
                    return false;
                }
                finishSource(dep, sources, false);
                auto& state = *dep.compileState();
                ModuleLoader::storeModuleInterface(q, *state.ir, nominalPath, dep.publishModuleInterface(state));
                interfaces.published.push_back(q);
            } catch (...) {
                ModuleLoader::storeFrontEndFailed(q);
                throw;
            }
            ModuleLoader::markBackendTailDone(q);
            loadInterface(rt, q);
            sources.importConstructors(rt, q);
            imported.push_back(q);
        }
    }
    if (!sourceFrontEnd(rt, imported)) return false;
    finishSource(rt, sources, true);
    // The software FMA library is a leaf containing only pure arithmetic.
    // Keep its runtime alive through emission, without publishing symbols
    // into the user's scope or loading a source file beside the caller.
    std::unique_ptr<Runtime> arithmetic;
    const CallableInfo* helpers[2] = {};
    auto fmaHelper = [&](bool dbl) -> const CallableInfo* {
        auto& cached = helpers[dbl ? 1 : 0];
        if (cached) return cached;
        const auto module = ISymbol::intern("wasm_fma");
        if (!helpers[0] && !helpers[1]) {
            std::filesystem::path path;
            for (const auto& dir : search.libraries) {
                const auto candidate = dir / "wasm_fma.phorm";
                if (!std::filesystem::is_regular_file(candidate)) continue;
                if (!path.empty() && !std::filesystem::equivalent(path, candidate))
                    throw std::runtime_error("Wasm __fma: ambiguous wasm_fma.phorm in module search paths");
                path = candidate;
            }
            if (path.empty()) throw std::runtime_error("Wasm __fma requires wasm_fma.phorm in the Phorm library");
            protect(path);
            if (auto it = sources.paths.find(module); it != sources.paths.end()) {
                if (!std::filesystem::equivalent(path, it->second))
                    throw std::runtime_error("Wasm __fma conflicts with module " + it->second.string());
            } else {
                arithmetic = std::make_unique<Runtime>();
                arithmetic->sourcePath = std::filesystem::absolute(path);
                // A nonempty preparation callback keeps Phorm's call
                // shape. The native SysV ABI splits Wide across registers.
                if (!sourceFrontEnd(*arithmetic, {}))
                    throw std::runtime_error("Wasm __fma: failed to compile " + path.string());
                finishSource(*arithmetic, sources, false);
            }
        }
        const auto name = ISymbol::intern(dbl ? "wasm_fma.fused64@double@double@double"
                                             : "wasm_fma.fused32@float@float@float");
        const auto it = sources.definitions.find(name);
        if (it == sources.definitions.end() ||
            resultType(sources.owner.at(it->second)->types, *it->second) != (dbl ? F64 : F32))
            throw std::runtime_error("Wasm __fma: missing or incompatible " + std::string(name.c_str()));
        cached = it->second->callable;
        return cached;
    };
    publishModule(output, encode(sources, *rt.compileState(), level, fmaHelper));
    return true;
}
