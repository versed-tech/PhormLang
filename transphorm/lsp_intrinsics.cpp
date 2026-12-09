#include <transphorm/lsp_intrinsics.h>

#include <inphorm/instr_format.h>   // inphorm single-source-of-truth listing formatter
#include <inphorm/instr_table.h>    // inphorm::desc / FasmKind for the x86-vs-pseudo split

#include <platphorm/actor_runtime.h>   // actorTrace: which worker filled / drained a compile result
#include <platphorm/fiber_seh.h>       // onPhormFiber: a compile called on a fiber leaves it
#include <platphorm/jit_debug.h>
#include <platphorm/runtime_helpers.h>

#include <transphorm/ast.h>
#include <transphorm/compile_timing.h>
#include <transphorm/diagnostic.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>
#include <transphorm/jit_compiler.h>
#include <transphorm/jit_emit_context.h>
#include <transphorm/jit_emitter_self.h>
#include <transphorm/json_escape.h>
#include <transphorm/keyword_registry.h>   // phorm_compile_keyword
#include <transphorm/lexer.h>
#include <transphorm/module_loader.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kSsaRegalloc
#include <transphorm/phorm_runtime.h>
#include <transphorm/type_checker.h>   // ResolutionRecord, UfcsRecord
#include <transphorm/type_info.h>
#include <transphorm/type_registry.h>      // phorm_compile_type_name

#include <transphorm/cfg/pipeline.h>   // PipelineConfig
#include <transphorm/cfg/transforms/emit_passes.h>
#include <transphorm/cfg/verify.h>

#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>   // compileOffFiber's compile
#include <thread>       // compileOffFiber: a compile called on a fiber runs on a native thread
#include <utility>      // std::move: a compile's thread-local results, back to the caller
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Shared helpers
// ============================================================================

namespace {

void writeU8 (std::vector<uint8_t>& b, uint8_t  v) { b.push_back(v); }
void writeU32(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v));
    b.push_back(static_cast<uint8_t>(v >> 8));
    b.push_back(static_cast<uint8_t>(v >> 16));
    b.push_back(static_cast<uint8_t>(v >> 24));
}

void appendBytes(std::vector<uint8_t>& dst, const std::vector<uint8_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

const char* severityName(DiagnosticSeverity s) {
    switch (s) {
        case DiagnosticSeverity::ERROR:   return "error";
        case DiagnosticSeverity::WARNING: return "warning";
        case DiagnosticSeverity::NOTE:    return "note";
    }
    return "error";
}

void writePosJson(std::ostream& os, int line, int col) {
    os << "{\"line\":" << line << ",\"col\":" << col << "}";
}

} // namespace

// ============================================================================
// Thread-local state — shared across all intrinsics on this thread
// ============================================================================

namespace {

// Snapshot of a Diagnostic owned by this translation unit so the accessors
// can hand out stable pointers (for `message`) after the Runtime that
// produced them has been destroyed at the end of phorm_compile.
struct DiagRecord {
    int32_t severity;   // 0=error, 1=warning, 2=note
    int32_t startLine, startCol, endLine, endCol;
    std::string message;
};

struct TokenRecord {
    int32_t kind;       // Token::Type enum value
    int32_t startLine, startCol, endLine, endCol;
    std::string text;
};

struct CompileState {
    std::vector<uint8_t> blob;       // final binary AST blob (strings + types + ast + resolutions + ufcs)
    std::vector<DiagRecord> diags;
    std::vector<TokenRecord> tokens;
};

thread_local CompileState t_compile;

// Backing storage for phorm_compile_json (legacy JSON path).
thread_local std::string t_compileJson;

// Backing storage for phorm_resolve_module's returned pointer.
thread_local std::string t_resolvedModulePath;

} // namespace

// ============================================================================
// LSP AST writer — self-contained blob format
// ============================================================================
//
// The writer maintains two growing stores:
//   stringsBuf:   { u32 len, utf8 bytes }* packed back-to-back. ISymbols are
//                 dedup'd by pointer; repeats return the cached byte offset.
//   typeRecords:  one byte-buffer per type, in index order. Types are dedup'd
//                 by pointer. The index is reserved (slot pushed) BEFORE
//                 recursive child emission so cycles (e.g. a pointer type
//                 whose base chain loops back) terminate. Each record is
//                 built into its own local buffer so recursive `getTypeId`
//                 calls during emission — which push more records into
//                 `typeRecords` — don't interleave bytes with the current
//                 record's serialization.
//   (ast bytes):  written separately by the caller via Node::serialize with
//                 this context as the AstSerializeContext impl.
//
// `getStringId(sym)` returns a byte offset into stringsBuf. `getTypeId(type)`
// returns a type INDEX (position in typeRecords, which matches the reader's
// position in its decoded TypeRef[] array). UINT32_MAX is the null sentinel
// for both.

namespace {

class LspAstWriter : public AstSerializeContext {
public:
    LspAstWriter() {
        // Hold full ranges for LSP — diagnostics/hover need both start and end.
        includeEndPosition = true;
    }

    std::vector<uint8_t> stringsBuf;
    // Finalized per-type byte buffers, in index order. Concatenating these
    // (prefixed with a count) yields the types section of the blob.
    std::vector<std::vector<uint8_t>> typeRecords;

    // LSP collection — populated by `phorm_compile_with_lsp` and consumed by
    // `noteSerializedNode` to stamp `resolutionsByOrdinal[ordinal] = …` so
    // the parallel array stays in lockstep with the AST node order. Both
    // are empty in the regular compile path; the writer is otherwise
    // identical so blobs with and without LSP collection share the same
    // first three sections.
    const std::unordered_map<const Node*, ResolutionRecord>* resolutionMap = nullptr;
    std::vector<ResolutionRecord> resolutionsByOrdinal;

    void noteSerializedNode(const Node* node) override {
        if (!resolutionMap) return;
        auto it = resolutionMap->find(node);
        if (it != resolutionMap->end()) {
            resolutionsByOrdinal.push_back(it->second);
        } else {
            // Empty record — kind=None — keeps `resolutionsByOrdinal[i]`
            // aligned with `nodes[i]` on the Phorm side.
            ResolutionRecord empty;
            empty.node = node;
            empty.kind = static_cast<int>(ResolutionKind::None);
            resolutionsByOrdinal.push_back(empty);
        }
    }

    // Emit the resolutions section: { u32 count, Resolution×count }.
    // Each Resolution: u32 kind | u32 declModule_off | u32 typeName_off.
    // Phorm-side reader (deserialize_ast_blob) pushes `resolutions[i]`
    // alongside `nodes[i]` so they stay parallel.
    void buildResolutionsSection(std::vector<uint8_t>& out) {
        writeU32(out, static_cast<uint32_t>(resolutionsByOrdinal.size()));
        for (const auto& r : resolutionsByOrdinal) {
            writeU32(out, static_cast<uint32_t>(r.kind));
            writeU32(out, getStringId(r.declModule));
            writeU32(out, getStringId(r.typeName));
        }
    }

    // Emit the UFCS section: { u32 count, Ufcs×count }.
    // Each Ufcs: u32 firstParamType_idx | u32 funcName_off | u32 declModule_off.
    void buildUfcsSection(std::vector<uint8_t>& out,
                          const std::vector<UfcsRecord>& ufcs) {
        writeU32(out, static_cast<uint32_t>(ufcs.size()));
        for (const auto& u : ufcs) {
            writeU32(out, u.firstParamType ? getTypeId(u.firstParamType) : UINT32_MAX);
            writeU32(out, getStringId(u.funcName));
            writeU32(out, getStringId(u.declModule));
        }
    }

    uint32_t getStringId(ISymbol sym) override {
        if (sym.empty()) return UINT32_MAX;
        auto it = stringOffsets_.find(sym);
        if (it != stringOffsets_.end()) return it->second;
        uint32_t off = static_cast<uint32_t>(stringsBuf.size());
        const char* s = sym.c_str();
        uint32_t len = static_cast<uint32_t>(std::strlen(s));
        writeU32(stringsBuf, len);
        stringsBuf.insert(stringsBuf.end(), s, s + len);
        stringOffsets_[sym] = off;
        return off;
    }

    uint32_t getTypeId(TypeInfo::ConstPointer type) override {
        if (!type) return UINT32_MAX;
        auto it = typeIndices_.find(type);
        if (it != typeIndices_.end()) return it->second;
        // Reserve the slot BEFORE emitting so recursive getTypeId calls see
        // this type's index and terminate. Recursion pushes new records
        // ahead of this one finishing, each in its own local buffer, so
        // bytes of different records never interleave.
        uint32_t idx = static_cast<uint32_t>(typeRecords.size());
        typeIndices_[type] = idx;
        typeRecords.emplace_back();
        std::vector<uint8_t> buf;
        emitTypeRecord(type, buf);
        typeRecords[idx] = std::move(buf);
        return idx;
    }

private:
    std::unordered_map<ISymbol, uint32_t> stringOffsets_;
    std::unordered_map<TypeInfo::ConstPointer, uint32_t> typeIndices_;

    // Type record layout (little-endian, packed):
    //   u8  kind          — TypeInfo::Kind enum
    //   u32 name_off      — offset into strings_buf
    //   u32 module_off    — defining module name, or UINT32_MAX
    //   u32 base_idx      — index into types[], or UINT32_MAX
    //   u32 size
    //   u32 alignment
    //   u8  tag_size      — enums only; 0 otherwise
    //   u32 field_count
    //   FieldRecord[] fields:
    //     u32 name_off    — UINT32_MAX for function-ptr/lambda/closure "slots"
    //     u32 type_idx    — index into types[]
    //     u32 offset      — byte offset in struct; variant tag value in enum; 0 for callable slots
    void emitTypeRecord(TypeInfo::ConstPointer type, std::vector<uint8_t>& buf) {
        writeU8 (buf, static_cast<uint8_t>(type->kind));
        writeU32(buf, getStringId(type->name));
        writeU32(buf, getStringId(type->module));
        writeU32(buf, type->base ? getTypeId(type->base) : UINT32_MAX);
        writeU32(buf, static_cast<uint32_t>(type->size));
        writeU32(buf, static_cast<uint32_t>(type->alignment));
        writeU8 (buf, static_cast<uint8_t>(type->tagBytes()));

        using K = TypeInfo::Kind;
        K k = type->kind;

        if (k == K::STRUCT || k == K::ENUM) {
            writeU32(buf, static_cast<uint32_t>(type->fields.size()));
            for (size_t i = 0; i < type->fields.size(); ++i) {
                writeU32(buf, getStringId(type->fields.names[i]));
                writeU32(buf, type->fields.types[i]
                                        ? getTypeId(type->fields.types[i])
                                        : UINT32_MAX);
                writeU32(buf, static_cast<uint32_t>(type->fields.offsets[i]));
            }
        } else if (k == K::FUNCTION_PTR || k == K::LAMBDA || k == K::CLOSURE) {
            // fields.types is [return, param1, param2, ...]
            uint32_t fc = static_cast<uint32_t>(type->fields.types.size());
            writeU32(buf, fc);
            for (size_t i = 0; i < fc; ++i) {
                writeU32(buf, UINT32_MAX);  // no name for callable slots
                writeU32(buf, type->fields.types[i]
                                        ? getTypeId(type->fields.types[i])
                                        : UINT32_MAX);
                writeU32(buf, 0);
            }
        } else {
            // POINTER, RVALUEREF, BUFFER, COROUTINE, GENERATOR, ACTOR, CONST_,
            // PRIMITIVE, TYPE_PARAM, SCOPED_TYPE_ALIAS — structural info comes
            // from the base/name alone.
            writeU32(buf, 0);
        }
    }
};

} // namespace

// ============================================================================
// phorm_compile — binary blob path
// ============================================================================
//
// One pass of lex + parse + typecheck. On exit, thread-local state holds:
//   t_compile.blob    — self-contained AST blob (empty if no AST produced)
//   t_compile.diags   — all diagnostics from the compile
//   t_compile.tokens  — a fresh lex of the source (one pass, separate from the
//                       parser's internal lexing — the parser doesn't retain
//                       its tokens for reuse here)
//
// Returns the blob size as a quick indicator; callers typically ignore the
// return and drain state through the accessors.

// Runs `parseAndCheck`, recording an exception as a diagnostic on `rt` rather
// than propagating it: lexer-level errors (unterminated string, invalid escape)
// and unrecovered parser panics throw, and an editor must get an answer back.
// Returns whether it threw.
template <typename ParseAndCheck>
static bool diagnoseThrow(Runtime& rt, ParseAndCheck&& parseAndCheck) {
    try {
        parseAndCheck();
        return false;
    } catch (const std::exception& e) {
        rt.diag.error(Strng(e.what()), SourceLocation{}, "");
    } catch (...) {
        rt.diag.error(Strng("internal compiler error"), SourceLocation{}, "");
    }
    return true;
}

// Shared body for `phorm_compile` and `phorm_compile_with_lsp`. When
// `collectLsp` is true, the typechecker is given resolution + UFCS sinks
// and the writer appends the two extra blob sections; otherwise the new
// sections are emitted as zero-length so the blob format stays uniform
// (5 sections always, last two empty in the regular path). Regular-path
// overhead beyond unchanged behavior: one virtual call per node serialized
// (default no-op `noteSerializedNode`) and 8 trailing bytes in the blob.
// `path` (empty for a buffer with no file) names the file the source is: its directory goes on the
// module path, as a run of the file puts it, and diagnostics name it.
static size_t compileImpl(const char* source, size_t len, bool collectLsp,
                          const char* moduleName, size_t moduleNameLen, const std::string& path);

// Runs `compile` -- a compile, whose exceptions the compiler throws and catches itself (the
// generic-name prescan's, a lexing error diagnoseThrow turns into a diagnostic) -- where those
// handlers run. On an actor's or a coroutine's fiber none does: fiber_seh's Mechanism B ends the
// fiber at the first C++ throw, so the LSP's document actor died compiling `string.phorm`. There
// it runs on a native thread, the fiber waiting for it, with a stack sized for a compile; `compile`
// carries what it left in that thread's thread-locals back through its own captures. Anywhere else
// (the main thread, comptime) it runs in place.
static void compileOffFiber(const std::function<void()>& compile) {
    if (!fiber_seh::onPhormFiber()) {
        compile();
        return;
    }
    std::exception_ptr failure;
    std::thread worker([&] {
        try {
            compile();
        } catch (...) {
            failure = std::current_exception();
        }
    });
    worker.join();
    if (failure) std::rethrow_exception(failure);
}

// compileImpl through compileOffFiber, its pools (t_compile) handed to the caller's thread.
static size_t compileInPools(const char* source, size_t len, bool collectLsp,
                             const char* moduleName, size_t moduleNameLen, const std::string& path) {
    size_t blobSize = 0;
    CompileState produced;
    compileOffFiber([&] {
        blobSize = compileImpl(source, len, collectLsp, moduleName, moduleNameLen, path);
        produced = std::move(t_compile);
    });
    t_compile = std::move(produced);
    return blobSize;
}

extern "C" size_t phorm_compile(const char* source, size_t len) {
    return compileInPools(source, len, /*collectLsp=*/false, nullptr, 0, "");
}

extern "C" size_t phorm_compile_at(const char* source, size_t len, const char* path, size_t pathLen) {
    return compileInPools(source, len, /*collectLsp=*/false, nullptr, 0,
                          path ? std::string(path, pathLen) : std::string());
}

extern "C" size_t phorm_compile_with_lsp(const char* source, size_t len,
                                          const char* moduleName, size_t moduleNameLen) {
    return compileInPools(source, len, /*collectLsp=*/true, moduleName, moduleNameLen, "");
}

static size_t compileImpl(const char* source, size_t len, bool collectLsp,
                          const char* moduleName, size_t moduleNameLen, const std::string& path) {
    t_compile.blob.clear();
    t_compile.diags.clear();
    t_compile.tokens.clear();

    if (!source) return 0;
    Strng src(source, len);

    // If the caller named the module the source IS, intern that name and
    // pass it to the parser so this source's decls are stamped with that
    // module as their provenance (cross-module goto-def / hover match on
    // it). An editing buffer passes no name and its decls stay script-local.
    ISymbol moduleSym{};
    if (moduleName && moduleNameLen > 0) {
        moduleSym = ISymbol::intern(moduleName, moduleNameLen);
    }

    // Declared before `rt` so it closes after it. A caller that compiles repeatedly keeps
    // the store warm by holding its own session (compiler.phorm's CompileSession).
    CompileSession session;
    Runtime rt;
    std::unique_ptr<Program> program;
    // LSP collectors live for the duration of typecheck. When `collectLsp`
    // is false they stay nullptr and the typechecker takes the fast path.
    std::vector<ResolutionRecord> resRecs;
    std::vector<UfcsRecord>        ufcsRecs;
    auto* resSink  = collectLsp ? &resRecs  : nullptr;
    auto* ufcsSink = collectLsp ? &ufcsRecs : nullptr;
    // The search paths are process-wide (thread-local) and a Runtime leaves them as it found
    // them set; the file's directory added below is this compile's alone, so it comes off again
    // when the compile is done. Left on, each compile_at saw every earlier file's directory: a
    // tool compiling the tree file by file found `dd` ambiguous once it had compiled a file
    // beside a second dd.phorm.
    const size_t searchMark = ModuleLoader::searchPathMark();
    // A throw leaves whatever partial state we already have.
    const bool parseThrew = diagnoseThrow(rt, [&] {
        // Load the buffer's own import DAG into the store BEFORE parse/typecheck,
        // exactly as Runtime::run does. parse() drives no module loading; without
        // this the source's `import string;` (etc.) is parsed but the module's
        // types never register, so every use of an imported type is flagged
        // "unknown type".
        ModuleLoader::startCompile();
        if (!path.empty()) {
            rt.sourcePath = std::filesystem::absolute(path);
            rt.addModuleSearchPath(rt.sourcePath.parent_path());
        }
        rt.precompileImports(std::string(src.c_str()));
        program = rt.parse(src, path.empty() ? "<input>" : path.c_str(), moduleSym);
        if (program) {
            if (collectLsp) {
                rt.typeCheck(*program, resSink, ufcsSink);
            } else {
                rt.typeCheck(*program);
            }
        }
    });
    ModuleLoader::restoreSearchPaths(searchMark);

    // --- Collect diagnostics ---
    // Diagnostics fired against synthetic buffers (e.g. `#insert` expansions)
    // carry positions in a buffer the editor doesn't have. Walk each
    // location's origin chain back to a sourceId=0 anchor so the editor
    // squiggle lands on the user's code (typically the `#insert` directive
    // site). When we remap, prefix the message with the synthetic buffer
    // name so the user can still see which expansion produced the error.
    for (const auto& d : rt.diag.all()) {
        DiagRecord rec;
        switch (d.severity) {
            case DiagnosticSeverity::ERROR:   rec.severity = 0; break;
            case DiagnosticSeverity::WARNING: rec.severity = 1; break;
            case DiagnosticSeverity::NOTE:    rec.severity = 2; break;
        }
        SourceLocation loc = d.location;
        std::string ctx;
        if (loc.sourceId != 0) {
            // Capture the innermost buffer name for the message prefix.
            Strng innerName = rt.diag.sourceName(loc.sourceId);
            if (!innerName.empty()) ctx = std::string(" (in ") + innerName.c_str() + ")";
            // Walk to the first ancestor in the user's main file.
            int hops = 0;
            while (loc.sourceId != 0 && hops < 16) {
                SourceLocation origin = rt.diag.sourceOrigin(loc.sourceId);
                if (origin.startLine == 0) break;       // no anchor; bail
                loc = origin;
                ++hops;
            }
            if (loc.sourceId != 0) {
                // No anchor reached source 0 — skip rather than emit a
                // location the editor can't render. This shouldn't happen
                // in normal flow but is the safe fallback.
                continue;
            }
        }
        rec.startLine = loc.startLine;
        rec.startCol  = loc.startColumn;
        rec.endLine   = loc.endLine;
        rec.endCol    = loc.endColumn;
        rec.message   = (Strng(d.message.c_str()) + ctx.c_str()).c_str();
        t_compile.diags.push_back(std::move(rec));
    }

    // --- Collect tokens via a fresh lex ---
    // Run a fresh Lexer over the same source to enumerate tokens for the LSP.
    // The parser consumes tokens from its own lexer and does not retain them,
    // so we do a separate pass here — cheap compared to parse+typecheck.
    //
    // Skip when the parse pass already threw — the source is malformed at
    // the lexer level (unterminated string, invalid escape, etc.), so a
    // fresh lex would just hit the same exception. The diagnostic is
    // already recorded.
    //
    // `nextToken` can still throw even when parse succeeded if the lexer
    // sees something the parser skipped over (rare). Catch and stop.
    if (!parseThrew) try {
        // sourceId = 0: tokens here flow into TokenRecord for LSP, never into
        // a DiagnosticEngine, so the value is unused.
        Lexer lex(src, rt.ctx, 0);
        for (;;) {
            Token tok = lex.nextToken();
            if (tok.type == Token::Type::END_OF_FILE) break;
            TokenRecord rec;
            rec.kind = static_cast<int32_t>(tok.type);
            rec.startLine = tok.line;
            rec.startCol  = tok.column;
            // The Lexer only tracks the start position. Approximate the end
            // as start + lexeme length on the same line. Multi-line tokens
            // (e.g. block strings) aren't tracked by the existing lexer, so
            // this is a best-effort approximation.
            const char* tstr = tok.lexeme.c_str();
            int tlen = tstr ? static_cast<int>(std::strlen(tstr)) : 0;
            rec.endLine = tok.line;
            rec.endCol  = tok.column + tlen;
            rec.text    = tstr ? tstr : "";
            t_compile.tokens.push_back(std::move(rec));
            if (tok.type == Token::Type::ERROR_) break;
        }
    } catch (...) {
        // Swallow — the parse pass above already recorded the real error.
    }

    // --- Serialize AST to binary blob ---
    if (program) {
        LspAstWriter ctx;
        std::vector<uint8_t> astBuf;

        // Build the Node*→ResolutionRecord lookup map for the writer's
        // `noteSerializedNode` hook. `resolutionsByOrdinal` stays empty in
        // the non-LSP path because `resolutionMap` is null.
        std::unordered_map<const Node*, ResolutionRecord> resMap;
        if (collectLsp) {
            resMap.reserve(resRecs.size());
            for (auto& r : resRecs) resMap.emplace(r.node, std::move(r));
            ctx.resolutionMap = &resMap;
        }

        // The Program header is simply a u32 statement count followed by the
        // serialized statements. Node::serialize already covers per-node
        // position + kind-specific fields (with endLine/endCol because
        // includeEndPosition is true on this context).
        //
        // Filter top-level statements that came from a synthetic buffer
        // (sourceId != 0, typically `#insert` expansions). Those nodes have
        // positions in a buffer the editor doesn't have, so emitting them
        // would point the LSP at coordinates the user can't navigate to.
        // The filtering only affects top-level decls; sub-expressions
        // inside a sourceId=0 stmt — including any non-zero sourceId
        // descendants — still serialize because Node::serialize recurses
        // into them. In practice such mixed parents only arise via
        // future-only paths (e.g. statement-level #insert), so this filter
        // alone keeps the LSP coherent for the supported top-level case.
        uint32_t emittedCount = 0;
        for (const auto& stmt : program->statements) {
            if (!stmt) continue;
            if (stmt->sourceId != 0) continue;
            ++emittedCount;
        }
        writeU32(astBuf, emittedCount);
        for (const auto& stmt : program->statements) {
            if (!stmt) continue;
            if (stmt->sourceId != 0) continue;
            stmt->serialize(astBuf, ctx);
        }

        // Build the types section as {u32 count, record_bytes×count}. The
        // reader walks this linearly, assigning each record to its position
        // in a TypeRef[] array (so index refs inside records are direct
        // array indices — no map, no offset-to-index resolution needed).
        std::vector<uint8_t> typesSection;
        writeU32(typesSection, static_cast<uint32_t>(ctx.typeRecords.size()));
        for (const auto& rec : ctx.typeRecords) {
            typesSection.insert(typesSection.end(), rec.begin(), rec.end());
        }

        // LSP-only sections (always emitted; empty for the regular path so
        // the blob format stays uniform). Resolutions are length-aligned
        // with the AST node count; UFCS is a flat candidate list.
        std::vector<uint8_t> resolutionsSection;
        std::vector<uint8_t> ufcsSection;
        ctx.buildResolutionsSection(resolutionsSection);
        ctx.buildUfcsSection(ufcsSection, ufcsRecs);

        // Assemble final self-contained blob:
        //   strings | types | ast | resolutions | ufcs
        auto& out = t_compile.blob;
        writeU32(out, static_cast<uint32_t>(ctx.stringsBuf.size()));
        appendBytes(out, ctx.stringsBuf);
        writeU32(out, static_cast<uint32_t>(typesSection.size()));
        appendBytes(out, typesSection);
        writeU32(out, static_cast<uint32_t>(astBuf.size()));
        appendBytes(out, astBuf);
        writeU32(out, static_cast<uint32_t>(resolutionsSection.size()));
        appendBytes(out, resolutionsSection);
        writeU32(out, static_cast<uint32_t>(ufcsSection.size()));
        appendBytes(out, ufcsSection);
    }

    actorTrace("COMPILE_RESULT blob=%zu diags=%zu", t_compile.blob.size(), t_compile.diags.size());
    return t_compile.blob.size();
}

extern "C" const uint8_t* phorm_compile_ast_data() {
    actorTrace("COMPILE_DRAIN ast_data blob=%zu", t_compile.blob.size());
    return t_compile.blob.empty() ? nullptr : t_compile.blob.data();
}

extern "C" size_t phorm_compile_ast_size() {
    return t_compile.blob.size();
}

// ---- Diagnostic accessors ----

extern "C" size_t phorm_compile_diag_count() {
    return t_compile.diags.size();
}
extern "C" int32_t phorm_compile_diag_severity(size_t i) {
    return (i < t_compile.diags.size()) ? t_compile.diags[i].severity : 0;
}
extern "C" int32_t phorm_compile_diag_start_line(size_t i) {
    return (i < t_compile.diags.size()) ? t_compile.diags[i].startLine : 0;
}
extern "C" int32_t phorm_compile_diag_start_col(size_t i) {
    return (i < t_compile.diags.size()) ? t_compile.diags[i].startCol : 0;
}
extern "C" int32_t phorm_compile_diag_end_line(size_t i) {
    return (i < t_compile.diags.size()) ? t_compile.diags[i].endLine : 0;
}
extern "C" int32_t phorm_compile_diag_end_col(size_t i) {
    return (i < t_compile.diags.size()) ? t_compile.diags[i].endCol : 0;
}
extern "C" const char* phorm_compile_diag_message(size_t i) {
    return (i < t_compile.diags.size()) ? t_compile.diags[i].message.c_str() : "";
}

// ---- Token accessors ----

extern "C" size_t phorm_compile_token_count() {
    return t_compile.tokens.size();
}
extern "C" int32_t phorm_compile_token_kind(size_t i) {
    return (i < t_compile.tokens.size()) ? t_compile.tokens[i].kind : 0;
}
extern "C" int32_t phorm_compile_token_start_line(size_t i) {
    return (i < t_compile.tokens.size()) ? t_compile.tokens[i].startLine : 0;
}
extern "C" int32_t phorm_compile_token_start_col(size_t i) {
    return (i < t_compile.tokens.size()) ? t_compile.tokens[i].startCol : 0;
}
extern "C" int32_t phorm_compile_token_end_line(size_t i) {
    return (i < t_compile.tokens.size()) ? t_compile.tokens[i].endLine : 0;
}
extern "C" int32_t phorm_compile_token_end_col(size_t i) {
    return (i < t_compile.tokens.size()) ? t_compile.tokens[i].endCol : 0;
}
extern "C" const char* phorm_compile_token_text(size_t i) {
    return (i < t_compile.tokens.size()) ? t_compile.tokens[i].text.c_str() : "";
}

// ---- The language's words ----

extern "C" size_t phorm_compile_keyword_count() {
    return KeywordRegistry::all().size();
}
extern "C" const char* phorm_compile_keyword(size_t i) {
    const std::vector<ISymbol>& kws = KeywordRegistry::all();
    return i < kws.size() ? kws[i].c_str() : "";
}
extern "C" size_t phorm_compile_contextual_count() {
    return KeywordRegistry::contextual().size();
}
extern "C" const char* phorm_compile_contextual(size_t i) {
    const std::vector<ISymbol>& words = KeywordRegistry::contextual();
    return i < words.size() ? words[i].c_str() : "";
}
extern "C" size_t phorm_compile_type_name_count() {
    return TypeRegistry::primitiveTypeNames().size();
}
extern "C" const char* phorm_compile_type_name(size_t i) {
    const std::vector<ISymbol>& names = TypeRegistry::primitiveTypeNames();
    return i < names.size() ? names[i].c_str() : "";
}

// ============================================================================
// phorm_resolve_module
// ============================================================================

extern "C" const char* phorm_resolve_module(const char* moduleName) {
    if (!moduleName) {
        t_resolvedModulePath.clear();
        return nullptr;
    }
    // A running program calls this from any thread (an actor worker, a spawned thread),
    // and the search paths are per-thread.
    Runtime::ensureDefaultSearchPaths();
    ISymbol sym = ISymbol::intern(moduleName);
    auto path = ModuleLoader::findSource(sym, {});
    actorTrace("RESOLVE_MODULE %s -> %s", moduleName, path.empty() ? "<not found>" : path.string().c_str());
    if (path.empty()) {
        t_resolvedModulePath.clear();
        return nullptr;
    }
    t_resolvedModulePath = path.string();
    return t_resolvedModulePath.c_str();
}

// ============================================================================
// phorm_compile_json — legacy JSON-producing compile
// ============================================================================

namespace {

void writeDiagnosticsJson(std::ostream& os, const DiagnosticEngine& diag) {
    os << "\"diagnostics\":[";
    bool first = true;
    for (const auto& d : diag.all()) {
        if (!first) os << ',';
        first = false;
        os << "{\"severity\":\"" << severityName(d.severity) << "\"";
        os << ",\"start\":"; writePosJson(os, d.location.startLine, d.location.startColumn);
        os << ",\"end\":";   writePosJson(os, d.location.endLine,   d.location.endColumn);
        os << ",\"message\":"; writeJsonString(os, d.message.c_str());
        if (!d.suggestion.empty()) {
            os << ",\"suggestion\":"; writeJsonString(os, d.suggestion.c_str());
        }
        os << '}';
    }
    os << ']';
}

void writeTokensJson(std::ostream& os, const Strng& source, CompileContext& ctx) {
    os << "\"tokens\":[";
    // sourceId = 0: tokens here are emitted as JSON for LSP, never feed Diag.
    Lexer lex(source, ctx, 0);
    bool first = true;
    for (;;) {
        Token tok = lex.nextToken();
        if (tok.type == Token::Type::END_OF_FILE) break;
        if (!first) os << ',';
        first = false;
        os << "{\"kind\":\"" << Lexer::typeToString(tok.type) << "\"";
        os << ",\"text\":"; writeJsonString(os, tok.lexeme.c_str());
        os << ",\"start\":"; writePosJson(os, tok.line, tok.column);
        int endCol = tok.column + static_cast<int>(std::string(tok.lexeme.c_str()).size());
        os << ",\"end\":"; writePosJson(os, tok.line, endCol);
        os << '}';
        if (tok.type == Token::Type::ERROR_) break;
    }
    os << ']';
}

} // namespace

static std::string compileJson(const char* source, size_t len) {
    std::ostringstream os;

    if (!source) return "{\"diagnostics\":[],\"tokens\":[],\"ast\":null}";

    CompileSession session;   // before `rt`, so it closes after it
    Runtime rt;
    Strng src(source, len);

    auto program = rt.parse(src, "<input>", ISymbol{});
    if (program) rt.typeCheck(*program);

    os << '{';
    writeDiagnosticsJson(os, rt.diag);
    os << ',';
    writeTokensJson(os, src, rt.ctx);
    os << ",\"ast\":";
    if (program) {
        program->toJson(os);
    } else {
        os << "null";
    }
    os << '}';
    return os.str();
}

extern "C" const char* phorm_compile_json(const char* source, size_t len) {
    std::string json;
    compileOffFiber([&] { json = compileJson(source, len); });
    t_compileJson = std::move(json);
    return t_compileJson.c_str();
}

// ============================================================================
// Compile-and-report intrinsics (the verifier lab)
// ============================================================================
//
// A program's CODE is not dumped here: `phorm --flag dump-code=...` prints it from the
// compile a run does, which an in-process replica could only approximate.

namespace {

// Allocate a plain `phorm_alloc`'d, NUL-terminated `char*` of `s`.
// The Phorm-side `adopt` (scripts/modules/string.phorm) takes RAII
// ownership and frees this buffer when the resulting string is
// destroyed — C++ stays string-agnostic, no string-module-internal layout
// here.
const char* allocAdoptableBuf(const std::string& s) {
    size_t n = s.size();
    void* block = phorm_alloc(n + 1);
    if (!block) return nullptr;
    auto* data = static_cast<char*>(block);
    std::memcpy(data, s.data(), n);
    data[n] = '\0';
    return data;
}

// Format the diagnostic list as the body of an "ERROR:\n…" return blob.
// Used for both the parse/typecheck failure path and the IR-gen failure
// path so the caller always sees a uniform shape.
std::string formatDiagnosticsAsError(const DiagnosticEngine& diag,
                                     const char* extra = nullptr) {
    std::ostringstream err;
    err << "ERROR:\n";
    for (const auto& d : diag.all()) {
        if (d.severity != DiagnosticSeverity::ERROR) continue;
        err << "  " << d.message.c_str()
            << " (line " << d.location.startLine
            << ":" << d.location.startColumn << ")\n";
    }
    if (extra) err << "  " << extra << "\n";
    return err.str();
}

}  // anonymous namespace

// Compile `source` end-to-end at the production opt level with the
// PHORM_VERIFY invariant checks active, and return a structured report of
// any violations ("VERIFY OK\n" when clean). This is the intrinsic the
// Phorm-hosted lab drives — the checks run in-pipeline (see
// cfg/pipeline.cpp) and collect into phorm_verify; we read the result here.
// `phase` mirrors the dump intrinsics: phase < 0 is the production "-O2"
// path (IRGen lowers at O2 — rotation etc. — and the CFG pipeline runs the
// O2 config), so the verifier sees the SAME allocation as the real `-O2`
// binary. A phase >= 0 keeps IRGen at the runtime default and runs the
// pipeline up to that phase (progressive). Without the O2 IRGen the verifier
// would miss -O2-only miscompiles.
extern "C" const char* phorm_compile_verify(const char* source, size_t len, int phase) {
    if (!source) return allocAdoptableBuf("ERROR:\nnull source\n");
    Strng src(source, len);

    phorm_verify::begin();
    CompileSession session;   // before `rt`, so it closes after it
    Runtime rt;
    std::unique_ptr<Program> program;
    const bool parseThrew = diagnoseThrow(rt, [&] {
        program = rt.parse(src, "<verify-input>", ISymbol{});
        if (program) rt.typeCheck(*program);
    });

    if (!program || rt.diag.hasErrors()) {
        phorm_verify::end();
        return allocAdoptableBuf(formatDiagnosticsAsError(rt.diag,
            parseThrew ? "(parser threw)" : nullptr));
    }

    auto ir = (phase < 0) ? rt.generateIR(*program, OptLevel::O2)
                          : rt.generateIR(*program, OptLevel::O1);
    if (!ir) {
        phorm_verify::end();
        return allocAdoptableBuf(formatDiagnosticsAsError(rt.diag,
            "IR generation returned null"));
    }

    rt.runPipeline(*ir, phase < 0 ? optLevelToConfig(OptLevel::O2) : phaseLadderConfig(phase));
    std::string report = phorm_verify::formatReport();
    phorm_verify::end();
    return allocAdoptableBuf(report);
}

// Print the cumulative pipeline-timing breakdown (Parse/TypeCheck/IRGen/CFG/
// JIT/Execute) accumulated across every Runtime run so far. Used by
// compiler.phorm's `print_timings()` to profile module compilation.
extern "C" void phorm_print_timings() {
    Runtime::printTimings();
}

// Zero the cumulative timing counters so a subsequent compile can be timed
// in isolation. Pair with print_timings() to attribute a single module's
// compile cost: reset_timings(); compile(src); print_timings().
extern "C" void phorm_reset_timings() {
    compile_timing::reset();
}

// A Phorm-held CompileSession (compiler.phorm), so a program that compiles repeatedly
// keeps the module store warm between its compile() calls instead of rebuilding it
// each time. The handle is an owned CompileSession*; closing null is a no-op, since a
// moved-from Phorm value drops a null handle.
extern "C" uint8_t* phorm_compile_session_open() {
    return reinterpret_cast<uint8_t*>(new CompileSession());
}

extern "C" void phorm_compile_session_close(uint8_t* handle) {
    delete reinterpret_cast<CompileSession*>(handle);
}
