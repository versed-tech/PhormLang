#pragma once

// =============================================================================
// Macro kernel -- comptime syntax arena
// =============================================================================
// A thin owning vector of Syntax entries keyed by integer handle. The
// macro kernel's irreducible storage: QUOTE_EXPR templates are registered
// here at type-check, __syn_instantiate clones-and-fills new entries from
// existing ones at comptime, and GRAFT_DIRECTIVE looks bodies back up by
// handle for splice.
//
// Entries come in two shapes:
//   - **Node entry**: owns a `unique_ptr<Node>` template
//     or a single lifted-literal node. `__syn_*_lit` and `__syn_instantiate`
//     register these.
//   - **List entry**: owns a `vector<int>` of child handles, each a
//     Syntax in its own right. `__syn_list_lit` registers these; they back
//     `$@xs` list splices, where the list of handles expands inline at
//     the parent of a SPLICE_LIST_EXPR placeholder.
//
// The arena lives on the TypeChecker (registration happens during
// type-check; the arena dies with the type-checker so Syntax handles can
// never outlive their compile — the COMPTIME_ONLY trait on `Syntax`
// enforces the same at the type-system level).
//
// The thread-local pointer below is set by TypeChecker before invoking
// the comptime evaluator (evaluateRunBlock / evaluateSyntaxSource path)
// and cleared after, so the comptime intrinsic handlers in
// interpreter_intrinsics.cpp can reach the arena without threading a
// reference through the Interpreter's intrinsic handler signature
// (`void(Interpreter::*)(ExecutionContext&, Instruction&)`, which has
// no extra slot). Single-threaded comptime evaluation makes the
// thread_local safe — concurrent compiles would each get their own
// pointer.

#include <transphorm/ast.h>
#include <transphorm/source_location.h>

#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class SyntaxArena {
public:
    struct Entry {
        // Exactly one of these is non-empty per entry:
        //   - `node` set ⇒ Node entry (template or single lifted literal)
        //   - `listHandles` set -> List entry (a $@ payload). `isList`
        //     also flags this so a zero-element list is still recognized
        //     as a list (the empty-`vector<int>` case otherwise looks
        //     identical to "nothing here").
        std::unique_ptr<Node> node;
        std::vector<int> listHandles;
        bool isList = false;
    };

    // Register a (cloned, owned) template node and return its handle.
    int registerNode(std::unique_ptr<Node> n) {
        Entry e;
        e.node = std::move(n);
        e.isList = false;
        entries_.push_back(std::move(e));
        return static_cast<int>(entries_.size() - 1);
    }

    // Register a list of child handles (an `$@xs` payload) and return its
    // handle. Each child handle should itself be a valid Node entry in
    // this arena (list-of-list is unsupported; the macro kernel does not
    // need it).
    int registerList(std::vector<int> handles) {
        Entry e;
        e.listHandles = std::move(handles);
        e.isList = true;
        entries_.push_back(std::move(e));
        return static_cast<int>(entries_.size() - 1);
    }

    // Non-owning entry lookup; returns nullptr on out-of-range.
    const Entry* entry(int handle) const {
        if (handle < 0 || handle >= static_cast<int>(entries_.size())) return nullptr;
        return &entries_[static_cast<size_t>(handle)];
    }

    // Non-owning Node lookup; returns nullptr on out-of-range, null entry,
    // or list entries.
    Node* lookup(int handle) const {
        const Entry* e = entry(handle);
        return (e && !e->isList) ? e->node.get() : nullptr;
    }

    // Clone the template referenced by handle. nullptr on invalid handle
    // or list entry (callers expecting a single Node must check `entry()`
    // first if list handles are possible at the call site).
    std::unique_ptr<Node> cloneTemplate(int handle) const {
        Node* p = lookup(handle);
        return p ? p->clone() : nullptr;
    }

    size_t size() const { return entries_.size(); }
    bool empty() const { return entries_.empty(); }

    // gensym uniqueness counter. Each call returns a fresh integer,
    // monotonic for the arena's lifetime. The arena dies with the
    // TypeChecker, so IDs reset between compiles (matches the per-compile
    // freshness gensym promises). Names of the form `prefix$N` use `$` —
    // structurally unreachable from user source (the lexer cannot emit
    // an IDENT containing `$`), so collisions are impossible by
    // construction.
    int nextGensymId() { return ++gensymCounter_; }

private:
    // std::deque, NOT std::vector: entry() hands out raw `Entry*` /
    // `listHandles&` into this container, and a re-entrant registerNode /
    // registerList (a `#`-splice parse or a `$@` list-build during a QUOTE
    // fill-gather) grows it mid-walk. A vector reallocates on growth and
    // dangles the held pointer -> the outer f-string instantiation is
    // skipped and the cook returns its last fragment (an intermittent
    // `Undefined variable '__fs'`). deque never invalidates element
    // references on push_back, and handles are indices so `[]` still works.
    std::deque<Entry> entries_;
    int gensymCounter_ = 0;
};

// Thread-local pointer to the arena active for the current comptime
// evaluation. TypeChecker sets this around evaluateSyntaxSource /
// evaluateRunBlock callouts; comptime intrinsics dereference it. nullptr
// when no comptime evaluation is in progress.
extern thread_local SyntaxArena* g_comptimeSyntaxArena;

// Thread-local handle of the decorated decl during a decorator
// expansion's comptime eval. TypeChecker sets this around the
// synthesized `decoratorExpr(__decoratee())` evaluation; the
// `__decoratee` intrinsic reads it. -1 when no decorator expansion
// is in progress.
extern thread_local int g_currentDecoratee;

// Thread-local "expected type" at the current comptime macro splice
// site. TypeChecker sets this around `evaluateSyntaxOperand` when an
// expression-context GRAFT_DIRECTIVE has a known expected type (the
// `expectedType` parameter that flows through `checkExpr`). The
// `expected_type()` intrinsic reads it. nullptr when there is no
// surrounding context type (top-level statement splice, decorator
// expansion on a decl, etc.).
extern thread_local TypeInfo::ConstPointer g_comptimeExpectedType;

// =============================================================================
// TemplateStore — process-global template store for quote bodies.
// =============================================================================
//
// QUOTE_EXPR templates need handles that are stable across compiles AND
// across process boundaries (pmod load from disk into a fresh phorm.exe
// run). The per-compile SyntaxArena above can't deliver that — it dies
// with its TypeChecker, so a cross-module handler whose IR bakes in a
// per-compile arena index points at garbage by the time the handler is
// INVOKED at a use-site compile. Templates are essentially compile-time
// constants (immutable AST snippets), so a process-wide CONTENT-HASH-
// keyed store is the natural home: register at IRGen-emit time, bake
// the body's content hash into the IR, look up by hash at runtime.
// Content-hash keying means the hash is stable across processes (no
// remap on pmod load) — at module-load the loader walks deserialized
// function bodies for QUOTE_EXPRs and registers each; idempotent on
// same-content registrations.
//
// Lifetime is the process, longer than any compile's registries, so an entry holds no
// TypeInfo pointer: a body is stored as a quote image (encodeQuoteImage), bytes naming
// every type by (name, module), and each compile decodes it into its own registries.
// Entries leak; size is bounded by the unique quote-bodies across all loaded modules.

struct CompileContext;   // compile_context.h -- a compile's registries and its decoded quote bodies

class TemplateStore {
public:
    static TemplateStore& global();
    // Compute the body's content hash, register `(hash, body)` if not
    // already present, return the hash. The body is cloned and stripped
    // (Node::stripTypeInfo) before hashing and encoding, so the caller's
    // tree is untouched. Idempotent: identical-content bodies registered
    // twice produce the same hash and the second registration is a no-op.
    uint64_t registerTemplate(const Node& body);
    // The body registered under `hash`, with `ctx`'s types: decoded the first time this
    // compile asks (into ctx.quoteBodies), that compile's copy after. Null for a hash
    // never registered.
    const Node* lookup(uint64_t hash, CompileContext& ctx) const;
    size_t size() const { std::lock_guard<std::mutex> lk(mutex_); return templates_.size(); }
private:
    struct Stored {
        std::shared_ptr<const std::vector<uint8_t>> image;   // encodeQuoteImage
        int sourceId = 0;   // the source every node of the body names
    };
    // Process-global + accessed concurrently by parallel-compile worker
    // threads (each module's IRGen registers its quote bodies; each module's
    // comptime f-string cook looks them up). registerTemplate/lookup both
    // touch templates_ (an unordered_map) -- unsynchronized, a
    // concurrent find+emplace races the map (rehash mid-insert -> corruption/
    // SIGSEGV; a torn read -> a wrong/null body -> `__fs` undefined). One
    // coarse lock: template ops are a tiny fraction of compile time, so the
    // serialization is negligible next to correctness.
    mutable std::mutex mutex_;
    std::unordered_map<uint64_t, Stored> templates_;
};

// Compute a content-based, process-stable hash for an AST subtree. Walks
// the tree recursively hashing NodeKind + ISymbol string content + key
// literal values. Type pointers and CallableInfo pointers are NOT hashed
// (they're TypeRegistry-owned and per-process); the typical caller has
// already stripped them via Node::stripTypeInfo so this is moot, but the
// hash function is conservative about it regardless.
uint64_t astHash(const Node& n);

// Companion thread-locals for the parse_expr / parse_stmt / parse_type
// intrinsics. They need to re-enter the parser, which expects a
// CallableRegistry and a DiagnosticEngine. The TypeChecker installs and
// clears these alongside g_comptimeSyntaxArena. Forward declarations
// only — interpreter_intrinsics.cpp includes the full headers.
class DiagnosticEngine;
extern thread_local CompileContext* g_comptimeCtx;   // owning bundle for comptime sub-parsers + type/registry lookups
extern thread_local DiagnosticEngine* g_comptimeDiag;
// Where the macro being expanded was written: the backtick literal, the `#graft`, the
// decorator. A handler's TEXT -- a `#` splice's fill, a parse_stmt string -- has no place in
// any file, so what parses from it is stamped here; otherwise its positions, counted from
// the text's own start, would print against the user's file (line 1). Unset outside an
// expansion (startLine 0).
extern thread_local SourceLocation g_comptimeUseSite;
// Where in the use site's own source text the next spliced text is searched for: a handler's
// text copied from what the user wrote (a backtick literal's `{expr}`) is found there and takes
// that position, searched in order so the same text written twice maps to each in turn. Reset
// with the use site.
extern thread_local size_t g_comptimeUseSiteCursor;
// The type parameters of the specialization whose body is being checked, by the names the
// body's source uses (`T` -> its type argument); null outside one. A handler's text written
// inside a generic body (`{one<T>(x)}` in a backtick literal) names them as the body does,
// so the sub-parser starts with them in scope.
extern thread_local const std::unordered_map<ISymbol, TypeInfo::ConstPointer>* g_comptimeTypeScope;
// The types an `#on_register` body is running for, in the order of its type parameters: what
// `_on_register_type(i)` hands out and `_type_add_trait` may mark. Null outside one.
extern thread_local const std::vector<TypeInfo::ConstPointer>* g_onRegisterTypes;

// One comptime evaluation's thread-locals above, installed for the scope and then put back: an
// evaluation can start inside another (a handler asks for a trait an `#on_register` gives).
class ComptimeEvalScope {
public:
    ComptimeEvalScope(SyntaxArena& arena, CompileContext& ctx, DiagnosticEngine& diag,
                      TypeInfo::ConstPointer expectedType, const SourceLocation& useSite,
                      const std::unordered_map<ISymbol, TypeInfo::ConstPointer>* typeScope);
    ~ComptimeEvalScope();
    ComptimeEvalScope(const ComptimeEvalScope&) = delete;
    ComptimeEvalScope& operator=(const ComptimeEvalScope&) = delete;
private:
    SyntaxArena* arena_;
    CompileContext* ctx_;
    DiagnosticEngine* diag_;
    TypeInfo::ConstPointer expected_;
    SourceLocation useSite_;
    size_t cursor_;
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>* typeScope_;
};
