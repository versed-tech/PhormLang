#include <transphorm/borrow_infer.h>

#include <transphorm/arg_binding.h>
#include <transphorm/ast.h>
#include <transphorm/borrow_facts.h>
#include <transphorm/borrow_frame_audit.h>
#include <transphorm/callable_registry.h>
#include <transphorm/compile_timing.h>
#include <transphorm/phorm_flags.h>   // kDumpBorrowFacts
#include <transphorm/symbols.h>
#include <transphorm/type_info.h>
#include <transphorm/type_registry.h>

#include <transphorm/cfg/verify.h>      // phorm_verify: the temporary-frame audit's findings

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// The abstract OBJECTS of one function, Andersen-style (field-insensitive points-to): a local's
// slot; the caller's object bound to a by-value parameter with a destructor (borrowed, not
// copied); and everything a parameter's value reaches, which the body cannot tell apart and so
// is one region. Each object has CONTENTS: the objects the pointers stored in it point into.
// A value is the set of objects its pointers point into; `*p` reads the contents of p's.
// TEMP: a temporary of the statement being checked (the check only; see BorrowInference::check).
enum class BorrowOriginKind : uint8_t { ParamObj, ParamDirect, ParamDeep, Local, Temp };

// `o0` / `t1` / `d2`, `?` when assumed: a fact's end as the dumps and traces print it.
static std::string borrowRefText(const BorrowRef& r) {
    const char* end = r.end == BorrowEnd::Object ? "o" : r.end == BorrowEnd::Direct ? "t" : "d";
    return std::string(end) + std::to_string(r.param) + (r.assumed ? "?" : "");
}

// `t0`, or `t0.b` for a part: a result or frees entry as the dumps print it.
static std::string borrowPartText(const BorrowPartRef& f) {
    std::string s = borrowRefText(f.ref);
    if (f.part.empty()) return s;
    const bool may = f.ref.assumed;
    if (may) s.pop_back();
    return s + "." + f.part.c_str() + (may ? "?" : "");
}

// Where an assumption entered the function being inferred: a call to an extern, to a function
// whose own fact is assumed, or (callee null) through a function pointer or closure. A warning
// resting on it names this call.
struct BorrowAssumption {
    const Node* site;
    const CallableInfo* callee;
};

struct BorrowOrigin {
    BorrowOriginKind kind;
    uint32_t index;
    bool assumed;
    const BorrowAssumption* assumedAt = nullptr;   // null when not assumed

    uint64_t key() const { return (static_cast<uint64_t>(kind) << 32) | index; }
    bool isParam() const {
        return kind == BorrowOriginKind::ParamObj || kind == BorrowOriginKind::ParamDirect ||
               kind == BorrowOriginKind::ParamDeep;
    }
};

// Whose storage a parameter's twin is: the parameter, and the part of it (a part index, or
// BorrowArgSides::kWholePart).
struct BorrowParamTwin {
    BorrowOrigin param;
    uint32_t part;
};

// A sorted set of origins, keyed by (kind, index). An origin present both by a visible path
// and by an assumed one is visible: the assumption adds nothing the compiler did not see.
struct BorrowOriginSet {
    std::vector<BorrowOrigin> items;

    bool empty() const { return items.empty(); }

    bool add(BorrowOrigin o) {
        auto it = std::lower_bound(items.begin(), items.end(), o,
            [](const BorrowOrigin& a, const BorrowOrigin& b) { return a.key() < b.key(); });
        if (it != items.end() && it->key() == o.key()) {
            if (it->assumed && !o.assumed) {
                it->assumed = false;
                it->assumedAt = nullptr;
                return true;
            }
            return false;
        }
        items.insert(it, o);
        return true;
    }

    // Each of `s`, assumed as it already is; and, with `assumedAt`, every one assumed at that call
    // (one already assumed keeps the call it was assumed at first).
    bool addAll(const BorrowOriginSet& s, const BorrowAssumption* assumedAt) {
        bool changed = false;
        for (BorrowOrigin o : s.items) {
            if (assumedAt && !o.assumed) {
                o.assumed = true;
                o.assumedAt = assumedAt;
            }
            changed |= add(o);
        }
        return changed;
    }
};

// A place: an object and the field of it (the last member named on the way, field-sensitive to
// one level), or the whole object when no field is named (a variable, `*p`, an element).
struct BorrowLoc {
    BorrowOrigin obj;
    uint32_t field;
};
using BorrowLocs = std::vector<BorrowLoc>;

// What a callee's parameter stands for at one call, end by end (BorrowEnd): the caller objects
// its bound OBJECT is (empty for a parameter the callee holds its own copy of), the objects its
// value points at DIRECTLY, and what those hold, transitively (DEEP).
struct BorrowArgSides {
    BorrowOriginSet obj;
    BorrowOriginSet direct;
    BorrowOriginSet deep;
    // DEEP less what is reached only through a pointer-to-const field to something owning no
    // storage (readOnlyField): where a store may land.
    BorrowOriginSet writableDeep;
    // Which PART of its root variable the argument names (`foo.items`: the field
    // under `foo`), or the whole (kWholePart). Storage reached through it is that part's.
    uint32_t part = kWholePart;
    static constexpr uint32_t kWholePart = UINT32_MAX;

    const BorrowOriginSet& at(BorrowEnd end) const {
        return end == BorrowEnd::Object ? obj : end == BorrowEnd::Direct ? direct : deep;
    }
    // The objects a store into this end may land in.
    const BorrowOriginSet& storeAt(BorrowEnd end) const { return end == BorrowEnd::Deep ? writableDeep : at(end); }
};

struct BorrowInference {
    BorrowInference(const TypeRegistry& types, const CallableRegistry& callables)
        : types_(types), callables_(callables) {}

    // The facts `decl`'s body implies, given the facts its callees have now. Records every
    // callee it reads in `callees`.
    BorrowFacts infer(const Node& decl, std::vector<const CallableInfo*>& callees);

    const TypeRegistry& types_;
    const CallableRegistry& callables_;
    std::unordered_map<const TypeInfo*, bool> carries_;

    // Per function.
    std::vector<const CallableInfo*>* callees_ = nullptr;
    std::unordered_map<const void*, uint32_t> localIds_;   // declaring node -> local index
    // Each object's contents, per field: what the pointers stored in that field point into.
    // The whole-object entry (kWholeField) holds what was stored without naming a field, and
    // every field read sees it too.
    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, BorrowOriginSet>>> contents_;
    const uint32_t kWholeField = ISymbol().index();
    // A storage-managing object's HEAP as a pseudo-field (managesStorage): what its storage
    // holds (a container's elements' targets). The object is its heap here -- a pointer field of
    // it points into the object itself -- so reading `arr.ptr` does not see this, while
    // `*arr.ptr`, a whole read, does. Only a parameter's seed goes here; a local's stores land
    // in it as whole.
    static constexpr uint32_t kHeapField = UINT32_MAX;
    std::vector<std::vector<std::pair<ISymbol, BorrowOrigin>>> scopes_;
    const TypeInfo* retType_ = nullptr;
    BorrowOriginSet returned_;
    std::vector<BorrowStore> stores_;
    bool changed_ = false;
    // --flag borrow-trace-fn: this function is traced, and what is storing right now.
    bool trace_ = false;
    std::string traceFn_;
    std::string traceSite_;

    // --- the check (check()): one flow-sensitive walk in statement order ---
    // A temporary is an object while the frame that made it is open: a full statement's, a
    // condition's, a for-each's (its source), or a block's, where IRGen destroys it
    // (borrow_frame_audit.h holds the two to the same answer). Reading a value that reaches a
    // temporary whose frame has closed is the error.
    using Contents = std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, BorrowOriginSet>>>;
    bool checking_ = false;
    bool reachable_ = true;                    // false after a return / break / continue
    struct TempInfo { const Node* node; int line; };
    std::vector<TempInfo> temps_;
    std::vector<bool> tempAlive_;
    std::unordered_map<const Node*, uint32_t> tempIds_;
    struct TempFrame { const Node* opener; std::vector<uint32_t> temps; };
    std::vector<TempFrame> tempFrames_;        // innermost last
    // PHORM_VERIFY: each temporary with the node opening the frame it dies in (one entry per
    // pair: a loop walked to its fixpoint makes the same one again).
    std::vector<std::pair<const Node*, const Node*>> frameRecords_;
    // An enclosing loop (a `switch` is none: a `break` in a case leaves the loop around it).
    struct LoopCtx { ISymbol label; bool hasBreak = false, hasContinue = false; Contents breaks{}, continues{}; };
    std::vector<LoopCtx*> loops_;
    // The loop a `break` / `continue` labeled `label` (empty: none) leaves, or null outside one.
    LoopCtx* jumpTarget(ISymbol label) {
        for (auto it = loops_.rbegin(); it != loops_.rend(); ++it)
            if (label.empty() || (*it)->label == label) return *it;
        return nullptr;
    }
    bool assignTarget_ = false;                // place() is computing an assignment's target
    std::vector<BorrowFinding> findings_;
    std::vector<std::pair<const Node*, uint32_t>> reported_;

    void pushFrame(const Node& opener) { tempFrames_.push_back({&opener, {}}); }
    void popFrame();
    uint32_t makeTemp(const Node& e);
    void useCheck(const BorrowOrigin& o, const Node& at, ISymbol name);
    std::string describeTemp(const Node& e) const;
    static void joinInto(Contents& into, const Contents& from);
    static bool sameContents(const Contents& a, const Contents& b);
    void setWhole(const BorrowOrigin& o, const BorrowOriginSet& v);
    void walkLoop(const Node* cond, const Node& body, const Node* increment, ISymbol label, bool bodyFirst);
    void beginFunction(const FunctionDeclData& fd);
    void declareParams(const FunctionDeclData& fd);

    // The check's findings for `decl`, whose callees' facts are known.
    std::vector<BorrowFinding> check(const Node& decl);
    // After check(): each temporary and the node opening the frame it died in.
    const std::vector<std::pair<const Node*, const Node*>>& frameRecords() const { return frameRecords_; }

    bool carriesPointer(const TypeInfo* t);
    bool mayCarry(const TypeInfo* t) { return !t || carriesPointer(t); }
    // Whether a COPY of a `t` can hold a pointer it does not own: what the copy constructor's
    // contract leaves of the source (an Array of views: the views; of strings: nothing).
    bool copyCarriesPointer(const TypeInfo* t);
    std::unordered_map<const TypeInfo*, bool> copyCarries_;
    // Whether past an object the callee may not write a store of a pointer can land.
    bool pastConstHoldsPointer(const TypeInfo* t, std::vector<const TypeInfo*>& seen);
    // A type that OWNS what its pointer fields point at: one with a user-written destructor
    // (string, Array), which frees that storage, so a copy replaces those fields. Not one the
    // library marks NON_OWNING (`LockGuard`, unlocking the mutex it points at): its destructor
    // owns nothing through them, they are views, and a copy shares them. Nor a type whose only
    // teardown is the synthesized glue (`Result<string, T*>`): it owns nothing through a
    // pointer either, and a copy copies its pointers as they are.
    bool managesStorage(const TypeInfo* t) const {
        return t && types_.hasUserDestructor(t) && (t->unwrap()->flags & types_.bits().NON_OWNING) == 0;
    }
    // A copy constructor's result points into nothing its source owns: a type with a destructor
    // frees its own storage, so a copy sharing it would be freed twice. The inference cannot see
    // that the copy's pointers are replaced (`memcpy` then a fresh buffer, on a flag it does not
    // follow); the contract drops the source, unless the source's storage holds pointers, which
    // the copy's copies of them still point through.
    void applyCopyContract(const CallableInfo* callee, BorrowFacts& f);
    const TypeInfo* typeOf(const Node& e) const { return exprInferredType(e, types_); }

    BorrowOrigin declare(const void* key, ISymbol name, const TypeInfo* type, const SourceLocation& at);

    // Whether an object can hold a pointer at all, from types: a local's or a bound object's
    // own type, the types a parameter's pointers point to (its direct objects), or those two
    // hops on (its deep ones). A store into one that cannot is no store: a `string`'s
    // characters never point anywhere. `u8` storage is untyped memory and may hold anything.
    std::vector<const TypeInfo*> localTypes_;   // by local index; null = unknown
    const FunctionDeclData* fd_ = nullptr;
    std::unordered_map<const TypeInfo*, bool> directHolds_;
    bool holds(const BorrowOrigin& o);
    bool directHolds(const TypeInfo* t);   // something one pointer hop from a T holds pointers
    bool deepHolds(const TypeInfo* t);     // something two or more hops from a T does
    // The types a value of `t` points to, through its pointer fields; false when one is
    // unknown (a closure's environment, an actor).
    bool pointees(const TypeInfo* t, std::vector<const TypeInfo*>& out);
    void declareAs(ISymbol name, BorrowOrigin object) { scopes_.back().push_back({name, object}); }
    bool lookup(ISymbol name, BorrowOrigin& object) const;
    void pushScope() { scopes_.emplace_back(); scopeLocals_.emplace_back(); }
    // Leaving a block: in the check, the locals it owns go out of scope -- dead, so a later
    // read of a value pointing into one is an error.
    void popScope();
    // Leaving a block expression: its names leave view, but its locals live on, as IRGen keeps
    // them (a block expression opens no scope) -- the enclosing scope owns them.
    void popScopeKeepingObjects();
    // Per scope, the locals whose storage it owns (by id; a name may be shadowed or aliased).
    std::vector<std::vector<uint32_t>> scopeLocals_;
    // Each local's name, where it is declared, and whether it is in scope (the check).
    struct LocalInfo { ISymbol name; SourceLocation at; bool previousIteration; };
    std::vector<LocalInfo> localInfo_;
    std::vector<bool> localAlive_;
    // A local declared in a loop body is one id, but a new object each iteration: a
    // redeclaration moves what points at the old object onto its PREVIOUS INSTANCE, a second
    // local that never lives (made once, so the loop's fixpoint still converges).
    std::unordered_map<uint32_t, uint32_t> previousInstance_;
    void retireLocal(uint32_t id);
    // A local's STORAGE, when its type manages one (string, Array): a second local, its heap
    // twin, which a callee's result pointing into the argument points into (`view(s)`,
    // `split(s)`, `at(a, i)`), as against `&s`, into the local itself. It holds what the local
    // holds (one contents entry) and dies with it, but a `return` of the local moves it out.
    // One twin per PART: `view(foo.name)` points into foo's `name` storage,
    // `at(foo.items, 0)` into its `items` storage, so a change to one part ends only that one;
    // a local whose type manages its storage has one, the whole (BorrowArgSides::kWholePart).
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> heapTwin_;   // (local, part) -> its twin
    std::unordered_map<uint32_t, uint32_t> heapOwner_;             // twin -> its local
    uint32_t heapTwin(uint32_t id, uint32_t part);
    // The same for what a PARAMETER reaches (`at(a, 0)` then `push(a, 1)` in one body): its twin holds what the parameter's object holds and never dies -- the storage is
    // the caller's -- but a call that frees or moves it ends it like a local's.
    std::map<std::pair<uint64_t, uint32_t>, uint32_t> paramTwin_;  // (parameter origin, part) -> twin
    std::unordered_map<uint32_t, BorrowParamTwin> twinParam_;   // twin (or its dead copy) -> whose
    uint32_t paramStorageTwin(const BorrowOrigin& param, uint32_t part);
    uint32_t ownerOf(uint32_t id) const {
        auto it = heapOwner_.find(id);
        return it == heapOwner_.end() ? id : it->second;
    }
    bool localAlive(uint32_t id) const { return localAlive_[ownerOf(id)]; }
    // The contents_ key of `o`: a heap twin's are its local's, a parameter's twin's its parameter's.
    uint64_t contentsKey(const BorrowOrigin& o) const {
        if (o.kind != BorrowOriginKind::Local) return o.key();
        auto p = twinParam_.find(o.index);
        if (p != twinParam_.end()) return p->second.param.key();
        return BorrowOrigin{BorrowOriginKind::Local, ownerOf(o.index), false}.key();
    }
    // `s` with each local a storage-managing argument names replaced by its heap twin for `part`.
    BorrowOriginSet intoStorage(const BorrowOriginSet& s, uint32_t part);
    // A fact's end for `o`: a parameter's own object or region, or a part's storage reached
    // through one (a parameter's twin). False for anything a caller cannot name.
    bool paramPartOf(const BorrowOrigin& o, BorrowPartRef* out) const;
    // Part `inner` of a callee's parameter, under the argument's own part `outer`: `&w.surface`
    // to a callee whose fact names `.atlas` is w's `surface.atlas`.
    uint32_t subPart(uint32_t outer, ISymbol inner) const;
    // The variable an object expression is rooted at, and which part of it the expression is
    // (`foo.items`: `foo`, part items; `s.data.heap` of a string: `s`, the whole). Null when the
    // chain reads through a pointer field on the way: that object is another one.
    const Node* rootOf(const Node& objExpr, uint32_t* part) const;
    mutable std::unordered_map<uint32_t, ISymbol> partNames_;   // a part (a member's index) -> its name
    // A pointer local's pointee as a member path of the object its origins name -- origins carry
    // no member -- so a part read through it is that object's part: with `in = &o.spec`, `in.tables`
    // is o's `spec.tables`, not o's own `tables` (the pointee type's member read as the object's).
    // The union over every binding of the local in the body: one naming another path, or one whose
    // path cannot be told (a call's result, a loaded field), makes it kUnknownPath, and a part read
    // through it is then the object's whole -- never a part it is not. Kept across a function's
    // walks (monotone; a change walks again); absent until a binding is seen.
    std::unordered_map<uint32_t, uint32_t> pointeePath_;
    static constexpr uint32_t kUnknownPath = UINT32_MAX - 1;
    bool pointeePathChanged_ = false;   // since the walk (or loop iteration) began
    uint32_t pointeePathOf(const Node& init) const;
    void notePointeePath(uint32_t local, const Node& init);
    // reported_ keys a temporary by its id; a local's id carries this bit, so the two differ.
    static constexpr uint32_t kLocalKey = 0x80000000u;
    const Node* fnDecl_ = nullptr;   // the function being walked (its parameters' position)
    std::string describeLocal(uint32_t id) const;

    BorrowOriginSet contentsOf(const BorrowOrigin& o) const;   // the whole object: every field
    BorrowOriginSet fieldContents(const BorrowOrigin& o, uint32_t field) const;
    BorrowOriginSet readLocs(const BorrowLocs& locs) const;
    static BorrowOriginSet objectsOf(const BorrowLocs& locs);
    BorrowLocs wholeLocs(const BorrowOriginSet& objects) const;
    static std::string renderSet(const BorrowOriginSet& s);
    BorrowOriginSet deref(const BorrowOriginSet& s) const;
    BorrowOriginSet closure(const BorrowOriginSet& s) const;
    // The objects a STORE through `s` may land in: closure without following what an object
    // holds in a pointer-to-const field whose pointee owns no storage (readOnlyField). Const is
    // shallow, so a const object's other pointers, and storage it owns, still are followed. A
    // read reaches all of it (closure).
    BorrowOriginSet writableClosure(const BorrowOriginSet& s) const;
    BorrowOriginSet closureOf(const BorrowOriginSet& s, bool writableOnly) const;
    BorrowOriginSet writableContentsOf(const BorrowOrigin& o) const;
    bool readOnlyField(const TypeInfo* t, uint32_t field) const;
    bool contentsReadOnly(const TypeInfo* t, std::vector<const TypeInfo*>& seen) const;
    // Where a store of a pointer through a `const T*` to object `o` (of type `t`) may land: the
    // storage its members own, which const leaves writable, as it is shallow, and which can hold a
    // pointer -- the whole object when `t` manages such storage (its heap IS the object here,
    // kHeapField), else each field holding some.
    BorrowLocs heapLocs(const BorrowOrigin& o, const TypeInfo* t);
    bool holdsStorage(const TypeInfo* t) const;
    // An object's type, where one is known: a local's or temporary's, a parameter's own object,
    // a pointer parameter's direct object (const kept); a deep object has none.
    const TypeInfo* objectType(const BorrowOrigin& o) const;
    void store(const BorrowLocs& into, const BorrowOriginSet& from);
    void addContents(const BorrowOrigin& o, uint32_t field, const BorrowOriginSet& from);
    void seedContents(const BorrowOrigin& o, uint32_t field, const BorrowOriginSet& from);
    // The origins object `o`'s `field` holds, an empty set created on first reach.
    BorrowOriginSet& contentsAt(const BorrowOrigin& o, uint32_t field);

    // A value of a type that holds no pointer points into nothing, whatever it was made from.
    BorrowOriginSet value(const Node& e);
    BorrowOriginSet valueOf(const Node& e);
    // valueOf's phases, one per node shape that needs more than a few lines.
    BorrowOriginSet valueAssignment(const Node& e);
    BorrowOriginSet valueIndex(const Node& e);
    BorrowOriginSet valueMemberAccess(const Node& e);
    BorrowOriginSet valueBlockExpr(const Node& e);
    BorrowOriginSet capturedContents(const std::vector<ISymbol>& names);
    BorrowLocs place(const Node& e);
    BorrowOriginSet convertTo(const Node& e, const TypeInfo* target);
    BorrowOriginSet boundValue(const Node& e, const TypeInfo* target);
    BorrowArgSides bind(const Node& arg, const TypeInfo* paramType, bool movesOwning);
    BorrowArgSides bindDirect(const Node& arg, const TypeInfo* paramType, bool movesOwning);
    // `site`: the expression making the call, which an assumption about the callee names.
    BorrowOriginSet call(const Node& site, const CallableInfo* callee, const std::vector<const Node*>& args);
    BorrowOriginSet apply(const Node& site, const CallableInfo* callee, const std::vector<BorrowArgSides>& sides,
                          const std::vector<const Node*>& args);
    BorrowOriginSet indirectCall(const Node& site);
    // One record per (call, callee) assumed about, addressed by the origins resting on it (a map:
    // stable addresses, and the fixpoint's repeated passes find the record they made before).
    std::map<std::pair<const Node*, const CallableInfo*>, BorrowAssumption> assumptions_;
    const BorrowAssumption* assume(const Node& site, const CallableInfo* callee);
    // " -- assumed at <the call>", or "" when `o` is not assumed: what a warning appends.
    std::string assumedText(const BorrowOrigin& o) const;
    BorrowFacts factsOf(const CallableInfo* callee);
    bool isBufferAccessor(const CallableInfo* callee) const;

    // --- A call or an assignment that may free or move an object's storage ---
    // Only a WHOLE object counts: the variable itself (auto-ref'd, by `&`, by `*`, or a
    // pointer naming it), or a member reached in it when the variable's type manages its
    // storage -- such a type has ONE storage, so `s.data.heap` (string's buffer array) or
    // `arr.ptr` is the variable's. A part of any other object (a field of a plain struct, an
    // element) is not tracked: the storage twin is per object, so ending it for one part
    // would end views into every other part too. `memberOnly`: realloc / free, which free
    // a raw block -- an object's storage only when the block IS a pointer field reached in it.
    // `*part`: which part of the variable (rootOf).
    const Node* namedObject(const Node& arg, bool memberOnly, uint32_t* part) const;
    // The objects the variable `named` (from namedObject on `arg`) denotes: a pointer
    // variable's targets, else -- or when `arg` takes its address -- the variable itself.
    BorrowOriginSet namedObjects(const Node& named, const Node& arg);
    // The inference: record that the body frees or moves the storage of the parameter
    // `named` is, if it is one.
    void recordFrees(const Node& named, ISymbol part, const BorrowOriginSet& objects, bool may);
    // A part's name (empty for the whole), and back: a fact names a part by its field.
    ISymbol partName(uint32_t part) const;
    uint32_t partIndex(ISymbol part) const;
    // Whether part `inner` is `outer` or lies inside it (`surface.atlas` inside `surface`).
    bool partWithin(uint32_t inner, uint32_t outer) const;
    std::vector<BorrowPartRef> frees_;
    std::unordered_map<uint32_t, uint32_t> paramLocals_;   // a pointer parameter's local -> its index
    // The check: the storage of each local in `objects` dies at `site` -- what points into it
    // now points into a dead copy, one per (storage, site), so a loop's fixpoint converges.
    // `part`: the one part ended, or the whole (every part's storage).
    void endStorage(const BorrowOriginSet& objects, uint32_t part, bool sure, const Node& site,
                    const std::string& what);
    struct DeadStorage { std::string what; int line; SourceLocation at; bool sure; uint32_t part; };
    std::unordered_map<uint32_t, DeadStorage> deadStorage_;          // dead copy -> why
    std::map<std::pair<uint32_t, const Node*>, uint32_t> deadCopy_;  // (twin, site) -> dead copy
    // At a call: `callee` may free or move what its arguments name.
    void applyFrees(const CallableInfo* callee, const BorrowFacts& f,
                    const std::vector<const Node*>& args);

    void stmt(const Node& s);
    // The per-kind statement phases of stmt().
    void stmtVarDecl(const Node& s);
    void stmtReturn(const Node& s);
    void reportReturnedPointers(const Node& s, const BorrowOriginSet& r);
    void stmtIf(const Node& s);
    void stmtForEach(const Node& s);
    void stmtSwitch(const Node& s);
    void stmtAsm(const Node& s);
    void stmts(const std::vector<std::unique_ptr<Node>>& list);

    // Field reads RELEASED from their owner: `x = o.f` (a declaration or a `=@`) of an owning
    // object's pointer field, followed in the same block by `o.f =@ ...` with nothing between
    // that names `o` or leaves the block (return, break, continue). The `take` idiom (Rust's
    // Option::take, C++'s unique_ptr::release): nothing can free `o`'s block between the read and
    // the rebind, and after it `o` frees it no more, so the read does not point into `o`
    // (valueMemberAccess). Only a named object (`o` a local or parameter), compared by name.
    std::unordered_set<const Node*> releasedReads_;
    void noteReleasedReads(const std::vector<std::unique_ptr<Node>>& list);
};

// How a type kind answers "does a value of it hold a pointer": never, always, as its base
// does, or as its fields do. The one classification both walks below recurse through.
enum class CarrierRule { Never, Always, AsBase, AsFields };

static CarrierRule carrierRule(const TypeInfo* t) {
    switch (t->kind) {
        case TypeInfo::Kind::PRIMITIVE:
        case TypeInfo::Kind::FUNCTION_PTR:   // code, which never dies
        case TypeInfo::Kind::LAMBDA:         // no environment
            return CarrierRule::Never;
        case TypeInfo::Kind::POINTER:        // copied as it is
        case TypeInfo::Kind::RVALUEREF:
        case TypeInfo::Kind::COROUTINE:      // an environment, which may hold anything
        case TypeInfo::Kind::CLOSURE:
        case TypeInfo::Kind::ACTOR:
        case TypeInfo::Kind::EXECUTABLE_RESULT:
            return CarrierRule::Always;
        case TypeInfo::Kind::BUFFER:
        case TypeInfo::Kind::CONST_:
            return CarrierRule::AsBase;
        case TypeInfo::Kind::STRUCT:
        case TypeInfo::Kind::ENUM:
            return CarrierRule::AsFields;
        case TypeInfo::Kind::TYPE_PARAM:
        case TypeInfo::Kind::SCOPED_TYPE_ALIAS:
        case TypeInfo::Kind::VALUE_CONST:
        case TypeInfo::Kind::VALUE_PARAM:
        case TypeInfo::Kind::ALIAS_APPLY:
            throw std::logic_error(std::string("borrow inference: unsubstituted type '") +
                                   t->name.c_str() + "' in a checked body");
        default:
            throw std::logic_error("borrow inference: unhandled TypeInfo::Kind");
    }
}

// The walk both questions share: memoized in `memo`, a type reached again through itself adding
// nothing, and recursing through `recurse` (an AsBase type's base) and `fieldsCarry` (an
// AsFields type's fields).
template <typename Recurse, typename FieldsCarry>
static bool carriesThrough(std::unordered_map<const TypeInfo*, bool>& memo, const TypeInfo* t,
                           Recurse&& recurse, FieldsCarry&& fieldsCarry) {
    auto it = memo.find(t);
    if (it != memo.end()) return it->second;
    memo[t] = false;   // a struct reached again through itself adds nothing
    bool r = false;
    switch (carrierRule(t)) {
        case CarrierRule::Never:
            break;
        case CarrierRule::Always:
            r = true;
            break;
        case CarrierRule::AsBase:
            r = t->base && recurse(t->base);
            break;
        case CarrierRule::AsFields:
            r = fieldsCarry(t);
            break;
    }
    memo[t] = r;
    return r;
}

bool BorrowInference::carriesPointer(const TypeInfo* t) {
    // `#return Enum::V(...)` in an inline body has the CALLER's return type, which IRGen learns
    // only when it expands the body: unknown here, so it may hold a pointer.
    if (t == types_.builtins().t_caller_return_type) {
        carries_[t] = true;
        return true;
    }
    return carriesThrough(carries_, t,
        [this](const TypeInfo* b) { return carriesPointer(b); },
        [this](const TypeInfo* s) {
            for (const TypeInfo* f : s->fields.types)
                if (f && carriesPointer(f)) return true;
            return false;
        });
}

bool BorrowInference::copyCarriesPointer(const TypeInfo* t) {
    return carriesThrough(copyCarries_, t,
        [this](const TypeInfo* b) { return copyCarriesPointer(b); },
        [this](const TypeInfo* s) {
            // A storage-managing type's pointer fields are its storage, copied element by
            // element: the question is the element's (an Array<string>'s copy holds strings
            // of its own, an Array<string_view>'s the same views).
            const bool manages = managesStorage(s);
            // Under any borrow-trace-fn, not the traced function's walk alone: the answer is
            // memoized, so it is decided while some other function is inferred.
            static const bool anyTrace = !kBorrowTraceFn.asStr().empty();
            if (anyTrace)
                std::fprintf(stderr, "[borrow-trace] (memo, in %s) copyCarriesPointer visits %s managesStorage=%d "
                             "userDestructor_=%p registry=%p\n", traceFn_.c_str(), s->traceName().c_str(),
                             (int)manages, (const void*)s->unwrap()->userDestructor_, (const void*)&callables_);
            for (const TypeInfo* f : s->fields.types) {
                if (!f) continue;
                const bool storage = manages && f->isPointer() && f->pointee();
                if (storage ? copyCarriesPointer(f->pointee()) : copyCarriesPointer(f)) return true;
            }
            return false;
        });
}

// A copy or move constructor of a type that manages storage: its result points into nothing of
// the source object -- a copy has storage of its own, a move took the source's, which is the
// result's now -- and, only when that storage can hold a pointer, into what the source points
// at (the copied views' targets).
void BorrowInference::applyCopyContract(const CallableInfo* callee, BorrowFacts& f) {
    const TypeInfo* rt = callee ? callee->returnType() : nullptr;
    const TypeInfo* t = rt ? rt->unwrap() : nullptr;
    if (!t || (t->copyCtor != callee && t->moveCtor != callee) || !managesStorage(t)) return;
    const bool keepDeep = copyCarriesPointer(t);
    f.result.erase(std::remove_if(f.result.begin(), f.result.end(),
                                  [&](const BorrowPartRef& r) {
                                      return r.ref.param == 0 && !(keepDeep && r.ref.end == BorrowEnd::Deep);
                                  }),
                   f.result.end());
}

BorrowOrigin BorrowInference::declare(const void* key, ISymbol name, const TypeInfo* type,
                                     const SourceLocation& at) {
    auto it = localIds_.find(key);
    uint32_t id;
    if (it != localIds_.end()) {
        id = it->second;
    } else {
        id = static_cast<uint32_t>(localTypes_.size());   // previous instances take ids too
        localIds_.emplace(key, id);
        localTypes_.push_back(type);
        localInfo_.push_back({name, at, false});
        localAlive_.push_back(true);
    }
    // Declared again out of scope: the next loop iteration's object. What still points at the
    // last one points at a dead one, and the new one starts empty.
    if (checking_ && !localAlive_[id]) retireLocal(id);
    localAlive_[id] = true;
    BorrowOrigin o{BorrowOriginKind::Local, id, false};
    declareAs(name, o);
    scopeLocals_.back().push_back(id);
    return o;
}

void BorrowInference::popScope() {
    if (scopes_.empty()) throw std::logic_error("borrow inference: a scope closed twice");
    if (checking_)
        for (uint32_t id : scopeLocals_.back()) localAlive_[id] = false;
    scopes_.pop_back();
    scopeLocals_.pop_back();
}

uint32_t BorrowInference::heapTwin(uint32_t id, uint32_t part) {
    auto [it, made] = heapTwin_.try_emplace({id, part}, 0u);
    if (made) {
        it->second = static_cast<uint32_t>(localTypes_.size());
        localTypes_.push_back(localTypes_[id]);
        localInfo_.push_back(localInfo_[id]);
        localAlive_.push_back(true);   // unread: a twin lives as its local does (localAlive)
        heapOwner_.emplace(it->second, id);
    }
    return it->second;
}

BorrowOriginSet BorrowInference::intoStorage(const BorrowOriginSet& s, uint32_t part) {
    BorrowOriginSet r;
    for (BorrowOrigin o : s.items) {
        if (o.kind == BorrowOriginKind::Local && !heapOwner_.count(o.index) && !twinParam_.count(o.index)) {
            o.index = heapTwin(o.index, part);
        } else if (o.isParam()) {
            o.index = paramStorageTwin(o, part);
            o.kind = BorrowOriginKind::Local;
        }
        r.add(o);
    }
    if (trace_)
        std::fprintf(stderr, "[borrow-trace] %s: into storage, part '%s': %s -> %s\n", traceFn_.c_str(),
                     partName(part).c_str(), renderSet(s).c_str(), renderSet(r).c_str());
    return r;
}

const Node* BorrowInference::rootOf(const Node& objExpr, uint32_t* part) const {
    auto strip = [](const Node* n) {
        while (n) {
            if (n->kind == NodeKind::GRAFT_DIRECTIVE && n->graftDirective.resolvedExpr) n = n->graftDirective.resolvedExpr.get();
            else if (n->kind == NodeKind::MOVE_EXPR) n = n->moveExpr.value.get();
            else if (n->kind == NodeKind::CAST_EXPR) n = n->castExpr.operand.get();
            else break;
        }
        return n;
    };
    *part = BorrowArgSides::kWholePart;
    std::vector<const Node*> members;   // outermost first: `w.surface.atlas` -> atlas, surface
    const Node* e = strip(&objExpr);
    while (e && e->kind == NodeKind::MEMBER_ACCESS) {
        const Node* object = strip(e->memberAccess.object.get());
        // `p.f` through a pointer that is not the root variable is a field of ANOTHER object.
        const TypeInfo* ot = object ? typeOf(*object) : nullptr;
        if (object && object->kind != NodeKind::IDENTIFIER && ot && ot->isPointer()) return nullptr;
        members.push_back(e);
        e = object;
    }
    if (!e || e->kind != NodeKind::IDENTIFIER || e->identifier.isFunctionRef) return nullptr;
    const TypeInfo* t = typeOf(*e);
    const TypeInfo* rootType = t && t->isPointer() ? t->pointee() : t;
    // Through a pointer local, the member path it points at comes first (pointeePath_): its
    // members are its pointee's, and the object its origins name may hold the pointee as a part.
    // A path that cannot be told makes the read the object's whole.
    uint32_t prefix = BorrowArgSides::kWholePart;
    if (t && t->isPointer()) {
        BorrowOrigin o;
        if (lookup(e->identifier.name, o) && o.kind == BorrowOriginKind::Local && !paramLocals_.count(o.index)) {
            auto it = pointeePath_.find(o.index);
            if (it != pointeePath_.end()) prefix = it->second;
        }
    }
    if (prefix == kUnknownPath) {
        if (trace_)
            std::fprintf(stderr, "[borrow-trace] %s: line %d root `%s` (%s) names the whole: the member path it points at is not known\n",
                         traceFn_.c_str(), objExpr.line, e->identifier.name.c_str(),
                         rootType ? rootType->traceName().c_str() : "-");
        return e;
    }
    // A root that manages its storage is that one storage through its pointer fields (`arr.ptr`
    // is arr's), but a field owning storage of its own is a part even there: a SpriteBatch's
    // `items` and `staging` are two Arrays, whatever its destructor frees.
    const bool firstOwns = !members.empty() && types_.needsCleanup(typeOf(*members.back()));
    if (members.empty() || (managesStorage(rootType) && !firstOwns)) {
        *part = prefix;
        if (trace_)
            std::fprintf(stderr, "[borrow-trace] %s: line %d root `%s` (%s) names %s: %s\n",
                         traceFn_.c_str(), objExpr.line, e->identifier.name.c_str(),
                         rootType ? rootType->traceName().c_str() : "-",
                         prefix == BorrowArgSides::kWholePart ? "the whole" : ("part '" + std::string(partName(prefix).c_str()) + "'").c_str(),
                         members.empty() ? "no member" : "the root manages its storage");
        return e;
    }
    // The PATH from the root down to the first member that manages its storage -- that member
    // has one storage -- or the whole chain: `w.surface.atlas` is part `surface.atlas`, apart
    // from `surface.pending`, where a one-level part would be `surface` for both.
    std::string path;
    for (auto m = members.rbegin(); m != members.rend(); ++m) {
        if (!path.empty()) path += ".";
        path += (*m)->memberAccess.member.c_str();
        if (managesStorage(typeOf(**m))) break;
    }
    *part = subPart(prefix, ISymbol::intern(path));
    if (prefix != BorrowArgSides::kWholePart) path = std::string(partName(prefix).c_str()) + "." + path;
    if (trace_)
        std::fprintf(stderr, "[borrow-trace] %s: line %d root `%s` (%s) names part '%s'\n", traceFn_.c_str(),
                     objExpr.line, e->identifier.name.c_str(), rootType ? rootType->traceName().c_str() : "-",
                     path.c_str());
    return e;
}

// The member path a pointer bound to `init` points at, of the object its origins name: `&x.f.g`
// is x's `f.g` (through a pointer local, after that local's own path), `&x` and a pointer
// parameter the whole, another pointer local its path; anything else (a call's result, a loaded
// field, an element) kUnknownPath.
uint32_t BorrowInference::pointeePathOf(const Node& init) const {
    const Node* n = &init;
    while (n) {
        if (n->kind == NodeKind::GRAFT_DIRECTIVE && n->graftDirective.resolvedExpr) n = n->graftDirective.resolvedExpr.get();
        else if (n->kind == NodeKind::MOVE_EXPR) n = n->moveExpr.value.get();
        else if (n->kind == NodeKind::CAST_EXPR) n = n->castExpr.operand.get();
        else break;
    }
    if (!n) return kUnknownPath;
    if (n->kind == NodeKind::UNARY && !n->unary.resolvedOp && n->unary.lexeme == sym::OP_AMPERSAND && n->unary.operand) {
        uint32_t part = BorrowArgSides::kWholePart;
        return rootOf(*n->unary.operand, &part) ? part : kUnknownPath;
    }
    if (n->kind == NodeKind::IDENTIFIER && !n->identifier.isFunctionRef) {
        const TypeInfo* t = typeOf(*n);
        BorrowOrigin o;
        if (!t || !t->isPointer() || !lookup(n->identifier.name, o)) return kUnknownPath;
        if (o.kind != BorrowOriginKind::Local || paramLocals_.count(o.index)) return BorrowArgSides::kWholePart;
        auto it = pointeePath_.find(o.index);
        return it == pointeePath_.end() ? kUnknownPath : it->second;
    }
    return kUnknownPath;
}

// Pointer local `local` bound to `init` (its declaration, or a rebind): its path joined with
// what it had. A null binding points at nothing, and so names no path.
void BorrowInference::notePointeePath(uint32_t local, const Node& init) {
    if (init.kind == NodeKind::NULL_LITERAL) return;
    const uint32_t path = pointeePathOf(init);
    auto [it, made] = pointeePath_.try_emplace(local, path);
    if (!made && it->second != path && it->second != kUnknownPath) it->second = kUnknownPath;
    else if (!made) return;
    pointeePathChanged_ = true;
    changed_ = true;   // the inference walks again: a read before this binding may name another part
    if (trace_)
        std::fprintf(stderr, "[borrow-trace] %s: line %d local L%u points at %s\n", traceFn_.c_str(), init.line, local,
                     it->second == kUnknownPath ? "a member path not known"
                     : it->second == BorrowArgSides::kWholePart ? "the whole object" : partName(it->second).c_str());
}

uint32_t BorrowInference::paramStorageTwin(const BorrowOrigin& param, uint32_t part) {
    BorrowOrigin key = param;
    key.assumed = false;
    auto [it, made] = paramTwin_.try_emplace({key.key(), part}, 0u);
    if (made) {
        it->second = static_cast<uint32_t>(localTypes_.size());
        localTypes_.push_back(nullptr);   // what the parameter reaches: unknown, may hold anything
        const ISymbol name = fd_ && param.index < fd_->paramNames.size() ? fd_->paramNames[param.index] : ISymbol();
        localInfo_.push_back({name, fnDecl_->getLocation(), false});   // only the check makes one
        localAlive_.push_back(true);      // the caller's storage outlives the body
        twinParam_.emplace(it->second, BorrowParamTwin{key, part});
    }
    return it->second;
}

void BorrowInference::retireLocal(uint32_t id) {
    auto [it, made] = previousInstance_.try_emplace(id, 0u);
    if (made) {
        it->second = static_cast<uint32_t>(localTypes_.size());
        localTypes_.push_back(localTypes_[id]);
        localInfo_.push_back({localInfo_[id].name, localInfo_[id].at, true});
        localAlive_.push_back(false);
    }
    // The last instance's storage is the previous instance's storage.
    std::vector<std::pair<uint32_t, uint32_t>> renames{{id, it->second}};
    std::vector<std::pair<uint32_t, uint32_t>> parts;   // (part, twin) of this instance
    for (auto t = heapTwin_.lower_bound({id, 0u}); t != heapTwin_.end() && t->first.first == id; ++t)
        parts.push_back({t->first.second, t->second});
    for (const auto& [part, twin] : parts) renames.push_back({twin, heapTwin(it->second, part)});
    const BorrowOrigin from{BorrowOriginKind::Local, id, false};
    const BorrowOrigin to{BorrowOriginKind::Local, it->second, false};
    for (auto& [key, fields] : contents_)
        for (auto& [field, set] : fields) {
            BorrowOriginSet moved;
            for (BorrowOrigin o : set.items) {
                if (o.kind == BorrowOriginKind::Local)
                    for (const auto& [a, b] : renames)
                        if (o.index == a) { o.index = b; break; }
                moved.add(o);
            }
            set = std::move(moved);
        }
    auto own = contents_.find(from.key());
    if (own == contents_.end()) return;
    auto held = std::move(own->second);
    contents_.erase(own);
    for (const auto& [field, set] : held) addContents(to, field, set);
}

void BorrowInference::popScopeKeepingObjects() {
    if (scopes_.size() < 2) throw std::logic_error("borrow inference: a block expression outside a scope");
    std::vector<uint32_t> owned = std::move(scopeLocals_.back());
    scopes_.pop_back();
    scopeLocals_.pop_back();
    scopeLocals_.back().insert(scopeLocals_.back().end(), owned.begin(), owned.end());
}

std::string BorrowInference::describeLocal(uint32_t id) const {
    const std::string name = localInfo_[id].name.c_str();
    if (name.rfind("__foreach_src", 0) == 0) return "the `for` loop's source";
    return "`" + name + "`";
}

bool BorrowInference::pointees(const TypeInfo* t, std::vector<const TypeInfo*>& out) {
    if (!t) return false;
    if (t == types_.builtins().t_caller_return_type) return false;
    switch (t->kind) {
        case TypeInfo::Kind::PRIMITIVE:
        case TypeInfo::Kind::FUNCTION_PTR:
        case TypeInfo::Kind::LAMBDA:
            return true;
        case TypeInfo::Kind::POINTER:
        case TypeInfo::Kind::RVALUEREF:
            out.push_back(t->base);
            return t->base != nullptr;
        case TypeInfo::Kind::CONST_:
        case TypeInfo::Kind::BUFFER:          // inline elements
            return pointees(t->base, out);
        case TypeInfo::Kind::STRUCT:
        case TypeInfo::Kind::ENUM:            // inline fields / payloads
            for (const TypeInfo* f : t->fields.types)
                if (f && f != t && !pointees(f, out)) return false;
            return true;
        case TypeInfo::Kind::COROUTINE:
        case TypeInfo::Kind::CLOSURE:
        case TypeInfo::Kind::ACTOR:
        case TypeInfo::Kind::EXECUTABLE_RESULT:
            return false;                     // an environment of unknown layout
        default:
            return false;
    }
}

bool BorrowInference::directHolds(const TypeInfo* t) {
    auto it = directHolds_.find(t);
    if (it != directHolds_.end()) return it->second;
    directHolds_[t] = true;   // provisional, for a type reached again through itself
    std::vector<const TypeInfo*> qs;
    bool r = !pointees(t, qs);
    for (const TypeInfo* q : qs) {
        if (r) break;
        const TypeInfo* u = q ? q->unwrap() : nullptr;
        if (!u || u == types_.builtins().t_u8->unwrap() || carriesPointer(u)) r = true;
    }
    directHolds_[t] = r;
    return r;
}

bool BorrowInference::deepHolds(const TypeInfo* t) {
    std::vector<const TypeInfo*> qs;
    if (!pointees(t, qs)) return true;
    for (const TypeInfo* q : qs) {
        const TypeInfo* u = q ? q->unwrap() : nullptr;
        if (!u || u == types_.builtins().t_u8->unwrap() || directHolds(u)) return true;
    }
    return false;
}

bool BorrowInference::holds(const BorrowOrigin& o) {
    const TypeInfo* pt = (o.kind != BorrowOriginKind::Local && fd_ &&
                          o.index + 1 < fd_->type->fields.types.size())
                             ? fd_->type->fields.types[o.index + 1] : nullptr;
    switch (o.kind) {
        case BorrowOriginKind::Local: {
            const TypeInfo* t = o.index < localTypes_.size() ? localTypes_[o.index] : nullptr;
            return !t || t == types_.builtins().t_caller_return_type || carriesPointer(t);
        }
        case BorrowOriginKind::ParamObj:    return !pt || carriesPointer(pt);
        case BorrowOriginKind::ParamDirect: return !pt || directHolds(pt);
        case BorrowOriginKind::ParamDeep:   return !pt || deepHolds(pt);
        case BorrowOriginKind::Temp: {
            const TypeInfo* t = o.index < temps_.size() ? typeOf(*temps_[o.index].node) : nullptr;
            return !t || t == types_.builtins().t_caller_return_type || carriesPointer(t);
        }
        default:
            throw std::logic_error("borrow inference: unhandled BorrowOriginKind");
    }
}

bool BorrowInference::lookup(ISymbol name, BorrowOrigin& object) const {
    for (auto s = scopes_.rbegin(); s != scopes_.rend(); ++s)
        for (auto v = s->rbegin(); v != s->rend(); ++v)
            if (v->first == name) { object = v->second; return true; }
    return false;
}

BorrowOriginSet BorrowInference::contentsOf(const BorrowOrigin& o) const {
    auto it = contents_.find(contentsKey(o));
    if (it == contents_.end()) return {};
    BorrowOriginSet r;
    for (const auto& [field, set] : it->second) r.addAll(set, o.assumedAt);
    return r;
}

BorrowOriginSet BorrowInference::fieldContents(const BorrowOrigin& o, uint32_t field) const {
    if (field == kWholeField) return contentsOf(o);
    auto it = contents_.find(contentsKey(o));
    if (it == contents_.end()) return {};
    BorrowOriginSet r;
    for (const auto& [f, set] : it->second)   // never kHeapField: see its note
        if (f == field || f == kWholeField) r.addAll(set, o.assumedAt);
    return r;
}

BorrowOriginSet BorrowInference::readLocs(const BorrowLocs& locs) const {
    BorrowOriginSet r;
    for (const BorrowLoc& l : locs) r.addAll(fieldContents(l.obj, l.field), nullptr);
    return r;
}

BorrowOriginSet BorrowInference::objectsOf(const BorrowLocs& locs) {
    BorrowOriginSet r;
    for (const BorrowLoc& l : locs) r.add(l.obj);
    return r;
}

BorrowLocs BorrowInference::wholeLocs(const BorrowOriginSet& objects) const {
    BorrowLocs r;
    for (const BorrowOrigin& o : objects.items) r.push_back({o, kWholeField});
    return r;
}

// `{o0 r1 L3?}`: a parameter's object, a parameter's region, local 3; `?` = assumed.
std::string BorrowInference::renderSet(const BorrowOriginSet& s) {
    std::string out = "{";
    for (size_t i = 0; i < s.items.size(); ++i) {
        const BorrowOrigin& o = s.items[i];
        out += i ? " " : "";
        out += o.kind == BorrowOriginKind::ParamObj    ? "o"
             : o.kind == BorrowOriginKind::ParamDirect ? "t"
             : o.kind == BorrowOriginKind::ParamDeep   ? "d"
             : o.kind == BorrowOriginKind::Temp        ? "T" : "L";
        out += std::to_string(o.index) + (o.assumed ? "?" : "");
    }
    return out + "}";
}

BorrowOriginSet BorrowInference::deref(const BorrowOriginSet& s) const {
    BorrowOriginSet r;
    for (const BorrowOrigin& o : s.items) r.addAll(contentsOf(o), nullptr);
    return r;
}

BorrowOriginSet BorrowInference::closure(const BorrowOriginSet& s) const {
    return closureOf(s, false);
}

BorrowOriginSet BorrowInference::writableClosure(const BorrowOriginSet& s) const {
    return closureOf(s, true);
}

BorrowOriginSet BorrowInference::closureOf(const BorrowOriginSet& s, bool writableOnly) const {
    BorrowOriginSet out = s;
    // add() keeps the set sorted, so an object added during a pass may land before the cursor:
    // repeat until a pass adds nothing. Sets are small.
    bool grew = true;
    while (grew) {
        grew = false;
        const std::vector<BorrowOrigin> snapshot = out.items;
        for (const BorrowOrigin& o : snapshot)
            if (out.addAll(writableOnly ? writableContentsOf(o) : contentsOf(o), nullptr)) grew = true;
    }
    return out;
}

BorrowOriginSet BorrowInference::writableContentsOf(const BorrowOrigin& o) const {
    auto it = contents_.find(contentsKey(o));
    if (it == contents_.end()) return {};
    const TypeInfo* t = objectType(o);
    BorrowOriginSet r;
    for (const auto& [field, set] : it->second)
        if (!readOnlyField(t, field)) r.addAll(set, o.assumedAt);
    return r;
}

// Owning storage is needing cleanup: a destructor, its own or a member's, is what frees it.
bool BorrowInference::holdsStorage(const TypeInfo* t) const {
    return t && types_.needsCleanup(t);
}

// Only storage that can hold a pointer (copyCarriesPointer: the element type's question): a const
// view lets a callee write a string's characters, and no store of a pointer lands among those.
// Without this, every unknown comparator given two `const T` borrows of a T holding a string is
// assumed to make each point into the other (algorithm.phorm's sorts).
BorrowLocs BorrowInference::heapLocs(const BorrowOrigin& o, const TypeInfo* t) {
    if (!t) return {{o, kWholeField}};   // nothing known: anything of it
    if (managesStorage(t)) return copyCarriesPointer(t) ? BorrowLocs{{o, kWholeField}} : BorrowLocs{};
    BorrowLocs r;
    if (!t->isStruct()) return r;
    for (size_t i = 0; i < t->fields.names.size(); ++i) {
        const TypeInfo* f = t->fields.types[i];
        if (holdsStorage(f) && copyCarriesPointer(f)) r.push_back({o, t->fields.names[i].index()});
    }
    return r;
}

// Past an object the callee may not write -- a `const T*`'s pointee, a `const T` borrow -- can a
// store of a pointer land anywhere? Not in its fields (const). In the storage they own only where
// its elements can hold a pointer (heapLocs' question). Through a pointer field: anywhere in a
// non-const pointee that holds a pointer, and past a const one the same question again. `seen`
// holds the types being asked, so a cycle through pointers to const ends. Without this an unseen
// comparator given two `const Item*` is assumed to make each Item point into the other however
// little an Item holds.
bool BorrowInference::pastConstHoldsPointer(const TypeInfo* t, std::vector<const TypeInfo*>& seen) {
    if (!t) return true;   // nothing known: anything of it
    const TypeInfo* u = t->unwrap();
    if (std::find(seen.begin(), seen.end(), u) != seen.end()) return false;
    seen.push_back(u);
    if (managesStorage(u)) return copyCarriesPointer(u);
    if (u->isPointer()) {
        const TypeInfo* pointee = u->base;
        if (!pointee) return true;
        return pointee->isConst() ? pastConstHoldsPointer(pointee, seen) : carriesPointer(pointee);
    }
    // A struct's fields, and an enum's payloads (its `fields`, one per variant), each the same
    // question: a const `JsonValue` borrow, whose payloads all own their storage, lets an unseen
    // callee store no pointer anywhere (uge's turn driver handing a choice to a game's `resolve`
    // warned ~1,280 lines through its state's `JsonValue turn`).
    if (u->isStruct() || u->isEnum()) {
        for (const TypeInfo* f : u->fields.types)
            if (pastConstHoldsPointer(f, seen)) return true;
        return false;
    }
    return carriesPointer(u);   // a closure, a coroutine: as much as it can hold
}

bool BorrowInference::readOnlyField(const TypeInfo* t, uint32_t field) const {
    if (!t) return false;
    // Not every field of a const object: const is shallow, so its fields are not rebound but
    // a pointer in one still writes what it points at unless that is const. What an entry
    // holds is what is reached past the object (past its storage's elements, for storage it
    // owns): a store into the object or its storage lands in the object itself. So an entry
    // is read-only where no store can land in anything reached past them (an
    // Array<string_view>'s views point at const chars).
    std::vector<const TypeInfo*> seen;
    if (field == kWholeField || field == kHeapField) return contentsReadOnly(t, seen);
    const TypeInfo* u = t->unwrap();
    if (!u->isStruct()) return false;
    for (size_t i = 0; i < u->fields.names.size(); ++i) {
        if (u->fields.names[i].index() != field) continue;
        const TypeInfo* f = u->fields.types[i];
        if (!f) return false;
        if (holdsStorage(f)) return contentsReadOnly(f, seen);
        // A pointer to const whose pointee owns no storage: one that does keeps the storage
        // writable (heapLocs), and the object stands for it here.
        return f->isPointer() && f->unwrap()->base && f->unwrap()->base->isConst() &&
               !holdsStorage(f->unwrap()->base);
    }
    return false;
}

// Whether nothing reached past a `t` can be written through it. Storage it owns, at any depth,
// is the object itself (a store into it lands in the object), so past a storage-managing type's
// pointer fields the question is its elements'. Any other pointer must point at const memory
// owning no storage (shallow const leaves another object's storage writable), and past
// it the same question again. An Array<string_view>, a TypeRef holding a TypeField[]: every
// view points at const chars, so a store through the object can land only in the object.
// `seen` ends a cycle, a type reached again adding nothing new.
bool BorrowInference::contentsReadOnly(const TypeInfo* t, std::vector<const TypeInfo*>& seen) const {
    if (!t) return false;
    const TypeInfo* u = t->unwrap();
    if (std::find(seen.begin(), seen.end(), u) != seen.end()) return true;
    seen.push_back(u);
    switch (u->kind) {
        case TypeInfo::Kind::PRIMITIVE:
        case TypeInfo::Kind::FUNCTION_PTR:   // a function, never data
            return true;
        case TypeInfo::Kind::BUFFER:
            return contentsReadOnly(u->base, seen);
        case TypeInfo::Kind::POINTER:
            return u->base && u->base->isConst() && !holdsStorage(u->base) && contentsReadOnly(u->base, seen);
        case TypeInfo::Kind::STRUCT:
        case TypeInfo::Kind::ENUM:
            for (const TypeInfo* f : u->fields.types) {
                if (!f) return false;
                const TypeInfo* reached = managesStorage(u) && f->isPointer() ? f->unwrap()->base : f;
                if (!contentsReadOnly(reached, seen)) return false;
            }
            return true;
        default:
            return false;   // a closure, a coroutine, an actor: as much as it can reach
    }
}

const TypeInfo* BorrowInference::objectType(const BorrowOrigin& o) const {
    switch (o.kind) {
        case BorrowOriginKind::Local:
            return o.index < localTypes_.size() ? localTypes_[o.index] : nullptr;
        case BorrowOriginKind::Temp:
            return o.index < temps_.size() ? typeOf(*temps_[o.index].node) : nullptr;
        case BorrowOriginKind::ParamObj:
        case BorrowOriginKind::ParamDirect: {
            const TypeInfo* pt = fd_ && o.index + 1 < fd_->type->fields.types.size()
                                     ? fd_->type->fields.types[o.index + 1] : nullptr;
            if (!pt || o.kind == BorrowOriginKind::ParamObj) return pt;
            // The pointer's own base, its const kept: what a `const T*` points at is read-only.
            return pt->isPointer() ? pt->unwrap()->base : nullptr;
        }
        case BorrowOriginKind::ParamDeep:
            return nullptr;   // a deep object: of no one type
        default:
            throw std::logic_error("borrow inference: unhandled BorrowOriginKind");
    }
}

static BorrowRef borrowRefOf(const BorrowOrigin& o) {
    BorrowRef r;
    r.param = static_cast<uint16_t>(o.index);
    r.end = o.kind == BorrowOriginKind::ParamObj    ? BorrowEnd::Object
          : o.kind == BorrowOriginKind::ParamDirect ? BorrowEnd::Direct
                                                    : BorrowEnd::Deep;
    r.assumed = o.assumed;
    return r;
}

bool BorrowInference::paramPartOf(const BorrowOrigin& o, BorrowPartRef* out) const {
    if (o.isParam()) {
        *out = {borrowRefOf(o), ISymbol()};
        return true;
    }
    if (o.kind != BorrowOriginKind::Local) return false;
    auto twin = twinParam_.find(o.index);
    if (twin == twinParam_.end()) return false;
    BorrowRef r = borrowRefOf(twin->second.param);
    r.assumed = r.assumed || o.assumed;
    *out = {r, partName(twin->second.part)};
    return true;
}

uint32_t BorrowInference::subPart(uint32_t outer, ISymbol inner) const {
    if (inner.empty()) return outer;
    if (outer == BorrowArgSides::kWholePart) return partIndex(inner);
    return partIndex(ISymbol::intern(std::string(partName(outer).c_str()) + "." + inner.c_str()));
}

// Stores pointers into the objects of `from` into object `o`. Into a parameter's object or
// region, that is a fact a caller needs: which of the callee's parameters it now points into.
BorrowOriginSet& BorrowInference::contentsAt(const BorrowOrigin& o, uint32_t field) {
    auto& fields = contents_[contentsKey(o)];
    auto it = std::find_if(fields.begin(), fields.end(),
                           [&](const auto& entry) { return entry.first == field; });
    if (it == fields.end()) {
        fields.push_back({field, BorrowOriginSet()});
        it = fields.end() - 1;
    }
    return it->second;
}

void BorrowInference::addContents(const BorrowOrigin& o, uint32_t field, const BorrowOriginSet& from) {
    if (from.empty() || !holds(o)) return;
    if (contentsAt(o, field).addAll(from, o.assumedAt)) {
        changed_ = true;
        if (trace_ && !o.isParam()) {
            BorrowOriginSet self;
            self.add(o);
            std::fprintf(stderr, "[borrow-trace] %s: %s holds %s from %s\n", traceFn_.c_str(),
                         renderSet(self).c_str(), renderSet(from).c_str(), traceSite_.c_str());
        }
    }
    // A store names whole parameters: a part's storage (a parameter's twin) is its parameter's.
    BorrowPartRef into;
    if (!paramPartOf(o, &into)) return;
    for (const BorrowOrigin& f : from.items) {
        BorrowPartRef fromRef;
        if (!paramPartOf(f, &fromRef) || contentsKey(f) == contentsKey(o)) continue;
        BorrowStore st;
        st.into = into.ref;
        st.from = fromRef.ref;
        st.into.assumed = st.from.assumed = st.into.assumed || st.from.assumed;
        // A parameter's object points at its direct objects, which hold its deep ones (the
        // seed). Storing a deeper end of a parameter into a shallower end of the same one adds
        // nothing reachable; at a caller it would only flatten what the argument holds.
        if (st.into.param == st.from.param && st.from.end > st.into.end) continue;
        if (trace_ && std::find(stores_.begin(), stores_.end(), st) == stores_.end()) {
            std::fprintf(stderr, "[borrow-trace] %s: store %s<%s from %s\n", traceFn_.c_str(),
                         borrowRefText(st.into).c_str(), borrowRefText(st.from).c_str(),
                         traceSite_.c_str());
        }
        stores_.push_back(st);
    }
}

// What an object holds before the body runs (a parameter's own region): contents, never a
// store the body made, so no fact.
void BorrowInference::seedContents(const BorrowOrigin& o, uint32_t field, const BorrowOriginSet& from) {
    if (!holds(o)) return;
    if (contentsAt(o, field).addAll(from, nullptr)) changed_ = true;
}

void BorrowInference::store(const BorrowLocs& into, const BorrowOriginSet& from) {
    if (from.empty()) return;
    for (const BorrowLoc& l : into) addContents(l.obj, l.field, from);
}

// The value `e` has once it becomes a `target`: read through an auto-deref'd pointer (a `T*`
// where a T is wanted, a for-each cursor), or made by a converting constructor.
BorrowOriginSet BorrowInference::convertTo(const Node& e, const TypeInfo* target) {
    const TypeInfo* from = typeOf(e);
    if (target && from && !target->isPointer() && from->pointsTo(target)) return deref(value(e));
    if (target && from && argNeedsConversion(types_, callables_, target, from)) {
        const CallableInfo* ctor = callables_.findConstructor(target, {from});
        if (!ctor)
            throw std::logic_error("borrow inference: a conversion with no constructor");
        return call(e, ctor, {&e});
    }
    return value(e);
}

// `e` bound to a destination of type `target` (a declaration's initializer, an assignment's
// value). A named place is COPIED there (IRGen's effectivelyOwnedExpr decides, as for
// genVarDecl). A copy that can hold no pointer it does not own points into nothing -- a struct
// of a string and numbers too, whose string the copy constructs afresh. A copy of a type that
// manages storage points where the source's storage points -- its value -- never into the
// source: the copy constructor's contract (applyCopyContract); any other copy copies its
// pointers as they are. A fresh value -- a call's result, `move(x)`, a conversion's
// construction -- is moved and keeps what it points into.
BorrowOriginSet BorrowInference::boundValue(const Node& e, const TypeInfo* target) {
    BorrowOriginSet v = convertTo(e, target);
    const TypeInfo* t = target ? target->unwrap() : nullptr;
    const TypeInfo* from = typeOf(e);
    // borrow-trace-fn: each decision below, so two compiles' different answers have a name.
    auto decide = [&](const char* why, const BorrowOriginSet& out) {
        if (trace_)
            std::fprintf(stderr, "[borrow-trace] %s: bound line %d target=%s from=%s value=%s -> %s (%s) "
                         "registry=%p\n", traceFn_.c_str(), e.line, t ? t->traceName().c_str() : "-",
                         from ? from->traceName().c_str() : "-", renderSet(v).c_str(), renderSet(out).c_str(), why,
                         (const void*)&callables_);
        return out;
    };
    if (!t || t->isPointer()) return decide("no target / pointer target", v);
    if (effectivelyOwnedExpr(e)) return decide("effectively owned expression", v);
    if (from && argNeedsConversion(types_, callables_, target, from)) return decide("needs a conversion", v);
    if (!copyCarriesPointer(t)) return decide("copyCarriesPointer=0", {});
    if (!managesStorage(t)) return decide("managesStorage=0", v);
    // The source itself, by its place (read unchecked: `v` was the checked read).
    const bool saved = assignTarget_;
    assignTarget_ = true;
    const BorrowOriginSet source = objectsOf(place(e));
    assignTarget_ = saved;
    BorrowOriginSet r;
    for (const BorrowOrigin& o : v.items) {
        bool own = false;
        for (const BorrowOrigin& s : source.items)
            own = own || (o.kind == s.kind && (o.kind == BorrowOriginKind::Local
                                                   ? ownerOf(o.index) == ownerOf(s.index)
                                                   : o.index == s.index));
        if (!own) r.add(o);
    }
    if (trace_)
        std::fprintf(stderr, "[borrow-trace] %s: bound line %d source=%s (what the value's own storage holds, dropped)\n",
                     traceFn_.c_str(), e.line, renderSet(source).c_str());
    return decide("manages storage: the source's own objects dropped", r);
}

// A fixed buffer's builtin `begin` / `end` / `back`: IRGen lowers it to an address inside the
// buffer argument itself.
bool BorrowInference::isBufferAccessor(const CallableInfo* callee) const {
    if (callee->kind != CallableInfo::ImplKind::INTRINSIC || callee->signature.size() != 2) return false;
    const TypeInfo* p = callee->signature[1];
    if (!p || !p->isBuffer()) return false;
    return callee->name == ISYM("begin") || callee->name == ISYM("end") || callee->name == ISYM("back");
}

const Node* BorrowInference::namedObject(const Node& arg, bool memberOnly, uint32_t* part) const {
    auto strip = [](const Node* n) {
        while (n) {
            if (n->kind == NodeKind::GRAFT_DIRECTIVE && n->graftDirective.resolvedExpr) n = n->graftDirective.resolvedExpr.get();
            else if (n->kind == NodeKind::MOVE_EXPR) n = n->moveExpr.value.get();
            else if (n->kind == NodeKind::CAST_EXPR) n = n->castExpr.operand.get();   // u8*(arr.ptr)
            else break;
        }
        return n;
    };
    const Node* e = strip(&arg);
    if (memberOnly) {
        // `x.ptr`: the object whose storage it is, x, must manage it.
        if (!e || e->kind != NodeKind::MEMBER_ACCESS) return nullptr;
        const Node* owner = strip(e->memberAccess.object.get());
        const TypeInfo* ot = owner ? typeOf(*owner) : nullptr;
        if (!managesStorage(ot && ot->isPointer() ? ot->pointee() : ot)) return nullptr;
        e = owner;
    }
    if (e && e->kind == NodeKind::UNARY && !e->unary.resolvedOp &&
        (e->unary.lexeme == sym::OP_AMPERSAND || e->unary.lexeme == sym::OP_STAR))
        e = strip(e->unary.operand.get());
    return e ? rootOf(*e, part) : nullptr;
}

BorrowOriginSet BorrowInference::namedObjects(const Node& named, const Node& arg) {
    const TypeInfo* t = typeOf(named);
    const bool addressTaken = arg.kind == NodeKind::UNARY && arg.unary.lexeme == sym::OP_AMPERSAND;
    if (t && t->isPointer() && !addressTaken) {
        // A pointer names a whole local only when it points at the local's own type: `&a` of an
        // `int[] a`, not `&sc.touched`, an `int[]` inside a struct --
        // a part, which a field can never be the type of its enclosing struct for.
        // The same for what a parameter reaches (regex's `sc` is a `DfaClosureScratch*`): its
        // bound object has the parameter's type, its direct objects the pointee's.
        const TypeInfo* pointee = t->pointee() ? t->pointee()->unwrap() : nullptr;
        BorrowOriginSet r;
        for (const BorrowOrigin& o : value(named).items) {
            const TypeInfo* ot = objectType(o);
            if (ot && pointee && ot->unwrap() != pointee) continue;
            r.add(o);
        }
        return r;
    }
    const bool saved = assignTarget_;
    assignTarget_ = true;   // naming the variable is not reading it
    BorrowOriginSet r = objectsOf(place(named));
    assignTarget_ = saved;
    return r;
}

// A parameter of the body's own, its storage freed or moved: a fact. `named` resolves to the
// parameter's bound object (a by-value parameter with a destructor) or to the local holding a
// pointer parameter; anything else is a local of the body's, which no caller sees.
void BorrowInference::recordFrees(const Node& named, ISymbol part, const BorrowOriginSet& objects,
                                  bool may) {
    BorrowOrigin o;
    if (!lookup(named.identifier.name, o)) return;
    BorrowRef r;
    BorrowOrigin expect;
    if (o.kind == BorrowOriginKind::ParamObj) {
        r.param = static_cast<uint16_t>(o.index);
        r.end = BorrowEnd::Object;
        expect = o;
    } else if (o.kind == BorrowOriginKind::Local && paramLocals_.count(o.index)) {
        r.param = static_cast<uint16_t>(paramLocals_.at(o.index));
        r.end = BorrowEnd::Direct;
        expect = {BorrowOriginKind::ParamDirect, r.param, false};
    } else {
        return;
    }
    // Sure only while the variable still names that parameter alone (not rebound with `=@`).
    const bool alone = objects.items.size() == 1 && objects.items[0].key() == expect.key();
    r.assumed = may || !alone;
    const BorrowPartRef freed{r, part};
    if (trace_)
        std::fprintf(stderr, "[borrow-trace] %s: frees %s from %s\n", traceFn_.c_str(),
                     borrowPartText(freed).c_str(), traceSite_.c_str());
    frees_.push_back(freed);
}

ISymbol BorrowInference::partName(uint32_t part) const {
    if (part == BorrowArgSides::kWholePart) return ISymbol();
    auto it = partNames_.find(part);
    if (it == partNames_.end()) throw std::logic_error("borrow inference: a part with no name");
    return it->second;
}

uint32_t BorrowInference::partIndex(ISymbol part) const {
    if (part.empty()) return BorrowArgSides::kWholePart;
    partNames_.emplace(part.index(), part);
    return part.index();
}

bool BorrowInference::partWithin(uint32_t inner, uint32_t outer) const {
    if (outer == BorrowArgSides::kWholePart || inner == outer) return true;
    if (inner == BorrowArgSides::kWholePart) return false;
    const std::string in = partName(inner).c_str();
    const std::string out = partName(outer).c_str();
    return in.size() > out.size() && in.compare(0, out.size(), out) == 0 && in[out.size()] == '.';
}

void BorrowInference::endStorage(const BorrowOriginSet& objects, uint32_t part, bool sure,
                                 const Node& site, const std::string& what) {
    // A local's own storage, or a parameter's: the part named and every part inside it (all of
    // them for the whole); a twin or a dead copy is a part of another object's. Nothing to end
    // where nothing ever pointed in (no twin).
    std::vector<std::pair<uint32_t, uint32_t>> twins;   // (twin, its part)
    for (const BorrowOrigin& o : objects.items) {
        if (o.isParam()) {
            BorrowOrigin key = o;
            key.assumed = false;
            for (auto p = paramTwin_.lower_bound({key.key(), 0u});
                 p != paramTwin_.end() && p->first.first == key.key(); ++p)
                if (partWithin(p->first.second, part)) twins.push_back({p->second, p->first.second});
        } else if (o.kind == BorrowOriginKind::Local && !heapOwner_.count(o.index) &&
                   !twinParam_.count(o.index)) {
            for (auto t = heapTwin_.lower_bound({o.index, 0u});
                 t != heapTwin_.end() && t->first.first == o.index; ++t)
                if (partWithin(t->first.second, part)) twins.push_back({t->second, t->first.second});
        }
    }
    if (trace_) {
        std::string ended;
        for (const auto& [twin, twinPart] : twins)
            ended += " L" + std::to_string(twin) + "('" + partName(twinPart).c_str() + "')";
        std::fprintf(stderr, "[borrow-trace] %s: line %d %s ends part '%s' of %s: twins%s\n", traceFn_.c_str(),
                     site.line, what.c_str(), partName(part).c_str(), renderSet(objects).c_str(),
                     ended.empty() ? " none" : ended.c_str());
    }
    for (const auto& [twin, twinPart] : twins) {
        auto [it, made] = deadCopy_.try_emplace({twin, &site}, 0u);
        if (made) {
            it->second = static_cast<uint32_t>(localTypes_.size());
            localTypes_.push_back(localTypes_[twin]);
            localInfo_.push_back(localInfo_[twin]);
            localAlive_.push_back(true);   // read through deadStorage_, never as a local
            // The dead copy keeps its object's contents entry: a local's, or a parameter's.
            auto p = twinParam_.find(twin);
            if (p != twinParam_.end()) twinParam_.emplace(it->second, p->second);
            else heapOwner_.emplace(it->second, heapOwner_.at(twin));
            deadStorage_[it->second] = {what, site.line, site.getLocation(), sure, twinPart};
        }
        const uint32_t dead = it->second;
        for (auto& [key, fields] : contents_)
            for (auto& [field, set] : fields) {
                BorrowOriginSet moved;
                for (BorrowOrigin p : set.items) {
                    if (p.kind == BorrowOriginKind::Local && p.index == twin) p.index = dead;
                    moved.add(p);
                }
                set = std::move(moved);
            }
    }
}

void BorrowInference::applyFrees(const CallableInfo* callee, const BorrowFacts& f,
                                 const std::vector<const Node*>& args) {
    if (f.frees.empty()) return;
    const auto& b = callables_.builtins();
    const bool rawBlock = callee == b.mem_realloc || callee == b.mem_free;
    for (const BorrowPartRef& freed : f.frees) {
        if (freed.ref.param >= args.size()) continue;
        const Node& arg = *args[freed.ref.param];
        uint32_t part = BorrowArgSides::kWholePart;
        const Node* named = namedObject(arg, rawBlock, &part);
        if (!named) continue;   // through another object's pointer field, or no variable at all
        part = subPart(part, freed.part);
        const BorrowOriginSet objects = namedObjects(*named, arg);
        if (checking_)
            endStorage(objects, part, !freed.ref.assumed && objects.items.size() == 1, arg,
                       std::string("the call to `") + callee->name.c_str() + "`");
        else
            recordFrees(*named, partName(part), objects, freed.ref.assumed);
    }
}

BorrowFacts BorrowInference::factsOf(const CallableInfo* callee) {
    // A callable with no body to read: what its result may point into follows from what
    // it is. A builtin's semantics are known: its pointer result points at the objects its
    // pointer arguments point at (`realloc` hands back the block it was given), and that is no
    // assumption. An extern's is unknown, so its result is assumed to point anywhere its
    // pointer arguments reach, and every reference says so.
    auto fromSignature = [&](bool assumed) {
        BorrowFacts f;
        f.known = true;
        for (size_t i = 1; i < callee->signature.size(); ++i) {
            const TypeInfo* p = callee->signature[i];
            if (!p || p == types_.builtins().t_void || !carriesPointer(p)) continue;
            BorrowRef r;
            r.param = static_cast<uint16_t>(i - 1);
            r.end = BorrowEnd::Direct;
            r.assumed = assumed;
            f.result.push_back({r, ISymbol()});
            if (assumed) {
                r.end = BorrowEnd::Deep;
                f.result.push_back({r, ISymbol()});
            }
        }
        return f;
    };
    switch (callee->kind) {
        case CallableInfo::ImplKind::FUNCTION:
            if (callee->synthesized) return fromSignature(false);
            // A body checked after its check's own pass is inferred now (resolveBorrowBodies).
            if (!callee->borrowFacts.known) callables_.resolveBorrowBody(callee);
            if (!callee->borrowFacts.known)
                throw std::logic_error(std::string("borrow inference: no facts for '") +
                                       callee->mangledName.c_str() + "'");
            return callee->borrowFacts;
        case CallableInfo::ImplKind::EXTERN:
            return fromSignature(true);
        case CallableInfo::ImplKind::IR_OP:
            return fromSignature(false);   // pointer arithmetic: into its operands
        case CallableInfo::ImplKind::INTRINSIC:
        case CallableInfo::ImplKind::NATIVE: {
            // A builtin's semantics are known one by one. Two return a pointer into an
            // argument: `realloc` (the block it was given) and a buffer's `begin` / `end` /
            // `back` (an element of the buffer). Every other pointer a builtin returns is fresh
            // memory (`alloc`), static text, or an opaque handle (`_file_open`).
            BorrowFacts f;
            f.known = true;
            BorrowRef r;
            r.param = 0;
            // `realloc` and `free` free the block they are given: applyFrees maps it
            // to an object only when the argument is that object's own pointer field.
            if (callee == callables_.builtins().mem_realloc || callee == callables_.builtins().mem_free) {
                BorrowPartRef freed;
                freed.ref.param = 0;
                freed.ref.end = BorrowEnd::Direct;
                f.frees.push_back(freed);
            }
            if (callee == callables_.builtins().mem_realloc) {
                r.end = BorrowEnd::Direct;
                f.result.push_back({r, ISymbol()});
            } else if (isBufferAccessor(callee)) {
                r.end = BorrowEnd::Object;
                f.result.push_back({r, ISymbol()});
            }
            return f;
        }
        case CallableInfo::ImplKind::GENERIC:
            throw std::logic_error(std::string("borrow inference: a call to the template '") +
                                   callee->mangledName.c_str() + "', not a specialization");
        default:
            throw std::logic_error("borrow inference: unhandled CallableInfo::ImplKind");
    }
}

BorrowArgSides BorrowInference::bind(const Node& arg, const TypeInfo* paramType, bool movesOwning) {
    BorrowArgSides s = bindDirect(arg, paramType, movesOwning);
    s.deep = closure(deref(s.direct));
    BorrowOriginSet held;
    for (const BorrowOrigin& o : s.direct.items) held.addAll(writableContentsOf(o), nullptr);
    s.writableDeep = writableClosure(held);
    return s;
}

// bind without the closure: the object the parameter binds to and what its value points at.
// `movesOwning`: the callee takes an owning argument over (`send`, a coroutine function's
// environment), so it binds to no object of the caller's and makes no temporary of the
// statement's.
BorrowArgSides BorrowInference::bindDirect(const Node& arg, const TypeInfo* paramType, bool movesOwning) {
    BorrowArgSides s;
    {
        // Which part of its variable the argument is (`foo.items`, `&foo.items`): a view the
        // callee returns into it is into that part's storage.
        const Node* a = &arg;
        if (a->kind == NodeKind::UNARY && a->unary.lexeme == sym::OP_AMPERSAND && !a->unary.resolvedOp)
            a = a->unary.operand.get();
        if (!rootOf(*a, &s.part)) s.part = BorrowArgSides::kWholePart;
    }
    const TypeInfo* argType = typeOf(arg);
    if (!paramType) {                       // past a variadic signature
        s.direct = value(arg);
        return s;
    }
    if (argBindsThroughPointee(types_, callables_, paramType, argType)) {
        // Auto-ref: the parameter points at the argument (or at its conversion).
        const TypeInfo* pointee = paramType->pointee();
        if (argType && pointee && argType->unwrap() != pointee->unwrap())
            s.direct = convertTo(arg, pointee);
        else
            s.direct = objectsOf(place(arg));
        return s;
    }
    if (paramType->isRvalueRef()) {         // `T&&`: the object itself, moved from
        // A named object (or `move(x)`) is the caller's; a temporary is the callee's from here
        // (IRGen moves it in, and the callee drops it), not a temporary of the statement.
        if (arg.isLValue() || arg.kind == NodeKind::MOVE_EXPR) s.obj = objectsOf(place(arg));
        s.direct = value(arg);
        return s;
    }
    if (paramType->isPointer()) {
        s.direct = value(arg);
        return s;
    }
    // By value. A type with a destructor is borrowed (the caller's object, or a temporary)
    // unless the callee moves it in; anything else is copied, so the callee's parameter is
    // its own.
    const bool borrowed = types_.needsCleanup(paramType) && !movesOwning;
    if (argType && argType->pointsTo(paramType)) {   // auto-deref
        BorrowOriginSet pointee = value(arg);
        if (borrowed) s.obj = pointee;
        s.direct = deref(pointee);
        return s;
    }
    if (argType && argNeedsConversion(types_, callables_, paramType, argType)) {
        s.direct = convertTo(arg, paramType);
        return s;
    }
    s.direct = value(arg);
    if (borrowed) s.obj = objectsOf(place(arg));
    return s;
}

BorrowOriginSet BorrowInference::call(const Node& site, const CallableInfo* callee,
                                      const std::vector<const Node*>& args) {
    if (callees_) callees_->push_back(callee);
    std::vector<BorrowArgSides> sides;
    sides.reserve(args.size());
    const auto& sig = callee->signature;
    for (size_t i = 0; i < args.size(); ++i) {
        const TypeInfo* p = (i + 1 < sig.size()) ? sig[i + 1] : nullptr;
        if (p == types_.builtins().t_void) p = nullptr;
        sides.push_back(bind(*args[i], p, callee->movesOwningArgs));
    }
    return apply(site, callee, sides, args);
}

const BorrowAssumption* BorrowInference::assume(const Node& site, const CallableInfo* callee) {
    return &assumptions_.try_emplace({&site, callee}, BorrowAssumption{&site, callee}).first->second;
}

std::string BorrowInference::assumedText(const BorrowOrigin& o) const {
    if (!o.assumed || !o.assumedAt) return "";
    const BorrowAssumption& a = *o.assumedAt;
    const std::string line = " on line " + std::to_string(a.site->line);
    if (!a.callee) return " -- assumed: the call through a function pointer or closure" + line + " cannot be seen into";
    const std::string name = std::string("`") + a.callee->name.c_str() + "`";
    if (a.callee->kind == CallableInfo::ImplKind::EXTERN)
        return " -- assumed: the extern " + name + " called" + line + " cannot be seen into";
    return " -- assumed: the call to " + name + line + " reaches code that cannot be seen into";
}

BorrowOriginSet BorrowInference::apply(const Node& site, const CallableInfo* callee,
                                       const std::vector<BorrowArgSides>& sides,
                                       const std::vector<const Node*>& args) {
    BorrowFacts f = factsOf(callee);
    const BorrowAssumption* assumed = nullptr;   // made on the first assumed fact used
    // What an end of the fact stands for here: read (`at`), or stored into (`storeAt`).
    auto sideOf = [&](const BorrowRef& r, bool into) {
        BorrowOriginSet s;
        if (r.param >= sides.size()) return s;
        if (r.assumed && !assumed) assumed = assume(site, callee);
        s.addAll(into ? sides[r.param].storeAt(r.end) : sides[r.param].at(r.end), r.assumed ? assumed : nullptr);
        return s;
    };
    auto side = [&](const BorrowRef& r) { return sideOf(r, false); };
    const int line = args.empty() ? 0 : args[0]->line;
    for (const BorrowStore& st : f.stores) {
        if (trace_) {
            traceSite_ = std::string("line ") + std::to_string(line) + " call " + callee->name.c_str() +
                         " (its " + borrowRefText(st.into) + "<" + borrowRefText(st.from) + ": into " +
                         renderSet(sideOf(st.into, true)) + " from " + renderSet(side(st.from)) + ")";
        }
        store(wholeLocs(sideOf(st.into, true)), side(st.from));
    }
    // memcpy / memmove copy the bytes of what the source points to: pointers only when the
    // source's own (pre-conversion) pointee type holds them. Appending a string's characters
    // copies no pointer.
    const auto& b = callables_.builtins();
    if ((callee == b.mem_copy || callee == b.mem_move) && args.size() >= 2 && sides.size() >= 2) {
        const TypeInfo* srcType = typeOf(*args[1]);
        const TypeInfo* pointee = srcType && srcType->isPointer() ? srcType->pointee() : nullptr;
        if (pointee && mayCarry(pointee)) {
            if (trace_) traceSite_ = std::string("line ") + std::to_string(line) + " " + callee->name.c_str();
            // The source's pointees' contents land in the destination's pointees.
            store(wholeLocs(sides[0].direct), deref(sides[1].direct));
        }
    }
    // Before the result: what the call returns into its argument's storage is the NEW storage.
    applyFrees(callee, f, args);
    BorrowOriginSet r;
    const TypeInfo* ret = callee->signature.empty() ? nullptr : callee->signature[0];
    if (ret && !mayCarry(ret)) return r;
    for (const BorrowPartRef& res : f.result) {
        const BorrowRef& ref = res.ref;
        // Into an argument that manages storage -- by value (its object) or by pointer (what
        // it points at) -- is into that storage: an object that manages one is its heap. Into
        // a part is into that part's storage, under the argument's own part.
        const TypeInfo* p = ref.param + 1u < callee->signature.size() ? callee->signature[ref.param + 1] : nullptr;
        const TypeInfo* pu = p ? p->unwrap() : nullptr;
        const TypeInfo* owner = !pu ? nullptr
                              : ref.end == BorrowEnd::Object && !pu->isPointer() ? pu
                              : ref.end == BorrowEnd::Direct && pu->isPointer()  ? pu->pointee()
                              : nullptr;
        const uint32_t argPart = ref.param < sides.size() ? sides[ref.param].part : BorrowArgSides::kWholePart;
        if (!res.part.empty() || managesStorage(owner))
            r.addAll(intoStorage(side(ref), subPart(argPart, res.part)), nullptr);
        else r.addAll(side(ref), nullptr);
    }
    return r;
}

// A call through a function pointer or closure: the callee is unknown, so its result is assumed
// to reach every pointer-carrying argument and the callee's own environment, and it is assumed
// to store each argument through every argument it may write through: a pointer's pointees, a
// BORROWED by-value aggregate's caller object (bindDirect's obj), and for any argument what its
// value points at and what is writable past that. Const is shallow: a `const T*` or a borrowed
// `const T` keeps the callee out of the object's own fields, not out of the storage those
// fields own (heapLocs) nor what its pointers reach; a `T* const` keeps nothing out.
BorrowOriginSet BorrowInference::indirectCall(const Node& site) {
    const Node& calleeExpr = *site.call.callee;
    BorrowOriginSet env = closure(value(calleeExpr));
    const TypeInfo* ft = typeOf(calleeExpr);
    const TypeInfo* fu = ft ? ft->unwrap() : nullptr;
    if (fu && fu->isPointer() && fu->base) fu = fu->base->unwrap();   // a pointer to a closure
    auto paramAt = [&](size_t i) -> const TypeInfo* {
        return (fu && i + 1 < fu->fields.types.size()) ? fu->fields.types[i + 1] : nullptr;
    };
    // An unknown callee may reach anything its arguments reach -- a borrowed argument's object
    // too, whose address the callee can take -- and store into what it may write.
    std::vector<BorrowOriginSet> reach;
    std::vector<BorrowLocs> writable;   // where a store through argument i may land
    // `objects` whole, or only the storage they own when `t` is const (heapLocs).
    auto addWritable = [&](BorrowLocs& into, const BorrowOriginSet& objects, const TypeInfo* t) {
        if (t && t->isConst()) {
            for (const BorrowOrigin& o : objects.items) {
                BorrowLocs h = heapLocs(o, t->unwrap());
                into.insert(into.end(), h.begin(), h.end());
            }
        } else {
            BorrowLocs w = wholeLocs(objects);
            into.insert(into.end(), w.begin(), w.end());
        }
    };
    for (size_t i = 0; i < site.call.args.size(); ++i) {
        const TypeInfo* p = paramAt(i);
        BorrowArgSides s = bind(*site.call.args[i], p, false);   // a closure borrows
        BorrowOriginSet all = s.obj;
        all.addAll(s.direct, nullptr);
        all.addAll(s.deep, nullptr);
        reach.push_back(std::move(all));
        // Past an object the callee may not write (a `const T*`'s pointee, a `const T` borrow),
        // what is writable further on counts only where a pointer can land.
        const TypeInfo* constPast = !p                                                    ? nullptr
                                  : p->isPointer() && p->unwrap()->base && p->unwrap()->base->isConst() ? p->unwrap()->base
                                  : !p->isPointer() && p->isConst()                       ? p
                                  : nullptr;
        std::vector<const TypeInfo*> seen;
        const bool pastHolds = !constPast || pastConstHoldsPointer(constPast, seen);
        BorrowLocs into = pastHolds ? wholeLocs(s.writableDeep) : BorrowLocs{};
        if (p && p->isPointer()) {
            addWritable(into, s.direct, p->unwrap()->base);
        } else {
            addWritable(into, s.obj, p);
            // A by-value argument's pointers' targets, on the same terms as what lies further
            // past it: a `const T` borrow whose pointers reach nothing that holds a pointer
            // gives a store of one nowhere to land (a sort's comparator given two `const Draw`,
            // each pointing only at bytes, was assumed to make each point into the other).
            if (pastHolds) addWritable(into, s.direct, nullptr);
        }
        // What a pointer argument points at, or a by-value argument itself: if nothing in it,
        // following the storage it owns, can hold a pointer it does not own, a store of one has
        // nowhere to land, const or not. Its pointers are its own storage, and one into another
        // argument would be freed twice (uge's table of appliers, each handed a `State*` and a
        // `const JsonValue` action, was assumed to make the state point into the action).
        const TypeInfo* target = !p ? nullptr : p->isPointer() ? p->unwrap()->base : p;
        if (target && !copyCarriesPointer(target)) into.clear();
        if (trace_) {
            BorrowOriginSet shown;
            for (const BorrowLoc& l : into) shown.add(l.obj);
            std::fprintf(stderr, "[borrow-trace] %s: line %d indirect call, argument %zu: direct %s, writable deep %s, a store may land in %s\n",
                         traceFn_.c_str(), site.line, i, renderSet(s.direct).c_str(), renderSet(s.writableDeep).c_str(),
                         renderSet(shown).c_str());
        }
        writable.push_back(std::move(into));
    }
    const BorrowAssumption* assumed = assume(site, nullptr);
    for (size_t i = 0; i < reach.size(); ++i) {
        if (writable[i].empty()) continue;
        for (size_t j = 0; j < reach.size(); ++j) {
            if (j == i) continue;
            BorrowOriginSet from;
            from.addAll(reach[j], assumed);
            if (trace_) traceSite_ = std::string("line ") + std::to_string(site.line) + " indirect call";
            store(writable[i], from);
        }
    }
    const TypeInfo* ret = typeOf(site);
    BorrowOriginSet r;
    // A result that owns its storage frees it, so that storage is no argument's: it points
    // into the arguments only through what the storage holds, the copy contract's question (an
    // `int[]` or `JsonValue[]` handed back points into nothing; a `string_view[]` may).
    if (ret && (!mayCarry(ret) || !copyCarriesPointer(ret))) return r;
    r.addAll(env, assumed);
    for (const auto& s : reach) r.addAll(s, assumed);
    return r;
}

// Where an lvalue's storage is: what a `&` of it points into, and what a store to it writes.
BorrowLocs BorrowInference::place(const Node& e) {
    switch (e.kind) {
        case NodeKind::IDENTIFIER: {
            BorrowOrigin o;
            if (lookup(e.identifier.name, o)) {
                if (!assignTarget_) useCheck(o, e, e.identifier.name);   // a field read or `&x`
                return {{o, kWholeField}};
            }
            return {};   // a global: static storage, never dies
        }
        case NodeKind::MEMBER_ACCESS: {
            const uint32_t field = e.memberAccess.member.index();
            const TypeInfo* ot = typeOf(*e.memberAccess.object);
            BorrowLocs r;
            if (ot && ot->isPointer()) {
                for (const BorrowOrigin& o : value(*e.memberAccess.object).items) r.push_back({o, field});
            } else {
                for (const BorrowLoc& l : place(*e.memberAccess.object)) r.push_back({l.obj, field});
            }
            return r;
        }
        case NodeKind::INDEX: {
            if (e.index.resolvedOp) {
                std::vector<const Node*> args{e.index.array.get()};
                for (const auto& i : e.index.indices) args.push_back(i.get());
                BorrowOriginSet r = call(e, e.index.resolvedOp, args);
                return e.index.resultIsValue ? BorrowLocs{} : wholeLocs(r);
            }
            for (const auto& i : e.index.indices) value(*i);
            const TypeInfo* at = typeOf(*e.index.array);
            if (at && at->isPointer()) return wholeLocs(value(*e.index.array));
            return place(*e.index.array);   // an element of a buffer is in the buffer's field
        }
        case NodeKind::UNARY:
            if (e.unary.lexeme == sym::OP_STAR) return wholeLocs(value(*e.unary.operand));
            value(e);
            return {};
        case NodeKind::GRAFT_DIRECTIVE:
            if (!e.graftDirective.resolvedExpr)
                throw std::logic_error("borrow inference: an unexpanded graft in a checked body");
            return place(*e.graftDirective.resolvedExpr);
        case NodeKind::MOVE_EXPR:
            return place(*e.moveExpr.value);
        case NodeKind::NULL_LITERAL:
            return {};   // no object: a null value is not stored anywhere
        case NodeKind::BLOCK_EXPR: {
            // The value is the block's own temporary only in the shape IRGen builds one for;
            // otherwise it is its trailing expression's (a call's result, a local).
            if (blockExprValueIsTemporary(types_, e, typeOf(e))) break;
            const auto& list = e.blockExpr.statements;
            if (list.empty() || !list.back() || list.back()->kind != NodeKind::EXPR_STMT) break;
            pushScope();
            for (size_t i = 0; i + 1 < list.size(); ++i)
                if (list[i]) stmt(*list[i]);
            BorrowLocs r = place(*list.back()->exprStmt.expr);
            popScope();
            return r;
        }
        default:
            break;
    }
    {
        // A temporary: its storage dies with its frame. The facts never name one, so the
        // inference has no object for it; the check does.
        value(e);
        if (!checking_) return {};
        return {{BorrowOrigin{BorrowOriginKind::Temp, makeTemp(e), false}, kWholeField}};
    }
}

BorrowOriginSet BorrowInference::value(const Node& e) {
    BorrowOriginSet r = valueOf(e);
    const TypeInfo* t = typeOf(e);
    if (t && !carriesPointer(t)) return {};
    return r;
}

BorrowOriginSet BorrowInference::valueAssignment(const Node& e) {
    const Node& l = *e.binary.left;
    const Node& r = *e.binary.right;
    const TypeInfo* lt = typeOf(l);
    BorrowLocs into;
    BorrowOriginSet from;
    // Writing a variable is not reading it: its target is computed unchecked.
    auto target = [&](const Node& n) {
        const bool saved = assignTarget_;
        assignTarget_ = true;
        BorrowLocs locs = place(n);
        assignTarget_ = saved;
        return locs;
    };
    bool rebindsWhole = false;   // the variable itself takes the new value
    if (sym::isPointerAssignmentOp(e.binary.lexeme)) {
        from = value(r);
        into = target(l);
        rebindsWhole = e.binary.lexeme == sym::OP_ASSIGN_AT;
        BorrowOrigin rebound;
        if (rebindsWhole && l.kind == NodeKind::IDENTIFIER && lookup(l.identifier.name, rebound) &&
            rebound.kind == BorrowOriginKind::Local && !paramLocals_.count(rebound.index))
            notePointeePath(rebound.index, r);
    } else if (lt && lt->isPointer()) {
        // `p = v` writes THROUGH p, auto-dereferencing both sides.
        from = boundValue(r, lt->pointee());
        into = wholeLocs(value(l));
    } else {
        from = boundValue(r, lt);
        into = target(l);
        rebindsWhole = e.binary.lexeme == sym::OP_ASSIGN;
    }
    if (trace_)
        traceSite_ = std::string("line ") + std::to_string(e.line) + " assignment (into " +
                     renderSet(objectsOf(into)) + " from " + renderSet(from) + ")";
    // `x = v` over a whole storage-managing value destroys the old value's
    // storage (a `p = v` through a pointer writes the object p names); `x.ptr =@ q`
    // repoints a storage-managing object's own storage (Array's growth, string's
    // buffer). Before the store, so the new value's pointers are not taken for the
    // old storage's.
    // A whole value with cleanup overwritten (a plain struct's strings go too), or
    // a field of one; `foo.name = v` ends foo's `name` storage only.
    const Node* named = nullptr;
    uint32_t part = BorrowArgSides::kWholePart;
    if (e.binary.lexeme == sym::OP_ASSIGN) {
        // Through a pointer, only a pointer VARIABLE names the object written: a
        // pointer field (`arr.ptr = v`) writes an element.
        const bool through = lt && lt->isPointer();
        const TypeInfo* dt = through ? lt->pointee() : lt;
        if (dt && types_.needsCleanup(dt) && (!through || l.kind == NodeKind::IDENTIFIER))
            named = namedObject(l, false, &part);
    } else if (e.binary.lexeme == sym::OP_ASSIGN_AT && l.kind == NodeKind::MEMBER_ACCESS) {
        named = namedObject(l, true, &part);
    }
    if (named) {
        const BorrowOriginSet objects = namedObjects(*named, l);
        if (checking_) endStorage(objects, part, objects.items.size() == 1, e, "the assignment");
        else recordFrees(*named, partName(part), objects, false);
    }
    // The check follows the flow: `x = v` replaces what x points into. The
    // inference unions over the whole body instead.
    if (checking_ && rebindsWhole && l.kind == NodeKind::IDENTIFIER && into.size() == 1 &&
        into[0].obj.kind == BorrowOriginKind::Local)
        setWhole(into[0].obj, from);
    else
        store(into, from);
    return from;
}

BorrowOriginSet BorrowInference::valueIndex(const Node& e) {
    if (e.index.resolvedOp) {
        std::vector<const Node*> args{e.index.array.get()};
        for (const auto& i : e.index.indices) args.push_back(i.get());
        BorrowOriginSet r = call(e, e.index.resolvedOp, args);
        // By value, the call IS the element; by `T*`, the element is what it points at.
        return e.index.resultIsValue ? r : deref(r);
    }
    for (const auto& i : e.index.indices) value(*i);
    const TypeInfo* at = typeOf(*e.index.array);
    if (at && at->isPointer()) return deref(value(*e.index.array));
    // A buffer's elements are its own contents: in the field the buffer is.
    if (e.index.array->isLValue()) return readLocs(place(*e.index.array));
    return value(*e.index.array);
}

BorrowOriginSet BorrowInference::valueMemberAccess(const Node& e) {
    const Node& obj = *e.memberAccess.object;
    const uint32_t field = e.memberAccess.member.index();
    const TypeInfo* ot = typeOf(obj);
    // A pointer field of an object that manages raw storage -- a type with a user-written
    // destructor, which frees what its pointers hold -- points into that storage, which
    // is the object itself here. A type whose cleanup is only field-wise (an enum with an
    // owning payload: `Result<string, T*>`) owns nothing through a pointer field, which
    // points wherever it was set. A field that owns storage of its own does not point into
    // its container either: read out, it is copied (deeply) or moved -- only what ITS
    // contents point into carries over.
    const TypeInfo* ft = e.memberAccess.inferredType;
    // A read released by the field's rebind (noteReleasedReads) points into what the field
    // held, not into the object that owned it.
    const bool fieldOwns = (ft && types_.needsCleanup(ft)) || releasedReads_.count(&e) > 0;
    if (ot && ot->isPointer()) {
        BorrowOriginSet pointees = value(obj);
        BorrowOriginSet r;
        for (const BorrowOrigin& o : pointees.items) r.addAll(fieldContents(o, field), nullptr);
        const TypeInfo* pt = ot->pointee();
        if (managesStorage(pt) && !fieldOwns) r.addAll(pointees, nullptr);
        return r;
    }
    if (!obj.isLValue()) {
        // A field of a temporary struct, which the check has an object for.
        BorrowOriginSet r = value(obj);
        if (checking_ && managesStorage(ot) && !fieldOwns)
            r.addAll(objectsOf(place(obj)), nullptr);
        return r;
    }
    BorrowLocs locs = place(obj);
    BorrowOriginSet r;
    for (const BorrowLoc& l : locs) r.addAll(fieldContents(l.obj, field), nullptr);
    if (managesStorage(ot) && !fieldOwns) r.addAll(objectsOf(locs), nullptr);
    return r;
}

BorrowOriginSet BorrowInference::valueBlockExpr(const Node& e) {
    // Not a full statement: its trailing expression's temporaries are the enclosing
    // statement's (its own statements frame theirs), as IRGen places them. A ternary
    // arm is one of these.
    pushScope();
    BorrowOriginSet r;
    const auto& list = e.blockExpr.statements;
    for (size_t i = 0; i < list.size(); ++i) {
        if (!list[i]) continue;
        if (i + 1 == list.size() && list[i]->kind == NodeKind::EXPR_STMT)
            r = value(*list[i]->exprStmt.expr);
        else
            stmt(*list[i]);
    }
    popScopeKeepingObjects();
    return r;
}

BorrowOriginSet BorrowInference::capturedContents(const std::vector<ISymbol>& names) {
    BorrowOriginSet r;
    for (ISymbol n : names) {
        BorrowOrigin o;
        if (lookup(n, o)) r.addAll(contentsOf(o), nullptr);
    }
    return r;
}

// The objects a value's pointers point into.
BorrowOriginSet BorrowInference::valueOf(const Node& e) {
    switch (e.kind) {
        case NodeKind::LITERAL:
        case NodeKind::CHAR_LITERAL:
        case NodeKind::STRING_LITERAL:   // rodata
        case NodeKind::NULL_LITERAL:
        case NodeKind::SELF_EXPR:
        case NodeKind::LAMBDA:
        case NodeKind::RUN_EXPR:         // a compile-time constant
        case NodeKind::QUOTE_EXPR:       // syntax values, never run as code here
        case NodeKind::SPLICE_EXPR:
        case NodeKind::SPLICE_LIST_EXPR:
        case NodeKind::TYPE_REF:
        case NodeKind::TYPE_APPLY:
            return {};
        case NodeKind::BUFFER_LITERAL: {
            BorrowOriginSet r;
            for (const auto& el : e.bufferLiteral.elements) r.addAll(value(*el), nullptr);
            return r;
        }
        case NodeKind::STRUCT_LITERAL: {
            const TypeInfo* t = e.structLiteral.inferredType;
            BorrowOriginSet r;
            for (size_t i = 0; i < e.structLiteral.fieldValues.size(); ++i) {
                const TypeInfo* ft = (t && i < t->unwrap()->fields.types.size())
                                         ? t->unwrap()->fields.types[i] : nullptr;
                r.addAll(convertTo(*e.structLiteral.fieldValues[i], ft), nullptr);
            }
            return r;
        }
        case NodeKind::IDENTIFIER: {
            if (e.identifier.isFunctionRef) return {};
            BorrowOrigin o;
            if (lookup(e.identifier.name, o)) {
                useCheck(o, e, e.identifier.name);
                return contentsOf(o);
            }
            return {};   // a global: what it holds is not tracked
        }
        case NodeKind::UNARY: {
            const Node& op = *e.unary.operand;
            if (e.unary.lexeme == sym::OP_AMPERSAND && !e.unary.resolvedOp) return objectsOf(place(op));
            if (e.unary.lexeme == sym::OP_STAR) return deref(value(op));
            if (e.unary.resolvedOp) return call(e, e.unary.resolvedOp, {&op});
            BorrowOriginSet r = value(op);
            return mayCarry(e.unary.inferredType) ? r : BorrowOriginSet{};
        }
        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
            if (e.incDec.resolvedOp) return call(e, e.incDec.resolvedOp, {e.incDec.operand.get()});
            return value(*e.incDec.operand);
        case NodeKind::BINARY: {
            const Node& l = *e.binary.left;
            const Node& r = *e.binary.right;
            const bool userOp = e.binary.resolvedOp &&
                                e.binary.resolvedOp->kind != CallableInfo::ImplKind::IR_OP;
            if (userOp) return call(e, e.binary.resolvedOp, {&l, &r});
            if (sym::isAssignmentOp(e.binary.lexeme)) return valueAssignment(e);
            BorrowOriginSet a = value(l);
            BorrowOriginSet c = value(r);
            if (!mayCarry(e.binary.inferredType)) return {};
            a.addAll(c, nullptr);
            return a;
        }
        case NodeKind::CALL: {
            const CallableInfo* callee = e.call.resolvedCallable;
            if (!callee) return indirectCall(e);
            std::vector<const Node*> args;
            for (const auto& a : e.call.args) args.push_back(a.get());
            return call(e, callee, args);
        }
        case NodeKind::INDEX:
            return valueIndex(e);
        case NodeKind::MEMBER_ACCESS:
            return valueMemberAccess(e);
        case NodeKind::CLOSURE:
            return capturedContents(e.closure.capturedNames);
        case NodeKind::COROUTINE_LITERAL:
            return capturedContents(e.coroutineLiteral.capturedNames);
        case NodeKind::BLOCK_EXPR:
            return valueBlockExpr(e);
        case NodeKind::ENUM_VARIANT_EXPR: {
            // The payload is bound into the variant as an initializer is into a variable: a
            // `T*` dereferenced to a `T` payload, a named place copied.
            // With a payload it is a construction, never a bare tag: its type is the enum.
            const EnumVariantExprData& v = e.enumVariantExpr;
            if (!v.payload) return {};
            const TypeInfo* et = typeOf(e);
            if (!et) throw std::logic_error("borrow inference: an enum variant with no type");
            return boundValue(*v.payload, et->unwrap()->getVariantPayload(v.variantName));
        }
        case NodeKind::CAST_EXPR: {
            BorrowOriginSet r = value(*e.castExpr.operand);
            return mayCarry(e.castExpr.targetType) ? r : BorrowOriginSet{};
        }
        case NodeKind::IF_EXPR: {
            value(*e.ifExpr.condition);
            BorrowOriginSet r = value(*e.ifExpr.thenBranch);
            r.addAll(value(*e.ifExpr.elseBranch), nullptr);
            return r;
        }
        case NodeKind::SPAWN_EXPR: {
            value(*e.spawnExpr.actorExpr);
            BorrowOriginSet r;
            for (const auto& a : e.spawnExpr.args) r.addAll(value(*a), nullptr);
            return r;
        }
        case NodeKind::MOVE_EXPR:
            return value(*e.moveExpr.value);
        case NodeKind::GRAFT_DIRECTIVE:
            if (!e.graftDirective.resolvedExpr)
                throw std::logic_error("borrow inference: an unexpanded graft in a checked body");
            return value(*e.graftDirective.resolvedExpr);
        default:
            throw std::logic_error(std::string("borrow inference: node kind ") +
                                   std::to_string(static_cast<int>(e.kind)) +
                                   " in expression position");
    }
}

// The field read `s` makes into a variable (`T* x = o.f;` or `x =@ o.f;`), its object a named
// variable: the MEMBER_ACCESS node, or null.
static const Node* namedFieldRead(const Node& s) {
    const Node* read = nullptr;
    if (s.kind == NodeKind::VAR_DECL) {
        read = s.varDecl.init.get();
    } else if (s.kind == NodeKind::EXPR_STMT && s.exprStmt.expr && s.exprStmt.expr->kind == NodeKind::BINARY &&
               s.exprStmt.expr->binary.lexeme == sym::OP_ASSIGN_AT &&
               s.exprStmt.expr->binary.left->kind == NodeKind::IDENTIFIER) {
        read = s.exprStmt.expr->binary.right.get();
    }
    if (!read || read->kind != NodeKind::MEMBER_ACCESS || !read->memberAccess.object ||
        read->memberAccess.object->kind != NodeKind::IDENTIFIER)
        return nullptr;
    return read;
}

// Whether `s` is `o.f =@ ...` for the variable `object` and the field `field`.
static bool rebindsNamedField(const Node& s, ISymbol object, ISymbol field) {
    if (s.kind != NodeKind::EXPR_STMT || !s.exprStmt.expr || s.exprStmt.expr->kind != NodeKind::BINARY) return false;
    const Node& b = *s.exprStmt.expr;
    if (b.binary.lexeme != sym::OP_ASSIGN_AT || b.binary.left->kind != NodeKind::MEMBER_ACCESS) return false;
    const Node* o = b.binary.left->memberAccess.object.get();
    return o && o->kind == NodeKind::IDENTIFIER && o->identifier.name == object &&
           b.binary.left->memberAccess.member == field;
}

// Whether `n` names the variable `object` or leaves its block (return, break, continue).
static bool namesOrLeaves(const Node& n, ISymbol object) {
    if (n.kind == NodeKind::IDENTIFIER && n.identifier.name == object) return true;
    if (n.kind == NodeKind::RETURN_STMT || n.kind == NodeKind::BREAK_STMT || n.kind == NodeKind::CONTINUE_STMT ||
        n.kind == NodeKind::CALLER_RETURN_STMT)
        return true;
    bool found = false;
    n.forEachChild([&](const Node& c) {
        if (!found && namesOrLeaves(c, object)) found = true;
    });
    return found;
}

void BorrowInference::noteReleasedReads(const std::vector<std::unique_ptr<Node>>& list) {
    for (size_t i = 0; i < list.size(); ++i) {
        const Node* read = list[i] ? namedFieldRead(*list[i]) : nullptr;
        if (!read) continue;
        const ISymbol object = read->memberAccess.object->identifier.name;
        const ISymbol field = read->memberAccess.member;
        for (size_t j = i + 1; j < list.size(); ++j) {
            if (!list[j]) continue;
            if (rebindsNamedField(*list[j], object, field)) {
                releasedReads_.insert(read);
                break;
            }
            if (namesOrLeaves(*list[j], object)) break;
        }
    }
}

void BorrowInference::stmts(const std::vector<std::unique_ptr<Node>>& list) {
    noteReleasedReads(list);
    for (const auto& s : list)
        if (s) stmt(*s);
}

void BorrowInference::stmtVarDecl(const Node& s) {
    // A declaration whose temporaries outlive it (a range-for's source) opens no
    // frame: they belong to the enclosing block, as IRGen gives them its scope.
    const bool frame = !s.varDecl.extendTemporaries;
    if (frame) pushFrame(s);
    BorrowOriginSet v;
    if (s.varDecl.init) v = boundValue(*s.varDecl.init, s.varDecl.typeInfo);
    if (trace_)
        traceSite_ = std::string("line ") + std::to_string(s.line) + " declaration of " +
                     s.varDecl.name.c_str();
    const BorrowOrigin var = declare(&s, s.varDecl.name, s.varDecl.typeInfo, s.getLocation());
    if (s.varDecl.init && s.varDecl.typeInfo && s.varDecl.typeInfo->isPointer() && var.kind == BorrowOriginKind::Local)
        notePointeePath(var.index, *s.varDecl.init);
    if (checking_) setWhole(var, v);
    else addContents(var, kWholeField, v);
    if (frame) popFrame();
}

void BorrowInference::reportReturnedPointers(const Node& s, const BorrowOriginSet& r) {
    // `return x;` of a local MOVES it out, the storage it manages with it: a value
    // pointing into that storage goes along (its heap twin is not dead).
    uint32_t moved = UINT32_MAX;
    if (const Node* v = s.returnStmt.value.get()) {
        if (v->kind == NodeKind::MOVE_EXPR) v = v->moveExpr.value.get();
        BorrowOrigin o;
        if (v && v->kind == NodeKind::IDENTIFIER && lookup(v->identifier.name, o) &&
            o.kind == BorrowOriginKind::Local)
            moved = o.index;
    }
    // A value pointing into this statement's own temporaries outlives them: the
    // caller can only read it.
    for (const BorrowOrigin& o : closure(r).items) {
        // A value pointing into one of this function's locals outlives it: every
        // local is destroyed by the return itself.
        if (o.kind == BorrowOriginKind::Local) {
            if (heapOwner_.count(o.index) && ownerOf(o.index) == moved) continue;
            if (twinParam_.count(o.index)) continue;   // a parameter's: the caller's storage
            const std::pair<const Node*, uint32_t> key{&s, kLocalKey | ownerOf(o.index)};
            if (std::find(reported_.begin(), reported_.end(), key) != reported_.end()) continue;
            reported_.push_back(key);
            const std::string what = describeLocal(o.index);
            BorrowFinding f;
            f.warning = o.assumed;
            f.loc = s.getLocation();
            f.message = "this returns a pointer into " + what +
                        ", which is destroyed when the function returns" + assumedText(o);
            f.help = "return an owning value, or take the storage as a parameter";
            f.noteLoc = localInfo_[o.index].at;
            f.note = what + " is declared here";
            findings_.push_back(std::move(f));
            continue;
        }
        if (o.kind != BorrowOriginKind::Temp) continue;
        const auto& mine = tempFrames_.back().temps;
        if (std::find(mine.begin(), mine.end(), o.index) == mine.end()) continue;
        const std::pair<const Node*, uint32_t> key{&s, o.index};
        if (std::find(reported_.begin(), reported_.end(), key) != reported_.end()) continue;
        reported_.push_back(key);
        BorrowFinding f;
        f.warning = o.assumed;
        f.loc = s.getLocation();
        const std::string what = describeTemp(*temps_[o.index].node);
        f.message = "this returns a pointer into " + what +
                    ", which is destroyed at the end of this statement" + assumedText(o);
        f.help = "return an owning value, or bind it where it outlives the call";
        f.noteLoc = temps_[o.index].node->getLocation();
        f.note = what + " is created here";
        findings_.push_back(std::move(f));
    }
}

void BorrowInference::stmtReturn(const Node& s) {
    pushFrame(s);
    BorrowOriginSet r;
    // Bound into the result as an initializer is: a named place is copied (a local
    // moved, which owns no less), and the copy points into nothing of its source.
    if (s.returnStmt.value) r = boundValue(*s.returnStmt.value, retType_);
    returned_.addAll(r, nullptr);
    if (trace_ && !r.empty())
        std::fprintf(stderr, "[borrow-trace] %s: return %s at line %d\n", traceFn_.c_str(),
                     renderSet(r).c_str(), s.line);
    if (checking_ && reachable_) reportReturnedPointers(s, r);
    popFrame();
    if (checking_) reachable_ = false;
}

void BorrowInference::stmtIf(const Node& s) {
    // The condition is a full expression of its own: its temporaries die before a
    // branch runs, as IRGen's condition scope ends them.
    pushFrame(*s.ifStmt.condition);
    value(*s.ifStmt.condition);
    popFrame();
    if (!checking_) {
        if (s.ifStmt.thenBranch) { pushScope(); stmt(*s.ifStmt.thenBranch); popScope(); }
        if (s.ifStmt.elseBranch) { pushScope(); stmt(*s.ifStmt.elseBranch); popScope(); }
        return;
    }
    // Both branches from the condition's state, joined after.
    const Contents before = contents_;
    const bool reachedBefore = reachable_;
    if (s.ifStmt.thenBranch) { pushScope(); stmt(*s.ifStmt.thenBranch); popScope(); }
    Contents afterThen = std::move(contents_);
    const bool reachedThen = reachable_;
    contents_ = before;
    reachable_ = reachedBefore;
    if (s.ifStmt.elseBranch) { pushScope(); stmt(*s.ifStmt.elseBranch); popScope(); }
    if (!reachedThen) return;
    if (!reachable_) { contents_ = std::move(afterThen); reachable_ = true; return; }
    joinInto(contents_, afterThen);
}

void BorrowInference::stmtForEach(const Node& s) {
    // A temporary source lives as long as the loop: the statement's frame holds it.
    pushFrame(s);
    // Only a coroutine's for-each is still one here (the checker desugars every other
    // into ordinary declarations). The element is the yielded value, a local of the
    // loop: it points at what the coroutine reaches, and a view of it dies with it.
    BorrowOriginSet src = closure(objectsOf(place(*s.forEachStmt.source)));
    src.addAll(closure(value(*s.forEachStmt.source)), nullptr);
    pushScope();
    addContents(declare(&s.forEachStmt, s.forEachStmt.elementName, nullptr, s.getLocation()),
                kWholeField, src);
    if (s.forEachStmt.hasIndex)
        declare(&s.forEachStmt.indexName, s.forEachStmt.indexName, types_.builtins().t_size_t,
                s.getLocation());
    if (checking_) walkLoop(nullptr, *s.forEachStmt.body, nullptr, s.forEachStmt.label, false);
    else stmt(*s.forEachStmt.body);
    popScope();
    popFrame();
}

void BorrowInference::stmtSwitch(const Node& s) {
    // A payload binding holds what the subject's payload points into.
    BorrowOriginSet subject = value(*s.switchStmt.expr);
    // Checking: each case from the subject's state (and, falling through, the case
    // before's), joined after, with the state no case matched when there is no default.
    const Contents before = contents_;
    const bool reachedBefore = reachable_;
    Contents joined;
    bool reachedAny = false;
    bool hasDefault = false;
    for (const CaseClause& c : s.switchStmt.cases) {
        hasDefault = hasDefault || c.isDefault;
        if (checking_) {
            if (!reachable_ || &c == &s.switchStmt.cases.front()) {
                contents_ = before;
            } else {
                Contents fall = contents_;   // the case before fell through
                contents_ = before;
                joinInto(contents_, fall);
            }
            reachable_ = reachedBefore;
        }
        pushScope();
        for (size_t i = 0; i < c.bindings.size(); ++i) {
            if (c.bindings[i].varName.empty()) continue;
            addContents(declare(&c.bindings[i], c.bindings[i].varName, c.bindings[i].payloadType,
                                s.getLocation()),
                        kWholeField, subject);
        }
        stmts(c.body);
        popScope();
        if (checking_ && reachable_ && !c.hasFallthrough) {
            joinInto(joined, contents_);
            reachedAny = true;
            reachable_ = false;   // the next case starts from `before`
        }
    }
    if (checking_) {
        if (reachable_) { joinInto(joined, contents_); reachedAny = true; }
        if (!hasDefault) { joinInto(joined, before); reachedAny = reachedAny || reachedBefore; }
        contents_ = std::move(joined);
        reachable_ = reachedAny;
    }
}

void BorrowInference::stmtAsm(const Node& s) {
    BorrowOriginSet in;
    for (const AsmConstraint& c : s.asmBlock.constraints)
        if (c.kind == AsmConstraintKind::In && c.valueExpr) in.addAll(value(*c.valueExpr), nullptr);
    for (const AsmConstraint& c : s.asmBlock.constraints) {
        if (!c.valueExpr) continue;
        if (trace_) traceSite_ = std::string("line ") + std::to_string(s.line) + " asm";
        if (c.kind == AsmConstraintKind::Out) store(place(*c.valueExpr), in);
        else if (c.kind == AsmConstraintKind::MemWrite) store(wholeLocs(value(*c.valueExpr)), in);
        else if (c.kind == AsmConstraintKind::MemRead) value(*c.valueExpr);
    }
}

void BorrowInference::stmt(const Node& s) {
    switch (s.kind) {
        case NodeKind::BLOCK:
            pushScope();
            pushFrame(s);
            stmts(s.block.statements);
            popFrame();
            popScope();
            break;
        case NodeKind::EXPR_STMT:
            pushFrame(s);
            value(*s.exprStmt.expr);
            popFrame();
            break;
        case NodeKind::VAR_DECL:
            stmtVarDecl(s);
            break;
        case NodeKind::RETURN_STMT:
            stmtReturn(s);
            break;
        case NodeKind::CALLER_RETURN_STMT:
            // `#return` leaves the CALLER of an inline body; it is not this function's result.
            if (s.returnStmt.value) value(*s.returnStmt.value);
            if (checking_) reachable_ = false;
            break;
        case NodeKind::IF_STMT:
            stmtIf(s);
            break;
        case NodeKind::WHILE_STMT:
            if (checking_) {
                walkLoop(s.whileStmt.condition.get(), *s.whileStmt.body, nullptr, s.whileStmt.label, false);
                break;
            }
            value(*s.whileStmt.condition);
            pushScope(); stmt(*s.whileStmt.body); popScope();
            break;
        case NodeKind::DO_STMT:
            if (checking_) {
                walkLoop(s.doStmt.condition.get(), *s.doStmt.body, nullptr, s.doStmt.label, true);
                break;
            }
            pushScope(); stmt(*s.doStmt.body); popScope();
            value(*s.doStmt.condition);
            break;
        case NodeKind::FOR_STMT:
            pushScope();
            pushFrame(s);
            if (s.forStmt.init) stmt(*s.forStmt.init);
            if (checking_) {
                walkLoop(s.forStmt.condition.get(), *s.forStmt.body, s.forStmt.increment.get(),
                         s.forStmt.label, false);
            } else {
                if (s.forStmt.condition) value(*s.forStmt.condition);
                if (s.forStmt.increment) stmt(*s.forStmt.increment);
                stmt(*s.forStmt.body);
            }
            popFrame();
            popScope();
            break;
        case NodeKind::RANGE_FOR_STMT:
            value(*s.rangeForStmt.start);
            value(*s.rangeForStmt.end);
            pushScope();
            declare(&s.rangeForStmt, s.rangeForStmt.varName, s.rangeForStmt.loopVarType, s.getLocation());
            if (checking_) walkLoop(nullptr, *s.rangeForStmt.body, nullptr, s.rangeForStmt.label, false);
            else stmt(*s.rangeForStmt.body);
            popScope();
            break;
        case NodeKind::FOREACH_STMT:
            stmtForEach(s);
            break;
        case NodeKind::SWITCH_STMT:
            stmtSwitch(s);
            break;
        case NodeKind::WITH_STMT:
            // The parser wrote each `.field` as `obj.field`: the body is ordinary code.
            if (s.withStmt.body) stmt(*s.withStmt.body);
            break;
        case NodeKind::BREAK_STMT:
            if (s.breakStmt.value) value(*s.breakStmt.value);
            if (checking_ && reachable_) {
                // The loop it leaves (the innermost, or the one it names) takes this state at
                // its exit.
                if (LoopCtx* loop = jumpTarget(s.breakStmt.label)) {
                    joinInto(loop->breaks, contents_);
                    loop->hasBreak = true;
                }
                reachable_ = false;
            }
            break;
        case NodeKind::CONTINUE_STMT:
            if (checking_ && reachable_) {
                if (LoopCtx* loop = jumpTarget(s.continueStmt.label)) {
                    joinInto(loop->continues, contents_);
                    loop->hasContinue = true;
                }
                reachable_ = false;
            }
            break;
        case NodeKind::YIELD_STMT:
            if (s.yieldStmt.value) value(*s.yieldStmt.value);
            break;
        case NodeKind::ASM_BLOCK:
            stmtAsm(s);
            break;
        case NodeKind::GRAFT_DIRECTIVE:
            if (!s.graftDirective.resolvedExpr)
                throw std::logic_error("borrow inference: an unexpanded graft in a checked body");
            stmt(*s.graftDirective.resolvedExpr);
            break;
        case NodeKind::FALLTHROUGH_STMT:
        case NodeKind::ASSERT_DIRECTIVE:      // a compile-time condition
        case NodeKind::TYPESUFFIX_DECL:
        case NodeKind::STRUCT_DECL:
        case NodeKind::ENUM_DECL:
        case NodeKind::EXTERN_DECL:
        case NodeKind::FUNCTION_DECL:         // a nested declaration is its own body
        case NodeKind::COROUTINE_FUNCTION_DECL:
        case NodeKind::ACTOR_FUNCTION_DECL:
            break;
        default:
            if (s.kind < NodeKind::EXPR_STMT) {   // an expression in statement position
                value(s);
                break;
            }
            throw std::logic_error(std::string("borrow inference: node kind ") +
                                   std::to_string(static_cast<int>(s.kind)) +
                                   " in statement position");
    }
}

// A fresh function: its state cleared, and what the body cannot see of each parameter seeded,
// as three objects -- its value points at its DIRECT objects (for a type that holds a pointer
// at all), they hold pointers into its DEEP ones, and those into themselves. An object that
// manages storage (managesStorage: a user-written destructor, not NON_OWNING) is its heap, so what it holds goes
// in the heap entry, unseen by a read of one of its pointer fields (see kHeapField).
void BorrowInference::beginFunction(const FunctionDeclData& fd) {
    callees_ = nullptr;
    localIds_.clear();
    localTypes_.clear();
    fd_ = &fd;
    contents_.clear();
    stores_.clear();
    returned_ = {};
    retType_ = fd.type->fields.types[0];
    temps_.clear();
    tempAlive_.clear();
    tempIds_.clear();
    tempFrames_.clear();
    frameRecords_.clear();
    localInfo_.clear();
    localAlive_.clear();
    previousInstance_.clear();
    heapTwin_.clear();
    heapOwner_.clear();
    frees_.clear();
    paramLocals_.clear();
    paramTwin_.clear();
    twinParam_.clear();
    pointeePath_.clear();
    pointeePathChanged_ = false;
    deadStorage_.clear();
    deadCopy_.clear();
    loops_.clear();
    findings_.clear();
    reported_.clear();
    reachable_ = true;
    assignTarget_ = false;
    static const std::string traceWanted = kBorrowTraceFn.asStr();
    traceFn_ = fd.mangledName.index() ? fd.mangledName.c_str() : fd.name.c_str();
    trace_ = !traceWanted.empty() && traceFn_.find(traceWanted) != std::string::npos;
    for (size_t i = 0; i < fd.paramNames.size(); ++i) {
        const TypeInfo* pt = fd.type->fields.types[i + 1];
        const BorrowOrigin direct{BorrowOriginKind::ParamDirect, static_cast<uint32_t>(i), false};
        const BorrowOrigin deep{BorrowOriginKind::ParamDeep, static_cast<uint32_t>(i), false};
        BorrowOriginSet deepSet;
        deepSet.add(deep);
        const TypeInfo* pointee = pt && pt->isPointer() ? pt->pointee() : nullptr;
        // In the heap entry only for a type that manages storage: a field read of one sees the
        // object itself instead. A glue-only type's pointer fields are what it holds, read by name.
        seedContents(direct, managesStorage(pointee) ? kHeapField : kWholeField, deepSet);
        seedContents(deep, kWholeField, deepSet);
    }
}

// The parameters as the body names them: a borrowed by-value parameter is the caller's object,
// any other a local of its own, holding the value (which points at its direct objects).
void BorrowInference::declareParams(const FunctionDeclData& fd) {
    for (size_t i = 0; i < fd.paramNames.size(); ++i) {
        const TypeInfo* pt = fd.type->fields.types[i + 1];
        const BorrowOrigin direct{BorrowOriginKind::ParamDirect, static_cast<uint32_t>(i), false};
        BorrowOrigin object;
        if (types_.needsCleanup(pt) && !pt->isPointer()) {
            object = {BorrowOriginKind::ParamObj, static_cast<uint32_t>(i), false};
            declareAs(fd.paramNames[i], object);
        } else {
            object = declare(&fd.paramNames[i], fd.paramNames[i], pt, fnDecl_->getLocation());
            if (pt && pt->isPointer()) paramLocals_[object.index] = static_cast<uint32_t>(i);
        }
        if (!carriesPointer(pt)) continue;
        BorrowOriginSet init;
        init.add(direct);
        seedContents(object, object.kind == BorrowOriginKind::ParamObj && managesStorage(pt)
                                 ? kHeapField : kWholeField,
                     init);
    }
}

void BorrowInference::popFrame() {
    if (tempFrames_.empty()) throw std::logic_error("borrow check: a frame closed twice");
    for (uint32_t id : tempFrames_.back().temps) tempAlive_[id] = false;
    tempFrames_.pop_back();
}

// The temporary `e` makes, alive in the innermost frame. One per node: the same expression run
// again (the next loop iteration) is the same temporary made again.
uint32_t BorrowInference::makeTemp(const Node& e) {
    if (tempFrames_.empty()) throw std::logic_error("borrow check: a temporary outside any frame");
    auto it = tempIds_.find(&e);
    uint32_t id;
    const Node* opener = tempFrames_.back().opener;
    if (it == tempIds_.end()) {
        id = static_cast<uint32_t>(temps_.size());
        tempIds_.emplace(&e, id);
        temps_.push_back({&e, opener->line});
        tempAlive_.push_back(true);
    } else {
        id = it->second;
        temps_[id].line = opener->line;
        tempAlive_[id] = true;
    }
    auto& mine = tempFrames_.back().temps;
    if (std::find(mine.begin(), mine.end(), id) == mine.end()) mine.push_back(id);
    // Audited: a temporary IRGen destroys, one whose type has cleanup. Any other has no scope
    // in the emitted code to compare with.
    const TypeInfo* et = typeOf(e);
    if (borrowFrameAuditEnabled() && et && types_.needsCleanup(et)) {
        const std::pair<const Node*, const Node*> rec{&e, opener};
        if (std::find(frameRecords_.begin(), frameRecords_.end(), rec) == frameRecords_.end())
            frameRecords_.push_back(rec);
    }
    return id;
}

std::string BorrowInference::describeTemp(const Node& e) const {
    const TypeInfo* t = typeOf(e);
    const std::string type = t ? t->name.c_str() : "value";
    if (e.kind == NodeKind::CALL && e.call.resolvedCallable && !e.call.isConstructorCall)
        return "the `" + type + "` returned by `" + e.call.resolvedCallable->name.c_str() + "`";
    return "a temporary `" + type + "`";
}

// A read of variable `o` (named `name`, at `at`): whatever it reaches that has died is reported,
// once per read and dead object.
void BorrowInference::useCheck(const BorrowOrigin& o, const Node& at, ISymbol name) {
    if (!checking_ || !reachable_) return;
    for (const BorrowOrigin& r : closure(contentsOf(o)).items) {
        // Into a local's storage as it was before a call or assignment freed or moved it.
        auto dead = r.kind == BorrowOriginKind::Local ? deadStorage_.find(r.index) : deadStorage_.end();
        if (dead != deadStorage_.end()) {
            const std::pair<const Node*, uint32_t> key{&at, kLocalKey | r.index};
            if (std::find(reported_.begin(), reported_.end(), key) != reported_.end()) continue;
            reported_.push_back(key);
            const DeadStorage& d = dead->second;
            std::string what = describeLocal(ownerOf(r.index));
            auto partName = partNames_.find(d.part);
            if (d.part != BorrowArgSides::kWholePart && partName != partNames_.end() &&
                !what.empty() && what.back() == '`')
                what = what.substr(0, what.size() - 1) + "." + partName->second.c_str() + "`";
            const std::string var = std::string("`") + name.c_str() + "`";
            BorrowFinding f;
            f.warning = r.assumed || !d.sure;
            f.loc = at.getLocation();
            f.message = var + " points into the storage of " + what + ", which " + d.what + " on line " +
                        std::to_string(d.line) + (d.sure ? " may have freed or moved"
                                                         : " may have freed or moved, if it named " + what) +
                        assumedText(r);
            f.help = "take " + var + " again after that change, or make the change after the last use of " + var;
            f.noteLoc = d.at;
            f.note = d.what + " is here";
            findings_.push_back(std::move(f));
            continue;
        }
        if (r.kind == BorrowOriginKind::Local && !localAlive(r.index)) {
            const std::pair<const Node*, uint32_t> key{&at, kLocalKey | ownerOf(r.index)};
            if (std::find(reported_.begin(), reported_.end(), key) != reported_.end()) continue;
            reported_.push_back(key);
            const std::string what = describeLocal(r.index);
            const std::string var = std::string("`") + name.c_str() + "`";
            BorrowFinding f;
            f.warning = r.assumed;
            f.loc = at.getLocation();
            f.message = var + " points into " + what + ", which went out of scope at the end of " +
                        (localInfo_[r.index].previousIteration ? "the previous iteration"
                                                               : "its block") +
                        assumedText(r);
            f.help = "declare " + what + " where it lives as long as " + var;
            f.noteLoc = localInfo_[r.index].at;
            f.note = what + " is declared here";
            findings_.push_back(std::move(f));
            continue;
        }
        if (r.kind != BorrowOriginKind::Temp || tempAlive_[r.index]) continue;
        const std::pair<const Node*, uint32_t> key{&at, r.index};
        if (std::find(reported_.begin(), reported_.end(), key) != reported_.end()) continue;
        reported_.push_back(key);
        const TempInfo& t = temps_[r.index];
        const std::string what = describeTemp(*t.node);
        const std::string var = std::string("`") + name.c_str() + "`";
        BorrowFinding f;
        f.warning = r.assumed;
        f.loc = at.getLocation();
        f.message = var + " points into " + what + ", which was destroyed at the end of the "
                    "statement on line " + std::to_string(t.line) + assumedText(r);
        f.help = "bind it to a variable first, so it lives as long as " + var;
        f.noteLoc = t.node->getLocation();
        f.note = what + " is created here";
        findings_.push_back(std::move(f));
    }
}

void BorrowInference::joinInto(Contents& into, const Contents& from) {
    for (const auto& [key, fields] : from) {
        auto& dst = into[key];
        for (const auto& [field, set] : fields) {
            auto it = std::find_if(dst.begin(), dst.end(),
                                   [&](const auto& entry) { return entry.first == field; });
            if (it == dst.end()) dst.push_back({field, set});
            else it->second.addAll(set, nullptr);
        }
    }
}

bool BorrowInference::sameContents(const Contents& a, const Contents& b) {
    // Equal when joining either into the other changes nothing.
    auto within = [](const Contents& x, const Contents& y) {
        for (const auto& [key, fields] : x) {
            auto yi = y.find(key);
            for (const auto& [field, set] : fields) {
                if (set.empty()) continue;
                if (yi == y.end()) return false;
                auto fi = std::find_if(yi->second.begin(), yi->second.end(),
                                       [&](const auto& entry) { return entry.first == field; });
                if (fi == yi->second.end()) return false;
                BorrowOriginSet probe = fi->second;
                if (probe.addAll(set, nullptr)) return false;
            }
        }
        return true;
    };
    return within(a, b) && within(b, a);
}

void BorrowInference::setWhole(const BorrowOrigin& o, const BorrowOriginSet& v) {
    contents_.erase(contentsKey(o));
    addContents(o, kWholeField, v);
}

// A loop, checked in order: its head's state is the entry joined with every way back (the end
// of the body, a `continue`), until that stops growing; it exits with the condition's state and
// every `break`'s. A loop with no condition (range-for, for-each) may stop at its head as well.
// `bodyFirst` (do-while): the body runs once before the condition is first asked, inside the
// loop, so a `break` there leaves this loop and a `continue` goes on to the condition.
void BorrowInference::walkLoop(const Node* cond, const Node& body, const Node* increment, ISymbol label,
                               bool bodyFirst) {
    LoopCtx ctx{label, false, false, {}, {}};
    loops_.push_back(&ctx);
    // One pass through the body, ending where the next step starts: its end joined with every
    // `continue` so far.
    auto walkBody = [&] {
        pushScope();
        stmt(body);
        popScope();
        if (ctx.hasContinue) {
            if (reachable_) joinInto(contents_, ctx.continues);
            else contents_ = ctx.continues;
            reachable_ = true;
        }
    };
    if (bodyFirst) walkBody();
    Contents head = contents_;
    const bool entryReached = reachable_;
    Contents atExit;
    for (int iteration = 0;; ++iteration) {
        if (iteration > 1000) throw std::logic_error("borrow check: no fixpoint in a loop");
        contents_ = head;
        reachable_ = entryReached;
        const bool outerWidened = pointeePathChanged_;   // an enclosing loop's, kept for it
        pointeePathChanged_ = false;
        if (cond) { pushFrame(*cond); value(*cond); popFrame(); }
        atExit = contents_;
        walkBody();
        if (reachable_ && increment) stmt(*increment);
        Contents next = head;
        if (reachable_) joinInto(next, contents_);
        // A pointer local's path widened in the body: its reads at the top see it next time.
        const bool widened = pointeePathChanged_;
        pointeePathChanged_ = outerWidened || widened;
        if (sameContents(next, head) && !widened) break;
        head = std::move(next);
    }
    if (ctx.hasBreak) joinInto(atExit, ctx.breaks);
    contents_ = std::move(atExit);
    reachable_ = entryReached;
    loops_.pop_back();
}

std::vector<BorrowFinding> BorrowInference::check(const Node& decl) {
    if (decl.kind != NodeKind::FUNCTION_DECL)
        throw std::logic_error("borrow check: a body that is not a FUNCTION_DECL");
    const FunctionDeclData& fd = decl.functionDecl;
    beginFunction(fd);
    fnDecl_ = &decl;
    checking_ = true;
    scopes_.clear();
    scopeLocals_.clear();
    pushScope();
    pushFrame(decl);
    declareParams(fd);
    if (fd.body) stmt(*fd.body);
    popFrame();
    popScope();
    checking_ = false;
    return std::move(findings_);
}

BorrowFacts BorrowInference::infer(const Node& decl, std::vector<const CallableInfo*>& callees) {
    if (decl.kind != NodeKind::FUNCTION_DECL)
        throw std::logic_error("borrow inference: a body that is not a FUNCTION_DECL");
    const FunctionDeclData& fd = decl.functionDecl;
    beginFunction(fd);
    fnDecl_ = &decl;
    callees_ = &callees;

    static compile_timing::Probe probeWalk("borrow.inferWalk");
    int walks = 0;
    do {
        compile_timing::ProbeScope walkScope(probeWalk);
        changed_ = false;
        // The last walk's frees only: contents grow walk by walk, and a free sure against an
        // earlier walk's (smaller) contents may be only a may against the final ones.
        frees_.clear();
        scopes_.clear();
        scopeLocals_.clear();
        pushScope();
        declareParams(fd);
        if (fd.body) stmt(*fd.body);
        popScope();
        if (++walks > 1000)
            throw std::logic_error(std::string("borrow inference: no fixpoint in '") +
                                   fd.name.c_str() + "'");
        callees_ = nullptr;   // one walk records the callees; the rest only refine
    } while (changed_);

    BorrowFacts f;
    f.known = true;
    if (!retType_ || mayCarry(retType_)) {
        // A parameter's own object or region, or a part's storage reached through it (a
        // parameter's twin: `at(t.items, 0)` is t0, part items).
        for (const BorrowOrigin& o : returned_.items) {
            BorrowPartRef ref;
            if (paramPartOf(o, &ref)) f.result.push_back(ref);
        }
    }
    if (trace_)
        std::fprintf(stderr, "[borrow-trace] %s: inferred in registry=%p after %d walk(s): mayCarry(ret)=%d "
                     "returned=%s result refs=%zu\n", traceFn_.c_str(), (const void*)&callables_, walks,
                     (int)(!retType_ || mayCarry(retType_)), renderSet(returned_).c_str(), f.result.size());
    f.stores = stores_;
    f.frees = frees_;
    // Normalize: sorted, one entry per end and part, visible (sure) before assumed (may), so the
    // visible one stays (BorrowPartRef's order).
    auto oneEach = [](std::vector<BorrowPartRef>& refs) {
        std::sort(refs.begin(), refs.end());
        refs.erase(std::unique(refs.begin(), refs.end(),
            [](const BorrowPartRef& a, const BorrowPartRef& b) {
                return a.ref.param == b.ref.param && a.ref.end == b.ref.end && a.part == b.part;
            }), refs.end());
    };
    oneEach(f.result);
    oneEach(f.frees);
    std::sort(f.stores.begin(), f.stores.end());
    f.stores.erase(std::unique(f.stores.begin(), f.stores.end(),
        [](const BorrowStore& a, const BorrowStore& b) {
            return a.into.param == b.into.param && a.into.end == b.into.end &&
                   a.from.param == b.from.param && a.from.end == b.from.end;
        }), f.stores.end());
    return f;
}

std::vector<BorrowFinding> checkBorrows(const std::vector<BorrowBody>& bodies,
                                        const TypeRegistry& types,
                                        const CallableRegistry& callables) {
    std::vector<BorrowFinding> out;
    if (!borrowCheckEnabled()) return out;
    compile_timing::TcScope _tc(compile_timing::TcPhase::BorrowCheck);
    std::vector<const CallableInfo*> seen;
    BorrowInference inf(types, callables);
    for (const BorrowBody& b : bodies) {
        if (!b.callable || !b.decl) continue;
        if (std::find(seen.begin(), seen.end(), b.callable) != seen.end()) continue;
        seen.push_back(b.callable);
        for (BorrowFinding& f : inf.check(*b.decl)) out.push_back(std::move(f));
        if (borrowFrameAuditEnabled()) {
            std::vector<BorrowTempFrame> frames;
            for (const auto& [maker, opener] : inf.frameRecords())
                frames.push_back({maker->getLocation(), opener->getLocation(), nodeKindName(maker->kind),
                                  nodeKindName(opener->kind), opener->kind == NodeKind::RETURN_STMT});
            recordBorrowTempFrames(b.callable, std::move(frames));
        }
    }
    return out;
}

bool borrowFrameAuditEnabled() {
    return phorm_verify::enabled() && borrowCheckEnabled();
}

// The records themselves live on the callable (CallableInfo::borrowTempFrames). These names
// serve only the exit report: one module is checked in several compile contexts of a process
// (several callables, one body), so a body counts as compared when any of them was.
static std::mutex g_frameAuditMutex;
static std::unordered_map<std::string, size_t> g_checkedBodies;   // name -> its temporaries
static std::unordered_set<std::string> g_comparedBodies;
static bool g_frameAuditDump = false;   // dump-borrow-facts, read when the first record is made
// With dump-borrow-facts: at exit, every checked body with temporaries that IRGen never
// generated (and so never compared). Reads only its own data.
static struct FrameAuditLeftovers {
    ~FrameAuditLeftovers() {
        if (!g_frameAuditDump) return;
        for (const auto& [name, count] : g_checkedBodies)
            if (count && !g_comparedBodies.count(name))
                std::fprintf(stderr, "[borrow-audit] never compared: %s, %zu temporaries\n",
                             name.c_str(), count);
    }
} g_frameAuditLeftovers;

// A body's name for the report: its module and mangled name.
static std::string auditBodyName(const CallableInfo* fn) {
    return std::string(fn->module.empty() ? "" : fn->module.c_str()) + "." + fn->mangledName.c_str();
}

void recordBorrowTempFrames(CallableInfo* fn, std::vector<BorrowTempFrame> frames) {
    static const bool dump = kDumpBorrowFacts.asBool();
    const std::string what = auditBodyName(fn);
    if (dump)
        std::fprintf(stderr, "[borrow-audit] checked %s (%p): %zu temporaries\n", what.c_str(),
                     static_cast<const void*>(fn), frames.size());
    {
        std::lock_guard<std::mutex> lock(g_frameAuditMutex);
        g_frameAuditDump = dump;
        g_checkedBodies[what] = frames.size();
    }
    fn->borrowTempFrames = std::make_shared<const std::vector<BorrowTempFrame>>(std::move(frames));
}

// The same source position. A node with none (line 0) matches nothing: two unlocated nodes are
// not thereby the same node, so a temporary or frame without a position is reported.
static bool sameSpot(const SourceLocation& a, const SourceLocation& b) {
    return a.startLine > 0 && a.sourceId == b.sourceId && a.startLine == b.startLine &&
           a.startColumn == b.startColumn;
}

// A scope opened at `opener` was open before the statement at `stmt` began.
static bool opensBefore(const SourceLocation& opener, const SourceLocation& stmt) {
    // A node with no location proves nothing: it is reported, not ordered first.
    if (opener.startLine <= 0 || opener.sourceId != stmt.sourceId) return false;
    return opener.startLine < stmt.startLine ||
           (opener.startLine == stmt.startLine && opener.startColumn < stmt.startColumn);
}

static std::string spot(const SourceLocation& l) {
    return std::to_string(l.startLine) + ":" + std::to_string(l.startColumn);
}

void auditBorrowTempFrames(const CallableInfo* fn, const std::string& name,
                           const std::vector<BorrowTempFrame>& emitted, size_t unopened) {
    static const bool dump = kDumpBorrowFacts.asBool();
    if (!fn->borrowTempFrames) {   // a body no check saw (or not yet: a comptime run mid-check)
        if (dump)
            std::fprintf(stderr, "[borrow-audit] %s (%p): not checked, %zu emitted\n", name.c_str(),
                         static_cast<const void*>(fn), emitted.size());
        return;
    }
    const std::vector<BorrowTempFrame>& checked = *fn->borrowTempFrames;
    {
        std::lock_guard<std::mutex> lock(g_frameAuditMutex);
        g_comparedBodies.insert(auditBodyName(fn));
    }
    if (unopened)
        throw std::logic_error("borrow frame audit: " + std::to_string(unopened) +
                               " temporaries of '" + name + "' in a scope no node opened");
    if (dump && !checked.empty()) {
        std::string pairs;
        for (const BorrowTempFrame& c : checked) {
            for (const BorrowTempFrame& e : emitted) {
                if (!sameSpot(e.maker, c.maker)) continue;
                pairs += " " + spot(c.maker) + "{" + c.frameKind + "@" + spot(c.frame) + " vs " +
                         e.frameKind + "@" + spot(e.frame) + "}";
            }
        }
        std::string all;
        for (const BorrowTempFrame& e : emitted)
            all += " " + e.makerKind + "@" + spot(e.maker) + "{" + e.frameKind + "@" + spot(e.frame) + "}";
        std::fprintf(stderr, "[borrow-audit] %s: %zu checked, %zu emitted:%s\n", name.c_str(),
                     checked.size(), emitted.size(), pairs.c_str());
        std::fprintf(stderr, "[borrow-audit] %s emitted:%s\n", name.c_str(), all.c_str());
    }
    for (const BorrowTempFrame& c : checked) {
        bool made = false, sameFrame = false;
        std::string frames;
        for (const BorrowTempFrame& e : emitted) {
            if (!sameSpot(e.maker, c.maker)) continue;
            made = true;
            if (sameSpot(e.frame, c.frame) || (c.leaves && opensBefore(e.frame, c.frame)) ||
                e.earlyUnaddressed)
                sameFrame = true;
            if (!frames.empty()) frames += ", ";
            frames += e.frameKind + " at " + spot(e.frame);
        }
        if (sameFrame) continue;
        const std::string theirs = c.frameKind + " at " + spot(c.frame);
        phorm_verify::record("borrow-check", name, spot(c.maker), "borrow-temp-frame",
                             made ? "the check ends this temporary (" + c.makerKind + ") with the " + theirs +
                                        ", IRGen with the " + frames
                                  : "the check has a temporary here (" + c.makerKind + ", dying with the " +
                                        theirs + "); IRGen emitted no owned temporary");
    }
}

BorrowFacts borrowFactsHoldingParams(size_t count) {
    BorrowFacts f;
    f.known = true;
    for (size_t i = 0; i < count; ++i) {
        BorrowRef r;
        r.param = static_cast<uint16_t>(i);
        r.end = BorrowEnd::Direct;
        f.result.push_back({r, ISymbol()});
    }
    return f;
}

bool borrowCheckEnabled() {
    static const bool enabled = kBorrowCheck.asBool();
    return enabled;
}

Flag kBorrowOwnershipAudit{"borrow-ownership-audit", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
    "list each type the borrow check takes to own its pointer fields' targets, and whether its destructor frees through them: the NON_OWNING candidates are among them"};

// The type whose user-written destructor `ci` is, or null.
static const TypeInfo* userDestructorOwner(const CallableInfo* ci) {
    if (ci->signature.size() != 2 || !ci->signature[1] || !ci->signature[1]->isPointer()) return nullptr;
    const TypeInfo* owner = ci->signature[1]->pointee();
    return owner && owner->unwrap()->userDestructor_ == ci ? owner->unwrap() : nullptr;
}

// --flag borrow-ownership-audit: each type with pointer fields the check takes to own their
// targets (a user destructor, not marked NON_OWNING), and what its destructor's facts free.
static void auditOwnership(const std::vector<BorrowBody>& unit, const TypeRegistry& types) {
    for (const BorrowBody& b : unit) {
        const TypeInfo* t = userDestructorOwner(b.callable);
        if (!t || (t->flags & types.bits().NON_OWNING) != 0) continue;
        std::string fields;
        for (size_t i = 0; i < t->fields.types.size(); ++i) {
            const TypeInfo* f = t->fields.types[i];
            if (!f || !f->unwrap()->isPointer()) continue;
            fields += (fields.empty() ? "" : ", ") + std::string(t->fields.names[i].c_str());
        }
        if (fields.empty()) continue;
        // A free in the facts includes a pointer field rebound (`this.handle =@ null`), so a
        // destructor that only closes and clears a handle reads as freeing: the line says which,
        // and the destructor's source decides.
        const auto& frees = b.callable->borrowFacts.frees;
        const bool freesSelf = std::any_of(frees.begin(), frees.end(),
                                           [](const BorrowPartRef& r) { return r.ref.param == 0; });
        std::fprintf(stderr, "[ownership] %s: pointer fields %s; its destructor %s\n", t->traceName().c_str(),
                     fields.c_str(), freesSelf ? "frees or rebinds through them" : "frees nothing through them");
    }
}

void inferBorrowFacts(const std::vector<BorrowBody>& bodies, const TypeRegistry& types,
                      const CallableRegistry& callables) {
    if (!borrowCheckEnabled()) return;
    compile_timing::TcScope _tc(compile_timing::TcPhase::Borrow);
    std::unordered_map<const CallableInfo*, size_t> index;
    std::vector<BorrowBody> unit;
    for (const BorrowBody& b : bodies) {
        if (!b.callable || !b.decl || index.count(b.callable)) continue;
        index.emplace(b.callable, unit.size());
        unit.push_back(b);
        b.callable->borrowFacts = BorrowFacts();
        b.callable->borrowFacts.known = true;   // grows from empty to the fixpoint
    }
    std::vector<std::vector<size_t>> callers(unit.size());
    std::vector<bool> walked(unit.size(), false);
    std::vector<size_t> work;
    for (size_t i = unit.size(); i-- > 0;) work.push_back(i);
    std::vector<bool> queued(unit.size(), true);

    BorrowInference inf(types, callables);
    while (!work.empty()) {
        size_t i = work.back();
        work.pop_back();
        queued[i] = false;
        std::vector<const CallableInfo*> callees;
        static compile_timing::Probe probeInfer("borrow.infer");
        static compile_timing::Probe probeReinfer("borrow.reinfer");
        compile_timing::ProbeScope inferScope(walked[i] ? probeReinfer : probeInfer);
        BorrowFacts f = inf.infer(*unit[i].decl, callees);
        inf.applyCopyContract(unit[i].callable, f);
        if (!walked[i]) {
            walked[i] = true;
            for (const CallableInfo* c : callees) {
                auto it = index.find(c);
                if (it == index.end()) continue;
                auto& list = callers[it->second];
                if (std::find(list.begin(), list.end(), i) == list.end()) list.push_back(i);
            }
        }
        if (f == unit[i].callable->borrowFacts) continue;
        unit[i].callable->borrowFacts = std::move(f);
        for (size_t c : callers[i])
            if (!queued[c]) { queued[c] = true; work.push_back(c); }
    }

    static const bool audit = kBorrowOwnershipAudit.asBool();
    if (audit) auditOwnership(unit, types);

    static const bool dump = kDumpBorrowFacts.asBool();
    if (dump) {
        // `[borrow] name: result=[t0 o1?] stores=[t0<t1]`: o = the parameter's bound object,
        // t = what its value points at directly, d = what those hold, transitively;
        // ? = assumed (an extern or an indirect call on the way).
        for (const BorrowBody& b : unit) {
            const BorrowFacts& f = b.callable->borrowFacts;
            std::string line = std::string("[borrow] ") + b.callable->name.c_str() + ": result=[";
            for (size_t k = 0; k < f.result.size(); ++k) line += (k ? " " : "") + borrowPartText(f.result[k]);
            line += "] stores=[";
            for (size_t k = 0; k < f.stores.size(); ++k)
                line += (k ? " " : "") + borrowRefText(f.stores[k].into) + "<" +
                        borrowRefText(f.stores[k].from);
            line += "]";
            // ` frees=[t0]`: the storage of what parameter 0 points at may be freed or moved
            // (`?` = may: the variable might not name that parameter alone). Only when any.
            if (!f.frees.empty()) {
                line += " frees=[";
                for (size_t k = 0; k < f.frees.size(); ++k) line += (k ? " " : "") + borrowPartText(f.frees[k]);
                line += "]";
            }
            line += "\n";
            std::fputs(line.c_str(), stderr);
        }
    }
}
