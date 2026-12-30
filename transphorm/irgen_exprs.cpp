// ============================================================================
// IRGen - GPR-First IR Generator Implementation
// ============================================================================

#include <inphorm/avx_predicate.h>
#include <inphorm/encoder_instruction.h>   // narrowToWidth
#include <inphorm/mem_access.h>            // isMemLoad

#include <platphorm/executable_status.h>
#include <platphorm/flat_map.h>
#include <platphorm/profile_scope.h>
#include <platphorm/runtime_helpers.h>   // phorm_freeze_begin/end (comptime materialization)
#include <platphorm/symbol_resolve.h>

#include <transphorm/arg_binding.h>
#include <transphorm/borrow_frame_audit.h>   // borrowFrameAuditEnabled: genNodes_ tracked for it
#include <transphorm/callable_registry.h>
#include <transphorm/compile_timing.h>  // CTRACE call tracer (glue-build / serve cascade investigation)
#include <transphorm/comptime_arena.h>   // TemplateStore
#include <transphorm/const_fold.h>      // evalIntLiteral, constBufferLiteralImage
#include <transphorm/environment_builder.h>
#include <transphorm/execution_context.h>
#include <transphorm/inline_debug.h>    // INLINE_DEBUG_PRINT, shared with the type checker's eligibility trace
#include <transphorm/interpreter.h>
#include <transphorm/irgen.h>
#include <transphorm/memory_layout.h>
#include <transphorm/module_debug.h>
#include <transphorm/module_loader.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>     // kIdxWidenValue
#include <transphorm/phorm_runtime.h>
#include <transphorm/registry_debug.h>
#include <transphorm/source_location.h>   // SourceLocation::moduleSourceId (a module's quote)
#include <transphorm/Strng.h>
#include <transphorm/sysv_abi.h>   // SysV aggregate classification (no-op on Windows)
#include <transphorm/type_registry.h>

#include <transphorm/cfg/pipeline.h>
#include <transphorm/cfg/verify.h>      // phorm_verify::record (inlined-param binding rule)
//#include "cfg/transforms/reg_alloc.h"
#include <cmath>       // std::nextafter
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <cassert>
#include <cstdio>    // std::fprintf: the arg-staging trace
#include <cstdlib>
#include <cstring>
#include <functional>


// ============================================================================
// irgen_exprs.cpp -- expression code generation, inline expansion, intrinsics
// ============================================================================


// =========================================================================
// Inline Expansion (#inline functions/operators)
// =========================================================================

int IRGen::inlineDepthOf(const CallableInfo* callable) const {
    int n = 0;
    for (const auto& ctx : inlineStack_)
        if (ctx.callable == callable) ++n;
    return n;
}

// The policy a callsite decides against.
// DERIVED rather than stored, so the existing writers of `isInline` -- auto-inline, the
// `#inline` directive, module import -- keep working untouched and no second field can fall
// out of step with them.
static CallableInfo::InlinePolicy inlinePolicyOf(const CallableInfo* callable) {
    if (!callable || !callable->declAst) return CallableInfo::InlinePolicy::Never;
    if (callable->declAst->functionDecl->isInline) return CallableInfo::InlinePolicy::Always;
    if (callable->isInline) return CallableInfo::InlinePolicy::Auto;
    if (callable->inlineHotOnly) return CallableInfo::InlinePolicy::HotOnly;
    return CallableInfo::InlinePolicy::Never;
}

// Whether an argument at a site is a compile-time constant: a string literal, a constant
// expression, or a parameter of an enclosing expansion whose own argument is one (resolved where
// that expansion was called, one level out). The fast-path limit's second hint: expanding there
// makes a literal's strlen and a memcpy's size constant (auto_inline_improvements.md 18.13-14).
bool IRGen::siteArgConstant(const Node& arg, size_t level) {
    if (arg.kind == NodeKind::STRING_LITERAL) return true;
    int64_t k = 0;
    if (tryFoldConstantInt(&arg, &k)) return true;
    if (arg.kind != NodeKind::IDENTIFIER || level == 0) return false;
    const InlineContext& ctx = inlineStack_[level - 1];
    if (!ctx.paramNames || !ctx.argNodes) return false;
    for (size_t i = 0; i < ctx.paramNames->size() && i < ctx.argNodes->size(); ++i)
        if ((*ctx.paramNames)[i] == arg.identifier.name && (*ctx.argNodes)[i])
            return siteArgConstant(*(*ctx.argNodes)[i], level - 1);
    return false;
}

// The callable whose body holds the call being decided: the innermost expansion, else the
// function being generated.
const CallableInfo* IRGen::enclosingBodyCallable() const {
    return inlineStack_.empty() ? selfCallable_ : inlineStack_.back().callable;
}

// The called-once SHRINK: expanding the only call deletes the callee's out-of-line body, so the
// expansion is a net size LOSS. That holds only where nothing else names the callee afterwards.
// The body holding the call names it again wherever THAT body is expanded or travels to importers
// (dropCalledOnceBodies then keeps the callee: "still named"), and the expansion is pure growth --
// string's `append` took its `_append_slow` back this way, five callee-saved pushes and a frame on
// every append for a path that almost never runs (auto_inline_improvements.md 18.6). So the
// enclosing body must be one no site expands. LLVM drops its last-call bonus at a cold site for
// the same reason: the growth can keep a non-cold caller from being inlined.
bool IRGen::inlineExpansionShrinks(const CallableInfo* callable) const {
    static const bool calledOnce = kInlineCalledOnce.asBool();
    if (!calledOnce || inlinePolicyOf(callable) != CallableInfo::InlinePolicy::HotOnly ||
        callable->inlineCallSites != 1 || !callable->inlineBodyRemovable)
        return false;
    const CallableInfo* enclosing = enclosingBodyCallable();
    return !enclosing || inlinePolicyOf(enclosing) == CallableInfo::InlinePolicy::Never;
}

// An expansion that leaves the out-of-line body in place DUPLICATES every call edge inside
// it, so each callee gains a call site -- gcc's inliner does the same bookkeeping. Without
// it, a callee resolved once in source but reached through N expansions of its caller would
// read as called-once and take the shrink at all N (`_bounds_fail` inside `at`). A shrink moves
// the edges instead, since its body goes away. 0 is "never counted" and stays 0.
void IRGen::countDuplicatedCallSites(const Node& node) {
    node.forEachStoredCallable([this](CallableInfo* callee) {
        if (callee->inlineCallSites > 0 && callee->inlineCallSites < 1000000) {
            ++callee->inlineCallSites;
            INLINE_DEBUG_PRINT("[census] in=%s callee=%s sites=%d (edge duplicated by expansion)\n",
                               currentFunc_ ? currentFunc_->name.c_str() : "<none>",
                               callee->name.c_str(), callee->inlineCallSites);
        }
    });
    node.forEachChild([this](const Node& child) { countDuplicatedCallSites(child); });
}

bool IRGen::argIsAddrOfLocal(const Node& arg, TypeInfo::ConstPointer paramType) const {
    const Node* n = &arg;
    const bool explicitAddr =
        n->kind == NodeKind::UNARY && n->unary.lexeme == sym::OP_AMPERSAND && n->unary.operand;
    if (explicitAddr) n = n->unary.operand.get();
    if (n->kind != NodeKind::IDENTIFIER) return false;
    if (!explicitAddr) {
        // A bare name binds by address only through auto-ref or a by-address aggregate, and
        // a name that already holds a pointer passes that pointer, not its own address.
        if (!paramType || !(paramType->unwrap()->isPointer() || types_.passByPointer(paramType)))
            return false;
        auto at = exprInferredType(*n, types_);
        if (!at || at->unwrap()->isPointer()) return false;
    }
    // A parameter -- of this function, or of a body being expanded into it -- is not a local
    // the caller's SRA can scalarize; what reaches it is someone else's storage.
    const ISymbol name = n->identifier.name;
    if (currentFunc_)
        for (const auto& p : currentFunc_->params) if (p.first == name) return false;
    for (const auto& ctx : inlineStack_)
        if (ctx.callable && ctx.callable->declAst)
            for (ISymbol pn : ctx.callable->declAst->functionDecl->paramNames)
                if (pn == name) return false;
    for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it)
        if (it->count(name)) return true;
    return false;   // a global
}

IRGen::InlineSiteArgs IRGen::InlineSiteArgs::unknown(size_t n) {
    return InlineSiteArgs{std::vector<bool>(n, false), std::vector<bool>(n, false)};
}

bool IRGen::InlineSiteArgs::anyConstant() const {
    for (bool c : constant) if (c) return true;
    return false;
}

// Constants are asked only of a fast-path callee's site: no other decision reads them.
IRGen::InlineSiteArgs IRGen::siteArgsOf(const CallableInfo* callable, const std::vector<const Node*>& args) {
    InlineSiteArgs out = InlineSiteArgs::unknown(args.size());
    if (!callable) return out;
    const auto& sig = callable->signature;
    const bool fastPath = callable->inlineFastPath != CallableInfo::FastPathShape::None;
    for (size_t i = 0; i < args.size(); ++i) {
        if (!args[i]) continue;
        out.addrOfLocal[i] = argIsAddrOfLocal(*args[i], i + 1 < sig.size() ? sig[i + 1] : nullptr);
        if (fastPath) out.constant[i] = siteArgConstant(*args[i], inlineStack_.size());
    }
    return out;
}

// `--flag inline-trace-fn=<substring>`: one line per inline decision made while generating a
// function whose name contains it -- the callee's inline state and the verdict. Unlike
// PHORM_INLINE_DEBUG it prints nothing elsewhere, so it does not reshape a parallel compile's
// timing.
bool IRGen::inlineTracedHere() const {
    static const std::string traceFn = kInlineTraceFn.asStr();
    return !traceFn.empty() && currentFunc_ &&
           std::string(currentFunc_->name.c_str()).find(traceFn) != std::string::npos;
}

// A decision's reason, under PHORM_INLINE_DEBUG everywhere or under inline-trace-fn for the
// function it names: the verdict line alone ("-> call") cannot say which rule refused.
#define INLINE_DECISION_PRINT(fmt, ...) \
    do { \
        if (inlineDebugEnabled() || inlineTracedHere()) { \
            std::fprintf(stderr, "[inline] " fmt, ##__VA_ARGS__); \
            std::fflush(stderr); \
        } \
    } while (0)

bool IRGen::canExpandInline(const CallableInfo* callable, const InlineSiteArgs& site) const {
    return canExpandInlineAtDepth(callable, site, loopDepth());
}

// gcc's caller_growth_limits (ipa-inline.cc), "to avoid problems with non-linear behavior of
// the compiler": once a function is LARGE, inlining may grow it to at most (1 + growth%) of
// the biggest body on the way -- the function's own size, any body it is expanding, and the
// callee. Sizes are CallableInfo::selfCost on every side. Without it, both inline flags on
// grow string_selftest's `main` 6.9x (3,555 -> 24,473 IR instructions) and its compile 4x.
//
// An expansion no bigger than the call it replaces is not growth (gcc's estimate_edge_growth is
// the callee's size less the call statement's), so it is never refused here: in a function
// forced past the limit by `#inline` bodies, `bit_cast` -- body 35, call 35 -- would stay a
// CALL, and the call alone can keep a loop of math kernels from vectorizing.
//
// The limit is spent in source order, where gcc spends it on the best sites first, so a LEAF
// (CallableInfo::inlineLeaf) at a site in a loop gets inline-growth-loop-leaf times as much of
// it: that call may be all that keeps the loop scalar, as one of a vector or quaternion helper
// does in a loop of geometry. A body with calls of its own leaves the loop scalar either way.
bool IRGen::inlineGrowthExceeded(const CallableInfo* callable, int callsiteCost, size_t loopDepth,
                                 std::string& why) const {
    if (inlineGrowthSelf_ < 0) return false;   // no own size: a lambda or synthesized body
    if (callable->selfCost < 0)
        throw std::runtime_error(std::string("inline growth limit: callee '") +
                                 callable->mangledName.c_str() +
                                 "' is expandable but has no size (CallableInfo::selfCost)");
    static const bool noCostIsNoGrowth = kInlineGrowthNoCost.asBool();
    if (noCostIsNoGrowth && callable->selfCost <= callsiteCost) return false;
    static const int largeInsns = kInlineLargeFunctionInsns.asInt();
    static const int growthPct = kInlineLargeFunctionGrowth.asInt();
    int base = std::max(inlineGrowthSelf_, callable->selfCost);
    for (const auto& ctx : inlineStack_)
        if (ctx.callable) base = std::max(base, ctx.callable->selfCost);
    const int limit = static_cast<int>(static_cast<int64_t>(base) * (100 + growthPct) / 100);
    const int newSize = inlineGrowthSize_ + callable->selfCost;
    static const int leafTimes = kInlineGrowthLoopLeaf.asInt();
    const int64_t times = loopDepth > 0 && callable->inlineLeaf ? std::max(1, leafTimes) : 1;
    if (newSize >= callable->selfCost && newSize > largeInsns * times && newSize > limit * times) {
        why = "size " + std::to_string(newSize) + " > limit " + std::to_string(limit) +
              " (base " + std::to_string(base) + ", own " + std::to_string(inlineGrowthSelf_) + ")";
        return true;
    }
    return false;
}

bool IRGen::canExpandInlineAtDepth(const CallableInfo* callable,
                                   const InlineSiteArgs& site, size_t loopDepth) const {
    // A body the called-once shrink removed cannot be called, so a site an expansion reaches
    // after that expands it whatever the price or the growth limit says: refusing would leave
    // a CALL to nothing, as for an auto-inline callee below (flywheel's `submit_prompt`, reached
    // again through `app_key` expanded into the served `app_run$WidgetTree`).
    if (callable && callable->bodyDroppedCalledOnce && callable->declAst) {
        INLINE_DECISION_PRINT("[called-once] in=%s callee=%s -> INLINE (its body was dropped)\n",
                           currentFunc_ ? currentFunc_->name.c_str() : "<none>",
                           callable->name.c_str());
        return true;
    }
    bool verdict = canExpandInlineImpl(callable, site, loopDepth);
    // Only a HOT-ONLY callee may be refused: it keeps an out-of-line body for the sites that
    // do not expand. An auto-inline callee (`isInline`) has none -- the flag also means "no
    // out-of-line body needed" -- so refusing it leaves a CALL to nothing ("no callTarget for
    // 'array.len@const Array<Syntax>'" in string's backtick handler). gcc never meets this:
    // every function it declines to inline still has its body. `#inline` is forced, as gcc
    // exempts always_inline. Every expansion's size counts toward the tally (genInlineBody).
    if (verdict && inlinePolicyOf(callable) == CallableInfo::InlinePolicy::HotOnly) {
        std::string why;
        if (inlineGrowthExceeded(callable, InlineCostUnits::siteCredit(types_, callable->signature), loopDepth, why)) {
            INLINE_DECISION_PRINT("[growth] in=%s callee=%s -> call (%s)\n",
                               currentFunc_ ? currentFunc_->name.c_str() : "<none>",
                               callable->name.c_str(), why.c_str());
            verdict = false;
        }
    }
    if (callable && inlineTracedHere()) {
        std::fprintf(stderr, "[inline-trace] module='%s' in='%s' callee='%s' policy=%d declAst=%d "
                     "isInline=%d hotOnly=%d callSites=%d removable=%d loopDepth=%zu -> %s\n",
                     moduleName_.c_str(), currentFunc_->name.c_str(), callable->mangledName.c_str(),
                     static_cast<int>(inlinePolicyOf(callable)), callable->declAst ? 1 : 0,
                     callable->isInline ? 1 : 0, callable->inlineHotOnly ? 1 : 0,
                     callable->inlineCallSites, callable->inlineBodyRemovable ? 1 : 0,
                     loopDepth, verdict ? "INLINE" : "call");
    }
    return verdict;
}

bool IRGen::canExpandInlineImpl(const CallableInfo* callable,
                                const InlineSiteArgs& site, size_t loopDepth) const {
    const std::vector<bool>& argAddrOfLocal = site.addrOfLocal;
    const auto policy = inlinePolicyOf(callable);
    if (policy == CallableInfo::InlinePolicy::Never) {
        // The one Never that is not a verdict: eligible, but no body here to splice.
        if (callable && callable->inlineHotOnly && !callable->declAst)
            INLINE_DECISION_PRINT("[price] unit=%s in=%s callee=%s -> call (hot-only, no body AST%s)\n",
                               moduleName_.c_str(), currentFunc_ ? currentFunc_->name.c_str() : "<none>",
                               callable->mangledName.c_str(),
                               callable->pendingInlineAst ? ": its transported body is still parked" : "");
        return false;
    }
    // HOT-ONLY: expand only where the callsite runs per iteration. `loopStack_` is already the
    // loop-context bracket EVERY loop form pushes (while / for / range / do / container /
    // coroutine), so its depth IS this callsite's nesting and there is no second counter to
    // drift from it. `pushPerIterationClause` brackets a loop's CONDITION and INCREMENT clauses
    // as well as its body, as a NON-target entry so break/continue resolution is untouched (see
    // irgen_stmts.cpp): a for loop's increment clause is the canonical, most reliably
    // per-iteration position there is.
    //
    // This is the one decision that actually required a callsite to make it. The body has a
    // surviving call boundary: pure size cost in straight-line code, a per-iteration speed
    // cost in a loop. `isInline` cannot express that, because it is read BOTH as "expand
    // here" and as "no out-of-line body needed" -- and a function expanded at only SOME
    // callsites still needs its body.
    //
    // Static nesting, not a profile: a loop running twice reads the same as one running a
    // million times. That is the approximation gcc's early inliner makes before it has
    // profile data, and the reason eligibility stays gated on the size facts as well.
    if (policy == CallableInfo::InlinePolicy::HotOnly) {
        // clang's price (InlineCostCallAnalyzer, InlineCost.cpp) for a callee not declared
        // inline, in its units (InlineCostUnits): the body's cost, less the loads/stores SROA
        // removes where this site passes a local's address, less getCallsiteCost, less the
        // last-call-to-static bonus when the body can be deleted -- against inline-threshold,
        // plus the single-block bonus for a body with no conditional control flow. Admitted
        // when cost < max(1, threshold).
        //
        // gcc's hot test stays in front of it:
        // clang at -O2 prices every site alike, but here a site outside a loop expands only
        // at a cost of zero or less -- nothing to pay, in the units that price the rest.
        //
        // The called-once case is the one that admits a large body, and it is a SHRINK
        // rather than a trade: a callable with a single call site has no out-of-line body
        // left to emit once that site expands, so the growth is negative however many
        // statements it has. That is gcc's own stated reason on exactly the body this gate
        // exists for -- it declines `_os_advance_slow` early ("code would grow at least by
        // 14") and accepts it later ("net change of -19"), and the two are the same body.
        // NO LOOP GATE AHEAD OF THE PRICE. A frequency argument needs a loop, but the SHRINK
        // is a size argument and does not: if the body can be deleted, expanding makes the
        // program smaller wherever the call sits, and depth 0 is where a called-once body most
        // often sits. Refusing every depth-0 callsite before pricing would make the shrink arm
        // unreachable exactly where it applies -- `oset.begin` is called once, at depth 0, and
        // gcc's cost-model pass inlines it ("Inlined begin.isra into walk_while") though its
        // early cutoff declines it. A body that GROWS is still refused at depth 0; only a
        // net shrink gets through there.
        // A body the auto-inline walk never estimated reports -1, which reads as UNKNOWN and
        // declines. Not "free": 0 is a real cost.
        // The price of the body as THIS site's rule will emit it: outside any loop its own calls
        // are decided by the outside-loop rule too, so it is priced that way (17).
        const int depth = static_cast<int>(loopDepth);
        const bool outsideLoop = depth == 0 && InlineCostUnits::outsideLoopRule();
        const InlinePrice& price = callable->inlinePrice(outsideLoop);
        const int bodyCost = price.cost;
        if (bodyCost < 0) {
            INLINE_DECISION_PRINT("[price] in=%s callee=%s -> call (cost UNKNOWN)\n",
                               currentFunc_ ? currentFunc_->name.c_str() : "<none>",
                               callable->name.c_str());
            return false;
        }

        // What SROA removes at THIS site, where the argument is a local's address.
        int sroaSaved = 0;
        for (size_t i = 0; i < price.sroaCost.size() && i < argAddrOfLocal.size(); ++i)
            if (argAddrOfLocal[i]) sroaSaved += price.sroaCost[i];

        // `inlineCallSites` is 0 when the census never counted this callable (an import, a
        // builtin), and 0 must read as unknown rather than as called-once -- granting the
        // shrink on a field nobody filled in would expand every imported body at every site.
        // The shrink needs BOTH halves: one call site, and a body that can actually be
        // deleted once that site expands (isSoleCallToLocalFunction: local linkage). An
        // exported body stays for importers, so its expansion is pure growth.
        const bool shrink = inlineExpansionShrinks(callable);
        const int bonus = shrink ? InlineCostUnits::lastCallToStaticBonus : 0;
        const int callsite = InlineCostUnits::siteCredit(types_, callable->signature);
        const int cost = bodyCost - sroaSaved - callsite - bonus;

        const int threshold = InlineCostUnits::threshold(price.singleBlock);
        // Outside a loop, gcc's small-function limit (InlineCostUnits::outsideLoopSmallGrowth),
        // at any loop depth in gcc; its one refusal by frequency is a profile-COLD call, which a
        // static nesting count cannot name. A RECURSIVE call is not one of these: under that
        // limit mutual_even_odd's `is_even` expands into itself copy after copy, burying the
        // self tail call TRE turns into a loop (10.7 -> 66.7 us). Recursive here is what gcc's
        // recursive_p means: a call back to the function being compiled, or to one already
        // being expanded.
        const bool recursive = callable == selfCallable_ || inlineDepthOf(callable) > 0;
        // gcc's two hints, each raising the small-function limit (outsideLoopSmallGrowthLimit).
        const bool fastPath = callable->inlineFastPath != CallableInfo::FastPathShape::None;
        const bool constantArg = site.anyConstant();
        const char* why;
        bool admit;
        if (cost <= 0)                          { admit = true;  why = shrink ? "shrink" : "no cost"; }
        else if (outsideLoop) {
            admit = InlineCostUnits::outsideLoopSmallGrowth(cost, recursive, fastPath, constantArg);
            why = admit ? "small growth" : "grows, not hot";
        }
        else if (cost < std::max(1, threshold)) { admit = true;  why = "under threshold"; }
        else                                    { admit = false; why = "over threshold"; }

        // EVERY input and the verdict, at the one place the decision is made, so the price
        // can be checked. `in=` is the caller because the same callee is priced differently
        // at each of its sites.
        INLINE_DECISION_PRINT(
            "[price] in=%s callee=%s body=%d (%s price) sroa=%d callsite=%d sites=%d depth=%d cost=%d "
            "threshold=%d single=%d removable=%d shrink=%d fastpath=%s const=%d limit=%d -> %s (%s)\n",
            currentFunc_ ? currentFunc_->name.c_str() : "<none>",
            callable->name.c_str(), bodyCost, outsideLoop ? "outside-loop" : "loop", sroaSaved, callsite,
            callable->inlineCallSites,
            depth, cost, threshold, price.singleBlock ? 1 : 0,
            callable->inlineBodyRemovable ? 1 : 0, shrink ? 1 : 0,
            CallableInfo::fastPathShapeName(callable->inlineFastPath), constantArg ? 1 : 0,
            InlineCostUnits::outsideLoopSmallGrowthLimit(fastPath, constantArg),
            admit ? "EXPAND" : "call", why);
        if (!admit) return false;

        // ---- bisection: inline-hot-fn / inline-hot-max --------------------
        static const std::string onlyFn = kInlineHotFn.asStr();
        if (!onlyFn.empty()) {
            const char* cn = currentFunc_ ? currentFunc_->name.c_str() : "";
            if (std::string(cn).find(onlyFn) == std::string::npos) {
                INLINE_DECISION_PRINT("[price] in=%s callee=%s -> call (inline-hot-fn filter)\n",
                                   cn, callable->name.c_str());
                return false;
            }
        }
        static const int hotMax = kInlineHotMax.asInt();
        if (hotMax >= 0) {
            const void* key = static_cast<const void*>(currentFunc_);
            if (key != hotExpandFn_) { hotExpandFn_ = key; hotExpandCount_ = 0; }
            if (hotExpandCount_ >= hotMax) {
                INLINE_DECISION_PRINT("[price] in=%s callee=%s -> call (inline-hot-max %d reached)\n",
                                   currentFunc_ ? currentFunc_->name.c_str() : "<none>",
                                   callable->name.c_str(), hotMax);
                return false;
            }
            ++hotExpandCount_;
            INLINE_DECISION_PRINT("[price] in=%s callee=%s -> EXPAND #%d\n",
                               currentFunc_ ? currentFunc_->name.c_str() : "<none>",
                               callable->name.c_str(), hotExpandCount_);
        }
    }
    const int depth = inlineDepthOf(callable);
    if (depth == 0) return true;                 // not recursing: unchanged
    // Explicit `#inline` keeps its hard error, thrown where it always was.
    if (callable->declAst->functionDecl->isInline) return true;
    static const int budget = kInlineRecursiveDepth.asInt();
    static const int sizeBudget = kInlineRecursiveSize.asInt();

    // SIZE BUDGET, with depth as the backstop -- gcc's arrangement:
    // `param_max_inline_insns_recursive_auto` is what binds there;
    // `max-inline-recursive-depth` only matters once size has not already
    // stopped the expansion.
    //
    // Why size and not depth: a body with ONE self-call adds one copy per level,
    // a body with TWO multiplies, so equal depth means wildly unequal amounts of
    // code. Measured at depth 6 -- tre_escape (1 self-call) -35%, while fib_rec /
    // tre_fp / tre_sub (2 self-calls) go +166% / +90% / +62%. No single depth
    // constant serves both.
    //
    // The meter is COPIES ALREADY EMITTED times body size, so the tree shape
    // stops itself -- its copy count is what runs away, and counting copies
    // rather than stack depth is the entire discrimination. A body the
    // auto-inline walk never analysed reports size 0, which DISABLES the size
    // test rather than reading as free.
    // ONE SELF-CALL ONLY, and that restriction is MEASURED. A copy cap C gives a
    // chain depth C-1 and a tree depth log2(C), but the trees want depth <= 2
    // while the chain wants >= 7 (at a budget of 32: tre_escape -35%, the
    // two-self-call kernels +40..48%), and no single C spans that. Peeling a
    // CHAIN removes a constant fraction of the calls for LINEAR code growth, so
    // it keeps paying; peeling a TREE buys the same fraction for EXPONENTIAL
    // growth, so it stops paying almost at once. A tree therefore stays on the
    // depth constant.
    if (sizeBudget > 0 && callable->inlineSelfCalls == 1 &&
        callable->inlineBodyStmts > 0) {
        auto it = inlineCopies_.find(callable);
        const int copies = (it == inlineCopies_.end()) ? 0 : it->second;
        return (copies + 1) * callable->inlineBodyStmts <= sizeBudget;
    }
    return depth < budget;
}

// Inline-expansion prologue shared by the Node-arg and reg-arg entries:
// recursion guard, clear the caller's pending owned slot, and allocate the
// result register/slot (using the caller's copy-elision dest slot for size>8
// returns when set). Split out so both arg sources get identical result and
// ownership handling. See genInlineBody for the body-gen half.
void IRGen::beginInlineExpansion(const CallableInfo* callable, const Dest& dest, VReg& resultReg,
                                 bool& isXmmResult, int32_t& inlineReturnSlot) {
    TypeInfo::ConstPointer returnType = callable->returnType();
    bool isVoid = !returnType || returnType->name == sym::TYPE_VOID;

    // Recursion check. An EXPLICIT `#inline` that recurses stays a hard error:
    // the user asked for something impossible and should be told, not silently
    // capped. An AUTO-inlined self-recursive body is budgeted instead, and the
    // budget is enforced by `canExpandInline` at the DECISION sites -- so
    // arriving here over budget would be a bug in that predicate, not user
    // error.
    // One more copy of this body in the function being generated. Counted HERE,
    // at the single point every expansion passes through, so the meter cannot
    // miss a path the way a count kept at the decision sites would.
    ++inlineCopies_[callable];

    const bool explicitInline =
        callable->declAst && callable->declAst->functionDecl->isInline;
    if (explicitInline && inlineDepthOf(callable) > 0) {
        throw std::runtime_error("IRGen: Recursive #inline function: " +
                                 std::string(callable->name.c_str()));
    }

    // Allocate result
    resultReg = NO_REG;
    isXmmResult = false;
    inlineReturnSlot = INT32_MIN;
    if (!isVoid) {
        if (types_.isFloatingPoint(returnType)) {
            resultReg = allocXmmFor(returnType);
            isXmmResult = true;
        } else if (returnType->isAddressCarried()) {
            // An address-carried result (over 8 bytes, or a buffer of any size) is
            // produced into a slot and handed on by its address.
            // Use the caller's destination if one was handed over (e.g., genVarDecl
            // gave the variable's home as the init's destination).
            if (dest.addr != NO_REG) {
                checkDestType(dest, returnType, "an inline expansion");
                traceDestSlot("inline expansion result", "builds in", dest.addr);
                resultReg = dest.addr;
            } else {
                // allocOwnedSlot emits STACK_ALLOC for needsCleanup types; the
                // expansion reports the slot (endInlineBody) once a return fills it,
                // so a consumer taking the inlined value can consume it.
                int32_t retOffset = allocOwnedSlot(returnType);
                inlineReturnSlot = retOffset;
                resultReg = allocGprWord();   // address of the return slot
                emitFrameAddr(resultReg, retOffset);
            }
        } else if (types_.needsCleanup(returnType)) {
            // Size <= 8 needsCleanup (Array<T> thin ptr, umap/uset handle, etc.):
            // allocate an owned slot anyway so drop-elab can track the inlined
            // return as a droppable allocation. Without this, an inlined call
            // whose result is used in a sub-expression (`int(len(make_array()))`)
            // leaks because the return value sits in a GPR with no tracked
            // STACK_ALLOC marker. The inline body stores the return value into
            // this slot via genReturn; the caller receives the value in
            // resultReg (loaded from the slot after the inline body) AND the
            // slot as the expansion's owned slot, so it can emit CONSUME_SLOT
            // when binding/forwarding, or leave it for drop-elab to drop at
            // scope exit.
            int32_t retOffset = allocOwnedSlot(returnType);
            inlineReturnSlot = retOffset;
            resultReg = allocGprFor(returnType);
        } else {
            resultReg = allocGprFor(returnType);
        }
    }
}

void IRGen::traceInlineParamBinding(const char* path, const FunctionDeclData& fd,
                                    size_t paramIndex,
                                    TypeInfo::ConstPointer paramType,
                                    const VarInfo& vi,
                                    TypeInfo::ConstPointer argType,
                                    bool borrowedLValue) const {
    // Both pointsTo directions, because the two that matter are different
    // questions: argToParam is auto-DEREF (the argument is a T* for a by-value
    // T, so its value already is the borrow), paramToArg is auto-REF (the
    // parameter is a T* and the argument a T, so its address is wanted).
    //
    // `in=` is the caller: without it, a body expanded at forty callsites prints
    // forty identical lines.
    INLINE_DEBUG_PRINT(
        "[param] in=%s path=%s %s::%s: reg=%d slot=%d address=%d borrowed=%d "
        "borrowedLValue=%d cleanup=%d composite=%d enum=%d "
        "size=%zu written=%d param='%s' argType='%s' argToParam=%d paramToArg=%d\n",
        currentFunc_ ? currentFunc_->name.c_str() : "<none>",
        path, fd.name.c_str(), fd.paramNames[paramIndex].c_str(),
        static_cast<int>(vi.home.reg.num()), (int)vi.home.slot, (int)vi.home.holdsAddress(),
        (int)(vi.drop == Drop::Never), (int)borrowedLValue,
        (int)types_.needsCleanup(paramType),
        (int)paramType->isInlineComposite(), (int)paramType->isEnum(),
        (size_t)paramType->size,
        (int)(fd.body && fd.body->writesParam(fd.paramNames[paramIndex], false, types_)),
        paramType->name.c_str(),
        argType ? argType->name.c_str() : "<null>",
        (int)(argType && argType->pointsTo(paramType)),
        (int)(argType && paramType->pointsTo(argType)));
}

VReg IRGen::genInlineExpansion(const CallableInfo* callable,
                                const std::vector<const Node*>& argNodes, const Dest& dest,
                                int32_t& owned) {
    owned = INT32_MIN;
    // Policy, not `isInline`: a hot-only callee reaches here with `isInline` false by
    // design (it still owns an out-of-line body for its cold callsites).
    //
    // THROWN, not asserted, so it holds in Release: a `declAst` freed with the
    // pending-specialization queue would otherwise run into `fd.paramNames.size()` below and
    // size a vector from freed memory.
    if (!callable || !callable->declAst ||
        inlinePolicyOf(callable) == CallableInfo::InlinePolicy::Never) {
        throw std::runtime_error(
            std::string("genInlineExpansion: callee '") +
            (callable ? callable->name.c_str() : "<null>") +
            "' is not expandable here (declAst=" + (callable && callable->declAst ? "set" : "null") +
            ") -- the callsite must consult canExpandInline first");
    }
    const auto& fd = *callable->declAst->functionDecl;

    // Every callable the body's nodes resolved to must be live and this registry's: the body is
    // emitted here, so a pointer another Runtime owns (or one freed since) would be followed below.
    // Liveness is asked first because it never dereferences the pointer.
    std::function<void(const Node&)> requireOwnedResolutions = [&](const Node& n) {
        n.forEachStoredCallable([&](const CallableInfo* r) {
            if (callableLivenessOn() && !callableIsLive(r)) {
                char reg[64];
                std::snprintf(reg, sizeof(reg), "%p, the inlined callee's owner %p",
                              static_cast<const void*>(&callables_), static_cast<const void*>(callable->owner));
                throw std::runtime_error(std::string("genInlineExpansion: body of '") + callable->mangledName.c_str()
                    + "' (module '" + callable->module.c_str() + "') has a node at line " + std::to_string(n.line)
                    + " (kind " + std::to_string(static_cast<int>(n.kind)) + ") resolved to a dead CallableInfo "
                    + describeDeadCallable(r) + "; this IRGen's registry is " + reg);
            }
            if (!callableOwnedBy(r, callables_))
                throwForeignCallable(r, callables_, std::string("genInlineExpansion body of '")
                    + callable->mangledName.c_str() + "' line " + std::to_string(n.line));
        });
        n.forEachChild(requireOwnedResolutions);
    };
    requireOwnedResolutions(*callable->declAst);

    VReg resultReg;
    bool isXmmResult;
    int32_t inlineReturnSlot;
    beginInlineExpansion(callable, dest, resultReg, isXmmResult, inlineReturnSlot);

    // Pre-evaluate expression arguments BEFORE pushing inline context.
    // This prevents false recursion detection for chained operators like a + b + c,
    // where evaluating (a+b) triggers another inline expansion of the same operator.
    // The arguments get no destination: the expansion's own is `dest`, which only
    // beginInlineExpansion has seen.
    std::vector<InlinePreEvalArg> preEvalArgs(fd.paramNames.size());
    for (size_t i = 0; i < fd.paramNames.size(); ++i) {
        TypeInfo::ConstPointer paramType = fd.type->fields.types[i + 1];
        // A converting argument is never aliased or borrowed below; it falls through to
        // the conversion arm, or a `string_view` field could be borrowed as a `string`.
        const bool converts = argNeedsConversion(types_, callables_, paramType,
                                                 getExprType(*argNodes[i]));
        // Nor is a NUMERIC conversion aliased: an i64 variable bound to a double parameter
        // would hand the body the integer's register, which sqrt would read as a double's bits.
        const bool numeric = argNeedsNumericConversion(types_, paramType, getExprType(*argNodes[i]));
        const bool rvalueRef = paramType->isRvalueRef() && paramType->base;

        if (argNodes[i]->kind == NodeKind::IDENTIFIER && !converts && !numeric && !rvalueRef) {
            // An auto-deref that also CONVERTS has no alias form: the alias bindings
            // below take a pointer to exactly the parameter's type, so `vals[k]` with
            // `k` an `int*` loop binding and a `size_t` index parameter would bind
            // the pointer itself as the index. Evaluated instead, as the out-of-line call is.
            auto derefConverts = [&](TypeInfo::ConstPointer argType) -> bool {
                return argType && argType->isPointer() && !paramType->isPointer() &&
                       !argType->pointsTo(paramType);
            };
            auto* argVar = lookupVar(argNodes[i]->identifier.name);
            if (argVar) {
                if (!derefConverts(argVar->type)) {
                    preEvalArgs[i].kind = InlinePreEvalArg::ALIAS_VAR;
                    preEvalArgs[i].varInfo = *argVar;
                    continue;
                }
            }
            ISymbol argMod = argNodes[i]->moduleQualifier;
            GlobalInfo* argGlobal = nullptr;
            if (argVar) {
                // A local shadows any global of its name; it is evaluated below.
            } else if (!argMod.empty()) {
                argGlobal = lookupGlobal(argNodes[i]->identifier.name, argMod);
            } else {
                auto* candidates = lookupGlobal(argNodes[i]->identifier.name);
                if (candidates && candidates->size() == 1) {
                    argGlobal = &candidates->begin()->second;
                }
            }
            // An address-carried POD value needs the same private storage as
            // an evaluated array element. The global alias path borrows it.
            if (argGlobal && !derefConverts(argGlobal->type) &&
                !(paramType->isAddressCarriedAsDeclared() && !types_.needsCleanup(paramType))) {
                preEvalArgs[i].kind = InlinePreEvalArg::ALIAS_GLOBAL;
                preEvalArgs[i].globalInfo = argGlobal;
                continue;
            }
        }

        // Complex expression: evaluate now, before pushing inline context
        preEvalArgs[i].kind = InlinePreEvalArg::EVALUATED;
        // Auto-ref: param expects T* but expression produces T — get address
        TypeInfo::ConstPointer exprType = getExprType(*argNodes[i]);
        // A borrow below of a FRESH owned value -- the shared predicate genVarDecl moves
        // by -- is of a temporary that dies with the statement (Own::Expiring). A pointer
        // is not one: it is auto-dereferenced to an object somebody else owns.
        const bool argExpires = effectivelyOwnedExpr(*argNodes[i]) && exprType &&
                                !exprType->isPointer();
        if (rvalueRef) {
            // A `T&&` body reads and empties its argument THROUGH the reference (`&val`,
            // `memset(&val, ...)`), so the binding must be the object's ADDRESS. Bound as
            // a borrow the caller keeps its drop, which becomes a null-drop once the body
            // moves out: the inline path has no callee-owned parameter to drop instead.
            // Bound as genExpr(move(x)), the body's `&val` would spill a register copy, the
            // moved-from source would keep its bytes, and the caller would free what `push`
            // had taken.
            preEvalArgs[i].reg = genArgumentAddress(*argNodes[i], paramType->base);
            preEvalArgs[i].borrowedLValue = true;
            preEvalArgs[i].expiring = true;   // given up: `move(x)`, or a temporary
        } else if (argBindsThroughPointee(types_, callables_, paramType, exprType)) {
            preEvalArgs[i].reg = genAutoRefArgAddr(*argNodes[i], paramType, callable, i);
        } else if (!paramType->isPointer() && types_.needsCleanup(paramType) &&
                   exprType && exprType->pointsTo(paramType)) {
            // EXPLICIT ADDRESS for a by-value cleanup parameter -- `push(&out, ...)`, where
            // the parameter is `Array<T>` and the argument is `Array<T>*` (auto-deref). The
            // expression's VALUE already IS the caller's address, so this is a borrow and
            // must be flagged as one.
            //
            // The two branches around it miss it: the first wants a NON-pointer argument
            // (auto-ref, param `T*`), the second an LVALUE, and `&out` is neither. On the
            // value path the body would treat the address as the handle (`&arr` would hand
            // `_grow` a `T**`).
            //
            // Narrow on purpose: at other call sites (omap, umap) a cleanup parameter's
            // register really does hold a value. The argument's own type is what separates
            // the two, which is why the test is `exprType->pointsTo(paramType)`.
            preEvalArgs[i].reg = genExpr(*argNodes[i], nullptr, NO_REG);
            preEvalArgs[i].borrowedLValue = true;
        } else if (!paramType->isPointer() && types_.needsCleanup(paramType) &&
                   argNodes[i]->isLValue() && !converts) {
            // By-value needsCleanup struct bound to a NON-identifier LVALUE arg
            // (c.arr, a[i], ...). The IDENTIFIER path already BORROWS these (the
            // ALIAS_VAR else-branch below: no copy, isBorrowed); extend the same
            // borrow to other lvalues by passing the lvalue's ADDRESS. Without
            // this, genExpr loads the value and any field access in the inlined
            // body must re-materialize it to a slot to take its address — inside
            // a loop that's an un-hoistable store/reload round-trip even for a
            // read-only accessor like `operator[]` (LICM can't lift the store).
            // NOTE: covers size<=8 needsCleanup too -- an 8-byte owning handle
            // (e.g. ThinArray<T>) is exactly the type this targets, so a
            // `size > 8` gate would wrongly exclude it.
            preEvalArgs[i].reg = genLValueAddr(*argNodes[i]);
            preEvalArgs[i].borrowedLValue = true;
            preEvalArgs[i].expiring = argExpires;
        } else if (converts) {
            // A CONVERTIBLE argument into a by-value CLEANUP parameter, which is
            // borrowed: construct the parameter's type from the argument and pass
            // the temporary's ADDRESS. `charAt("ABCDE", i)` against
            // `charAt(const string, size_t)` is this shape -- a `char*` that has to
            // become a `string`.
            //
            // The three branches above all miss it: the first wants a pointer
            // parameter, the second an argument that already points AT the
            // parameter type, the third an lvalue. The plain genExpr below does not
            // run the converting constructor when the expected type is
            // CONST-qualified, so the callee would read the literal's own bytes as
            // the string's header. genArgumentAddress owns conversion-then-address
            // already, including the const unwrap, so this routes there.
            preEvalArgs[i].reg = genArgumentAddress(*argNodes[i], paramType);
            preEvalArgs[i].borrowedLValue = true;
            preEvalArgs[i].expiring = true;   // the converted value is built for this call
        } else if (!paramType->isPointer() && types_.needsCleanup(paramType) &&
                   fd.body && fd.body->writesParam(fd.paramNames[i], false, types_)) {
            // An OWNING argument the body ASSIGNS to (`s = g(s)`) is bound as the
            // out-of-line call binds it: by the address of storage that owns the value --
            // for a temporary, an owned slot (genArgumentAddress) -- with the parameter a
            // borrow of it. Bound as a register value, the assignment would destroy the
            // value through the parameter's private slot and store the new one there,
            // while the temporary stays owned by its register: the caller would then drop
            // the stale register (a double free) and nothing would drop the new value.
            preEvalArgs[i].reg = genArgumentAddress(*argNodes[i], paramType);
            preEvalArgs[i].borrowedLValue = true;
            preEvalArgs[i].expiring = argExpires;
        } else {
            preEvalArgs[i].reg = genExpr(*argNodes[i], paramType, NO_REG);
        }
    }

    return genInlineBody(callable, preEvalArgs, &argNodes, resultReg,
                         isXmmResult, inlineReturnSlot, owned);
}

VReg IRGen::genInlineArgAsCaller(const Node& arg, size_t callerScopeCount,
                                 std::optional<ISymbol> callerModule, bool asAddress) {
    // An aliased argument is an identifier by construction (genInlineExpansion only aliases
    // one), so evaluating it opens no scope the bound below could wrongly hide.
    if (arg.kind != NodeKind::IDENTIFIER) {
        throw std::runtime_error(std::string("genInlineArgAsCaller: aliased inline argument at line ") +
                                 std::to_string(arg.line) + " is not an identifier (kind " +
                                 std::to_string(static_cast<int>(arg.kind)) + ")");
    }
    struct Restore {
        IRGen& g;
        size_t scopes;
        std::optional<ISymbol> module;
        ~Restore() { g.visibleScopeCount_ = scopes; g.inlineOwnerModule_ = module; }
    } restore{*this, visibleScopeCount_, inlineOwnerModule_};
    visibleScopeCount_ = callerScopeCount;
    inlineOwnerModule_ = callerModule;
    return asAddress ? genLValueAddr(arg) : genExpr(arg, nullptr, NO_REG);
}

struct IRGen::InlineParamSite {
    const FunctionDeclData& fd;
    size_t i;
    TypeInfo::ConstPointer paramType;
    // Null for the reg-arg entry, whose arguments are always EVALUATED.
    const std::vector<const Node*>* argNodes;
    size_t callerScopeCount;
    std::optional<ISymbol> callerModule;
};

// Body-gen half of inline expansion, shared by the Node-arg and reg-arg
// entries: create the exit block, push the inline context, bind params from
// preEvalArgs, generate the body, and finalize the return slot. argNodes is
// consulted only for the ALIAS_VAR auto-ref / large-value-copy branches (the
// reg-arg caller passes null: its args are always EVALUATED). See
// beginInlineExpansion for the prologue half.
VReg IRGen::genInlineBody(const CallableInfo* callable,
                          std::vector<InlinePreEvalArg>& preEvalArgs,
                          const std::vector<const Node*>* argNodes,
                          VReg resultReg, bool isXmmResult, int32_t inlineReturnSlot,
                          int32_t& owned) {
    const auto& fd = *callable->declAst->functionDecl;
    TypeInfo::ConstPointer returnType = callable->returnType();

    // Before the body is lowered, so its own nested calls are priced on the updated census.
    if (inlineExpansionShrinks(callable)) calledOnceExpanded_.push_back(callable);
    else if (fd.body) countDuplicatedCallSites(*fd.body);
    // The growth limit's tally: this body now lands in the function. A forced `#inline` with
    // no estimated size adds nothing it can measure.
    inlineGrowthSize_ += std::max(callable->selfCost, 0);

    // Create exit block
    ISymbol exitLabel = ISymbol::intern(
        ("inline.exit." + std::to_string(inlineCounter_++)).c_str());
    BasicBlock* exitBlock = createBlock(exitLabel);

    // THE BODY IS EMITTED AS ITS OWN MODULE, mirroring what the type checker does when it
    // re-checks a transported body. An unqualified global named in this body means what it
    // meant where the body was WRITTEN -- and another module's non-exported global is not
    // visible there at all.
    //
    // Without this, `lookupVarOrGlobal` would resolve against the CONSUMER's set, so two
    // modules each holding a private global of the same name would make every program
    // importing both fail as an ambiguous unqualified global.
    //
    // A SEPARATE FIELD, NOT `moduleName_`: that field is overloaded -- it names float/double
    // constants, builds comptime site ids and keys the TLS-init lookup -- so repurposing it for
    // NAME RESOLUTION would silently change which module those believe they are emitting for.
    // `inlineOwnerModule_` means exactly one thing and is read in exactly one place.
    //
    // Restored in the same place the rest of the inline context is popped.
    //
    // The compile's OWN function (the empty module) is an owner too: inlined inside another
    // module's expansion, its body names the compile's globals, not that module's.
    std::optional<ISymbol> savedInlineModule = inlineOwnerModule_;
    if (callable) {
        inlineOwnerModule_ = callable->module;
        if (!callable->module.empty()) importForeignGlobals(callable->module);
    }

    // Push inline context (AFTER argument evaluation)
    size_t scopeDepth = scopeIdStack_.size();
    InlineContext ctx;
    ctx.resultReg = resultReg;
    ctx.exitBlock = exitBlock;
    ctx.isXmmResult = isXmmResult;
    ctx.callable = callable;
    ctx.scopeDepth = scopeDepth;
    // For nested inline expansions, the "caller" is the enclosing inline function,
    // not currentFunc_ (which is the outermost real function).
    ctx.callerReturnType = !inlineStack_.empty()
        ? inlineStack_.back().returnType
        : (currentFunc_ ? currentFunc_->returnType : nullptr);
    ctx.returnType = returnType;
    ctx.inlineReturnSlot = inlineReturnSlot;
    // The inline half of NRVO: if every `return` in this body hands back the same
    // local, aliasNrvoOrAllocStack homes it AT resultReg so the return copies
    // nothing. Asked for an address-carried return, the cases beginInlineExpansion
    // gives a destination slot to alias to -- a <= 8-byte buffer included.
    if (returnType && returnType->isAddressCarried() && fd.body)
        ctx.nrvoVarName = singleReturnedLocal(*fd.body, fd.paramNames, returnType);
    ctx.savedBlockNrvoName = blockNrvoName_;
    blockNrvoName_ = ISymbol();
    ctx.callerScopeCount = scopes_.size();
    ctx.callerLoopDepth = loopDepth();
    ctx.paramNames = &fd.paramNames;
    ctx.argNodes = argNodes;
    inlineStack_.push_back(ctx);

    // Create a scope for inline body. Everything below it is the caller's, which is where an
    // aliased argument must still be resolved (genInlineArgAsCaller).
    const size_t callerScopeCount = scopes_.size();
    pushScope();

    // Scan body for by-ref vars BEFORE binding: the parameters it names need a stack home
    // from the start (see the EVALUATED arm below), not only the locals declared later.
    // THIS body's names only, for the whole expansion -- parameters, locals and loop
    // indices alike -- with the caller's set restored when it ends. The set is keyed by
    // NAME, so merging the caller's into it would give a body variable a stack home because
    // a CALLER variable of the same name had its address taken -- a slot a narrow #asm
    // parameter can be read past, and one that costs a hot loop its register.
    FlatSet<ISymbol> bodyByRef;
    FlatSet<ISymbol> outerByRef;
    struct RestoreCallerByRef {
        FlatSet<ISymbol>& live;
        FlatSet<ISymbol>& caller;
        bool armed = false;
        ~RestoreCallerByRef() { if (armed) live.swap(caller); }
    } restoreByRef{varsNeedingStack_, outerByRef};
    if (fd.body) {
        outerByRef.swap(varsNeedingStack_);
        restoreByRef.armed = true;
        scanForByRefVars(*fd.body);
        bodyByRef = varsNeedingStack_;
    }

    // Bind parameters: alias for identifiers, bind pre-evaluated register for expressions.
    for (size_t i = 0; i < fd.paramNames.size(); ++i) {
        const InlineParamSite site{fd, i, fd.type->fields.types[i + 1], argNodes,
                                   callerScopeCount, savedInlineModule};
        const auto& pea = preEvalArgs[i];
        if (pea.kind == InlinePreEvalArg::ALIAS_VAR) bindInlineAliasVar(site, pea);
        else if (pea.kind == InlinePreEvalArg::ALIAS_GLOBAL) bindInlineAliasGlobal(site, pea);
        else bindInlineEvaluated(site, pea, bodyByRef);
    }

    // Generate inline body
    if (fd.body) {
        genBlock(*fd.body);
    }

    owned = endInlineBody(callable, exitBlock, savedInlineModule);
    return resultReg;
}

VReg IRGen::inlineArgAsCaller(const InlineParamSite& site, bool asAddress) {
    return genInlineArgAsCaller(*(*site.argNodes)[site.i], site.callerScopeCount,
                                site.callerModule, asAddress);
}

// A parameter whose argument is a caller VARIABLE, aliased rather than evaluated: how it
// binds depends on whether auto-ref / auto-deref applies and on the parameter's type.
void IRGen::bindInlineAliasVar(const InlineParamSite& site, const InlinePreEvalArg& pea) {
    const auto& fd = site.fd;
    const size_t i = site.i;
    const TypeInfo::ConstPointer paramType = site.paramType;
    const VarInfo& callerVar = *pea.varInfo;
    // Auto-ref: param expects T* but argument is T -- pass address
    if (callerVar.type && !callerVar.type->isPointer() &&
        paramType->pointsTo(callerVar.type)) {
        VReg addrReg = inlineArgAsCaller(site, true);
        declareVar(fd.paramNames[i],
                   VarInfo(Home::ofRegister(addrReg, paramType, false),
                           Drop::AtScopeEnd, Own::Owned, paramType));
    // Auto-deref: arg is T* but param expects T (passed by pointer).
    // Inherit the argument's home (reg OR stackOffset OR stackInline)
    // rather than only its register -- a loop-carried pointer arg is
    // stack-homed (reg == NO_REG), and copying just the register would
    // leave the inlined param with no storage. isPointerParam=true means the
    // home holds the address, so member access reads through either a
    // register base or a `mov reg, [rbp+off]` load of the pointer value.
    //
    // A pointer variable whose home holds the ADDRESS of its storage (a closure's
    // captured pointer lives in the environment) is not the pointer: its value is
    // read first, or the parameter would alias the storage the pointer sits in.
    } else if (!paramType->isPointer() && callerVar.type &&
               callerVar.type->pointsTo(paramType) &&
               types_.needsCleanup(paramType)) {
        const Home& h = callerVar.home;
        const Home home = h.holdsAddress()    ? Home::ofRegister(inlineArgAsCaller(site, false), paramType, true)
                          : h.inRegister()    ? Home::ofRegister(h.reg, paramType, true)
                                              : Home::ofSlot(h.slot, paramType, true);
        declareVar(fd.paramNames[i], VarInfo(home, Drop::Never, Own::Borrowed, paramType));
    // Same shape -- arg is `T*`, param is a by-value `T` -- but the type
    // does NOT need cleanup, so the parameter is a VALUE and the callee
    // may assign to it. Binding the caller's pointer as a borrow (the
    // branch above) would let an inlined `f(T v) { v.x = 1; }` write
    // straight through into the caller's object.
    //
    // `for xs : x { f(x); }` is how this is reached: a container-for
    // loop variable binds as `T*`.
    //
    // A cleanup type stays a borrow above, matching the out-of-line
    // convention: the caller keeps ownership and its drop, and copying
    // would make a shallow duplicate of the heap state with no
    // scope-end drop.
    } else if (!paramType->isPointer() && callerVar.type &&
               callerVar.type->pointsTo(paramType)) {
        // The pointer's VALUE is the address of the source.
        VReg srcAddr = inlineArgAsCaller(site, false);
        std::optional<Home> home;
        // Address-carried (a buffer of any size, anything over 8 bytes): its value
        // IS its storage, so it gets a private copy bound by address, not a load.
        if (paramType->isAddressCarried()) {
            home = Home::ofRegister(emitPrivateCopy(srcAddr, paramType), paramType, true);
        } else {
            // Small enough to live in a register: read the value through
            // the pointer and bind that, so the parameter has no link
            // back to the caller's storage at all.
            //
            // emitScalarLoadTyped, not emitLoad: a floating-point parameter
            // must be loaded into the XMM register its isXmm binding reads,
            // not a GPR of the same index. `for vals : v { push(sorted, v); }`
            // binds `v` as `double*` and lands exactly here.
            home = Home::ofRegister(emitScalarLoadTyped(paramType, srcAddr, 0),
                                    paramType, false);
            freeGpr(srcAddr);
        }
        declareVar(fd.paramNames[i], VarInfo(*home, Drop::AtScopeEnd, Own::Owned, paramType));
    // Large value-type param (not borrowed): must copy to own stack slot.
    // Normal calls copy to callee's frame; inline alias must do the same.
    // A <= 8-byte buffer deliberately does not come here: the alias branch
    // below binds it to the caller's variable and gives it storage of its own
    // only if the body writes to it, which saves the copy for a read-only
    // parameter (an element write and a whole assignment both leave the
    // caller's buffer untouched).
    } else if (!paramType->isPointer() && paramType->size > 8 &&
               !types_.needsCleanup(paramType)) {
        VReg srcAddr = inlineArgAsCaller(site, true);
        VReg destAddr = emitPrivateCopy(srcAddr, paramType);
        declareVar(fd.paramNames[i],
                   VarInfo(Home::ofRegister(destAddr, paramType, true),
                           Drop::AtScopeEnd, Own::Owned, paramType));
    // A caller variable that holds its scalar at an ADDRESS -- a switch case's payload,
    // bound in place inside the enum -- is read, not aliased: an alias would make the
    // by-value parameter follow a later write to the enum (`keep(d, &c)` returning the
    // overwritten payload). Its address is the caller variable's own register, so it is
    // not freed.
    } else if (callerVar.home.holdsAddress() && !paramType->isInlineComposite() &&
               !paramType->isAddressCarried() && !types_.needsCleanup(paramType)) {
        VReg srcAddr = inlineArgAsCaller(site, true);
        declareVar(fd.paramNames[i],
                   VarInfo(Home::ofRegister(emitScalarLoadTyped(paramType, srcAddr, 0), paramType, false),
                           Drop::AtScopeEnd, Own::Owned, paramType));
    } else {
        bindInlineAliasByValue(site, callerVar);
    }
}

// The alias proper: the parameter takes the caller variable's VarInfo, given storage of
// its own only where the body writes to it.
void IRGen::bindInlineAliasByValue(const InlineParamSite& site, const VarInfo& callerVar) {
    const auto& fd = site.fd;
    const size_t i = site.i;
    const TypeInfo::ConstPointer paramType = site.paramType;
    const auto* argNodes = site.argNodes;
    VarInfo vi = callerVar;
    if (types_.needsCleanup(paramType)) {
        vi.drop = Drop::Never;
        vi.own = Own::Borrowed;   // the caller's variable, which goes on living
    }
    // Register-resident parameter the body ASSIGNS to: give it its
    // own register. `vi.reg` is the CALLER's variable register here
    // -- that is the whole point of aliasing -- so without this the
    // body's assignment would write the caller's variable. See the note
    // on the matching EVALUATED branch (bindInlineEvaluated).
    //
    // needsCleanup types are excluded deliberately: they are passed
    // by reference by DESIGN (reference ch06: "all mutations affect the
    // caller"), and this branch has already marked them borrowed. Only
    // POD, whose spec says copy, is corrected.
    // PHORM_INLINE_DEBUG=1 reports how every aliased parameter is
    // held and which isolation branch it takes: a caller's variable has
    // several representations (register, slot with no register,
    // address-in-register above 8 bytes, tag-in-register for an
    // enum) and NOTHING in the code says which applies to a given
    // type. One line per binding makes the shape visible.
    const bool paramWritten =
        fd.body && fd.body->writesParam(fd.paramNames[i], false, types_);
    traceInlineParamBinding("alias", fd, i, paramType, vi,
                            callerVar.type, /*borrowedLValue=*/false);
    if (vi.drop == Drop::Never && paramWritten && argNodes && (*argNodes)[i] &&
        (*argNodes)[i]->isLValue()) {
        // A BORROWED parameter the body WRITES THROUGH must resolve to the
        // CALLER'S home. Aliasing the caller's VarInfo is not enough to deliver
        // "all mutations affect the caller": when the caller holds the variable
        // in a register, genLValueAddr spills it to a FRESH slot and rebinds the
        // VarInfo it was handed -- which here is the parameter's COPY -- so the
        // callee's write-back would land in a private home and the caller keep the
        // stale value (e.g. `_grow`'s write of a reallocated buffer pointer back
        // through an inlined `push`'s borrow).
        //
        // Taking the address HERE spills the caller's variable through the
        // caller's own VarInfo, so the caller reads the same home afterwards.
        VReg addr = inlineArgAsCaller(site, true);
        vi.home = Home::ofRegister(addr, vi.type, true);
    } else if (vi.drop == Drop::AtScopeEnd && !types_.needsCleanup(paramType) &&
               paramWritten) {
        isolateWrittenAliasParam(site, vi);
    }
    // POST-CONDITION on the binding, checked on the OUTCOME rather than
    // inside one branch -- a rule that restates a branch's own guard is
    // dead the moment that guard is right. A by-value SCALAR parameter
    // must end up holding its VALUE; only an inline composite (value ==
    // storage) or a BORROW (write-back by design) may end up holding an
    // address. An address-bound scalar has no register-level signature,
    // so no post-coloring rule can see it, and the type information
    // exists only here.
    if (vi.home.holdsAddress() && vi.drop == Drop::AtScopeEnd &&
        !paramType->isInlineComposite() && !paramType->isAddressCarried() &&
        phorm_verify::enabled()) {
        phorm_verify::record(
            "irgen-inline",
            currentFunc_ ? currentFunc_->name.c_str() : "?",
            std::string(fd.name.c_str()) + "::" +
                fd.paramNames[i].c_str(),
            "param-bound-to-address",
            std::string("by-value scalar parameter of type '") +
                paramType->name.c_str() +
                "' is bound to an ADDRESS instead of a loaded value");
    }
    declareVar(fd.paramNames[i], vi);
}

// A POD parameter the body writes: give it storage of its own, so the write does not land
// in the caller's variable.
//
// Branch on how the caller HOLDS the variable, not on its
// type: a 1-byte enum is register-resident (reg set, no slot)
// while an 8-byte struct is slot-resident (no reg, slot set),
// so any type-shaped predicate -- "is composite", "size > 8" --
// splits the wrong way.
//
// Larger by-value aggregates never arrive here: the
// dedicated size > 8 branch of bindInlineAliasVar already copies them into a
// private slot.
void IRGen::isolateWrittenAliasParam(const InlineParamSite& site, VarInfo& vi) {
    const TypeInfo::ConstPointer paramType = site.paramType;
    if (!vi.home.inRegister() && site.argNodes) {
        // An aggregate: copy the bytes into a private slot and
        // bind the parameter to THAT, exactly as the size > 8
        // branch already does. The source address comes
        // from genLValueAddr on the argument -- the same way
        // that branch gets it -- rather than from `vi`, whose
        // register/stackOffset split varies by how the caller
        // happens to hold the variable.
        //
        // The test is "is it an aggregate", not `isPointerParam`
        // or a size comparison: that flag is only set above 8
        // bytes, so a two-int struct -- the commonest POD there
        // is -- has it clear while still being address-bound.
        VReg srcAddr = inlineArgAsCaller(site, true);
        // A SCALAR's value is the bytes INSIDE the slot, so it must be
        // LOADED; only an inline composite -- a struct/enum/buffer,
        // whose value IS its storage -- may be bound to an address.
        // Binding a scalar to the slot's address would make every later
        // read compute slot+offset instead of load(slot), so the
        // parameter would silently carry a POINTER.
        //
        // A pointer IS a scalar for this purpose -- its value is the 8
        // bytes in the slot; bound to the slot's address, a later
        // `s.field` would read the storage HOLDING the pointer as though
        // it were the pointee. A pointer parameter reaches this branch
        // because address-of counts as a write (Node::writesParam,
        // deliberately), e.g. `data(string* s)` taking `&s.data`.
        // `size > 8` stays on the byte-copy path: emitScalarLoadTyped
        // is for <= 8 bytes, and the dedicated size > 8 branch
        // means nothing larger should reach here anyway.
        // Never a `T&&` here: ALIAS_VAR excludes a reference parameter.
        if (!paramType->isInlineComposite() && !paramType->isAddressCarried()) {
            // Owns the register-CLASS decision: a double must land in
            // an XMM, and post-RA the two files share the vreg index
            // space, so getting it wrong reads a different register.
            VReg valReg = emitScalarLoadTyped(paramType, srcAddr, 0);
            freeGpr(srcAddr);
            // The private copy is the parameter's ONLY home: the slot in
            // `vi` is the caller's, copied in with the alias.
            vi.home = Home::ofRegister(valReg, vi.type, false);
            INLINE_DEBUG_PRINT("[param]   -> scalar VALUE load\n");
        } else {
            vi.home = Home::ofRegister(emitPrivateCopy(srcAddr, paramType),
                                       vi.type, true);
            INLINE_DEBUG_PRINT("[param]   -> private SLOT copy\n");
        }
    } else if (vi.home.kind == HomeKind::RegValue) {
        const bool xmm = types_.isFloatingPoint(vi.type);
        VReg privateReg = xmm ? allocXmmFor(paramType) : allocGprFor(paramType);
        if (xmm) emit(Instr::movsd_rr(privateReg, vi.home.reg));
        else     emit(Instr::mov_rr(privateReg, vi.home.reg));
        vi.home.reg = privateReg;
        INLINE_DEBUG_PRINT("[param]   -> private REGISTER copy\n");
    } else {
        // Reached when the parameter is written but neither
        // branch applies -- an ENUM, or a shape
        // held some way this code does not model. Those still
        // alias the caller. Printed, so the remaining hole is
        // visible rather than silent.
        INLINE_DEBUG_PRINT("[param]   -> NOT ISOLATED (still aliases caller)\n");
    }
}

void IRGen::bindInlineAliasGlobal(const InlineParamSite& site, const InlinePreEvalArg& pea) {
    const auto& fd = site.fd;
    const size_t i = site.i;
    const TypeInfo::ConstPointer paramType = site.paramType;
    std::optional<VarInfo> vi;
    TypeInfo::ConstPointer globalType = pea.globalInfo->type;
    // Auto-ref: the param expects T* and the global IS a T, so bind the
    // global's ADDRESS -- the same thing the ALIAS_VAR branch does
    // for a local.
    //
    // This has to be tested BEFORE the size gate below. That gate asks
    // whether the PARAM is a large value needing to be passed by
    // address, but an auto-ref'd param is a pointer, hence size 8, so an
    // auto-ref'd global would fall through to the value load and the
    // inlined body dereference the global's CONTENTS as an address. (The
    // ALIAS_VAR and EVALUATED paths test auto-ref explicitly.)
    if (globalType && !globalType->isPointer() &&
        paramType->pointsTo(globalType)) {
        VReg addrReg = emitGlobalAddr(*pea.globalInfo);
        vi.emplace(Home::ofRegister(addrReg, paramType, false), Drop::AtScopeEnd, Own::Owned,
                   paramType);
    // passByPointer, not a bare `size > 8`: this is the "materialize the
    // whole value through its address" question that helper is the one
    // definition of, and a cleanup type answers yes at ANY size. A size
    // gate alone would send an 8-byte owning handle (a thin-pointer
    // container) to the value load below as a register claiming to be the
    // caller's address while holding its contents -- wrong wherever the
    // body FORWARDS the parameter to another borrowing callee.
    } else if (types_.passByPointer(paramType)) {
        VReg addrReg = emitGlobalAddr(*pea.globalInfo);
        vi.emplace(Home::ofRegister(addrReg, paramType, true), Drop::Never, Own::Borrowed,
                   paramType);
    } else {
        VReg reg = emitLoadGlobal(pea.globalInfo);
        vi.emplace(Home::ofRegister(reg, globalType, false), Drop::AtScopeEnd, Own::Owned,
                   globalType);
    }
    // Traced like every other binding path: an untraced one reads in the
    // inline-param output as "this call site does not bind that parameter".
    traceInlineParamBinding("global", fd, i, paramType, *vi, globalType,
                            /*borrowedLValue=*/false);
    declareVar(fd.paramNames[i], *vi);
}

void IRGen::bindInlineEvaluated(const InlineParamSite& site, const InlinePreEvalArg& pea,
                                const FlatSet<ISymbol>& bodyByRef) {
    const auto& fd = site.fd;
    const size_t i = site.i;
    const TypeInfo::ConstPointer paramType = site.paramType;
    const auto* argNodes = site.argNodes;
    // The evaluated argument of an address-carried type IS an address (a buffer
    // at any size, not only above 8 bytes): an 8-byte `int[]<1>` bound here as a
    // register VALUE would have its body index a private slot nothing ever filled.
    // Home::ofRegister derives that from the type.
    VarInfo vi(Home::ofRegister(pea.reg, paramType, pea.borrowedLValue),
               pea.borrowedLValue ? Drop::Never : Drop::AtScopeEnd,
               !pea.borrowedLValue ? Own::Owned : pea.expiring ? Own::Expiring : Own::Borrowed,
               paramType);

    // A register-resident parameter the body ASSIGNS to needs its own
    // register. `pea.reg` is whatever the argument evaluated to, and for
    // a plain local that is the CALLER'S variable register -- so the
    // body's assignment would write the caller's variable:
    //
    //     function bump(int n) -> int { n = n + 100; return n; }
    //     int b = 1;  bump(b);  bump(b);        // b would become 201
    //
    // A small parameter arrives in a register, i.e. a copy, and the
    // reference says POD "modifications don't affect caller", as the
    // out-of-line call does.
    //
    // This is the chokepoint for BOTH inline entries -- the Node-arg one
    // (which also declines to ALIAS_VAR for a written parameter) and the
    // reg-arg one used by synthesized call sites, whose args are always
    // EVALUATED and would otherwise bind the caller's register directly.
    //
    // For address-carried POD, genExpr can return the caller's storage
    // (an indexed element, dereference or field). Snapshot the bytes as
    // for ALIAS_VAR, even if the body only reads the parameter: a second
    // argument may write the same storage. A borrow must keep its address.
    // A cleanup-type parameter's register does NOT always hold the caller's
    // ADDRESS: at some call sites `pea.reg` genuinely holds a VALUE, and
    // `borrowedLValue` is the only thing that distinguishes them (the
    // inline-param-eval trace below tells them apart).
    //
    // When pea.borrowedLValue is set, pea.reg is the borrowed lvalue ADDRESS --
    // read through it, and don't drop it (the caller owns the underlying value).
    // Mirrors the ALIAS_VAR needsCleanup borrow branch.
    if (!pea.borrowedLValue && pea.reg != NO_REG &&
        paramType->isAddressCarriedAsDeclared() && !types_.needsCleanup(paramType)) {
        vi.home = Home::ofRegister(emitPrivateCopy(pea.reg, paramType), paramType, true);
    } else if (vi.home.kind == HomeKind::RegValue && pea.reg != NO_REG &&
        fd.body && fd.body->writesParam(fd.paramNames[i], false, types_)) {
        const bool xmm = types_.isFloatingPoint(paramType);
        VReg privateReg = xmm ? allocXmmFor(paramType) : allocGprFor(paramType);
        if (xmm) emit(Instr::movsd_rr(privateReg, pea.reg));
        else     emit(Instr::mov_rr(privateReg, pea.reg));
        vi.home.reg = privateReg;
    }
    // `borrowedLValue` is the bit that matters on this path: it decides
    // whether `pea.reg` is an ADDRESS (write-backs reach the caller) or a
    // VALUE (they cannot). argNodes is null for the reg-arg entry
    // (synthesized call sites), so the argument's type is only available
    // when it is not.
    traceInlineParamBinding("eval", fd, i, paramType, vi,
                            (argNodes && (*argNodes)[i])
                                ? getExprType(*(*argNodes)[i]) : nullptr,
                            pea.borrowedLValue);
    declareVar(fd.paramNames[i], vi);
    // The parameter owns an argument its body never addresses: it dies with the
    // expansion, before the statement's end, unobservably (the borrow frame audit).
    if (borrowFrameAuditEnabled() && argNodes && (*argNodes)[i] && vi.drop == Drop::AtScopeEnd &&
        types_.needsCleanup(paramType) && !bodyByRef.count(fd.paramNames[i]))
        frameAudit_.earlyUnaddressed.push_back((*argNodes)[i]);
    // A parameter the body passes where its ADDRESS is needed gets its slot here, at the
    // expansion's entry (genFunction does the same for a function's own parameters).
    if (bodyByRef.count(fd.paramNames[i])) homeAddressedParam(fd.paramNames[i]);
}

int32_t IRGen::endInlineBody(const CallableInfo* callable, BasicBlock* exitBlock,
                          std::optional<ISymbol> callerModule) {
    // Implicit void: if current block not terminated, jump to exit
    if (currentBlock_ && !currentBlock_->instructions.empty()) {
        auto& lastInstr = currentBlock_->instructions.back();
        if (lastInstr.op != Op::X86_JMP && lastInstr.op != Op::X86_RET &&
            lastInstr.op != OpRegistry::RETURN) {
            emit(Instr::jmp(exitBlock));
            addSuccessor(currentBlock_, exitBlock);
        }
    } else if (currentBlock_ && currentBlock_->instructions.empty()) {
        emit(Instr::jmp(exitBlock));
        addSuccessor(currentBlock_, exitBlock);
    }

    // Switch to exit block
    setCurrentBlock(exitBlock);
    popScope();
    int32_t retSlot = inlineStack_.back().inlineReturnSlot;
    bool slotPopulated = inlineStack_.back().inlineReturnSlotPopulated;
    blockNrvoName_ = inlineStack_.back().savedBlockNrvoName;
    inlineStack_.pop_back();
    // Popped with the rest of the inline context: everything after this line is the CALLER's
    // code again, and must resolve names as the caller.
    inlineOwnerModule_ = callerModule;

    // Which arm runs decides who owns the inline result: report the slot and
    // the consumer takes its bytes, or consume it here as an empty slot. Getting
    // that wrong is invisible in the VALUE and surfaces only as a leak or a
    // double free, so the decision is traced rather than inferred.
    INLINE_DEBUG_PRINT("[retslot] %s: retSlot=%d populated=%d -> %s\n",
                       callable->name.c_str(), retSlot, (int)slotPopulated,
                       retSlot == INT32_MIN
                           ? "no slot"
                           : (slotPopulated ? "ADVERTISE (consumer takes the bytes)"
                                            : "CONSUME here (slot never populated)"));

    if (retSlot != INT32_MIN) {
        if (slotPopulated) {
            // Slot holds the returned value -- it is the expansion's owned slot, so the
            // consumer can emit CONSUME_SLOT after taking ownership of the bytes
            // (genVarDecl copying into a variable, outer genReturn forwarding, etc.).
            return retSlot;
        } else {
            // Slot was allocated for a potential ownership transfer (the
            // inline-return convention for size-8 needsCleanup types)
            // but no return path populated it — no owned source was
            // consumed; the return value is a pass-through of some
            // non-owning read (e.g. `return r.ok` where r is borrowed).
            // Emit CONSUME_SLOT so drop-elab doesn't see a phantom
            // STACK_ALLOC whose destructor would then run on the
            // uninitialized stack bytes at scope exit.
            emit(Instr::consume_slot(retSlot));
        }
    }
    return INT32_MIN;
}

VReg IRGen::genInlineExpansionRegs(const CallableInfo* callable,
                                   const std::vector<InlineRegArg>& regArgs, const Dest& dest,
                                   int32_t& owned) {
    owned = INT32_MIN;
    // Policy, not `isInline` -- see genInlineExpansion. Thrown for the same reason: an
    // assert here is absent from the build that ships.
    if (!callable || !callable->declAst ||
        inlinePolicyOf(callable) == CallableInfo::InlinePolicy::Never) {
        throw std::runtime_error(
            std::string("genInlineExpansionRegs: callee '") +
            (callable ? callable->name.c_str() : "<null>") +
            "' is not expandable here (declAst=" + (callable && callable->declAst ? "set" : "null") +
            ") -- the callsite must consult canExpandInline first");
    }
    const auto& fd = *callable->declAst->functionDecl;
    if (regArgs.size() != fd.paramNames.size()) {
        throw std::runtime_error(
            std::string("genInlineExpansionRegs: arg count mismatch for '") +
            callable->name.c_str() + "': " + std::to_string(regArgs.size()) + " args vs " +
            std::to_string(fd.paramNames.size()) + " params");
    }

    VReg resultReg;
    bool isXmmResult;
    int32_t inlineReturnSlot;
    beginInlineExpansion(callable, dest, resultReg, isXmmResult, inlineReturnSlot);

    // Reg args bind as EVALUATED (value already materialized). A borrowed-
    // address arg (a by-pointer param over an lvalue we don't own — e.g. the
    // container in a for-loop's begin(container)) uses borrowedLValue so the
    // body reads through it and drop-elab leaves it to the owner.
    std::vector<InlinePreEvalArg> preEvalArgs(regArgs.size());
    for (size_t i = 0; i < regArgs.size(); ++i) {
        preEvalArgs[i].kind = InlinePreEvalArg::EVALUATED;
        preEvalArgs[i].reg = regArgs[i].reg;
        preEvalArgs[i].borrowedLValue = regArgs[i].borrowedAddr;
    }
    return genInlineBody(callable, preEvalArgs, nullptr, resultReg,
                         isXmmResult, inlineReturnSlot, owned);
}

VReg IRGen::emitCallOrInline(const CallableInfo* callable,
                             const std::vector<InlineRegArg>& srcArgs,
                             VReg dstReg, VReg structRetSlot,
                             bool resultIsFP, int64_t scopeId) {
    // Inlinable callee: expand the body instead of emitting a CALL, so a
    // compiler-synthesized call site (container-for begin/end/neq/accessors)
    // inlines its own inlinable accessors exactly as a source-level call would.
    InlineSiteArgs site = InlineSiteArgs::unknown(srcArgs.size());
    for (size_t i = 0; i < srcArgs.size(); ++i) site.addrOfLocal[i] = srcArgs[i].addrOfLocal;
    if (canExpandInline(callable, site)) {
        // size>8 struct return: the inline body NRVO-writes into the hidden
        // return slot, handed to beginInlineExpansion as the destination.
        const Dest dest = structRetSlot != NO_REG ? Dest{structRetSlot, callable->returnType()} : noDest();
        // A synthesized call site's result is the loop machinery's; a slot the body made stays
        // drop-tracked, so who owns it is not asked here.
        int32_t owned = INT32_MIN;
        VReg r = genInlineExpansionRegs(callable, srcArgs, dest, owned);
        if (structRetSlot != NO_REG) return structRetSlot;  // body wrote the slot
        // r == NO_REG for a void callee — nothing to move.
        if (dstReg != NO_REG && r != NO_REG && r != dstReg) {
            if (resultIsFP) emit(Instr::movsd_rr(dstReg, r));
            else emit(Instr::mov_rr(dstReg, r));
        }
        return dstReg != NO_REG ? dstReg : r;
    }

    // Non-inline: emit a plain CALL through the two-phase chokepoint.
    //
    // The caller-supplied destination goes to prepareCallResult as the argument
    // it is -- so the hidden-pointer prepend and the register-pair stores are
    // decided in ONE place; a second spelling of that decision here could
    // disagree with the callee.
    const TypeInfo::ConstPointer retTy = callable ? callable->returnType() : nullptr;
    VRegArgs regs;
    std::vector<TypeInfo::ConstPointer> types;
    for (const auto& a : srcArgs) { regs.push_back(a.reg); types.push_back(a.type); }

    const Dest dest = structRetSlot != NO_REG ? Dest{structRetSlot, retTy} : noDest();
    CallConv conv = beginCall(callable, regs, types, retTy, dest);

    emit(Instr::call(callable, std::move(regs), std::move(types),
                     conv.result, conv.resultIsFP, scopeId, nullptr));
    const VReg result = finishCall(conv, retTy);
    // Materialize the result into the caller's register, exactly as the inline
    // path above does. prepareCallResult only builds in `dstReg` when it arrived
    // as its destination, which happens for a hidden-return slot
    // (structRetSlot) but NOT for a scalar dstReg -- so it picks its own
    // conv.result and, without this, the caller's register would have no
    // definition at all (e.g. the container-for condition `cmp validReg, 0`
    // when operator!= does not inline).
    // Opcode, not an FP flag, picks the register class (movsd vs mov).
    if (dstReg != NO_REG && result != NO_REG && result != dstReg) {
        if (conv.resultIsFP) emit(Instr::movsd_rr(dstReg, result));
        else emit(Instr::mov_rr(dstReg, result));
    }
    return dstReg != NO_REG ? dstReg : result;
}

int32_t IRGen::ownedHomeSlot(const Node& value) {
    if (value.kind != NodeKind::IDENTIFIER) return kNoStackSlot;
    auto lookup = lookupVarOrGlobal(value.identifier.name);
    if (!lookup.found() || !ownsItsStorage(lookup.binding())) return kNoStackSlot;
    return homeSlot(lookup.binding());
}

// See the declaration. The inlined `!` takes `return r.ok;` here: `r` bound to a temporary
// is Own::Expiring and its payload moves; a named Result is Own::Borrowed and keeps its own.
// Ownership, not ownsItsStorage: an Expiring or `T&&` binding holds its referent's ADDRESS.
bool IRGen::returnMovesFrom(const Node& value) {
    const Node* n = &value;
    while (n->kind == NodeKind::MEMBER_ACCESS) {
        const Node& base = *n->memberAccess.object;
        TypeInfo::ConstPointer t = getExprType(base);
        if (!t || t->isConst()) return false;
        t = t->unwrap();
        if (t->isPointer() || types_.hasUserDestructor(t)) return false;
        n = &base;
    }
    if (n->kind != NodeKind::IDENTIFIER) return false;
    auto lookup = lookupVarOrGlobal(n->identifier.name);
    if (!lookup.found()) return false;
    const VarInfo& info = lookup.binding();
    return (info.own == Own::Owned || info.own == Own::Expiring) &&
           info.home.kind != HomeKind::Global &&
           info.type && !info.type->isConst() && !info.type->unwrap()->isPointer();
}

// See the declaration.
bool IRGen::returnsThroughPointer(const Node& value, TypeInfo::ConstPointer retType) {
    if (!retType || retType->unwrap()->isPointer()) return false;
    TypeInfo::ConstPointer t = getExprType(value);
    return t && t->unwrap()->isPointer();
}

VReg IRGen::cloneRegisterValue(VReg valueReg, TypeInfo::ConstPointer type) {
    if (!serveCopyCtor(type)) return valueReg;
    int32_t tmpOffset = allocSlotAligned(type, 8);
    emitSlotLayoutMarker(tmpOffset, type);
    VReg destAddr = allocGprWord();
    emitFrameAddr(destAddr, tmpOffset);
    // Zero the fresh dest before invoking the copy ctor -- same
    // convention as emitCloneValue / genVarDecl. User-defined
    // copy ctors lower `dst.f = expr` to "destroy old + copy
    // new"; without the zero, that destroy dereferences poison.
    emitInlineZero(destAddr, type->size);
    VReg srcAddr = addressOfValue(valueReg, type);
    auto* ptrType = types_.registerPointer(type);
    emitCtorToAddr(destAddr, type->copyCtor, {srcAddr}, {ptrType}, type);
    freeGpr(srcAddr);
    VReg copy = allocGprFor(type);
    emitLoad(copy, physGpr(x64::RBP), tmpOffset, static_cast<uint8_t>(type->size), false);
    freeGpr(destAddr);
    return copy;
}

void IRGen::emitMoveOutOf(VReg dst, VReg src, TypeInfo::ConstPointer type) {
    if (const CallableInfo* moveCtor = serveMoveCtor(type)) {
        emitInlineZero(dst, type->size);
        emitCtorToAddr(dst, moveCtor, {src}, {moveCtor->signature[1]}, type);
    } else {
        emitInlineZero(src, type->size);
    }
}

VReg IRGen::moveRegisterValueOutOf(VReg valueReg, VReg srcAddr, TypeInfo::ConstPointer type) {
    if (!serveMoveCtor(type)) {
        emitInlineZero(srcAddr, type->size);   // the register already holds the bytes
        return valueReg;
    }
    int32_t tmpOffset = allocSlotAligned(type, 8);
    emitSlotLayoutMarker(tmpOffset, type);
    VReg destAddr = allocGprWord();
    emitFrameAddr(destAddr, tmpOffset);
    emitMoveOutOf(destAddr, srcAddr, type);
    freeGpr(valueReg);
    VReg moved = allocGprFor(type);
    emitLoad(moved, physGpr(x64::RBP), tmpOffset, static_cast<uint8_t>(type->size), false);
    freeGpr(destAddr);
    return moved;
}

void IRGen::transferReturnValue(const Node* value, VReg dst, VReg src,
                                TypeInfo::ConstPointer retType, int32_t srcOwned) {
    // A borrowed source is not ours to zero, and zeroing through a field, an element
    // or a dereference would empty the caller's object in place. A dereference is
    // always a borrow (effectivelyOwnedExpr says the same).
    bool borrowed = false;
    bool ownedLocal = false;
    bool movedField = false;
    int32_t ownedSlot = kNoStackSlot;
    if (value && returnsThroughPointer(*value, retType)) {
        borrowed = true;
    } else if (value && value->kind == NodeKind::MEMBER_ACCESS && returnMovesFrom(*value)) {
        // A field of storage that dies here (`!`'s `return r.ok;` on a temporary):
        // the bytes are dst's, and the source field is left empty for its root's drop.
        movedField = true;
    } else if (value && value->kind == NodeKind::IDENTIFIER) {
        auto lookup = lookupVarOrGlobal(value->identifier.name);
        if (lookup.found()) {
            // A global never owns its storage (it is not ours to empty) and has no slot.
            borrowed = !ownsItsStorage(lookup.binding());
            ownedSlot = ownedHomeSlot(*value);
            ownedLocal = ownedSlot != kNoStackSlot && types_.needsCleanup(retType);
        }
    } else if (value && (value->kind == NodeKind::MEMBER_ACCESS ||
                         (value->kind == NodeKind::INDEX && namesStorage(*value)) ||
                         (value->kind == NodeKind::UNARY &&
                          value->unary.lexeme == sym::OP_STAR))) {
        borrowed = true;
    }
    // A move constructor builds dst from src itself, from a zeroed dst, so the bytes are
    // copied only where none does: a copy first would be overwritten unread, and its 16-byte
    // reloads of the source's fresh narrower stores stall on store forwarding (`f()!`).
    const bool movesOut = types_.needsCleanup(retType) &&
                          (movedField || (borrowed && !types_.isCopyable(retType)));
    if (!(movesOut && serveMoveCtor(retType))) emitMemcpy(dst, src, retType->size);
    if (movedField) {
        if (types_.needsCleanup(retType)) emitMoveOutOf(dst, src, retType);
    } else if (!borrowed) {
        emitFieldTransfers(src, 0, retType);
    } else if (types_.needsCleanup(retType) && types_.isCopyable(retType)) {
        // The shallow memcpy shares heap pointers with the source: deep-copy them.
        emitFieldCopy(dst, src, 0, retType);
    } else if (types_.needsCleanup(retType)) {
        // Not copyable, so not copied: the checker lets a field of a local, a by-value
        // parameter or a temporary be returned because that source dies at the return,
        // which makes this a MOVE, and the source must be left empty for its own drop.
        // A field copy would share the raw resource, and `query(db, sql)!`
        // (`return r.ok;`) would hand back an odbc statement the temporary Result's
        // drop had already freed.
        emitMoveOutOf(dst, src, retType);
    }
    // Consume the source so drop elaboration does not drop it too: emitFieldTransfers
    // does not reach enum payloads or suppress a user destructor. Only a MOVED source: a
    // borrowed one was deep-copied above and still owns its bytes.
    if (srcOwned != INT32_MIN) {
        if (!borrowed && !movedField) emit(Instr::consume_slot(srcOwned));
    } else if (ownedLocal) {
        emit(Instr::consume_slot(ownedSlot));
    }
}

// See the declaration.
VReg IRGen::transferRegisterReturn(const Node& retExpr, VReg valueReg,
                                   TypeInfo::ConstPointer retType, int32_t valueOwned) {
    // needsCleanup, not hasDestructor: whether returning the value hands over
    // something owned is recursive over fields and elements. hasDestructor asks
    // about the type's OWN destructor, which a buffer of owning elements (an
    // `int[]<1>`) has only once glue has been synthesized for it -- so the same
    // function compiled earlier and later would disagree, and the earlier copy
    // would drop its local at the return while handing its handle to the caller:
    // a use-after-free and, for a global, a double-free at teardown.
    if (!retType || !types_.needsCleanup(retType)) return valueReg;
    // An OWNED TEMPORARY is the value whatever the expression's kind -- e.g.
    // `return Array<u8>(data, n);`, `return MyStruct{...};`, or a name converted
    // to the return type (`return name;` with a `char* name` and a converting
    // constructor): its STACK_ALLOC slot is the one its Value names. We're
    // returning its value (the <=8-byte handle / thin pointer) by value in RAX,
    // transferring ownership to the caller. Mark the slot consumed so drop
    // elaboration doesn't ALSO DROP it at this function's scope exit -- that
    // would free the heap block the caller's returned copy still references
    // (a double-free). First, because the arms below ask about the NAME: a
    // converted parameter is a name the body does not own, and taken as one it
    // was deep-copied while its conversion was destroyed here, running the
    // destructor twice.
    if (valueOwned != INT32_MIN) {
        emit(Instr::consume_slot(valueOwned));
        return valueReg;
    }
    // A source that can't be ownership-transferred (a borrowed identifier, or a
    // field or element of storage the return does not own -- those have no
    // STACK_ALLOC marker of their own for drop-elab to suppress) is deep-cloned
    // through cloneRegisterValue, and the clone is returned instead.
    if (returnsThroughPointer(retExpr, retType)) {
        valueReg = cloneRegisterValue(valueReg, retType);
    } else if (retExpr.kind == NodeKind::IDENTIFIER) {
        auto lookup = lookupVarOrGlobal(retExpr.identifier.name);
        if (lookup.found()) {
            const VarInfo& info = lookup.binding();
            if (!ownsItsStorage(info)) {
                // Borrowed/global: value isn't ours to zero. Deep-copy so the
                // caller gets an independently-owned value returned in RAX.
                valueReg = cloneRegisterValue(valueReg, retType);
            } else if (homeSlot(info) != kNoStackSlot) {
                // Source is a local on our stack — mark its STACK_ALLOC
                // consumed so drop elaboration skips the scope-exit DROP.
                // Cheaper than zeroing the slot: no runtime memset and no
                // branch on null-ptr inside the user destructor.
                emit(Instr::consume_slot(homeSlot(info)));
            }
        }
    } else if (retExpr.kind == NodeKind::MEMBER_ACCESS && returnMovesFrom(retExpr)) {
        // A field of storage that dies here: MOVE it, leaving the source field
        // empty so the root's drop at scope exit frees nothing the caller holds.
        VReg srcAddr = genLValueAddr(retExpr);
        valueReg = moveRegisterValueOutOf(valueReg, srcAddr, retType);
        freeGpr(srcAddr);
    } else if (retExpr.kind == NodeKind::MEMBER_ACCESS ||
               retExpr.kind == NodeKind::INDEX) {
        // Returning a needsCleanup field/element shallow-copies just the
        // header bytes (an Array<T>'s ptr, length and capacity). The root
        // composite still owns the heap block and will free it when its
        // destructor walks the field at scope exit -- both in the callee
        // (if owned local) and in the caller (if borrowed). The result in
        // RAX would alias the freed block. Deep-clone so the caller gets
        // an independently-owned value.
        valueReg = cloneRegisterValue(valueReg, retType);
    }
    return valueReg;
}

// See the declaration.
VReg IRGen::loadReturnedBufferContents(VReg valueReg, TypeInfo::ConstPointer retType) {
    if (!retType || !retType->isBuffer()) return valueReg;
    VReg contents = allocGprWord();
    emitLoad(contents, valueReg, 0, static_cast<uint8_t>(retType->size), false);
    freeGpr(valueReg);
    return contents;
}

void IRGen::genCallerReturn(const Node& stmt) {
    assert(stmt.kind == NodeKind::CALLER_RETURN_STMT);

    if (inlineStack_.empty()) {
        throw std::runtime_error("IRGen: #return used outside of #inline function body");
    }

    const auto& retStmt = stmt.returnStmt;

    // The value is built where it is returned, as a plain return builds it: the caller's return
    // slot, or an inlined caller's result. Built in a temporary of its own instead, every
    // `#return` -- each `!` of the `result` module's operator -- took a return-type-sized slot of
    // the frame, never shared: 206 `!` on a 3.3 KB CudaResult made an 844 KB frame (cacotopos'
    // dag_pack_cuda open_with), and the NVRTC it called overflowed a 1 MiB stack.
    if (inlineStack_.size() >= 2) {
        // The #inline op is inlineStack_.back(); its caller, the next one out, is itself an
        // expansion. The value is that expansion's result, returned exactly as its own `return`
        // returns one (genInlineReturnValue): built in its result, and the result then owned by
        // the expansion. Stored here by hand, the expansion's own return slot was never marked
        // filled, so an expansion every value of which came through `#return` (`x!` then `panic`)
        // consumed the slot as empty and nothing dropped the value.
        const size_t callerIndex = inlineStack_.size() - 2;
        const InlineContext& target = inlineStack_[callerIndex];
        if (retStmt.value && liveNrvoLocalAt(target.nrvoVarName, target.resultReg, inlineStack_.back().callerScopeCount)) {
            // The expansion's NRVO local is in its result: dropped, not overwritten.
            genOverNrvoLocal(retStmt, target.resultReg, target.returnType);
            if (target.inlineReturnSlot != INT32_MIN && types_.needsCleanup(target.returnType))
                inlineStack_[callerIndex].inlineReturnSlotPopulated = true;
        } else {
            genInlineReturnValue(retStmt, callerIndex);
        }
        const InlineContext callerCtx = inlineStack_[callerIndex];
        emitScopeExits(callerCtx.scopeDepth);
        emit(Instr::jmp(callerCtx.exitBlock));
        addSuccessor(currentBlock_, callerCtx.exitBlock);
        setCurrentBlock(createBlock(ISYM("inline.dead")));
        return;
    }

    VReg valueReg = NO_REG;
    int32_t valueOwned = INT32_MIN;
    bool isXmm = false;
    const TypeInfo::ConstPointer callerRetType = currentFunc_->returnType;
    if (retStmt.value && nrvoEligible_ &&
        liveNrvoLocalAt(nrvoVarName_, returnSlotPtr(), inlineStack_.back().callerScopeCount)) {
        // The function's NRVO local is in the return slot: dropped, not overwritten.
        genOverNrvoLocal(retStmt, returnSlotPtr(), callerRetType);
        valueReg = returnSlotPtr();
    } else if (retStmt.value) {
        const VReg dest = directReturnDest();
        const Dest valueDest = dest != NO_REG ? Dest{dest, callerRetType} : noDest();
        const Value value = genValue(*retStmt.value, callerRetType, dest, valueDest);
        valueReg = value.reg;
        valueOwned = value.slot;
        isXmm = callerRetType && types_.isFloatingPoint(callerRetType);
    }

    // The caller is a real function.
    if (returnSlotPtr() != NO_REG && valueReg != NO_REG) {
        // built in the return slot already (directReturnDest): no copy, no transfer
        if (valueReg != returnSlotPtr()) {
            transferReturnValue(retStmt.value.get(), returnSlotPtr(), valueReg, callerRetType,
                                valueOwned);
        }
        valueReg = returnSlotPtr();
    } else if (valueReg != NO_REG) {
        valueReg = loadReturnedBufferContents(valueReg, callerRetType);
        valueReg = transferRegisterReturn(*retStmt.value, valueReg, callerRetType, valueOwned);
    }
    emitScopeExits(0);
    genFrameExit(valueReg, isXmm);
}

bool IRGen::liveNrvoLocalAt(ISymbol name, VReg slot, size_t scopeCount) {
    if (!name.index() || slot == NO_REG) return false;
    const VarInfo* v = lookupVarIn(name, scopeCount);
    return v && v->home.inRegister() && v->home.reg == slot;
}

void IRGen::genOverNrvoLocal(const ReturnStmtData& retStmt, VReg slot, TypeInfo::ConstPointer type) {
    // Not built in `slot`: the local is there, and the value may read it. A plain slot, not an
    // owned one: the move below takes its bytes, and nothing else may drop them.
    std::vector<int32_t>& temps = nrvoReturnTemps_[type];
    if (temps.size() <= nrvoReturnDepth_)
        temps.push_back(allocSlotFor(type));
    const int32_t temp = temps[nrvoReturnDepth_];
    VReg tempAddr = allocGprWord();
    emitFrameAddr(tempAddr, temp);
    emitInlineZero(tempAddr, type->size);
    ++nrvoReturnDepth_;   // a #return inside the value's own evaluation takes the next one
    const Value value = genValue(*retStmt.value, type, tempAddr, Dest{tempAddr, type});
    --nrvoReturnDepth_;
    if (value.reg != slot) {
        emitFieldDestructors(slot, 0, type);
        transferReturnValue(retStmt.value.get(), slot, value.reg, type, value.slot);
    }
    freeGpr(tempAddr);
}

// gcc runs tailr before it inlines a function into itself, so a tree recursion such as
// `v + f(l) + f(r)` becomes a loop over the r chain and only f(l) is expanded. Self-inlining
// runs here, ahead of Ssa::TailRecursion, and expanding the tail call as well leaves TRE
// nothing to take. The tail call is the accumulator form TRE matches: the whole returned
// expression, or the right operand of its top-level `+`, evaluated after everything else.
//
// Left in place only for an integer result (TRE does not reassociate a floating-point sum)
// and only when the self-calls do NOT overlap. In `f(n-1) + f(n-2)` every call passes the
// parameters unchanged except one, offset by a constant, so the expansions share subtrees,
// and expanding both is what measures as the win.
const Node* IRGen::treTailSelfCall(const Node& expr) const {
    static const bool leaveTail = kInlineRecursiveLeaveTail.asBool();
    if (!leaveTail || !currentFunc_ || !selfCallable_ || !selfParams_) return nullptr;
    if (currentFunc_->returnType && types_.isFloatingPoint(currentFunc_->returnType))
        return nullptr;
    const CallableInfo* self = selfCallable_;
    const std::vector<ISymbol>& params = *selfParams_;
    auto isSelfCall = [&](const Node& n) {
        return n.kind == NodeKind::CALL && n.call.resolvedCallable == self;
    };
    const Node* tail = nullptr;
    if (isSelfCall(expr))
        tail = &expr;
    else if (expr.kind == NodeKind::BINARY && expr.binary.lexeme == sym::OP_PLUS &&
             expr.binary.right && isSelfCall(*expr.binary.right))
        tail = expr.binary.right.get();
    if (!tail) return nullptr;

    auto isParam = [&](const Node* n, size_t i) {
        return n && n->kind == NodeKind::IDENTIFIER && i < params.size() &&
               n->identifier.name == params[i];
    };
    int selfCalls = 0;
    int offsetAt = -1;        // the one argument every overlapping call changes
    bool overlap = true;
    std::function<void(const Node&)> walk = [&](const Node& n) {
        if (isSelfCall(n)) {
            ++selfCalls;
            int changed = -1;
            for (size_t i = 0; i < n.call.args.size(); ++i) {
                const Node* a = n.call.args[i].get();
                if (isParam(a, i)) continue;
                const bool offset = a && a->kind == NodeKind::BINARY &&
                    (a->binary.lexeme == sym::OP_PLUS || a->binary.lexeme == sym::OP_MINUS) &&
                    isParam(a->binary.left.get(), i) && a->binary.right &&
                    a->binary.right->kind == NodeKind::LITERAL;
                if (!offset || changed >= 0) overlap = false;
                changed = static_cast<int>(i);
            }
            if (changed < 0 || (offsetAt >= 0 && changed != offsetAt)) overlap = false;
            offsetAt = changed;
        }
        n.forEachChild(walk);
    };
    walk(expr);
    if (selfCalls < 2 || overlap) return nullptr;
    return tail;
}

void IRGen::genReturn(const Node& stmt) {
    assert(stmt.kind == NodeKind::RETURN_STMT);

    const auto& retStmt = stmt.returnStmt;

    // Inline expansion: return exits the expansion, not the caller function
    if (!inlineStack_.empty()) {
        genInlineReturn(stmt);
        return;
    }

    // #run redirect: store result to a global instead of returning via RAX
    if (runResultGlobalOffset_ >= 0 && retStmt.value) {
        genRunResultReturn(stmt);
        return;
    }

    bool isXmm = false;
    const Value value = genReturnValue(retStmt, isXmm);
    genReturnEpilogue(stmt, value, isXmm);
}

void IRGen::genInlineReturnValue(const ReturnStmtData& retStmt, size_t ctxIndex) {
    // A COPY: generating the value can grow inlineStack_. The populated mark goes through the index.
    const InlineContext ctx = inlineStack_[ctxIndex];
    if (retStmt.value && ctx.resultReg != NO_REG) {
        TypeInfo::ConstPointer retType = ctx.returnType;
        // For large return types, resultReg is an address -- pass as destAddr
        // so genExpr can construct directly there (converting constructors, etc.)
        VReg destAddr = (retType && retType->isAddressCarried()) ? ctx.resultReg : NO_REG;
        // The value's own owned slot, never a sibling branch's: the inlined `!` on
        // Result<E, T> is `if (b.tag == err) { #return ::err(b.err); } return b.ok;`, and
        // `return b.ok` taken as owning `::err(b.err)`'s slot left the payload field
        // un-nulled, so the inline return slot and the enum's payload dropped the same
        // heap ptr (a double free).
        // The returned value is the expansion's result, so it is built in the result's storage
        // (the caller's destination, or the expansion's own return slot) when that is memory.
        const Dest resultDest = destAddr != NO_REG ? Dest{destAddr, retType} : noDest();
        const Value value = genValue(*retStmt.value, retType, destAddr, resultDest);
        VReg valueReg = value.reg;
        if (ctx.isXmmResult) {
            emit(Instr::movsd_rr(ctx.resultReg, valueReg));
        } else if (retType && retType->isAddressCarried()) {
            // For large returns, ctx.resultReg holds the address of
            // inlineReturnSlot (from genInlineExpansion's alloc+lea).
            // Mark the slot populated: either the valueReg == resultReg
            // case (genExpr constructed directly into the slot via
            // NRVO-style destAddr) or the transfer below put the value
            // into it. Either way, the slot holds the inline return
            // value, so the inline-expansion exit reports it as the
            // expansion's owned slot (not CONSUME_SLOT it).
            if (ctx.inlineReturnSlot != INT32_MIN &&
                types_.needsCleanup(retType)) {
                inlineStack_[ctxIndex].inlineReturnSlotPopulated = true;
            }
            if (valueReg != ctx.resultReg) {
                transferReturnValue(retStmt.value.get(), ctx.resultReg, valueReg, retType, value.slot);
            }
        } else {
            genInlineReturnSmall(retStmt, ctxIndex, retType, valueReg, value.slot);
        }
    }
}

void IRGen::genInlineReturnSmall(const ReturnStmtData& retStmt, size_t ctxIndex,
                                 TypeInfo::ConstPointer retType, VReg valueReg, int32_t valueOwned) {
    const InlineContext ctx = inlineStack_[ctxIndex];
    // The size <= 8 tracking slot holds a value OF THE RETURN TYPE (allocOwnedSlot
    // sized it), not a word. A fixed 8-byte store would spill into the neighbouring
    // slot: a 4-byte struct with a destructor, inlined as `o = CD(2)`, would zero
    // the upper half of the variable it was being assigned to.
    auto storeTrackingSlot = [&]() {
        emitStore(physGpr(x64::RBP), ctx.inlineReturnSlot, valueReg,
                  static_cast<uint8_t>(retType->size));
        inlineStack_[ctxIndex].inlineReturnSlotPopulated = true;
    };
    emit(Instr::mov_rr(ctx.resultReg, valueReg));
    // NO return-value sign/zero-extension here. A real `CALL` leaves the
    // upper register bits UNDEFINED per the x86-64 ABI, so those results
    // are canonicalised; an inlined callee emits no CALL (the body is
    // spliced in above), so there is no ABI boundary and no undefined
    // bits: the inlined arithmetic defines them, and any 64-bit use
    // widens at its own site (the int->i64 conversion). Extending here
    // would force the whole downstream chain to run 64-bit where clang
    // keeps a 32-bit chain.

    // Consume owned temps (array/struct/map literals,
    // explicit constructor calls) whose bytes are now
    // being returned. Without this, drop-elab drops the
    // temp at scope exit -- freeing the backing data that
    // the caller is about to use via the returned pointer.
    if (valueOwned != INT32_MIN && retType && types_.needsCleanup(retType)) {
        // If this inline return has a tracking slot (allocated
        // for size-8 needsCleanup returns), redirect ownership
        // to it by storing the transferred value. Drop-elab
        // sees the tracking slot as a live allocation and drops
        // it at the caller's scope exit. Without this, the
        // consumed source's slot would be the sole drop-elab entry
        // for these bytes, and suppressing it on return leaks
        // the heap data (e.g. inlined make_array() used only
        // as `len(make_array())`).
        if (ctx.inlineReturnSlot != INT32_MIN &&
            retType && types_.needsCleanup(retType)) {
            storeTrackingSlot();
        }
        emit(Instr::consume_slot(valueOwned));
    } else if (ctx.inlineReturnSlot != INT32_MIN && retType &&
               types_.needsCleanup(retType) && takeTemporary(valueReg)) {
        // AN OWNED TEMPORARY WITH NO SLOT -- `return mk(n);`, a real call's
        // result -- moves into the tracking slot like the arms around it.
        // Without this it would leave only through the register copy above:
        // drop elaboration would still own the call result in THIS return's
        // scope and drop it there, before the consumer has it (a by-value
        // parameter would then read freed or never-written bytes).
        storeTrackingSlot();
    } else if (retType && types_.hasDestructor(retType) && retStmt.value &&
        (retStmt.value->kind == NodeKind::IDENTIFIER ||
         retStmt.value->kind == NodeKind::MEMBER_ACCESS ||
         retStmt.value->kind == NodeKind::INDEX) &&
        !returnMovesFrom(*retStmt.value) && types_.isCopyable(retType)) {
        // A NAMED LVALUE THE BODY DOES NOT OWN -- a caller's variable this body
        // aliases, a field through a pointer -- is COPIED, as transferRegisterReturn
        // copies it out of line. Moved like the arm below, it would empty the caller's
        // object: `Counted a = r!; Counted b = r!;` on a named Result would give `b` a
        // null payload and leave none in `r`.
        valueReg = cloneRegisterValue(valueReg, retType);
        emit(Instr::mov_rr(ctx.resultReg, valueReg));
        if (ctx.inlineReturnSlot != INT32_MIN && types_.needsCleanup(retType)) {
            storeTrackingSlot();
        }
    } else if (retType && types_.hasDestructor(retType) && retStmt.value &&
        (retStmt.value->kind == NodeKind::IDENTIFIER ||
         retStmt.value->kind == NodeKind::MEMBER_ACCESS ||
         retStmt.value->kind == NodeKind::INDEX)) {
        // A MOVE OUT OF A NAMED LVALUE the body owns (or of a type that cannot be
        // copied): emptying the source below makes its own drop a null-drop,
        // so after it these bytes have
        // exactly one owner and it is not the source. Redirect
        // that ownership into the tracking slot for the same reason
        // the owned-temp arm above does. Without it the finalizer
        // reads an unpopulated slot, CONSUME_SLOTs it as a phantom,
        // and NOTHING drops the value.
        //
        // This is the arm `return xs;` takes in an inlined body, and
        // the arm the std `!` operator's `return r.ok;` takes, so
        // without it every `!` whose payload owns heap data would leak
        // it unless the caller binds the result to a variable itself.
        //
        // The body's OWN local is consumed, as transferRegisterReturn does at a
        // real call: a zeroed local would still be dropped, and a user
        // destructor would run on the moved-from bytes -- `CD r; ...; return r;`
        // would log a destructor for an object that was never constructed.
        const int32_t ownSlot = ownedHomeSlot(*retStmt.value);
        if (ownSlot != kNoStackSlot) {
            emit(Instr::consume_slot(ownSlot));
        } else {
            // Through the move constructor when the type has one, which rebuilds the
            // value in a register of its own: the result and the slot take that one.
            VReg srcAddr = genLValueAddr(*retStmt.value);
            VReg moved = moveRegisterValueOutOf(valueReg, srcAddr, retType);
            freeGpr(srcAddr);
            if (moved != valueReg) {
                valueReg = moved;
                emit(Instr::mov_rr(ctx.resultReg, valueReg));
            }
        }
        if (ctx.inlineReturnSlot != INT32_MIN && types_.needsCleanup(retType)) {
            storeTrackingSlot();
        }
    }
}

void IRGen::genInlineReturn(const Node& stmt) {
    const auto& retStmt = stmt.returnStmt;
    const size_t ctxIndex = inlineStack_.size() - 1;
    genInlineReturnValue(retStmt, ctxIndex);
    const InlineContext ctx = inlineStack_[ctxIndex];
        emitScopeExits(ctx.scopeDepth);
        emit(Instr::jmp(ctx.exitBlock));
        addSuccessor(currentBlock_, ctx.exitBlock);
        setCurrentBlock(createBlock(ISYM("inline.dead")));
}

void IRGen::genRunResultReturn(const Node& stmt) {
    const auto& retStmt = stmt.returnStmt;
    // The cleanup below consumes the RESULT's own slot, never one left over from earlier
    // in the #run body, which would leave the result to be dropped -- corrupting the frozen
    // value rather than merely leaking.
    const Value value = genValue(*retStmt.value, runResultType_, NO_REG, noDest());
    VReg valueReg = value.reg;
    VReg destReg = allocGprWord();   // global address
    emit(Instr::global_addr(destReg, runResultGlobalOffset_, globalOwner(ISymbol())));   // #run result: own

    bool transferred = false;   // transferReturnValue consumed the source itself
    if (runResultType_->isBuffer()) {
        // Buffers: valueReg is always a pointer to stack data, use memcpy
        emitMemcpy(destReg, valueReg, runResultType_->size);
    } else if (!runResultType_->isAddressCarried()) {
        // The value itself, a constructor call's included (genConstructorCall loads it).
        emitStore(destReg, 0, valueReg, static_cast<uint8_t>(runResultType_->size));
    } else {
        // Large value types (structs, enums, buffers > 8 bytes)
        transferReturnValue(retStmt.value.get(), destReg, valueReg, runResultType_, value.slot);
        transferred = true;
    }

    // Exempt the RESULT from cleanup, then run the body's scope cleanup
    // like any other return. Destroying the child Interpreter frees its
    // globalMemory -- the slot storage -- NOT the phorm heap a #run body's
    // locals allocated, so skipping cleanup would leak every owned temporary
    // for the life of the process.
    //
    // Cleanup must not destroy the value the global now points at: consume
    // that one slot so drop elaboration skips it and drops everything else.
    // The >8-byte branch above hands the value over (and consumes its source)
    // in transferReturnValue; this is the <=8-byte handle's equivalent.
    if (!transferred && value.slot != INT32_MIN) {
        emit(Instr::consume_slot(value.slot));
    } else if (!transferred && retStmt.value->kind == NodeKind::IDENTIFIER) {
        // `return a;` -- a named local still owns its slot; the store above
        // copied the handle out, so the global and the local now alias one
        // heap block and exactly one of them may drop it.
        if (VarInfo* vi = lookupVar(retStmt.value->identifier.name);
            vi && ownsItsStorage(*vi) && homeSlot(*vi) != kNoStackSlot)
            emit(Instr::consume_slot(homeSlot(*vi)));
    }
    emitScopeExits(0);
    genFrameExit(NO_REG, false);
}

VReg IRGen::directReturnDest() {
    // For large return types with a hidden return pointer, tell genExpr to
    // construct the result directly at the caller's buffer. This eliminates
    // the temp allocation + memcpy for return expressions like ternaries,
    // constructor calls, and function calls.
    //
    // Only the return expression's own value is built there: genExprInto hands the
    // destination to a kind that builds a value (a call, a ctor, a literal, a ternary's
    // branch, a block's trailing value or the declaration its NRVO aliases) and to nothing
    // else -- not an argument, not a field read's base (`return f().field` copies the field
    // out of f()'s own temporary), not a block's other statements.
    // NRVO already handles this via genVarDecl aliasing.
    if (returnSlotPtr() == NO_REG || nrvoEligible_) return NO_REG;
    return returnSlotPtr();
}

IRGen::Value IRGen::genReturnValue(const ReturnStmtData& retStmt, bool& isXmm) {
    if (!retStmt.value) return Value{NO_REG, Held::Borrow, INT32_MIN};
    // Generate return value into a virtual register BEFORE emitting scope exits.
    // Pass hiddenRetPtrVReg as destAddr so converting constructors (char*->string,
    // ternaries, etc.) construct directly at the caller's buffer. The Value says whether
    // the return expression itself produced an owned temp (a `Type(args...)` ctor call,
    // struct literal, ...) -- the small/large return-value paths consume its slot to avoid
    // a double-drop.
    const VReg exprDestAddr = directReturnDest();
    const Node* outerTail = treTailSelfCall_;
    treTailSelfCall_ = treTailSelfCall(*retStmt.value);
    const Dest retDest = exprDestAddr != NO_REG ? Dest{exprDestAddr, currentFunc_->returnType} : noDest();
    const Value value = genValue(*retStmt.value, currentFunc_->returnType, exprDestAddr, retDest);
    treTailSelfCall_ = outerTail;
    isXmm = currentFunc_->returnType && types_.isFloatingPoint(currentFunc_->returnType);
    return value;
}

void IRGen::genReturnEpilogue(const Node& stmt, const Value& value, bool isXmm) {
    const auto& retStmt = stmt.returnStmt;
    VReg valueReg = value.reg;

    // For large return values (>8 bytes), copy to hidden return pointer
    // The hidden ret ptr was set up in genFunction and holds caller-allocated address
    if (returnSlotPtr() != NO_REG && valueReg != NO_REG) {
        TypeInfo::ConstPointer retType = currentFunc_->returnType;

        // NRVO: data is already at the hidden return pointer -- skip copy and zeroing
        bool isNrvoReturn = nrvoEligible_ && retStmt.value &&
            retStmt.value->kind == NodeKind::IDENTIFIER &&
            retStmt.value->identifier.name == nrvoVarName_;

        // Direct return expression: genExpr constructed directly at hidden ret ptr
        if (!isNrvoReturn && valueReg == returnSlotPtr()) {
            isNrvoReturn = true;  // Same effect -- data already in place
        }

        if (isNrvoReturn) {
            // Data already at hiddenRetPtrVReg -- no copy, no field transfer.
            valueReg = returnSlotPtr();
        } else {
        transferReturnValue(retStmt.value.get(), returnSlotPtr(), valueReg, retType, value.slot);

        // Return the hidden ret ptr (caller expects address in RAX)
        valueReg = returnSlotPtr();
        } // end else (non-NRVO path)
    }

    if (returnSlotPtr() == NO_REG && valueReg != NO_REG) {
        valueReg = loadReturnedBufferContents(valueReg, currentFunc_->returnType);
        if (retStmt.value)
            valueReg = transferRegisterReturn(*retStmt.value, valueReg, currentFunc_->returnType, value.slot);
    }

    // Widen narrow integer return values so the slot reaches genFrameExit
    // already extended to the source type's width. genFrameExit emits an
    // additional extension keyed off the function's return type, but that
    // alone is wrong when the expression's type is narrower than the
    // declared return type (e.g. `i8 t; return t;` from a function
    // returning int -- MOVSXD on bit 31 would miss bit 7 of the i8). Extend
    // here using the *expression's* type so the i8 / i16 sign bit is
    // honored before any wider read.
    // `narrow-ret-canon` (default OFF) gates this; see the note at genReturn's
    // RAX copy in irgen_stmts.cpp for why the callee does not widen its own
    // return and which interpreter boundaries canonicalize instead. THIS is
    // the site that actually emits the widen for a narrow return -- it fires on
    // the EXPRESSION's type, ahead of the copy to RAX -- so gating only that
    // other one would change nothing.
    static const bool retCanonExpr = kNarrowRetCanon.asBool();
    if (retCanonExpr && valueReg != NO_REG && !isXmm && retStmt.value) {
        auto exprType = getExprType(*retStmt.value);
        if (exprType && types_.isIntegral(exprType) && exprType->size < 8) {
            emitCallReturnExtension(valueReg, exprType);
        }
    }

    // Drop the return expression's intermediate temporaries on the LIVE path.
    // Example: `return int(len(make_array()))` -- the make_array() result is a
    // pending temporary that `len(...)` only borrows. genStmt's statement-end
    // dropTemporaries() runs after genFrameExit's RET (dead code), so without
    // a live-path drain it leaks. Drop elaboration can't cover it either: the
    // borrow materialises the value into len's argument slot, which DE reads
    // as a consume that dominates the scope exit, so DE skips its own drop.
    //
    // Consume the returned value FIRST so the drain never frees the bytes the
    // caller receives. For an owned return (`return make_array()`) the value's
    // heap ownership was already transferred above (consume_slot / clone) and
    // DE skips its scope-exit drop; removing its pending-temporary entry here
    // keeps dropTemporaries() from re-dropping it. For a value return the reg
    // isn't a tracked temporary, so the consume is a no-op.
    if (valueReg != NO_REG) consumeTemporary(valueReg);
    // 0, not a watermark: the function is RETURNING, so every pending temporary
    // is dead regardless of which statement created it.
    dropTemporaries(0, stmt);

    // Emit SCOPE_END for all active scopes (return exits everything)
    emitScopeExits(0);

    // Emit epilogue and return
    genFrameExit(valueReg, isXmm);
}

void IRGen::genExprStmt(const Node& stmt) {
    PROFILE("IRGen::genExprStmt");
    assert(stmt.kind == NodeKind::EXPR_STMT);

    // The result is discarded; an owned slot it has stays tracked by drop_elab's
    // scope-end pass. An assignment statement's value is not wanted, so it makes none.
    const Node* top = stmt.exprStmt.expr.get();
    if (top && top->kind == NodeKind::BINARY && sym::isAssignmentOp(top->binary.lexeme))
        assignValueUnused_ = top;
    VReg reg = genExpr(*stmt.exprStmt.expr, nullptr, NO_REG);
    assignValueUnused_ = nullptr;
    // Discard result
    if (reg != NO_REG) {
        // Determine if XMM or GPR based on expression type
        auto type = getExprType(*stmt.exprStmt.expr);
        if (type && types_.isFloatingPoint(type)) {
            freeXmm(reg);
        } else {
            freeGpr(reg);
        }
    }
}

// ============================================================================
// Expression Code Generation
// ============================================================================

bool IRGen::trackGenNodes() const {
    static const bool traceTbaa = kTraceTbaa.asBool();
    static const bool traceDestSlot = kTraceDestSlot.asBool();   // its lines name the expression
    return traceTbaa || traceDestSlot || borrowFrameAuditEnabled();
}

VReg IRGen::genExpr(const Node& expr, TypeInfo::ConstPointer expectedType, VReg destAddr) {
    return genExprInto(expr, expectedType, destAddr, noDest());
}

VReg IRGen::genExprInto(const Node& expr, TypeInfo::ConstPointer expectedType, VReg convertAddr,
                        const Dest& dest) {
    return genValue(expr, expectedType, convertAddr, dest).reg;
}

IRGen::Value IRGen::genValue(const Node& expr, TypeInfo::ConstPointer expectedType, VReg convertAddr,
                             const Dest& dest) {
    PROFILE("IRGen::genExpr");
    GenNodeFrame frame(this, expr);
    TypeInfo::ConstPointer actualType = getExprType(expr);
    // A value applyAutoDeref will CONVERT is the converting constructor's argument, not the
    // value the destination is for, so it is built with none. Otherwise `return [`a{n}`,
    // `b{n}`];` would build its first element's block value straight into the return slot,
    // which the Array constructor then overwrites: a leak per call.
    const bool converts = dest.addr != NO_REG && expectedType && actualType &&
                          types_.hasConstructor(expectedType) &&
                          callables_.findConvertingConstructor(expectedType, actualType);
    // Only a producer or a forwarder may build in it (buildsInDestination); every other kind's
    // sub-expressions are generated with none, as everything is that is not given one.
    const bool gives = dest.addr != NO_REG && !converts && buildsInDestination(expr.kind);
    if (gives) traceDestSlot("genExprInto", "hands over", dest.addr);
    // Who owns the value is what its producer reports, and nothing else: a sub-expression's
    // slot is never the expression's.
    int32_t produced = INT32_MIN;
    VReg reg = genExprKind(expr, gives ? dest : noDest(), produced);
    reg = applyAutoDeref(reg, actualType, expectedType, convertAddr, produced);
    if (dest.addr != NO_REG && reg == dest.addr) return Value{reg, Held::InDest, INT32_MIN};
    if (produced != INT32_MIN) return Value{reg, Held::Slot, produced};
    if (isPendingTemporary(reg)) return Value{reg, Held::Temp, INT32_MIN};
    return Value{reg, Held::Borrow, INT32_MIN};
}

VReg IRGen::genExprRaw(const Node& expr) {
    PROFILE("IRGen::genExprRaw");
    int32_t produced = INT32_MIN;   // a raw read: the caller converts or reads it
    return genExprKind(expr, noDest(), produced);
}

bool IRGen::buildsInDestination(NodeKind kind) {
    switch (kind) {
        case NodeKind::CALL:
        case NodeKind::BINARY:
        case NodeKind::UNARY:
        case NodeKind::STRUCT_LITERAL:
        case NodeKind::ENUM_VARIANT_EXPR:
        case NodeKind::IF_EXPR:
        case NodeKind::BLOCK_EXPR:
        case NodeKind::GRAFT_DIRECTIVE:
            return true;
        // Not the value's producer: a read, a conversion, or a value made in a register or a
        // temporary of its own. Their sub-expressions (a call as a field's base, a cast's
        // operand, a buffer literal's element) must not take it.
        case NodeKind::BUFFER_LITERAL:
        case NodeKind::MOVE_EXPR:
        case NodeKind::RUN_EXPR:
        case NodeKind::LITERAL:
        case NodeKind::CHAR_LITERAL:
        case NodeKind::NULL_LITERAL:
        case NodeKind::STRING_LITERAL:
        case NodeKind::QUOTE_EXPR:
        case NodeKind::IDENTIFIER:
        case NodeKind::INDEX:
        case NodeKind::MEMBER_ACCESS:
        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
        case NodeKind::CAST_EXPR:
        case NodeKind::LAMBDA:
        case NodeKind::CLOSURE:
        case NodeKind::COROUTINE_LITERAL:
        case NodeKind::SPAWN_EXPR:
        case NodeKind::SELF_EXPR:
            return false;
        default:
            throw std::runtime_error("IRGen::buildsInDestination: unexpected expression NodeKind " +
                                     std::to_string(static_cast<int>(kind)));
    }
}

VReg IRGen::genExprKind(const Node& expr, const Dest& dest, int32_t& owned) {
    owned = INT32_MIN;
    switch (expr.kind) {
        case NodeKind::LITERAL:
        case NodeKind::CHAR_LITERAL:
        case NodeKind::NULL_LITERAL:
            return genLiteral(expr, nullptr);

        case NodeKind::STRING_LITERAL:
            return genStringLiteral(expr.stringLiteral.value);

        case NodeKind::GRAFT_DIRECTIVE:
            // Macro kernel structural splice. The type-checker extracted
            // the inline `quote { … }` body (or the sigil-literal handler's
            // comptime-evaluated Syntax) and stored it in resolvedExpr;
            // this directive is a transparent wrapper at IRGen time.
            if (!expr.graftDirective.resolvedExpr) {
                throw std::runtime_error(
                    "IRGen: GRAFT_DIRECTIVE has no resolvedExpr (type-checker bug)");
            }
            // Its value IS the spliced expression's, so are its destination and its owner.
            {
                const Value spliced = genValue(*expr.graftDirective.resolvedExpr, nullptr, NO_REG, dest);
                owned = spliced.slot;
                return spliced.reg;
            }

        case NodeKind::QUOTE_EXPR:
            return genQuoteExpr(expr);

        case NodeKind::IDENTIFIER:
            return genIdentifier(expr);

        case NodeKind::BINARY:
            return genBinary(expr, dest, owned);

        case NodeKind::UNARY:
            return genUnary(expr, dest, owned);

        case NodeKind::CALL:
            return genCall(expr, dest, owned);

        case NodeKind::IF_EXPR:
            // Ternary expressions are desugared to IF_EXPR
            return genIfExpr(expr, dest, owned);

        case NodeKind::BLOCK_EXPR:
            return genBlockExpr(expr, dest, owned);

        case NodeKind::BUFFER_LITERAL:
            return genBufferLiteral(expr, owned);

        case NodeKind::INDEX:
            return genIndexRead(expr, owned);

        case NodeKind::MEMBER_ACCESS:
            return genMember(expr);

        case NodeKind::STRUCT_LITERAL:
            return genStructLiteral(expr, dest, owned);

        case NodeKind::ENUM_VARIANT_EXPR:
            return genEnumVariantExpr(expr, dest, owned);

        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
            return genIncDec(expr);

        case NodeKind::CAST_EXPR:
            return genCastExpr(expr);

        case NodeKind::LAMBDA:
            return genLambda(expr);

        case NodeKind::CLOSURE:
            return genClosure(expr);

        case NodeKind::COROUTINE_LITERAL:
            return genCoroutineLiteral(expr);

        case NodeKind::SPAWN_EXPR:
            return genSpawnExpr(expr);

        case NodeKind::SELF_EXPR:
            return genSelfExpr(expr);

        case NodeKind::MOVE_EXPR:
            return genMoveExpr(expr, owned);

        case NodeKind::RUN_EXPR:
            return genRunExpr(expr, owned);

        default:
            // TODO: Handle other expression types
            throw std::runtime_error("IRGen: Unhandled expression kind");
    }
}

// Lift fill `fi` of a QUOTE_EXPR into a Syntax handle (a CALL to the matching __syn_*_lit,
// or a pass-through for a fill that already is Syntax) and return the handle's register.
VReg IRGen::genQuoteFillLift(const Node& expr, size_t fi) {
    const auto& q = *expr.quoteExpr;
    auto& b = types_.builtins();
    auto syntaxType = b.t_syntax;
    const auto& fillExpr = q.fillExprs[fi];
    TypeInfo::ConstPointer fillType = getExprType(*fillExpr);
    SpliceMode mode = fi < q.modes.size() ? q.modes[fi] : SpliceMode::Identity;
    bool isList = fi < q.isListSplice.size() && q.isListSplice[fi];
    CallableInfo* liftCall = nullptr;
    // List splices (`$@xs` or `#@xs`) -- the TypeChecker has
    // already rewritten fillExprs[fi] to a __syn_list_lit /
    // __syn_str_list_lit CALL whose return type is Syntax.
    // The single-`#` arm below would reject Syntax as
    // "expected char*"; treat list fills like Identity here
    // and let the apply-time SPLICE_LIST_EXPR.mode direct
    // expandChildList's per-element conversion.
    if (mode != SpliceMode::Identity && !isList) {
        // # sigil family -- the apply-time resolver
        // (resolveSpliceFill) expects a STRING_LITERAL Node,
        // so the fill must lift via syn_str_lit. The
        // typechecker has type-checked the fill at the quote
        // site; require it to be char* here (callers with a
        // `string` value pass `#data(&fname)` -- # accepts any
        // expression at expression position).
        if (fillType != b.t_char_ptr) {
            throw std::runtime_error(
                std::string("IRGen QUOTE_EXPR: `#` splice expects "
                            "char* fill; got type '")
                + (fillType ? fillType->name.c_str() : "<null>")
                + "'. For a `string` value, use `data(&str)`.");
        }
        liftCall = callables_.builtins().syn_str_lit;
        VReg fillReg = genExpr(*fillExpr, nullptr, NO_REG);
        VReg liftReg = allocGprFor(syntaxType);
        VRegArgs liftArgs = {fillReg};
        std::vector<TypeInfo::ConstPointer> liftArgTypes = {b.t_char_ptr};
        emit(Instr::call(liftCall, liftArgs, std::move(liftArgTypes),
                         liftReg, false, currentScopeId(), nullptr));
        freeGpr(fillReg);
        return liftReg;
    }
    if (fillType == syntaxType) {
        // Already a Syntax handle (e.g. `$(some_syntax_value)`);
        // pass through without re-lifting.
        return genExpr(*fillExpr, nullptr, NO_REG);
    }
    bool liftFpBits = false;
    if (types_.isIntegral(fillType)) {
        // STRUCTURALLY, for the same reason as the FP arm below:
        // every integral spelling lifts, size_t (what len()
        // returns) included, so a macro can splice a container
        // length.
        //
        // `bool` is deliberately NOT caught here: it carries
        // neither INTEGRAL nor NUMERIC, so it falls through to
        // syn_bool_lit below and keeps lifting as a bool literal.
        //
        // A fill >= 2^63 wraps: the literal node holds an int64_t
        // and there is no unsigned literal form, so a u64 with the
        // high bit set splices as negative -- the literal
        // representation's limit.
        liftCall = callables_.builtins().syn_int_lit;
    } else if (types_.isFloatingPoint(fillType)) {
        // STRUCTURALLY, so every alias is accepted (every primitive
        // here has an alias family: f32/float, f64/double, i32/int,
        // i8/char, u64/size_t, ...).
        liftCall = callables_.builtins().syn_float_lit;
        // __syn_float_lit takes the raw BITS of a double in a GPR
        // (macro_intrinsics.h: `int64_t phorm_syn_float_lit(int64_t
        // rawBits)`), so every FP fill is widened to double and
        // passed as RAW BITS in a GPR: an FP value left in XMM
        // would not be read.
        liftFpBits = true;
    } else if (fillType == b.t_bool) {
        liftCall = callables_.builtins().syn_bool_lit;
    } else if (fillType == b.t_char_ptr) {
        liftCall = callables_.builtins().syn_str_lit;
    } else {
        throw std::runtime_error(
            std::string("IRGen QUOTE_EXPR: unsupported fill type '")
            + (fillType ? fillType->name.c_str() : "<null>")
            + "'; the lift covers integral/64-bit FP/bool/char*/Syntax.");
    }
    // Generate the fill AT THE LIFT PARAMETER'S TYPE, and stamp the
    // CALL with that type too.
    //
    // The lift builtins take fixed parameter types (__syn_int_lit
    // takes int, __syn_float_lit takes double). Generating at the
    // fill's own type and stamping the CALL with it would hand a
    // 32-bit float's bits to a double parameter with no conversion.
    // Generating at the parameter type runs the normal conversion
    // path (cvtss2sd).
    TypeInfo::ConstPointer liftParamType =
        (liftCall && liftCall->signature.size() >= 2 && liftCall->signature[1])
            ? liftCall->signature[1]
            : fillType;

    VReg fillReg = NO_REG;
    if (liftFpBits) {
        // Widen to double (cvtss2sd for a 32-bit source), then move
        // the 64 bits into a GPR: the callee's parameter is i64 raw
        // bits, not an FP value.
        VReg fpReg = genExpr(*fillExpr, types_.builtins().t_double, NO_REG);
        fillReg = allocGprWord();   // raw double bits, not an FP value
        emit(Instr::movq_rx(fillReg, fpReg));
        freeXmm(fpReg);
    } else {
        fillReg = genExpr(*fillExpr, liftParamType, NO_REG);
    }

    VReg liftReg = allocGprFor(syntaxType);
    VRegArgs liftArgs = {fillReg};
    std::vector<TypeInfo::ConstPointer> liftArgTypes = {liftParamType};
    emit(Instr::call(liftCall, liftArgs, std::move(liftArgTypes),
                     liftReg, false, currentScopeId(), nullptr));
    freeGpr(fillReg);
    return liftReg;
}

// QUOTE_EXPR: macro kernel template instantiation (registered at emit).
VReg IRGen::genQuoteExpr(const Node& expr) {
    // The type-checker has already collected SPLICE_EXPRs into
    // quoteExpr->fillExprs (in slot order) and stamped slot
    // indices on the hole-marked body. We emit a runtime sequence
    // that uses a stable, process-global template handle:
    //   1. At IRGen time, register the body in TemplateStore::global()
    //      -- a process-wide store whose handles outlive any single
    //      Runtime, holding each body as bytes that name its types
    //      by (name, module).
    //   2. mov_ri(tidReg, templateHandle) bakes the global handle
    //      into the IR as an integer literal.
    //   3. For each fill: CALL the matching __syn_*_lit (or pass
    //      through for Syntax-typed fills) -> write into a stack-
    //      local Syntax[] buffer.
    //   4. CALL __syn_instantiate(tidReg, n_fills, buf) -- look
    //      up the body in TemplateStore by tidReg (decoded with the
    //      use site's types), clone, fill
    //      the holes, register the result in the per-compile
    //      arena, return its handle.
    // Cross-process pmod plumbing: every QUOTE_EXPR's body is
    // also carried on the IR (`templateBodies` below). The pmod
    // writer serializes the table (`module_writer.cpp`) and the
    // loader re-registers each body in the loading process's
    // TemplateStore via `TemplateStore::global().registerTemplate`
    // (`module_reader.cpp`). The hash is content-stable so the
    // baked tidReg immediate still resolves after load.
    const auto& q = *expr.quoteExpr;
    auto& b = types_.builtins();
    auto syntaxType = b.t_syntax;

    // Register the template body in the PROCESS-GLOBAL TemplateStore
    // by CONTENT HASH; bake the hash into the IR. The store dedupes
    // on hash -- the same body content registered twice produces the
    // same hash and the second register is a no-op (the cloned
    // body is dropped). The hash is content-stable across processes
    // (no per-process index), so the same IR works after pmod load
    // into a fresh phorm.exe -- provided pmod-load re-registers the
    // bodies it carries (see ModuleLoader). `registerTemplate`
    // stores the body as an image naming its types by (name, module),
    // which each use site decodes into its own TypeRegistry.
    // A module's quote names the module's source, as the same template decoded from its pmod
    // does: the store keeps the first body registered, and a cold compile registers it here with
    // the module compile's own buffer id, which in the importer's engine is the importer's file.
    uint64_t templateHash = 0;
    if (!moduleName_.empty() && expr.sourceId >= 0) {
        auto tagged = q.body->clone();
        tagged->retagSource(expr.sourceId, SourceLocation::moduleSourceId(moduleName_));
        templateHash = TemplateStore::global().registerTemplate(*tagged);
    } else {
        templateHash = TemplateStore::global().registerTemplate(*q.body);
    }
    // Carry a serialization-ready copy on the IR so a pmod write
    // can persist this template alongside the IR; a cross-process
    // load re-registers it in the loading process's TemplateStore
    // (the hash is content-stable, so the baked immediate still
    // resolves after load).
    if (ir_) {
        auto carry = q.body->clone();
        carry->stripTypeInfo();
        ir_->templateBodies.push_back(std::move(carry));
    }
    VReg tidReg = allocGprWord();   // a full 64-bit template hash
    emit(Instr::mov_ri(tidReg, static_cast<int64_t>(templateHash)));

    // Lift each fill into a Syntax handle.
    VRegArgs liftedRegs;
    liftedRegs.reserve(q.fillExprs.size());
    for (size_t fi = 0; fi < q.fillExprs.size(); ++fi) {
        liftedRegs.push_back(genQuoteFillLift(expr, fi));
    }

    // Build the fills buffer on the comptime stack. Each slot is 8
    // bytes (the Syntax handle's representation). Zero-fill case
    // passes a null pointer + count 0.
    size_t nFills = liftedRegs.size();
    VReg bufReg = allocGprWord();   // frame address of the fills buffer
    if (nFills > 0) {
        int32_t bufOffset = allocStack(
            static_cast<int32_t>(nFills * 8), /*align*/ 8);
        emitFrameAddr(bufReg, bufOffset);
        for (size_t i = 0; i < nFills; ++i) {
            emitStore(bufReg, static_cast<int32_t>(i * 8),
                      liftedRegs[i], /*size*/ 8);
            freeGpr(liftedRegs[i]);
        }
    } else {
        emit(Instr::mov_ri(bufReg, 0));
    }

    // CALL __syn_instantiate(tidReg, n_fills, buf) using the handle
    // produced by __syn_register_template above.
    VReg nReg = allocGprFor(b.t_size_t);
    emit(Instr::mov_ri(nReg, static_cast<int64_t>(nFills)));

    VReg result = allocGprFor(syntaxType);
    VRegArgs args = {tidReg, nReg, bufReg};
    std::vector<TypeInfo::ConstPointer> argTypes = {
        b.t_i64, b.t_size_t, types_.registerPointer(syntaxType)};
    emit(Instr::call(callables_.builtins().syn_instantiate, args,
                     std::move(argTypes), result, /*isFP*/ false,
                     currentScopeId(), nullptr));
    freeGpr(tidReg);
    freeGpr(nReg);
    freeGpr(bufReg);
    return result;
}

// BLOCK_EXPR: generate all statements and return the value of the trailing expression.
VReg IRGen::genBlockExpr(const Node& expr, const Dest& dest, int32_t& owned) {
    owned = INT32_MIN;
    const auto& statements = expr.blockExpr.statements;
    if (statements.empty()) {
        throw std::runtime_error("IRGen: Empty block expression");
    }
    const auto& lastStmt = *statements.back();
    if (lastStmt.kind != NodeKind::EXPR_STMT) {
        throw std::runtime_error("IRGen: Block expression must end with expression statement");
    }
    const Node* trailing = lastStmt.exprStmt.expr.get();

    // Block-expression NRVO: if the caller supplied a destination
    // (`dest`) AND the trailing expression is a bare
    // identifier, mark that name so aliasNrvoOrAllocStack aliases
    // the matching var-decl to the destination. The classic
    // backtick desugar `{ auto __fs = string(""); ...; __fs }`
    // benefits: __fs is built directly in the caller's slot
    // instead of in a local that gets copy-constructed at the
    // block boundary.
    ISymbol savedBlockNrvoName = blockNrvoName_;
    // With no destination from the caller, the block's value is a temporary of the
    // statement it is in, destroyed at that statement's end (reference ch07). Built as
    // a local, it would take the ENCLOSING BLOCK's scope -- a block expression opens
    // none -- and live to that block's end. So the trailing local is built, by the
    // NRVO above, in an owned slot of the statement. Only when the block DECLARES it
    // first, the backtick desugar's shape: an earlier statement's large-returning call
    // would otherwise take the destination.
    Dest blockDest = dest;
    int32_t ownedResultSlot = INT32_MIN;
    if (blockDest.addr == NO_REG && blockExprValueIsTemporary(types_, expr, getExprType(expr))) {
        ownedResultSlot = allocOwnedSlot(getExprType(expr));
        const VReg addr = allocGprWord();
        emitFrameAddr(addr, ownedResultSlot);
        blockDest = Dest{addr, getExprType(expr)};
    }
    if (blockDest.addr != NO_REG && trailing &&
        trailing->kind == NodeKind::IDENTIFIER) {
        blockNrvoName_ = trailing->identifier.name;
    }

    // The block's names are its own: a local it declares shadows an enclosing one of the same
    // name until the block ends, then the enclosing one is visible again. Names only -- the
    // locals' lifetimes stay the enclosing scope's (no SCOPE_BEGIN/END here). Without it
    // `int s = 1; int b = { int s = 5; s };` rebound the enclosing `s` to the inner one, and a
    // nested comprehension's inner `__comp_result` took the outer's place.
    scopes_.emplace_back();
    struct PopNames {
        std::vector<FlatMap<ISymbol, VarInfo>>& scopes;
        ~PopNames() { scopes.pop_back(); }
    } popNames{scopes_};

    // Only the block's value may be built in its destination: the declaration NRVO aliases to
    // it (that local IS the value) or else the trailing expression. No other statement sees it
    // (`{ mkhuge(9); mkbig(7) }` built the Huge there).
    bool nrvoDeclared = false;
    for (size_t i = 0; i + 1 < statements.size(); ++i) {
        const Node& st = *statements[i];
        const bool nrvoDecl = !blockNrvoName_.empty() && st.kind == NodeKind::VAR_DECL &&
                              st.varDecl.name == blockNrvoName_;
        if (nrvoDecl) {
            const Dest savedNrvoDest = blockNrvoDest_;
            blockNrvoDest_ = blockDest;   // aliasNrvoOrAllocStack homes the declaration there
            genStmtInList(statements, i);
            blockNrvoDest_ = savedNrvoDest;
            nrvoDeclared = true;
        } else {
            genStmtInList(statements, i);
        }
    }
    // The trailing value is the block's: it gets the destination unless the declaration NRVO
    // aliased already holds the value there.
    const Value value = genValue(*trailing, nullptr, NO_REG, nrvoDeclared ? noDest() : blockDest);
    blockNrvoName_ = savedBlockNrvoName;
    // The block's own slot is the statement's temporary, which a consumer may take, as it
    // takes a call's result slot; else the trailing value's owner is the block's.
    owned = ownedResultSlot != INT32_MIN ? ownedResultSlot : value.slot;
    return value.reg;
}

// INDEX in read context: genIndex, then load through operator[]'s T* result.
VReg IRGen::genIndexRead(const Node& expr, int32_t& owned) {
    VReg reg = genIndex(expr, owned);
    // operator[] returns T* but INDEX expression type is T (auto-deref).
    // Load through the pointer for read context.
    if (isCallOperator(expr.index.resolvedOp)) {
        auto opRetType = expr.index.resolvedOp->returnType();
        auto exprType = expr.index.inferredType;
        if (opRetType->pointsTo(exprType)) {
            if (!exprType->isAddressCarried()) {
                VReg rd = loadThroughPtr(reg, exprType);
                freeGpr(reg);
                reg = rd;
            }
            // else: large type, or a BUFFER of any size -- keep the
            // pointer as-is, because the caller uses it as an address.
            //
            // The isBuffer() term is not redundant with size > 8: a
            // buffer is address-carried at EVERY size, so an eight-byte
            // one loaded here yields its first eight BYTES where its
            // ADDRESS was meant, and `h[0][0]` would index through the
            // element's contents.
        }
    }
    return reg;
}

// ENUM_VARIANT_EXPR: a payload-less variant used as its tag type is just the tag value.
VReg IRGen::genEnumVariantExpr(const Node& expr, const Dest& dest, int32_t& owned) {
    owned = INT32_MIN;
    const auto& ev = expr.enumVariantExpr;
    // If no payload and inferred type is tag type (not enum), just emit tag value
    // This handles case labels like `case Op::Add:` where we compare against tag
    if (!ev.payload && ev.inferredType && ev.inferredType->kind != TypeInfo::Kind::ENUM) {
        TypeInfo::ConstPointer enumType = ev.enumType;
        if (!enumType) {
            throw std::runtime_error("IRGen: enum variant '" + std::string(ev.enumName.c_str()) + "::" +
                                     ev.variantName.c_str() + "' reached IRGen without the checker's enum");
        }
        int tag = enumType->getVariantTag(ev.variantName);
        if (tag < 0) {
            throw std::runtime_error("IRGen: Unknown enum variant: " + std::string(ev.variantName.c_str()));
        }
        // Guarded above: inferredType is the TAG type here, not the enum.
        VReg resultReg = allocGprFor(ev.inferredType);
        emit(Instr::mov_ri(resultReg, static_cast<int64_t>(tag)));
        return resultReg;
    }
    return genEnumVariant(expr, dest, owned);
}

VReg IRGen::genMovePlainAddr(const Node& source) {
    const TypeInfo::ConstPointer type = getExprType(source)->unwrap();
    const int32_t slot = allocOwnedSlot(type);
    const VReg srcAddr = genReferentAddr(source);
    const VReg destAddr = allocGprWord();
    emitFrameAddr(destAddr, slot);
    emitMoveValue(destAddr, srcAddr, type);
    freeGpr(srcAddr);
    return destAddr;
}

VReg IRGen::genMovePlain(const Node& source) {
    const TypeInfo::ConstPointer type = getExprType(source)->unwrap();
    const VReg destAddr = genMovePlainAddr(source);
    if (type->isAddressCarried()) return destAddr;
    const VReg value = allocGprFor(type);
    emitLoad(value, destAddr, 0, static_cast<uint8_t>(type->size), false);
    freeGpr(destAddr);
    return value;
}

// MOVE_EXPR: move(var) -- transfer ownership, emit MOVE_OWNERSHIP so DE consumes source.
VReg IRGen::genMoveExpr(const Node& expr, int32_t& owned) {
    owned = INT32_MIN;
    auto& moveData = expr.moveExpr;
    auto srcType = getExprType(*moveData.value);

    // move() of a POD is a plain copy: its value, the source
    // neither emptied nor consumed. One whose copy is forbidden is emptied (movesByCopy), but no
    // drop waits for its bytes, so drop elaboration is told nothing.
    if (srcType && types_.movesByCopy(srcType)) return genExpr(*moveData.value, nullptr, NO_REG);
    if (srcType && !types_.needsCleanup(srcType)) return genMovePlain(*moveData.value);

    // A needsCleanup SOURCE MUST BE EMPTIED, and the only thing that
    // empties it is the move constructor.
    //
    // `isOwnedExpression` already claims MOVE_EXPR is an owned rvalue,
    // and every consumer believes it: storeToLValue's owned-temp
    // branches shallow-copy the bytes and call consumePending() to stop
    // the double drop. That works for a GENUINE temp -- a call result, a
    // struct literal -- which leaves a pending slot behind. `move(x)`
    // over an LVALUE leaves none: the source is a named value with a
    // drop of its own already scheduled, so consumePending() consumed
    // nothing, the bytes were aliased into the destination, and BOTH
    // dropped. One 64KB buffer, two frees, both through the same free in
    // the destructor -- which is how the fs watcher double-freed at
    // shutdown.
    //
    // Rather than teach four store branches to zero a source they each
    // rediscover, MAKE THE CLAIM TRUE HERE: materialise a real temp via
    // the move ctor (memcpy + zero the source) and register it as a
    // pending owned slot. Every consumer -- global, local, member,
    // index, var-decl -- is then handling exactly the owned temp it
    // already thinks it has.
    // ADDRESS-CARRIED ONLY, and that bound is the point rather than a guard.
    //
    // The broken path is the AGGREGATE one: storeToLValue's owned-temp
    // branches memcpy the bytes and rely on consumePending(), which
    // covers a real temp and not a named lvalue. A register-carried value is
    // a HANDLE -- one pointer in a register or a single slot -- and its
    // ownership is already modelled end to end by MOVE_OWNERSHIP plus
    // CONSUME_SLOT, with takeOwnershipSmallHandle zeroing the source
    // explicitly on the argument path. Materialising a struct temp for
    // one of those adds a SECOND mechanism on top of a working first:
    // `takeArray(move(a))` on an `int[]` would drop the array twice,
    // once through the temp and once through the handle machinery.
    // THE SIZE TEST IS ON THE REFERENT, not on the reference. A `T&&`'s own
    // size is 8 -- it IS an address -- so asking `srcType->size > 8` would send
    // an rvalue-ref to a LARGE aggregate down the small-handle path below, which
    // is only correct for a value that genuinely fits in one slot: its bytes
    // would never be properly transferred and the payload would be orphaned.
    // With the callee inlined the source is a plain local and takes this path
    // regardless, so such a leak comes and goes with inlining decisions.
    //
    // genLValueAddr below already loads through an `isPointerParam` slot, so
    // it yields the REFERENT's address for a `T&&` -- which is what this path
    // needs and what the note on the small-handle path below says.
    //
    // Carriage, not size: an owning BUFFER of 8 bytes (`int[]<1>`, one Array
    // handle) is address-carried -- its value is its address -- so it takes this
    // path too. As a "handle" its 8 bytes would be loaded and then used as the
    // buffer's address.
    auto srcValueType = (srcType && srcType->isRvalueRef() && srcType->base)
                            ? srcType->base : srcType;
    if (srcValueType && srcValueType->isAddressCarried() &&
        types_.needsCleanup(srcValueType) && moveData.value->isLValue()) {
        // serveMoveCtor, NEVER the raw moveCtor pointer: under a
        // per-module compile the type carries HAS_MOVE_CTOR while the
        // cached pointer is still null, because the ci has not been
        // served across the per-Runtime wall into this one. Read raw,
        // this would be a shallow copy on a from-source build and a
        // correct move from a .pmod.
        const CallableInfo* moveCtor = serveMoveCtor(srcValueType);
        if (!moveCtor) {
            // No way to empty the source, so no safe way to move it. The
            // alternative is a shallow copy; a diagnosed failure beats
            // a latent double free.
            // Every struct needing cleanup gets a synthesized move ctor,
            // so reaching this means the type genuinely has none.
            throw std::runtime_error(
                "IRGen: cannot move() a value of type '" +
                std::string(srcValueType->name.c_str()) +
                "': it needs cleanup but has no move constructor, so its "
                "source cannot be emptied and both copies would be destroyed");
        }
        VReg srcAddr = genReferentAddr(*moveData.value);
        // Evaluating the source may have left its own pending slot;
        // ours replaces it below, so stash nothing and let allocOwnedSlot
        // overwrite the marker.
        int32_t slot = allocOwnedSlot(srcValueType);
        VReg destAddr = allocGprWord();
        emitFrameAddr(destAddr, slot);
        emitInlineZero(destAddr, srcValueType->size);
        emitCtorToAddr(destAddr, moveCtor, {srcAddr},
                       {moveCtor->signature[1]}, srcValueType);
        // Drop elaboration reads it to retire the source's own drop, which the
        // ctor has just made a no-op.
        markMovedFrom(*moveData.value, srcAddr);
        freeGpr(srcAddr);
        // Our slot is the moved value's owner.
        owned = slot;
        // Address-carried, so genExpr's convention is an ADDRESS.
        return destAddr;
    }

    // A `T&&` SOURCE HOLDS AN ADDRESS, so the handle has to be LOADED through
    // it. The plain path below is right for a local -- `genExpr` reads the
    // handle straight out of its slot -- but a `T&&` parameter's slot holds the
    // address OF the caller's handle (`isPointerParam`), so `genExpr` yields
    // that address, and the rename below would store it as if it were the
    // handle: the destination would hold a STACK address for its destructor
    // to free.
    //
    // The aggregate path above is unaffected: it goes through
    // `genLValueAddr`, which already loads through an `isPointerParam` slot --
    // the same reason `memcpy(u8*(&v), ...)` reads the referent in array's own
    // `push(Array<T>, T&&)`.
    //
    // `takeOwnershipSmallHandle` is exactly this operation and is already the
    // one used by the actor-send and closure-capture paths: it takes the
    // address, loads the handle, zeroes the source (the callee owns it now,
    // which is the documented `T&&` contract), and emits the CONSUME_SLOT and
    // MOVE_OWNERSHIP markers drop elaboration reads.
    //
    // So is every other PLACE that is not a variable of this body's own: a field, an
    // element, a pointee, a global. The rename below retires a variable's drop, and nothing
    // else's: what a field is part of still drops it, so it must be left empty here.
    if (srcValueType && !srcValueType->isAddressCarried() && types_.needsCleanup(srcValueType) &&
        moveData.value->isLValue() &&
        (srcType->isRvalueRef() || ownedHomeSlot(*moveData.value) == kNoStackSlot)) {
        return takeOwnershipSmallHandle(*moveData.value, srcValueType);
    }

    VReg srcReg = genExpr(*moveData.value, nullptr, NO_REG);
    // A move renames the value; the destination holds exactly what the
    // source held, so it takes the source's class.
    VReg dstReg = allocGprLike(srcReg);
    emit(Instr::move_ownership(dstReg, srcReg));
    freeGpr(srcReg);
    return dstReg;
}

// The sign bit of an FP type's bits: a float's is bit 31.
static int64_t fpSignBit(TypeInfo::ConstPointer type) {
    return type->size == sizeof(float) ? int64_t(0x80000000) : static_cast<int64_t>(0x8000000000000000ULL);
}

// The bits as an immediate, lifted into the XMM register: MOVD for a float (zero-extends
// its 32 bits, so the whole register is written), MOVQ for a double. FpConstFold turns a
// single use into a constant-pool operand.
VReg IRGen::emitFpConstBits(TypeInfo::ConstPointer type, int64_t bits) {
    VReg xd = allocXmmFor(type);
    VReg tempGpr = allocGprWord();   // raw bits
    emit(Instr::mov_ri(tempGpr, bits));
    emit(Instr::lift_xr(xd, tempGpr, type->size == sizeof(float) ? 4 : 8));
    freeGpr(tempGpr);
    return xd;
}

VReg IRGen::emitScalarConst(TypeInfo::ConstPointer type, int64_t raw) {
    if (types_.isFloatingPoint(type)) return emitFpConstBits(type, raw);
    VReg rd = allocGprFor(type);
    emit(Instr::mov_ri(rd, narrowToWidth(raw, static_cast<uint8_t>(type->size), types_.isSigned(type))));
    return rd;
}

// `value` rounded to `type` (round-to-nearest, as CVTSD2SS rounds under the default MXCSR).
VReg IRGen::emitFpConst(TypeInfo::ConstPointer type, double value) {
    if (type->size == sizeof(float)) {
        const float f = static_cast<float>(value);
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        return emitFpConstBits(type, static_cast<int64_t>(bits));
    }
    int64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return emitFpConstBits(type, bits);
}

// The value of an FP literal, possibly negated (`-1.5`, `-0.0`): exact, since a float
// literal widens to double without rounding and negation only flips the sign.
bool IRGen::foldFpLiteral(const Node& e, double& out) {
    if (e.kind == NodeKind::UNARY) {
        if (e.unary.lexeme != sym::OP_MINUS || isCallOperator(e.unary.resolvedOp) ||
            !foldFpLiteral(*e.unary.operand, out))
            return false;
        out = -out;
        return true;
    }
    if (e.kind != NodeKind::LITERAL || !e.literal.type || !types_.isFloatingPoint(e.literal.type))
        return false;
    const int64_t bits = evalPrimitiveLiteral(e);
    if (e.literal.type->size == sizeof(float)) {
        const uint32_t b = static_cast<uint32_t>(bits);
        float f;
        std::memcpy(&f, &b, sizeof(f));
        out = f;
    } else {
        std::memcpy(&out, &bits, sizeof(out));
    }
    return true;
}

// The float whose compare with a float f by `op` answers as the double literal `e` does (`literalLeft`:
// `e op f`), or false where there is none. An exact literal is its own float. Else no float lies
// between c's two neighbours lo < c < hi, so `f < c` is `f < hi`, `f <= c` is `f <= lo`, `f > c` is
// `f > lo` and `f >= c` is `f >= hi` (past float's range a neighbour is an infinity; a NaN f fails
// both). `==` and `!=` with such a literal stay in double.
bool IRGen::floatCompareLiteral(const Node& e, ISymbol op, bool literalLeft, int64_t& bits) {
    double c;
    if (!foldFpLiteral(e, c) || c != c) return false;
    float f = static_cast<float>(c);
    if (static_cast<double>(f) != c) {
        const bool strict = op == sym::OP_LT || op == sym::OP_GT;
        if (!strict && op != sym::OP_LE && op != sym::OP_GE) return false;
        const bool less = (op == sym::OP_LT || op == sym::OP_LE) != literalLeft;   // f below the literal, as `f < c`
        const bool above = less == strict;                 // the neighbour over c: `f < c`, `f >= c`
        const float inf = std::numeric_limits<float>::infinity();
        if (static_cast<double>(f) < c && above) f = std::nextafter(f, inf);
        else if (static_cast<double>(f) > c && !above) f = std::nextafter(f, -inf);
    }
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    bits = b;
    return true;
}

VReg IRGen::genLiteral(const Node& expr, TypeInfo::ConstPointer /*expectedType*/) {
    PROFILE("IRGen::genLiteral");
    // Handle LITERAL node - type is stored in expr.literal.type
    if (expr.kind == NodeKind::LITERAL) {
        TypeInfo::ConstPointer type = expr.literal.type;
        ISymbol valueStr = expr.literal.value;

        // Bool and integer literals: the one integer-literal parser (const_fold.h), so a
        // run-time literal and a compile-time fold of it can never read differently.
        if (type == types_.builtins().t_bool || (type && types_.isIntegral(type))) {
            VReg rd = allocGprFor(type);
            emit(Instr::mov_ri(rd, evalIntLiteral(expr, types_)));
            return rd;
        }

        if (types_.isFloatingPoint(type)) return emitFpConstBits(type, evalPrimitiveLiteral(expr));

        // A valid-but-foreign builtin type (a cross-Runtime AST carrying another
        // registry's t_bool/t_int) fails the pointer-equality checks above and lands
        // here. Gated detail distinguishes that from a genuinely unhandled type.
        throw std::runtime_error(std::string("IRGen: Unknown literal type '")
            + (type ? type->name.c_str() : "<null>") + "' for value '" + valueStr.c_str() + "'");
    }

    // Handle CHAR_LITERAL
    if (expr.kind == NodeKind::CHAR_LITERAL) {
        char c = expr.charLiteral.value.empty() ? '\0' : expr.charLiteral.value.c_str()[0];
        VReg rd = allocGprFor(types_.builtins().t_char);
        emit(Instr::mov_ri(rd, static_cast<int64_t>(c)));
        return rd;
    }

    // Handle NULL_LITERAL
    if (expr.kind == NodeKind::NULL_LITERAL) {
        VReg rd = allocGprWord();   // a null pointer
        emit(Instr::mov_ri(rd, 0));
        return rd;
    }

    throw std::runtime_error("IRGen: Unknown literal kind");
}

VReg IRGen::genStringLiteral(ISymbol value) {
    // Store null-terminated string bytes in .rodata (deduplicated by content)
    size_t rodataOffset = ir_->rodata.getStringOffset(value.c_str(), value.size());

    // Return pointer to null-terminated rodata bytes (type: char*)
    VReg rd = allocGprWord();
    emit(Instr::rodata_addr(rd, static_cast<int32_t>(rodataOffset)));
    return rd;
}

VReg IRGen::emitConvertingConstruct(CallableInfo* ctor,
                                    TypeInfo::ConstPointer destType,
                                    TypeInfo::ConstPointer srcType,
                                    VReg srcReg,
                                    VReg destAddr, int32_t& owned) {
    owned = INT32_MIN;
    bool ownsDest = (destAddr == NO_REG);
    if (ownsDest) {
        // The converted temp's slot is the value's owned slot, so the consumer (e.g.
        // genStructLiteral's field store, or the applyAutoDeref conversion path) can emit
        // CONSUME_SLOT after taking ownership of its bytes.
        int32_t slot = allocOwnedSlot(destType);
        owned = ownedSlotOf(slot, destType);
        destAddr = allocGprWord();
        emitFrameAddr(destAddr, slot);
    }
    emitInlineZero(destAddr, destType->size);

    emitCtorToAddr(destAddr, ctor, {srcReg}, {srcType}, destType);
    freeGpr(srcReg);
    return destAddr;
}

// Reserve a dispatch slot for one `F(addr)` site and emit the runtime bind.
//
// Three steps, and the middle one is the subtle one:
//   1. Register a late-bound NATIVE carrying F's signature. This allocates the
//      funcId out of the ordinary allocator, so numFuncIds() counts it and
//      JitFunctionTable sizes itself for it with no change to buildFromIR.
//   2. Reach that funcId with FUNC_ADDR, by NAME, rather than baking the
//      integer as an immediate. A funcId is only meaningful inside the registry
//      that minted it -- a module compiled separately has its callables
//      re-registered in the consumer, where the same callable holds a different
//      id. FUNC_ADDR resolves the name at emit/import time, which is exactly
//      how `&some_function` already survives that boundary; a baked immediate
//      would not, and a GL loader is a module.
//   3. Call __bind_foreign(funcId, addr), which stores the address where both
//      engines look and returns the funcId. That return value IS the cast's
//      result, so the expression evaluates to an ordinary function_ptr.
VReg IRGen::genForeignPtrBind(const TypeInfo& fnPtrType, VReg addrReg) {
    // The site's callable. Named per-site: two casts to the same signature are
    // two independent bindings and must not share a slot, which is what makes
    // a loader's twenty entry points twenty distinct function pointers.
    //
    // The name carries the MODULE, and the callable is registered under it.
    // Both matter, and a module is the case that proves it rather than an
    // afterthought -- a GL loader IS a module. Under `sym::NO_MODULE` the site
    // is a script-local callable inside a module compile, which loses the
    // enclosing function from the module's exported interface; and two modules
    // that each cast the same signature would both mint `__foreign_0` in the
    // same (module-less) namespace and collide, quietly sharing one slot.
    std::string site_id = "__foreign_";
    if (!moduleName_.empty()) {
        site_id += moduleName_.c_str();
        site_id += "_";
    }
    site_id += std::to_string(foreignBindSites_++);
    ISymbol siteName = ISymbol::intern(site_id.c_str());
    CallableInfo* site = callables_.registerLateBoundNative(
        siteName, fnPtrType.fields.types,
        moduleName_.empty() ? sym::NO_MODULE : moduleName_);
    // Marks it for the module writer: a site has no body, so it is invisible to
    // the IR-function walk that builds a pmod's exports and has to be carried
    // deliberately (module_format.h, FN_FOREIGN_SITE).
    site->isForeignBindSite = true;

    // NOTE: the bind target is deliberately NOT set here. IRGen mints this
    // site in whatever registry is compiling -- a module's, during a module
    // build. The funcId that actually
    // reaches __bind_foreign is the RUNNING program's, reminted on import,
    // which is the whole reason step 2 below goes through FUNC_ADDR (whose name,
    // not its callTarget, survives serialization and resolves on import).
    // Pointing the binder at the minting registry therefore aims it at a table
    // that does not own the id, and (with concurrent module IRGen) races other
    // compiles for a process-global. Runtime sets it at execution instead.

    VReg funcIdReg = allocGprWord();
    emit(Instr::func_addr(site, funcIdReg));

    VReg resultReg = allocGprWord();
    VRegArgs args = {funcIdReg, addrReg};
    std::vector<TypeInfo::ConstPointer> argTypes = {
        types_.builtins().t_i64, types_.builtins().t_byte_ptr};
    emit(Instr::call(callables_.builtins().bind_foreign, args, std::move(argTypes),
                     resultReg, false, currentScopeId(), nullptr));
    freeGpr(funcIdReg);
    return resultReg;
}

VReg IRGen::genIdentifier(const Node& expr) {
    PROFILE("IRGen::genIdentifier");
    assert(expr.kind == NodeKind::IDENTIFIER);

    ISymbol name = expr.identifier.name;

    // A function reference: the address of the function the checker resolved it to --
    // qualified, with its target, the way a CALL is, so the reachability closure serves
    // it even when it is another module's private function (a body inlined from there
    // was re-checked as that module).
    if (expr.identifier.isFunctionRef) {
        const CallableInfo* target = expr.identifier.resolvedFunction;
        if (!target && !expr.moduleQualifier.empty()) {
            // The checker qualified it by its owner: a private function this unit never
            // registered, which the owner's spec store serves.
            target = resolveOrServe(CallableRegistry::mangleFunctionRef(
                name, expr.identifier.explicitTypeArgs, expr.identifier.inferredType), expr.moduleQualifier);
        }
        if (!target)
            throw std::runtime_error("IRGen: function reference '" + std::string(name.c_str()) +
                                     "' reached IRGen without the checker's resolved function");
        VReg rd = allocGprWord();   // code pointer
        emit(Instr::func_addr(target, rd));
        return rd;
    }

    ISymbol module = expr.moduleQualifier;
    PMOD_LOG("genIdentifier: name='" << name.c_str() << "' module='"
             << (module.empty() ? "(local)" : module.c_str()) << "'");
    auto lookup = module.empty() ? lookupVarOrGlobal(name) : lookupVarOrGlobal(name, module);

    if (!lookup.found()) {
        std::string desc = module.empty() ? std::string(name.c_str())
            : std::string(module.c_str()) + "." + name.c_str();
        // Dump globals_ to understand what's registered
        PMOD_LOG("genIdentifier: globals_ dump (" << globals_.size() << " names):");
        for (const auto& [gname, inner] : globals_) {
            for (const auto& [gmod, ginfo] : inner) {
                PMOD_LOG("  name='" << gname.c_str() << "' module='"
                         << (gmod.empty() ? "(local)" : gmod.c_str())
                         << "' offset=" << ginfo.offset);
            }
        }
        // Where the lookup looked: the owner it asks first, the unit, and every module that
        // declares this name here, so a module global an inline body cannot see reads as that.
        std::string declaredIn;
        if (auto* cands = lookupGlobal(name))
            for (const auto& [gmod, ginfo] : *cands)
                declaredIn += std::string(declaredIn.empty() ? "" : ",") +
                              (gmod.empty() ? "(local)" : gmod.c_str());
        throw std::runtime_error(
            "IRGen: unresolved variable '" + desc + "' in function '" +
            (currentFunc_ ? std::string(currentFunc_->name.c_str())
                          : std::string("<top-level>")) +
            "' at " + std::to_string(expr.line) + ":" +
            std::to_string(expr.column) +
            " (unit module '" + moduleName_.c_str() + "', inline owner '" +
            inlineOwnerModule_.value_or(ISymbol()).c_str() + "', declared here in: " +
            (declaredIn.empty() ? std::string("no module") : declaredIn) + "; generator: " +
            role_ + ", " + std::to_string(globals_.size()) + " global names)"
            " -- not a local, parameter, capture, or global. Inside a closure "
            "this usually means the name was not captured into the environment "
            "(e.g. a captured variable whose name collides with a function name).");
    }

    const VarInfo& info = lookup.binding();

    // Check for auto-dereference: variable is pointer but expression type is dereferenced
    TypeInfo::ConstPointer inferredType = expr.identifier.inferredType;
    bool needsAutoDeref = info.type && info.type->pointsTo(inferredType);

    if (!needsAutoDeref) return readValue(info);

    // The pointer, wherever the variable lives: a register home, a slot, or a global.
    // (Rarely reached: the checker leaves a pointer identifier at its pointer type and
    // the enclosing expression dereferences it.)
    VReg ptr = readValue(info);
    if (inferredType && types_.isFloatingPoint(inferredType)) {
        VReg xd = allocXmmFor(inferredType);
        if (isDoubleType(inferredType)) {
            emit(Instr::movsd_rm(xd, ptr, 0));
        } else {
            emit(Instr::movss_rm(xd, ptr, 0));
        }
        return xd;
    }
    // An ADDRESS-CARRIED pointee (size > 8, or a buffer) is held by address
    // everywhere else, and the pointer already IS that address, so hand it back.
    // The load underneath would clamp the width to 8, which for a 16-byte
    // aggregate silently drops half.
    if (inferredType && inferredType->isAddressCarried()) {
        return ptr;
    }
    // Scalars only, so the width is exact rather than clamped.
    return emitScalarLoadTyped(inferredType, ptr, 0);
}

// =========================================================================
// Call helper: prepare result register and hidden return pointer
// =========================================================================
// See the declaration.
IRGen::CallConv IRGen::beginCall(const CallableInfo* callee,
                                 VRegArgs& args,
                                 std::vector<TypeInfo::ConstPointer>& argTypes,
                                 TypeInfo::ConstPointer returnType, const Dest& dest) {
    // Order is load-bearing:
    //   1. choose the result form   -- may PREPEND a hidden pointer to `args`
    //   2. take the pending record  -- immediately, before any nested call can
    //      overwrite it during argument setup
    //   3. split aggregate args     -- after the prepend, so indices line up
    //   4. stage MEMORY-class args  -- LAST, on the final argument list: the
    //      split changes positions, and a MEMORY argument's stack ordinal is
    //      decided by what the arguments before it consumed
    CallConv conv;
    // A small buffer result is copied into the destination after the call (finishCall);
    // prepareCallResult then sees none, since that destination is not a return slot.
    Dest resultDest = dest;
    if (returnType && returnType->isBuffer() && !returnType->returnByAddress() && dest.addr != NO_REG) {
        checkDestType(dest, returnType, "a call's small buffer result");
        traceDestSlot("small buffer call result", "builds in", dest.addr);
        conv.smallBufferDest = dest.addr;
        resultDest = noDest();
    }
    conv.result = prepareCallResult(returnType, args, argTypes, conv.resultIsFP, resultDest, conv.owned);
    conv.aggRet = takeAggRetPending();
    splitAggregateArgs(callee, args, argTypes);
    stageMemoryArgs(callee, args, argTypes);
    return conv;
}

VReg IRGen::finishCall(CallConv& conv, TypeInfo::ConstPointer returnType) {
    // A HIDDEN-POINTER CALL DOES NOT DEFINE THE POINTER IT WAS HANDED. `CallConv`
    // has ONE `result` field serving two roles -- the value the caller uses and the
    // CALL's result operand -- and under this convention they differ: the caller's
    // value is the DESTINATION ADDRESS it already materialised (a LEA, or the
    // destination it was given), while the call itself produces nothing. Left as
    // the CALL's result, the CALL would claim that def and KILL the LEA's, so every
    // address walk reaching the pointer would stop at the call and lose the frame
    // slot (and with it, e.g., the hoisting of loop-invariant loads through it).
    //
    // This is the SAME correction `stampCallReturnCanon` applies to the
    // register-pair form, for the reason stated there ("clearing callResult is what
    // stops the CALL claiming a def it does not produce").
    //
    // Nothing is lost: `conv.result` is still returned as the expression's value and
    // the address stays defined by its LEA, which every pass and both allocators
    // already handle. Guarded on the exact shape (the call's result IS its first
    // argument) so it cannot fire on a scalar return that merely happens to be large.
    if (returnType && returnType->returnByAddress() && !conv.aggRet.active &&
        conv.result != NO_REG && currentBlock_ && !currentBlock_->instructions.empty()) {
        Instruction& call = currentBlock_->instructions.back();
        if (isCallOp(call.op) &&
            call.callResult() == conv.result && !call.callArgs.empty() &&
            call.callArgs[0] == conv.result) {
            call.setCallResult(NO_REG);
        }
    }
    stampCallReturnCanon(returnType, conv.aggRet);
    // A Vector2-shaped aggregate came back in XMM0 (prepareCallResult). Phorm holds a
    // <=8-byte aggregate as its bytes in a GPR, as a parameter of this shape is bound
    // (setupParamAbiSplit), so cross with one MOVQ here: the value a consumer gets is the
    // form it already handles. Handed on as the XMM, every consumer that stores the
    // aggregate with an integer store would give that store an XMM value (e.g. a
    // `struct Num { double v; }` return on Linux).
    if (nativeAggregates_ && sysv::inXmmAsWholeValue(types_, returnType) && conv.result != NO_REG) {
        const VReg bytes = allocGprWord();
        emit(Instr::movq_rx(bytes, conv.result));
        freeXmm(conv.result);
        conv.resultIsFP = false;
        return bytes;
    }
    // A small buffer's CONTENTS came back in RAX (genReturn). A buffer is carried by
    // address, so give it a home: an OWNED slot, which drop elaboration destroys at
    // scope exit exactly as it does a >8-byte result's hidden-return slot.
    if (returnType && returnType->isBuffer() && !returnType->returnByAddress() &&
        conv.result != NO_REG) {
        // The caller's own storage when it offered one: the contents land in their
        // final home, and no owned temp exists to double-own the element handles.
        if (conv.smallBufferDest != NO_REG) {
            emitStore(conv.smallBufferDest, 0, conv.result,
                      static_cast<uint8_t>(returnType->size));
            freeGpr(conv.result);
            return conv.smallBufferDest;
        }
        return homeBytesInOwnedSlot(conv.result, returnType, conv.owned);
    }
    return conv.result;
}

VReg IRGen::emitCallReturning(const CallableInfo* callee,
                              VRegArgs& args,
                              std::vector<TypeInfo::ConstPointer>& argTypes,
                              TypeInfo::ConstPointer returnType,
                              int64_t scopeId,
                              bool& resultIsFP, const Dest& dest, int32_t& owned) {
    CallConv conv = beginCall(callee, args, argTypes, returnType, dest);
    emit(Instr::call(callee, args, std::move(argTypes), conv.result,
                     conv.resultIsFP, scopeId, nullptr));
    VReg result = finishCall(conv, returnType);
    resultIsFP = conv.resultIsFP;
    owned = conv.owned;
    // An owned result is a pending temporary, as genCall's is: the same rule for a
    // call however it was spelled. The user-operator paths (`a & b`, `-x`, `xs[i]`)
    // come through here, and without it their results would be invisible to every
    // consumer that asks takeTemporary -- an inlined `return a & b;` would never move
    // its value into the inline tracking slot, and a body with two such returns would
    // leave a merged result nobody drops.
    trackTemporaryIfUnowned(result, returnType);
    return result;
}

// See the declaration.
void IRGen::splitAggregateArgs([[maybe_unused]] const CallableInfo* callee,   // SysV only
                               VRegArgs& args,
                               std::vector<TypeInfo::ConstPointer>& argTypes) {
#ifndef _WIN32
    // See the declaration. A null callee is an INDIRECT call (closure, function
    // pointer): the callee is a Phorm body whose prologue reassembles, so it
    // splits like a direct FUNCTION. Only intrinsics and native handlers -- C++
    // code reading the register file by Phorm's own convention -- are skipped,
    // and neither is ever called indirectly.
    // Every callee EXCEPT an intrinsic or native handler.
    //
    // A Phorm callee rewrites the same aggregate into the same eightbytes in
    // setupParams, so the two sides agree by construction. A C callee follows
    // SysV natively. A null callee is an indirect call -- which is how the
    // whole raylib binding is reached, since it exports function pointers --
    // and its target is either of those.
    //
    // Intrinsics and native handlers are C++ functions that read the
    // interpreter's register file by Phorm's own convention, so they still
    // want the pointer.
    if (!nativeAggregates_ || !sysv::calleeUsesSysvArgs(callee)) return;
    // The two vectors are NOT always the same length -- callArgTypes carries a
    // trailing `void` marker for the zero-parameter convention -- so splicing
    // into both with separate index guards lets them drift apart, after which
    // every later argument is classified by the wrong type. Rebuild them
    // together instead: one loop, one append per element, no index arithmetic.
    if (args.size() != argTypes.size()) return;
    if (args.size() > 64)
        throw std::runtime_error("IRGen::splitAggregateArgs: >64 arguments unsupported");

    // Which register-pair aggregates actually get their registers, decided on the UNSPLIT
    // list (classifyArgList: all-or-nothing). One that does not stays a pointer to its bytes
    // and is staged on the stack as a MEMORY-class argument is (stageMemoryArgs).
    // hasSret=false: a hidden return pointer is already an explicit leading argument here.
    x64::AbiArgClass cls[64];
    x64::AbiArgPlacement loc[64];
    sysv::classifyArgList(types_, argTypes.data(), argTypes.size(), callee, /*hasSret=*/false,
                          cls, loc);

    VRegArgs outArgs;
    std::vector<TypeInfo::ConstPointer> outTypes;
    outArgs.reserve(args.size() + 2);
    outTypes.reserve(argTypes.size() + 2);
    bool changed = false;

    for (size_t i = 0; i < args.size(); ++i) {
        TypeInfo::ConstPointer at = argTypes[i];

        // Vector2-shaped: one eightbyte, all float. Phorm has the VALUE in a
        // GPR (a <=8-byte aggregate is passed by value, not by address), so
        // bitcast it into an XMM vreg and retype it -- the existing FP
        // classification then places it in an XMM parameter register.
        if (sysv::inXmmAsWholeValue(types_, at)) {
            const VReg x = allocXmmChunk(8);   // raw 8 bytes, no float type behind them
            // A BITCAST, not a load: `passByPointer` is false for a <=8-byte
            // POD, so the argument register holds the VALUE. (A trace that
            // appears to show an address here is showing the struct being built
            // into a temp whose register is reloaded before the argument is
            // formed.)
            emit(Instr::movq_xr(x, args[i]));
            outArgs.push_back(x);
            outTypes.push_back(types_.builtins().t_double);
            changed = true;
            continue;
        }

        sysv::Aggregate a;
        if (sysv::argInRegisterPair(types_, at)) a = sysv::classify(types_, at);
        if (!a.inRegisters() || loc[i].reg < 0) {
            outArgs.push_back(args[i]);
            outTypes.push_back(at);
            continue;
        }
        // args[i] is the ADDRESS of the aggregate (Phorm's by-pointer form for
        // anything over 8 bytes). Load each eightbyte out of it.
        const VReg base = args[i];
        for (int e = 0; e < a.count; ++e) {
            const bool isSse = a.eightbyte[e] == sysv::Cls::SSE;
            const VReg part = loadEightbyte(at, base, e * 8, isSse);
            outArgs.push_back(part);
            outTypes.push_back(isSse ? types_.builtins().t_double
                                     : types_.builtins().t_i64);
        }
        changed = true;
    }
    if (changed) { args = std::move(outArgs); argTypes = std::move(outTypes); }
#else
    (void)args; (void)argTypes;
#endif
}

static Flag kArgWordStaging{"arg-word-staging", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
    "stage a stack-passed all-double aggregate argument as qword moves, not a block copy"};
static Flag kTraceArgStaging{"trace-arg-staging", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
    "IRGen: print how each stack-passed aggregate argument is staged, and why"};

// See the declaration.
void IRGen::stageMemoryArgs(const CallableInfo* callee,
                            const VRegArgs& args,
                            const std::vector<TypeInfo::ConstPointer>& argTypes) {
#ifndef _WIN32
    // Same callee gate as splitAggregateArgs, for the same reason: an INTRINSIC
    // or NATIVE handler is C++ reading the register file by Phorm's own
    // convention and still wants the pointer.
    if (!currentFunc_) return;
    // The host pipeline still lays out outgoing stack slots for the
    // interpreter, even when aggregates stay in a single argument.
    if (!nativeCallAbi_ || !sysv::calleeUsesSysvArgs(callee)) return;
    if (args.size() != argTypes.size()) return;

    // The trailing `void` marker of the zero-parameter convention is not an
    // argument; cc_lowering strips it before classifying and so must this, or
    // the two disagree about every ordinal after it.
    size_t n = argTypes.size();
    while (n > 0 && argTypes[n - 1] == types_.builtins().t_void) --n;
    if (n == 0 || n > 64) return;

    // An object on the stack: a MEMORY-class aggregate, or a register-pair one whose registers
    // ran out (classifyArgList), which splitAggregateArgs left unsplit.
    x64::AbiArgClass cls[64];
    x64::AbiArgPlacement loc[64];
    // hasSret=false matches the call site in cc_lowering: IRGen has already
    // prepended any hidden return pointer as an ordinary explicit argument, so
    // classifying it a second time would consume RDI twice.
    sysv::classifyArgList(types_, argTypes.data(), n, callee, /*hasSret=*/false, cls, loc);

    // The whole outgoing area this call writes, to the end of its LAST stack argument. emit()
    // sizes the area as "arguments past the six register slots", one slot each, which falls
    // short as soon as an object on the stack takes more than one: relocate(..., Position, four
    // more) puts the Position in slots 0-1 and the four after it in 2-5, six slots against
    // emit()'s five. The sixth then landed on the caller's first local, and once the stores were
    // lowered before colouring (lowerCallOverflowArgsSsa) a value the allocator kept there was
    // overwritten before it was read: every uge engine test at -O2 on Linux. Reserved in both
    // counters, for the reason given below.
    size_t areaEnd = 0;
    for (size_t i = 0; i < n; ++i)
        if (loc[i].reg < 0)
            areaEnd = std::max(areaEnd, static_cast<size_t>(loc[i].stackOrd) +
                                            std::max<size_t>(1, loc[i].stackSlots));
    if (areaEnd > 0) {
        currentFunc_->frameBuilder.outgoingArgSlot(static_cast<uint32_t>(areaEnd - 1));
        maxOutgoingArgs_ = std::max(maxOutgoingArgs_, areaEnd);
    }

    for (size_t i = 0; i < n; ++i) {
        if (loc[i].stackSlots == 0 || args[i] == NO_REG) continue;
        // Reserve the whole footprint first -- outgoingArgSlot grows the area
        // to cover the index it is asked for, and the object runs to its LAST
        // slot even though the copy is addressed from its first.
        currentFunc_->frameBuilder.outgoingArgSlot(
            loc[i].stackOrd + loc[i].stackSlots - 1u);
        // ... and grow the counter the FRAME is actually sized from. These are
        // two different counters: frameBuilder.maxOutgoingArgs hands out slot
        // ids, but the prologue's reservation comes from `maxOutgoingArgs_` via
        // Function::outgoingArgsCount (frame_layout.cpp adds
        // outgoingArgsCount*8). Growing only the first reserves nothing, and
        // the outgoing area would OVERLAP the locals. emit()'s "args beyond
        // the six register slots" accounting cannot cover this: a MEMORY
        // argument takes stack space with SIX OR FEWER arguments, and takes
        // stackSlots slots rather than one.
        maxOutgoingArgs_ = std::max(maxOutgoingArgs_,
                                    static_cast<size_t>(loc[i].stackOrd) +
                                        static_cast<size_t>(loc[i].stackSlots));
        // An object of doubles small enough that its copy would be word moves anyway
        // (the Scalar tier) is staged as those words, each a load into a value and a
        // store to its outgoing slot. As a MEM_COPY the words exist only after
        // lowering, so a function passing the same by-value parameter to two calls
        // read it from memory before each (fwd_n in bench/kernels/vec3_args.phorm);
        // as values, the loads before the second call are the first call's, and a
        // value the callee does not clobber stays in its register across it, as
        // gcc's IPA-RA keeps them (vec3_forward 379 us; 503 with -fno-ipa-ra).
        static const bool wordStaging = kArgWordStaging.asBool();
        static const bool traceStaging = kTraceArgStaging.asBool();
        const size_t bytes = argTypes[i]->size;
        const bool scalarTier = classifyCopyTier(bytes) == CopyTier::Scalar;
        const bool allSse = sysv::allEightbytesSse(types_, argTypes[i]);
        const bool asWords = wordStaging && scalarTier && allSse;
        if (traceStaging)
            std::fprintf(stderr, "[arg-staging] %s: argument %zu (%s, %zu bytes) %s\n",
                         currentFunc_->name.c_str(), i, argTypes[i]->name.c_str(), bytes,
                         asWords ? "as qwords" :
                         !wordStaging ? "copied: arg-word-staging is off" :
                         !scalarTier ? "copied: past the scalar copy tier" :
                         "copied: an eightbyte is not all floating point");
        VReg dst = allocGprWord();   // outgoing-arg slot address
        emit(Instr::lea_r_slot(
            dst, currentFunc_->frameBuilder.outgoingArgSlot(loc[i].stackOrd)));
        if (asWords) {
            // Scalar qwords: scalar replacement turns each 8-byte load of the argument's
            // temporary into a value and drops the temporary. GPR moves, not XMM: the
            // callee's own loads read them back at 8 bytes, and the XMM form (16 + 8, or
            // scalar) measured 18% slower (allocator_quality.md, the 24-byte arguments).
            // SLP takes no seed from these stores (slp-call-arg-stores).
            for (size_t w = 0; w < bytes / 8; ++w) {
                const VReg word = allocGprWord();
                const int32_t off = static_cast<int32_t>(w * 8);
                emit(Instr::mov_rm(word, args[i], off));
                emit(Instr::mov_mr(dst, off, word));
                freeGpr(word);
            }
            freeGpr(dst);
            continue;
        }
        // emitInlineCopy, not unrolled stores: MEM_COPY reports a byte-copy to
        // the #run freeze barrier rather than having each eightbyte classified
        // as a pointer -- the same reason the aggregate assignment path uses it.
        emitInlineCopy(dst, args[i], argTypes[i]);
        freeGpr(dst);
    }
#else
    (void)callee; (void)args; (void)argTypes;
#endif
}

// See the declaration.
int IRGen::emitAggregateReturnCopyOut(TypeInfo::ConstPointer type, VReg* staged) {
    sysv::RetSlot slots[2];
    const int n = sysv::returnRegisters(types_, type, slots);
    for (int i = 0; i < n; ++i) {
        staged[i] = slots[i].isSse ? allocXmmChunk(8) : allocGprWord();
        Instruction copy = Instr::copy(staged[i], slots[i].isSse ? physVec(slots[i].reg) : physGpr(slots[i].reg));
        // One parallel-copy group, snapshotting the return registers together.
        // Without the markers copy_elim merges these with an adjacent group and
        // is free to reorder or fold them against it -- and folding a use back
        // onto RAX/RDX is only sound while nothing has clobbered them. That is
        // why this is -O2-only: at -O0 the copies stand and the code is
        // correct.
        copy.setFlag(FLAG_PM_MEMBER);
        if (i == n - 1) copy.setFlag(FLAG_PM_LAST);
        emit(copy);
    }
    return n;
}

// See the declaration.
VReg IRGen::loadEightbyte(TypeInfo::ConstPointer type, VReg base, int32_t offset, bool isSse) {
    const VReg part = isSse ? allocXmmChunk(8) : allocGprWord();
    const size_t remaining = type->size - static_cast<size_t>(offset);
    const uint8_t w = remaining >= 8 ? 8 : static_cast<uint8_t>(remaining);
    // An all-float eightbyte holds one float or two, so its partial form is 4 bytes.
    if (!isSse)      emitLoad(part, base, offset, w, /*isSigned=*/false);
    else if (w >= 8) emit(Instr::movsd_rm(part, base, offset));
    else             emit(Instr::movss_rm(part, base, offset));
    return part;
}

// See the declaration.
void IRGen::emitAggregateReturnStoreTo(VReg dest, TypeInfo::ConstPointer type,
                                       const VReg* staged) {
    sysv::RetSlot slots[2];
    const int n = sysv::returnRegisters(types_, type, slots);
    for (int i = 0; i < n; ++i) {
        // Write only the bytes the object HAS.
        //
        // A trailing eightbyte can be partial -- a 12-byte KeyEvent is 8 + 4 --
        // and the ABI delivers it in a whole register with the surplus
        // undefined. Storing all 8 overruns the destination by 4 and corrupts
        // its neighbour.
        size_t remaining = type->size - static_cast<size_t>(slots[i].offset);
        uint8_t w = remaining >= 8 ? 8 : static_cast<uint8_t>(remaining);
        // An SSE eightbyte needs an FP STORE OPCODE, not MOV_MR plus a flag.
        // Register class is decided from the opcode, so a MOV_MR carrying an
        // XMM virtual in rs1 gets that virtual allocated as a GPR, and the
        // eightbyte is stored out of RAX instead of XMM0. This is the GPR/XMM
        // vreg-index-space hazard -- the class must come from the opshape,
        // never from a blanket FP flag.
        if (slots[i].isSse) {
            emit(w >= 8 ? Instr::movsd_mr(dest, slots[i].offset, staged[i])
                        : Instr::movss_mr(dest, slots[i].offset, staged[i]));
        } else {
            // emitStore: 3, 5, 6 and 7 bytes are no store width, and take more than one.
            emitStore(dest, slots[i].offset, staged[i], w);
        }
    }
}

// See the declaration.
void IRGen::emitAggregateReturnStores(VReg dest, TypeInfo::ConstPointer type) {
    VReg staged[2];
    emitAggregateReturnCopyOut(type, staged);
    emitAggregateReturnStoreTo(dest, type, staged);
}

VReg IRGen::prepareCallResult(TypeInfo::ConstPointer returnType,
                              VRegArgs& args,
                              std::vector<TypeInfo::ConstPointer>& argTypes,
                              bool& resultIsFP, const Dest& dest, int32_t& owned) {
    resultIsFP = false;
    owned = INT32_MIN;
    pendingAggRet_ = PendingAggRet{};  // only the SysV aggregate path below sets it
    if (!returnType || returnType->name == sym::TYPE_VOID) {
        return NO_REG;
    }
    // SysV aggregate of 16 bytes or less: NO hidden pointer is passed, because
    // the callee returns it in RAX:RDX / XMM0:XMM1 (see sysv_abi.h). The result
    // "register" is still an ADDRESS -- a slot for cc_lowering to store the
    // return registers into -- so every caller downstream, which already treats
    // a >8-byte result as an address, needs no change.
    //
    // A caller-supplied destination is used directly when there is one, so the
    // store lands in the final home and no copy follows. There is no NRVO
    // across the call either way: the value comes back through registers, so
    // there is no caller storage for the callee to have constructed into.
    if (nativeAggregates_ && sysv::returnsInRegisterPair(types_, returnType)) {
        pendingAggRet_.type = returnType;
        pendingAggRet_.active = true;
        if (dest.addr != NO_REG) {
            // The caller already has storage (an NRVO return slot, a var-decl's
            // home). Its address is an ordinary long-lived value, so it may be
            // live across the call like any other.
            checkDestType(dest, returnType, "a register-pair call result");
            traceDestSlot("register-pair call result", "builds in", dest.addr);
            VReg reg = dest.addr;
            pendingAggRet_.dest = reg;
            pendingAggRet_.ownSlot = false;
            return reg;
        }
        // Our own temp. The LEA is deliberately NOT emitted here: it is emitted
        // AFTER the call, so nothing has to survive the call at all.
        pendingAggRet_.slotOffset = allocOwnedSlot(returnType);
        owned = ownedSlotOf(pendingAggRet_.slotOffset, returnType);
        pendingAggRet_.dest = allocGprWord();   // holds the temp's ADDRESS (LEA'd after the call)
        pendingAggRet_.ownSlot = true;
        return pendingAggRet_.dest;
    }

    if (returnType->returnByAddress()) {
        // Caller-supplied destination slot (NRVO into a function's return
        // slot, or a var-decl writing directly into its target stack
        // offset): write straight there, no temp.
        if (dest.addr != NO_REG) {
            checkDestType(dest, returnType, "a hidden-pointer call result");
            traceDestSlot("hidden-pointer call result", "builds in", dest.addr);
            VReg reg = dest.addr;
            args.insert(args.begin(), reg);
            argTypes.insert(argTypes.begin(), types_.builtins().t_byte_ptr);
            return reg;
        }
        // No caller destination — allocate a stack temp. allocOwnedSlot
        // for needsCleanup types so the slot carries a STACK_ALLOC
        // marker and `owned` reports the offset; drop_elab
        // already auto-tracks the CALL itself as an allocation (see
        // collectAllocationsWithScope), so without the offset-based
        // marker, a caller that memcpys the result into a variable can't
        // emit CONSUME_SLOT to suppress the scope-exit drop on the temp.
        int32_t retOffset = allocOwnedSlot(returnType);
        owned = ownedSlotOf(retOffset, returnType);
        VReg hiddenRetPtrReg = allocGprWord();
        emitFrameAddr(hiddenRetPtrReg, retOffset);
        args.insert(args.begin(), hiddenRetPtrReg);
        argTypes.insert(argTypes.begin(), types_.builtins().t_byte_ptr);
        return hiddenRetPtrReg;
    }
    // Vector2-shaped: the callee returns it in XMM0, so the CALL's result is FP.
    // The vreg holds the aggregate's 8 bytes as a bit pattern, and finishCall
    // moves them into a GPR, Phorm's form for a <=8-byte aggregate. allocXmmChunk,
    // not allocXmmFor: there is no float TYPE behind these 8 bytes, and the whole
    // register is live, which is exactly the chunk allocator's contract.
    if (nativeAggregates_ && sysv::inXmmAsWholeValue(types_, returnType)) {
        resultIsFP = true;
        return allocXmmChunk(8);
    }

    // Small return type: allocate GPR or XMM. The CALL carries the advertised
    // return width (stampCallReturnCanon) and every call-completion boundary
    // canonicalizes to it, so the register really does hold a returnType-class
    // value rather than the callee's raw low bytes.
    if (types_.isFloatingPoint(returnType)) {
        resultIsFP = true;
        return allocXmmFor(returnType);
    }
    return allocGprFor(returnType);
}

// Structural equality for AST nodes — compares the two expression trees
// for "obviously same value" so that rotate-pattern matching can prove
// (a) the rotand `x` is the same on both sides of the OR, and (b) the
// shift-amount expression `e` matches the `e` inside `(W - e)`. Covers
// IDENTIFIER, LITERAL, and one level of UNARY/BINARY recursion — enough
// for SHA-1's `_rotl(x, 5)` (after inlining: identifier `n` on the left,
// `32 - n` on the right) and the symmetric ROR shape.
static bool astExprEqual(const Node& a, const Node& b) {
    if (a.kind != b.kind) return false;
    switch (a.kind) {
        case NodeKind::IDENTIFIER:
            return a.identifier.name == b.identifier.name &&
                   a.moduleQualifier == b.moduleQualifier;
        case NodeKind::LITERAL:
            return a.literal.value == b.literal.value &&
                   a.literal.type == b.literal.type;
        case NodeKind::UNARY:
            return a.unary.lexeme == b.unary.lexeme &&
                   a.unary.operand && b.unary.operand &&
                   astExprEqual(*a.unary.operand, *b.unary.operand);
        case NodeKind::BINARY:
            return a.binary.lexeme == b.binary.lexeme &&
                   a.binary.left && b.binary.left &&
                   a.binary.right && b.binary.right &&
                   astExprEqual(*a.binary.left, *b.binary.left) &&
                   astExprEqual(*a.binary.right, *b.binary.right);
        case NodeKind::MEMBER_ACCESS:
            return a.memberAccess.member == b.memberAccess.member &&
                   a.memberAccess.object && b.memberAccess.object &&
                   astExprEqual(*a.memberAccess.object, *b.memberAccess.object);
        case NodeKind::INDEX: {
            if (a.index.indices.size() != b.index.indices.size()) return false;
            if (!a.index.array || !b.index.array) return false;
            if (!astExprEqual(*a.index.array, *b.index.array)) return false;
            for (size_t i = 0; i < a.index.indices.size(); ++i) {
                if (!a.index.indices[i] || !b.index.indices[i]) return false;
                if (!astExprEqual(*a.index.indices[i], *b.index.indices[i])) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

// Detect the canonical rotate idiom and emit ROL/ROR directly. Phorm has
// no built-in rotate operator; users write
//     (x << e) | (x >> (W - e))       // rotate-left
//     (x >> e) | (x << (W - e))       // rotate-right
// for W = 8 * sizeof(result_type). Lowering each side independently
// produces ~22 x86 ops in the JIT — five times the size of GCC -O2's
// single `rol`. SHA-1's round body has 5 rotates × 80 iterations; the
// dispatch cost dominates the bench.
//
// `e` can be a literal (→ ROL_RI) or an arbitrary expression (→ ROL_RR
// with count materialized in CL). The match condition is purely
// structural: the right shift amount must be a `(W_literal - e)` BINARY
// minus where `W_literal` equals the result-type's bit width and `e`
// matches the left shift amount via astExprEqual. This works for both
// `_rotl(x, 5)` (after inlining, `n` is an IDENTIFIER bound locally) and
// for direct `(x << 5) | (x >> 27)` writeouts (LITERAL on both sides
// with matching W==32).
//
// Constant-amount detection: when both shift amounts are literals
// summing to W, we collapse to ROL_RI / ROR_RI directly. Otherwise we
// match the symbolic `(W - e)` form and emit ROL_RR / ROR_RR with `e`
// materialized as the count (x86 masks count to 5/6 bits, so the same
// register feeds both ROL_RR and the implicit "minus e" wrap).
//
// Returns true and sets *outReg to the rotated result if matched.
bool IRGen::tryEmitRotate(const Node& expr, TypeInfo::ConstPointer resultType, VReg& outReg) {
    if (!resultType || !types_.isIntegral(resultType)) return false;
    if (resultType->size != 4 && resultType->size != 8) return false;
    if (expr.kind != NodeKind::BINARY) return false;
    const auto& bin = expr.binary;
    if (bin.lexeme != sym::OP_PIPE) return false;
    if (!bin.left || !bin.right) return false;

    const Node& L = *bin.left;
    const Node& R = *bin.right;
    if (L.kind != NodeKind::BINARY || R.kind != NodeKind::BINARY) return false;

    bool leftIsLshift  = (L.binary.lexeme == sym::OP_LSHIFT);
    bool leftIsRshift  = (L.binary.lexeme == sym::OP_RSHIFT);
    bool rightIsLshift = (R.binary.lexeme == sym::OP_LSHIFT);
    bool rightIsRshift = (R.binary.lexeme == sym::OP_RSHIFT);
    bool isRol = (leftIsLshift && rightIsRshift);
    bool isRor = (leftIsRshift && rightIsLshift);
    if (!isRol && !isRor) return false;

    if (!L.binary.left || !L.binary.right || !R.binary.left || !R.binary.right) return false;
    if (!astExprEqual(*L.binary.left, *R.binary.left)) return false;

    int64_t width = resultType->size * 8;
    const Node& lAmtNode = *L.binary.right;
    const Node& rAmtNode = *R.binary.right;

    // Constant-amount fast path: both sides are literals summing to W.
    int64_t lAmt = 0, rAmt = 0;
    bool lIsImm = tryGetImmediate(lAmtNode, lAmt);
    bool rIsImm = tryGetImmediate(rAmtNode, rAmt);
    if (lIsImm && rIsImm) {
        if (lAmt + rAmt != width) return false;
        if (lAmt <= 0 || lAmt >= width) return false;
        if (rAmt <= 0 || rAmt >= width) return false;
        // The first shift supplies both the direction and the distance.
        // The second shift supplies only the wrapped bits.
        VReg x = genExpr(*L.binary.left, resultType, NO_REG);
        VReg rd = allocGprFor(resultType);
        emit(Instr::mov_rr(rd, x));
        freeGpr(x);
        Instruction rot;
        rot.op = isRol ? Op::ROL_RI : Op::ROR_RI;
        rot.rd = rd;
        rot.rs1 = rd;
        rot.imm = lAmt;
        applySizedTrunc(rot, resultType);
        emit(rot);
        outReg = rd;
        return true;
    }

    // Symbolic form: one side has an arbitrary expression `e`, the other
    // is structurally `(W - e)`. Decide which side is `e` (the "natural"
    // rotate-by amount) and which is the complement, then match.
    auto matchComplement = [&](const Node& complementNode, const Node& eNode) -> bool {
        if (complementNode.kind != NodeKind::BINARY) return false;
        if (complementNode.binary.lexeme != sym::OP_MINUS) return false;
        if (!complementNode.binary.left || !complementNode.binary.right) return false;
        int64_t wLit = 0;
        if (!tryGetImmediate(*complementNode.binary.left, wLit)) return false;
        if (wLit != width) return false;
        return astExprEqual(*complementNode.binary.right, eNode);
    };

    // Try ROL form: left amount is `e`, right amount is `(W - e)`.
    // Try ROR form: right amount is `e`, left amount is `(W - e)`.
    bool eIsLeft;
    if (matchComplement(rAmtNode, lAmtNode)) {
        eIsLeft = true;
    } else if (matchComplement(lAmtNode, rAmtNode)) {
        eIsLeft = false;
    } else {
        return false;
    }

    // For (x << e) | (x >> (W - e)) → ROL by e   (eIsLeft && isRol)
    // For (x >> e) | (x << (W - e)) → ROR by e   (eIsLeft && isRor)
    // For (x << (W - e)) | (x >> e) → ROR by e   (!eIsLeft && isRol — same value, opposite naming)
    // For (x >> (W - e)) | (x << e) → ROL by e   (!eIsLeft && isRor)
    bool emitRol = (eIsLeft ? isRol : isRor);
    const Node& eNode = eIsLeft ? lAmtNode : rAmtNode;

    VReg x = genExpr(*L.binary.left, resultType, NO_REG);
    auto intType = types_.builtins().t_int;
    VReg cnt = genExpr(eNode, intType, NO_REG);
    VReg rd = allocGprFor(resultType);
    emit(Instr::mov_rr(rd, x));
    freeGpr(x);

    Instruction rot;
    rot.op = emitRol ? Op::ROL_RR : Op::ROR_RR;
    rot.rd = rd;
    rot.rs1 = rd;
    rot.rs2 = cnt;
    applySizedTrunc(rot, resultType);
    emit(rot);
    freeGpr(cnt);

    outReg = rd;
    return true;
}

IRGen::BinaryPath IRGen::classifyBinary(const Node& expr) const {
    const auto& binary = expr.binary;
    ISymbol lexeme = binary.lexeme;

    // User-defined operator (resolved by the type checker), first: a library may define an
    // `@` operator of its own, which the built-in pointer path below does not
    // know. isCallOperator rather than a null check: a built-in IR_OP carries a non-null
    // resolvedOp too, and treating that as a call has a recorded cost (see its comment).
    if (isCallOperator(binary.resolvedOp)) {
        return BinaryPath::UserOp;
    }
    // Pointer operators (@ suffix), excluding assignment @ ops (=@, +=@, -=@)
    // which are handled through the resolved operator path below.
    if (lexeme.size() > 0 && lexeme.c_str()[lexeme.size() - 1] == '@' &&
        !sym::isPointerAssignmentOp(lexeme)) {
        return BinaryPath::PointerOp;
    }
    // Short-circuit logical operators.
    if (lexeme == sym::OP_AND) return BinaryPath::LogicalAnd;
    if (lexeme == sym::OP_OR)  return BinaryPath::LogicalOr;
    // Built-in assignment operators. sym::isAssignmentOp names the set.
    if (sym::isAssignmentOp(lexeme)) {
        return BinaryPath::Assignment;
    }
    return BinaryPath::Plain;
}

VReg IRGen::lhsFromPre(const Node& expr, TypeInfo::ConstPointer expected,
                       VReg preLhs, bool hasPreLhs) {
    if (!hasPreLhs) return genExpr(*expr.binary.left, expected, NO_REG);
    // The driver already emitted this operand. genExpr would have been
    // `applyAutoDeref(genExprRaw(left), actual, expected, dest)`; the raw half is
    // done, so apply this site's own expected type to it and nothing else.
    int32_t operandOwned = INT32_MIN;   // an operand of a built-in operator: read, not taken
    return applyAutoDeref(preLhs, getExprType(*expr.binary.left), expected, NO_REG, operandOwned);
}

VReg IRGen::genBinary(const Node& expr, const Dest& dest, int32_t& owned) {
    assert(expr.kind == NodeKind::BINARY);
    owned = INT32_MIN;
    // Only a user-defined operator produces a value a destination can hold, and only the root
    // of a chain can be one (the spine below joins only built-in operators).
    if (classifyBinary(expr) == BinaryPath::UserOp) return genUserDefinedBinaryOp(expr, dest, owned);

    // Collect the left-deep spine, outermost first. A node joins it only when it
    // will actually consume its left through one of genBinaryNode's operand
    // sites: `Plain` excludes the early-return shapes, and OP_PIPE is excluded
    // because tryEmitRotate can claim a `|` node and emit both operands itself
    // (its first hard gate is `lexeme != OP_PIPE`, so no other operator can
    // reach it). Chaining either would emit the left operand twice.
    std::vector<const Node*> spine;
    const Node* cur = &expr;
    while (cur->binary.left && cur->binary.left->kind == NodeKind::BINARY &&
           classifyBinary(*cur) == BinaryPath::Plain &&
           cur->binary.lexeme != sym::OP_PIPE) {
        spine.push_back(cur);
        cur = cur->binary.left.get();
    }
    spine.push_back(cur);

    // Deepest node normally, then outward, each consuming the accumulated raw
    // left register. One frame per iteration, sequential rather than nested.
    VReg acc = genBinaryNode(*spine.back(), NO_REG, false);
    for (size_t i = spine.size() - 1; i-- > 0; ) {
        acc = genBinaryNode(*spine[i], acc, true);
    }
    return acc;
}

VReg IRGen::genBinaryNode(const Node& expr, VReg preLhs, bool hasPreLhs) {
    PROFILE("IRGen::genBinary");
    CTRACE("genBinary");
    assert(expr.kind == NodeKind::BINARY);

    const auto& binary = expr.binary;
    ISymbol lexeme = binary.lexeme;

    switch (classifyBinary(expr)) {
        case BinaryPath::PointerOp:  return genPointerOp(expr);
        case BinaryPath::LogicalAnd: return genShortCircuit(expr, true);
        case BinaryPath::LogicalOr:  return genShortCircuit(expr, false);
        case BinaryPath::UserOp: {
            // An operand of a built-in operator: no destination, and a slot it makes stays
            // drop-tracked (the operator reads the value).
            int32_t operandOwned = INT32_MIN;
            return genUserDefinedBinaryOp(expr, noDest(), operandOwned);
        }
        case BinaryPath::Assignment: return genAssignmentOp(expr);
        case BinaryPath::Plain:      break;
        default:
            throw std::runtime_error("IRGen::genBinaryNode: unhandled BinaryPath");
    }

    // Built-in operator - fall through to existing handling
    // Get operand types
    TypeInfo::ConstPointer lhsType = getExprType(*binary.left);
    TypeInfo::ConstPointer rhsType = getExprType(*binary.right);
    TypeInfo::ConstPointer resultType = binary.inferredType ? binary.inferredType : lhsType;

    // FP operand type for genExpr/genFloatOp. The FP paths pass each operand
    // its OWN type (so genFloatOp promotes from the real precision — see the
    // float*double note below), but a pointer-to-numeric operand (`sum + p`
    // where p is double*, e.g. the for-each-over-buffer element pointer) must
    // first auto-deref one level: pass the POINTEE so genExpr loads the value,
    // not the raw pointer bits (which genFloatOp would misread as an XMM lane).
    auto fpOperandType = [&](TypeInfo::ConstPointer t) -> TypeInfo::ConstPointer {
        if (t && t->isPointer() && t->base &&
            (isFloatType(t->base) || isDoubleType(t->base) || types_.isIntegral(t->base)))
            return t->base;
        return t;
    };

    // Idiom recognition: `(x << n) | (x >> (W - n))` and the symmetric
    // ROR form lower to a single `rol`/`ror` instruction instead of the
    // five-op shift+shift+sub+or dance.
    {
        VReg rotReg = NO_REG;
        if (tryEmitRotate(expr, resultType, rotReg)) {
            return rotReg;
        }
    }

    // Check if RHS is an immediate (for integer operations)
    int64_t rhsImm = 0;
    bool rhsIsImm = tryGetImmediate(*binary.right, rhsImm);

    // For integer types with immediate RHS, use optimized path.
    //
    // Gate on the operator actually matching one of the sub-paths
    // below before emitting the LHS. For ops the fast path doesn't
    // handle (`*`, `/`, `%`, `&`, `|`, `^`, out-of-range shifts) the
    // general register path calls `genExpr(*binary.left)` itself, so
    // emitting it here too would run a CALL on the LHS twice
    // (`f(n) * 2`).
    bool fastCmp = lexeme == sym::OP_LT || lexeme == sym::OP_LE ||
                   lexeme == sym::OP_GT || lexeme == sym::OP_GE ||
                   lexeme == sym::OP_EQ || lexeme == sym::OP_NE;
    bool fastAddSub = lexeme == sym::OP_PLUS || lexeme == sym::OP_MINUS;
    bool fastShift = (lexeme == sym::OP_LSHIFT || lexeme == sym::OP_RSHIFT) &&
                     rhsImm >= 0 && rhsImm <= 63;
    bool anyFastPath = fastCmp || fastAddSub || fastShift;
    if (rhsIsImm && lhsType && types_.isIntegral(lhsType) &&
        !types_.isFloatingPoint(lhsType) && anyFastPath) {
        VReg lhs = lhsFromPre(expr, resultType, preLhs, hasPreLhs);

        // Integer comparison with immediate
        if (sym::isValueComparisonOp(lexeme)) {
            // SETcc writes the low BYTE and leaves the rest undefined, so the
            // result is a one-byte bool however wide the compared operands are.
            VReg rd = allocGprFor(types_.builtins().t_bool);
            // At the promoted type (intCompareType: `u8 > -1` compares as int). Its
            // width, not a default size=0 (which the encoder promotes to 8): `cmp
            // rN, imm` for an int comparison is the 4-byte REX.W encoding where
            // 3-byte `cmp eN, imm` suffices.
            const TypeInfo::ConstPointer cmpType = intCompareTypeImm(lhsType, rhsType, rhsImm);
            lhs = widenToCompare(lhs, lhsType, cmpType);
            {
                Instruction cmp = Instr::cmp_ri(lhs, rhsImm);
                cmp.size = static_cast<uint8_t>(std::min<size_t>(cmpType->size, 8));
                emit(cmp);
            }
            freeGpr(lhs);

            bool isSigned = isSignedType(cmpType);
            if (lexeme == sym::OP_LT) emit(isSigned ? Instr::setl_r(rd) : Instr::setb_r(rd));
            else if (lexeme == sym::OP_LE) emit(isSigned ? Instr::setle_r(rd) : Instr::setbe_r(rd));
            else if (lexeme == sym::OP_GT) emit(isSigned ? Instr::setg_r(rd) : Instr::seta_r(rd));
            else if (lexeme == sym::OP_GE) emit(isSigned ? Instr::setge_r(rd) : Instr::setae_r(rd));
            else if (lexeme == sym::OP_EQ) emit(Instr::sete_r(rd));
            else if (lexeme == sym::OP_NE) emit(Instr::setne_r(rd));
            return rd;
        }

        // Integer arithmetic with immediate (+, -)
        if (lexeme == sym::OP_PLUS || lexeme == sym::OP_MINUS) {
            VReg rd = allocGprFor(resultType);
            emit(Instr::mov_rr(rd, lhs));
            freeGpr(lhs);
            // Sized-int truncation: same reason as the register-path
            // arithmetic in genIntegerOp — wrap bits on u32 / int / etc.
            // must not leak into bits 32+ of the 64-bit slot.
            auto arith = (lexeme == sym::OP_PLUS) ? Instr::add_ri(rd, rd, rhsImm)
                                                  : Instr::sub_ri(rd, rd, rhsImm);
            applySizedTrunc(arith, resultType);
            emit(arith);
            return rd;
        }

        // Integer shifts with constant count (<<, >>) — emit SHL_RI / SHR_RI /
        // SAR_RI directly instead of materializing the count into a vreg and
        // marshaling it through RCX via SHL_RR. The const_prop rrToRI rewrite
        // intentionally skips SHL/SHR/SAR to avoid the address-mode-folder
        // hazard described in const_prop.cpp:31-46, so IRGen has to emit the
        // immediate form itself when the RHS is a literal. Safe vs the
        // address-mode folder: amMatchAddr (ssa_pipeline.cpp:1145-1146) only
        // recognises SHL_RI as a SIB index when imm ≤ 3; SHA-1's 24/16/8
        // shifts never trip it, and the legitimate 0..3 shifts for `arr[i<<k]`
        // were already being emitted as SHL_RI by the address-mode IRGen
        // path. Bounds: x86 SHL/SHR/SAR mask the count to 6 bits regardless,
        // but a literal >63 in source is a UB pattern — fall through to the
        // register path so the user's intent (if any) round-trips through the
        // RR form rather than silently masking. Negative literals likewise.
        if ((lexeme == sym::OP_LSHIFT || lexeme == sym::OP_RSHIFT) &&
            rhsImm >= 0 && rhsImm <= 63) {
            VReg rd = allocGprFor(resultType);
            bool isSigned = isSignedType(lhsType);
            Instruction shift;
            if (lexeme == sym::OP_LSHIFT) {
                shift = Instr::shl_ri(rd, lhs, static_cast<uint8_t>(rhsImm));
            } else {
                shift = isSigned ? Instr::sar_ri(rd, lhs, static_cast<uint8_t>(rhsImm))
                                 : Instr::shr_ri(rd, lhs, static_cast<uint8_t>(rhsImm));
            }
            applySizedTrunc(shift, resultType);
            emit(shift);
            freeGpr(lhs);
            return rd;
        }

        // Unreachable: the `anyFastPath` gate at entry ensures the
        // op was one of cmp / add / sub / shift, all of which
        // return above. Kept here as a defensive free in case a
        // future op landing in the fast-path entry forgets its
        // return.
        freeGpr(lhs);
    }

    // Comparison operators: route based on operand types, not result type.
    // Comparisons return bool but need float/double instructions (UCOMISD/UCOMISS).
    // If either operand is floating-point, promote the other to the same FP type.
    // ensureInXmm handles int-to-FP conversion using the type hint.
    if (sym::isValueComparisonOp(lexeme)) {
        bool lhsFP = lhsType && types_.isFloatingPoint(lhsType);
        bool rhsFP = rhsType && types_.isFloatingPoint(rhsType);
        if (lhsFP || rhsFP) {
            // genFloatOp picks single vs double precision from the common
            // type (double > float > int) and uses ensureInXmm to promote
            // each operand from its ACTUAL type — so pass the real lhsType/
            // rhsType, not the common FP type. (Passing the common type for
            // both would make ensureInXmm a no-op when an operand is a
            // `float` but the comparison `double`: the 32-bit float bits
            // would be compared as a 64-bit double.)
            TypeInfo::ConstPointer lhsFp = fpOperandType(lhsType);
            TypeInfo::ConstPointer rhsFp = fpOperandType(rhsType);
            // `f < 1.5`, f a float: single precision (floatCompareLiteral).
            const TypeInfo::ConstPointer tFloat = types_.builtins().t_float;
            int64_t fbits;
            if (isFloatType(lhsFp) && isDoubleType(rhsFp) && floatCompareLiteral(*binary.right, lexeme, false, fbits)) {
                VReg lhs = lhsFromPre(expr, lhsFp, preLhs, hasPreLhs);
                return genFloatOp(expr, lhs, emitFpConstBits(tFloat, fbits), lhsFp, tFloat, resultType);
            }
            if (!hasPreLhs && isDoubleType(lhsFp) && isFloatType(rhsFp) && floatCompareLiteral(*binary.left, lexeme, true, fbits)) {
                VReg lhs = emitFpConstBits(tFloat, fbits);
                return genFloatOp(expr, lhs, genExpr(*binary.right, rhsFp, NO_REG), tFloat, rhsFp, resultType);
            }
            VReg lhs = lhsFromPre(expr, lhsFp, preLhs, hasPreLhs);
            VReg rhs = genExpr(*binary.right, rhsFp, NO_REG);
            return genFloatOp(expr, lhs, rhs, lhsFp, rhsFp, resultType);
        }
    }

    if (resultType && types_.isFloatingPoint(resultType)) {
        // FP arithmetic: evaluate each operand at its ACTUAL type and let
        // genFloatOp promote (via ensureInXmm) — same reason as the comparison
        // path above. Passing the common result type makes ensureInXmm
        // double-convert a `float` operand (the cvtss2sd runs twice: once if a
        // conversion already happened at the genExpr boundary, once in
        // genFloatOp), reading the 64-bit double bits as a 32-bit float → garbage
        // (`float f; double d = f * 10.0;`).
        TypeInfo::ConstPointer lhsFp = fpOperandType(lhsType);
        TypeInfo::ConstPointer rhsFp = fpOperandType(rhsType);
        VReg lhs = lhsFromPre(expr, lhsFp, preLhs, hasPreLhs);
        VReg rhs = genExpr(*binary.right, rhsFp, NO_REG);
        return genFloatOp(expr, lhs, rhs, lhsFp, rhsFp, resultType);
    } else {
        if (!sym::isValueComparisonOp(lexeme)) {
            // Integer arithmetic: pass resultType for auto-deref (`sum + elem`
            // where elem is int* but result is int).
            VReg lhs = lhsFromPre(expr, resultType, preLhs, hasPreLhs);
            VReg rhs = genExpr(*binary.right, resultType, NO_REG);
            return genIntegerOp(expr, lhs, rhs, lhsType, resultType);
        }
        // A comparison's result is a bool, which says nothing about its operands: each is
        // read at the value type the checker's auto-dereference gave it (reconcileDeref, as
        // genPrimitiveCondBranch does), so `p == q` on two `int*` compares the ints.
        const TypeRegistry::DerefPair dp = types_.reconcileDeref(lhsType, rhsType, /*pointerOp=*/false);
        VReg lhs = lhsFromPre(expr, dp.left, preLhs, hasPreLhs);
        VReg rhs = genExpr(*binary.right, dp.right, NO_REG);
        const TypeInfo::ConstPointer cmpType = intCompareType(dp.left, dp.right);
        lhs = widenToCompare(lhs, dp.left, cmpType);
        rhs = widenToCompare(rhs, dp.right, cmpType);
        return genIntegerOp(expr, lhs, rhs, cmpType, resultType);
    }
}


// =========================================================================
// genBinary helper: User-defined operator call emission
// =========================================================================

VReg IRGen::markMovedFrom(const Node& source, VReg addr) {
    const Node& place = source.kind == NodeKind::MOVE_EXPR && source.moveExpr.value
                            ? *source.moveExpr.value : source;
    // A field, an element or a pointee: what it is part of still owns the rest. Drop
    // elaboration knows a variable by its address, which its first field shares, so a mark
    // here would retire the whole variable's drop and leak the other fields.
    if (place.isLValue() && place.kind != NodeKind::IDENTIFIER) return addr;
    VReg moved = allocGprLike(addr);
    emit(Instr::move_ownership(moved, addr));
    return moved;
}

VReg IRGen::genReferentAddr(const Node& lvalue) {
    auto type = getExprType(lvalue);
    return (type && type->isRvalueRef()) ? genExpr(lvalue, nullptr, NO_REG)
                                         : genLValueAddr(lvalue);
}

VReg IRGen::genParamArgument(const Node& arg, TypeInfo::ConstPointer paramType,
                             const CallableInfo* callee, size_t paramIndex, bool isExternCall) {
    // The aggregate convention is decided here and baked into the call, so a type whose
    // HAS_DESTRUCTOR is set late gets the wrong passing silently. Logged with the drop
    // trace it interleaves with.
    const bool byPointer = !isExternCall && types_.passByPointer(paramType);
    if (kDropDebug && paramType) {
        fprintf(stderr, "[PASSBY] in='%s' callee='%s' arg[%zu] paramType='%s' ptr=%p "
                "needsCleanup=%d size=%u passByPtr=%d\n",
                currentFunc_ ? currentFunc_->name.c_str() : "(none)",
                callee ? callee->name.c_str() : "<indirect>", paramIndex,
                paramType->name.c_str(), (const void*)paramType,
                (int)types_.needsCleanup(paramType), (unsigned)paramType->size, (int)byPointer);
    }
    // A callee that MOVES its owning arguments in (a coroutine function) is handed the
    // address of storage no caller-side owner still holds: it moves the value out, and
    // the caller drops nothing -- not the variable, not a temporary's slot, not the
    // register a temporary call result is tracked by.
    if (byPointer && callee && callee->movesOwningArgs && types_.needsCleanup(paramType))
        return genConsumedArgumentAddress(arg, paramType);
    // A TEMPORARY bound to a `T&&` parameter is the callee's, as a `move(x)` is: the
    // callee drops it (ownedParams), so no caller-side owner may keep it. `move(x)` keeps
    // genArgumentAddress's MOVE_EXPR arm, which hands over the named source.
    if (byPointer && paramType->isRvalueRef() && paramType->base &&
        arg.kind != NodeKind::MOVE_EXPR && types_.needsCleanup(paramType->base))
        return genConsumedArgumentAddress(arg, paramType->base);
    if (byPointer) {
        VReg addr = genArgumentAddress(arg, paramType);
        // A by-pointer argument is a BORROW: an owned temporary's slot stays the
        // caller's (drop elaboration tracks it), so no consumer may CONSUME_SLOT it.
        return addr;
    }
    if (!isExternCall && argBindsThroughPointee(types_, callables_, paramType, getExprType(arg)))
        return genAutoRefArgAddr(arg, paramType, callee, paramIndex);
    return genExpr(arg, paramType, NO_REG);
}

VReg IRGen::genAutoRefArgAddr(const Node& operand, TypeInfo::ConstPointer expected,
                              const CallableInfo* callee, size_t paramIndex) {
    // An lvalue that ALREADY IS the pointee hands over its own address. Two gates, and
    // both matter:
    //
    // The NODE KIND is genLValueAddr's own set, deliberately, not Node::isLValue(): the
    // two differ (isLValue accepts PREFIX/SUFFIX_INC_DEC, which genLValueAddr has no case
    // for), so gating on isLValue would reroute shapes into genArgumentAddress, which
    // COPIES a POD rather than addressing it. A UNARY has an address only as a dereference: any other
    // (an unwrap `r()!`) is an rvalue and takes the materialising path below.
    //
    // The TYPE must already match, because an lvalue needing a CONVERSION must not hand
    // over its own address: a `string` lvalue bound to a `const string_view*` would pass
    // the string, and the callee would read its first 8 bytes as the view's `ptr`.
    auto pointee = expected ? expected->pointee() : nullptr;
    auto argType = getExprType(operand);
    const bool alreadyPointee = pointee && argType &&
                                argType->unwrap() == pointee->unwrap();
    if (alreadyPointee) {
        switch (operand.kind) {
            case NodeKind::IDENTIFIER:
            case NodeKind::INDEX:
            case NodeKind::MEMBER_ACCESS:
                return genLValueAddr(operand);
            case NodeKind::UNARY:
                if (operand.unary.lexeme == sym::OP_STAR) return genLValueAddr(operand);
                break;
            default:
                break;
        }
    }

    // An RVALUE (a call result, a literal) has no address, and genLValueAddr has no
    // case for one. The ordinary call path materialises one into a slot via
    // genArgumentAddress; the operator and inline-expansion paths do it here, so
    // `x != end(m)` works for a `const OMapIter<K,V>*` parameter as `f(x, end(m))` does.
    //
    // CONST POINTEE ONLY, and that is the whole safety argument: the callee cannot
    // write through it, so nobody can observe that the object it borrowed was a
    // temporary. A MUTATING parameter handed a temporary would write back into a
    // slot that is then discarded, which is a silent wrong answer, so it stays an
    // error -- a NAMED one, giving the callee, the parameter and the reason.
    const bool constPointee = expected && expected->base && expected->base->isConst();

    // A LARGE rvalue that is ALREADY the pointee needs no copy at all: whatever
    // produced it (a call's result slot, a literal staging area) has its address,
    // and a CONST pointee means the callee cannot write through it, so there is
    // nothing to protect the original from.
    //
    // genArgumentAddress would memcpy it into a fresh temp. Its early-out for this
    // is gated on `needsCleanup`, so a cleanup-free aggregate falls through and
    // pays -- and `OMapIter` is 328 bytes and cleanup-free, so `itr != end(m)`
    // would memcpy 328 bytes PER WALK STEP to compare one `size_t`.
    // Every input to the elision decision, on ONE line, because the three
    // conditions fail for different reasons and the asm shows only that a copy
    // happened. Rides PHORM_INLINE_DEBUG with the [param] trace, since a
    // binding and its address-materialisation are read together.
    // Carriage, not size: eliding hands back genExpr's result as the address, which is
    // right exactly when genExpr yields an address -- an address-carried pointee, a
    // <= 8-byte buffer included. A register-carried one yields its value and must
    // still be materialised.
    const bool elide = constPointee && alreadyPointee && pointee->isAddressCarried();
    if (inlineDebugEnabled()) {
        fprintf(stderr,
            "[autoref] callee='%s' param=%zu expected='%s' argType='%s' "
            "pointee='%s' constPointee=%d alreadyPointee=%d pointeeSize=%zu "
            "-> %s\n",
            callee ? callee->name.c_str() : "?", paramIndex,
            expected ? expected->name.c_str() : "<null>",
            argType ? argType->name.c_str() : "<null>",
            pointee ? pointee->name.c_str() : "<null>",
            (int)constPointee, (int)alreadyPointee,
            pointee ? (size_t)pointee->size : (size_t)0,
            elide ? "ELIDE (genExpr direct)"
                : constPointee ? "genArgumentAddress(pointee) -- COPIES"
                               : "fall through");
        fflush(stderr);
    }

    if (elide)
        return genExpr(operand, pointee, NO_REG);

    // The POINTEE, not the pointer. genArgumentAddress sizes the temp slot from the
    // type it is handed and looks for a converting ctor on it, so passing the `T*`
    // would allocate 8 bytes for a 16-byte `span<T>` and the callee would read the
    // second half as garbage.
    //
    // Handing it the pointee is also what makes CONVERSION work: its default arm
    // already finds a converting constructor and materialises through it, which is
    // exactly what `charAt("ABCDE", i)` needs against a `const string_view*`.
    if (constPointee)
        return genArgumentAddress(operand, pointee);

    throw std::runtime_error(
        std::string("IRGen: line ") + std::to_string(operand.line) + ":" +
        std::to_string(operand.column) + ": '" + (callee ? callee->name.c_str() : "?") +
        "' takes parameter " + std::to_string(paramIndex + 1) + " as a non-const '" +
        (expected ? expected->name.c_str() : "?") +
        "', so it cannot bind a temporary: a write back through it would be "
        "discarded. Bind the value to a named variable first, or make the "
        "parameter const.");
}

VReg IRGen::genUserDefinedBinaryOp(const Node& expr, const Dest& dest, int32_t& owned) {
    const auto& binary = expr.binary;
    owned = INT32_MIN;

    // Inline operator expansion
    {
        std::vector<const Node*> argPtrs = {binary.left.get(), binary.right.get()};
        if (canExpandInline(binary.resolvedOp, siteArgsOf(binary.resolvedOp, argPtrs)))
            return genInlineExpansion(binary.resolvedOp, argPtrs, dest, owned);
    }

    // User-defined operator - emit function call with mangled name
    const CallableInfo* resolved = binary.resolvedOp;

    // Use expected param types for auto-deref (signature[0]=return, [1..]=params)
    TypeInfo::ConstPointer lhsExpected = resolved->signature[1];
    TypeInfo::ConstPointer rhsExpected = resolved->signature[2];

    // The operands see no destination: the operator's own is its argument `dest`.
    VReg lhsReg = genParamArgument(*binary.left, lhsExpected, resolved, 0, false);
    VReg rhsReg = genParamArgument(*binary.right, rhsExpected, resolved, 1, false);

    // Prepare call arguments
    TypeInfo::ConstPointer lhsType = lhsExpected ? lhsExpected : getExprType(*binary.left);
    TypeInfo::ConstPointer rhsType = rhsExpected ? rhsExpected : getExprType(*binary.right);
    VRegArgs args = {lhsReg, rhsReg};
    std::vector<TypeInfo::ConstPointer> argTypes = {lhsType, rhsType};

    // Allocate result register (or hidden return pointer for large types)
    TypeInfo::ConstPointer returnType = resolved->returnType();
    bool resultIsFP;
    VReg rd = emitCallReturning(resolved, args, argTypes, returnType, 0, resultIsFP, dest, owned);

    freeGpr(lhsReg);
    freeGpr(rhsReg);

    return rd;
}

// =========================================================================
// genBinary helper: emit `lhs <op>= rhs` scalar arithmetic (int or float),
// returning the result vreg and freeing the `lhs`/`rhs` inputs. Shared by the
// generic compound-assign store path (LHS is a value lvalue) and the
// auto-deref-pointer compound path (`elem *= k` where elem is a T* container
// binding — the value lives at *elem). `rhsNode` enables the shift-immediate
// fast path. `+=@`/`-=@` element-scaling of `rhs` is the caller's job (it is
// pointer arithmetic, not a scalar op) and is applied before this is called.
VReg IRGen::emitBuiltinCompoundArith(VReg lhs, VReg rhs, ISymbol lexeme,
                                     TypeInfo::ConstPointer targetType,
                                     const Node& rhsNode) {
    // Map `<op>=` to the base binary `<op>` and reuse the same opcode
    // selectors the regular `a <op> b` path uses (selectArithOp /
    // selectFloatArithOp), so there is one source of truth per operator —
    // including the signed/unsigned split for `/=`, `%=`, `>>=`.
    ISymbol base = baseArithLexeme(lexeme);

    if (targetType && types_.isFloatingPoint(targetType)) {
        // Float/double compound: compute lhs <op> rhs in XMM. The integer
        // path below would run bitwise GPR arithmetic on the FP bit patterns
        // (a `double` accumulator would silently fail to accumulate).
        bool isD = isDoubleType(targetType);
        auto targetFP = isD ? types_.builtins().t_double : types_.builtins().t_float;
        Op fop = selectFloatArithOp(base, isD);

        // Both callers generate the right side against the target's type, which widens it
        // (genValue -> applyAutoDeref), so it arrives in that type. Converting it again from
        // its source type read a widened float as a float: `s += f` added 0 for 0.5f.
        VReg xs1 = ensureInXmm(lhs, targetType, targetFP);
        VReg xs2 = ensureInXmm(rhs, targetType, targetFP);
        return emitFpArith(fop, isD, allocXmmFor(targetFP), lhs, rhs, xs1, xs2);
    }

    // Shift compound assignment with literal RHS — emit SHL_RI / SHR_RI /
    // SAR_RI directly instead of materializing the count into a vreg and
    // marshaling through CL via SHL_RR. Mirrors the binary-op immediate
    // fast-path in genBinary; see the rationale comment there for the
    // address-mode-folding safety argument.
    int64_t rhsImm = 0;
    bool isShiftAssign = (lexeme == sym::OP_LSHIFT_ASSIGN || lexeme == sym::OP_RSHIFT_ASSIGN);
    if (isShiftAssign && tryGetImmediate(rhsNode, rhsImm) &&
        rhsImm >= 0 && rhsImm <= 63) {
        bool isSigned = isSignedType(targetType);
        VReg result = allocGprFor(targetType);
        Instruction shift;
        if (lexeme == sym::OP_LSHIFT_ASSIGN) {
            shift = Instr::shl_ri(result, lhs, static_cast<uint8_t>(rhsImm));
        } else {
            shift = isSigned ? Instr::sar_ri(result, lhs, static_cast<uint8_t>(rhsImm))
                             : Instr::shr_ri(result, lhs, static_cast<uint8_t>(rhsImm));
        }
        applySizedTrunc(shift, targetType);
        emit(shift);
        freeGpr(lhs);
        freeGpr(rhs);  // dead MOV_RI from the genExpr above — DCE cleans it
        return result;
    }

    // General RR form: result = lhs op rhs (rs1=lhs, rs2=rhs).
    VReg result = allocGprFor(targetType);
    emit(Instr::mov_rr(result, lhs));

    Instruction instr;
    instr.op = selectArithOp(base, targetType);
    instr.rd = result;
    instr.rs1 = result;
    instr.rs2 = rhs;
    applySizedTrunc(instr, targetType);
    emit(instr);

    freeGpr(lhs);
    freeGpr(rhs);
    return result;
}

// genBinary helper: emit `p +=@ n` / `p -=@ n` pointer arithmetic, returning
// the new-pointer vreg and freeing the `lhs`/`rhs` inputs. Element-scaled to
// match binary `+@`/`-@` and `++@`/`--@` (ch07: `p +=@ n` == `p =@ p +@ n`,
// advancing by n ELEMENTS not bytes). Counterpart to emitBuiltinCompoundArith
// for the pointer compound ops.
VReg IRGen::emitPointerCompoundArith(VReg lhs, VReg rhs, ISymbol lexeme,
                                     TypeInfo::ConstPointer targetType,
                                     TypeInfo::ConstPointer rhsType) {
    size_t elemSize = 1;
    if (targetType && targetType->isPointer() && targetType->base) {
        elemSize = targetType->base->size;
    }
    VReg result = allocGprFor(targetType);   // a pointer
    emitScaledPointerArith(result, lhs, rhs, rhsType, elemSize,
                           lexeme == sym::OP_PLUS_ASSIGN_AT);
    freeGpr(lhs);
    freeGpr(rhs);
    return result;
}

// Emit `rd = ptr (+/-) offset * elemSize` — the scaled pointer add/sub shared
// by genPointerOp (`+@`/`-@`) and the compound pointer path (`+=@`/`-=@`).
// Does not free ptr/offset; the caller owns them.
void IRGen::emitScaledPointerArith(VReg rd, VReg ptr, VReg offset,
                                   TypeInfo::ConstPointer offsetType,
                                   size_t elemSize, bool isAdd) {
    const VReg narrow = offset;
    offset = widenSignedIndex(offset, offsetType);
    if (elemSize > 1) {
        // Fold the scale into a single IMUL_RI (not MOV_RR + IMUL_RI) so
        // ConstProp sees offset's reaching def directly; a loop-invariant
        // constant `wp +=@ 1` then collapses to MOV_RI + ADD_RI, saving one
        // instruction per iteration.
        // A byte offset added to a pointer: full-width, like the pointer.
        VReg scaled = allocGprWord();
        emit(Instr::imul_ri(scaled, offset, static_cast<int64_t>(elemSize)));
        emit(isAdd ? Instr::add_rr(rd, ptr, scaled) : Instr::sub_rr(rd, ptr, scaled));
        freeGpr(scaled);
    } else {
        emit(isAdd ? Instr::add_rr(rd, ptr, offset) : Instr::sub_rr(rd, ptr, offset));
    }
    if (offset != narrow) freeGpr(offset);
}

// genBinary helper: obtain the T* pointer VALUE held by an auto-deref lvalue
// (a container-for element binding, or any pointer-typed lvalue used at its
// pointee type). A bare identifier reads the variable's home (register /
// stack / global); the other lvalue shapes evaluate to a T** slot address and
// load 8 bytes out of it. Shared by the plain- and compound-assign auto-deref
// paths in genAssignmentOp.
VReg IRGen::emitAutoDerefTargetPtr(const Node& lvalue) {
    // Computed pointer expression (`buf +@ i = v`, a call returning T*, a
    // parenthesized pointer expr): there is no slot holding the pointer --
    // the expression's VALUE is the target pointer. Evaluate it directly.
    // The lvalue-shaped cases below instead load the pointer FROM its slot.
    // Store-through is this shape's only coherent meaning (`=@` rebind
    // is meaningless against a temporary).
    if (lvalue.kind != NodeKind::IDENTIFIER &&
        lvalue.kind != NodeKind::MEMBER_ACCESS &&
        lvalue.kind != NodeKind::INDEX &&
        !(lvalue.kind == NodeKind::UNARY &&
          lvalue.unary.lexeme == sym::OP_STAR)) {
        return genExpr(lvalue, nullptr, NO_REG);
    }
    VReg ptrReg = allocGprWord();
    if (lvalue.kind == NodeKind::IDENTIFIER) {
        ISymbol name = lvalue.identifier.name;
        auto lookup = lookupVarOrGlobal(name);
        emit(Instr::mov_rr(ptrReg, readValue(lookup.binding())));
    } else {
        VReg slotAddr = genLValueAddr(lvalue);
        emit(Instr::mov_rm(ptrReg, slotAddr, 0));
        freeGpr(slotAddr);
    }
    return ptrReg;
}

// Load *ptr (scalar pointee) into a fresh vreg: XMM for float/double, GPR
// (sized, sign-aware) otherwise.
VReg IRGen::loadThroughPtr(VReg ptrReg, TypeInfo::ConstPointer valueType) {
    if (types_.isFloatingPoint(valueType)) {
        VReg x = allocXmmFor(valueType);
        emit(isDoubleType(valueType) ? Instr::movsd_rm(x, ptrReg, 0)
                                     : Instr::movss_rm(x, ptrReg, 0));
        tagLastAccess(valueType);
        return x;
    }
    VReg r = allocGprFor(valueType);
    emitLoad(r, ptrReg, 0, static_cast<uint8_t>(valueType->size), isSignedType(valueType));
    tagLastAccess(valueType);
    return r;
}

// Store `value` through ptr and free it, by carriage: an address-carried value (a
// buffer of any size included) IS its address, so its bytes are copied; otherwise
// MOVSD/MOVSS for float/double, a sized integer store for the rest.
void IRGen::storeThroughPtr(VReg ptrReg, VReg value, TypeInfo::ConstPointer valueType) {
    if (valueType->isAddressCarried()) {
        emitMemcpy(ptrReg, value, valueType->size);
        freeGpr(value);
    } else if (types_.isFloatingPoint(valueType)) {
        emit(isDoubleType(valueType) ? Instr::movsd_mr(ptrReg, 0, value)
                                     : Instr::movss_mr(ptrReg, 0, value));
        tagLastAccess(valueType);
        freeXmm(value);
    } else {
        emitStore(ptrReg, 0, value, static_cast<uint8_t>(valueType->size));
        tagLastAccess(valueType);
        freeGpr(value);
    }
}

// genAssignmentOp phase: assignment through an auto-deref pointer lvalue.
// Returns true when the assignment was fully emitted here, false when the LHS
// is not an auto-deref target (the caller falls through to the generic path).
bool IRGen::genAssignAutoDeref(const Node& expr, bool isBuiltinCompound) {
    const auto& binary = expr.binary;
    ISymbol lexeme = binary.lexeme;
    TypeInfo::ConstPointer lhsExprType = getExprType(*binary.left);
    bool isAutoDeref = lhsExprType && lhsExprType->pointsTo(binary.inferredType);
    // Every LHS shape is supported: the four lvalue shapes load the
    // pointer from its slot, and any OTHER pointer-typed expression
    // (`buf +@ i = v`) evaluates to the target pointer directly --
    // emitAutoDerefTargetPtr handles both. isAutoDeref (the checker
    // stamped the pointee as inferredType) is the real gate.
    if (!isAutoDeref) return false;

    // Auto-deref assignment: write the rvalue into *lhs.
    TypeInfo::ConstPointer valueType = binary.inferredType;

    // A value something owns is moved in, constructed in place or copied by the rule every
    // other target follows (storeToLValue). Below, a value is only ever copied: so is what a
    // pointer to a handle points to, which has no copy of its own and which the checker warns of
    // (checkAssignBetweenPointers).
    TypeInfo::ConstPointer rhsExprType = getExprType(*binary.right);
    const bool handleThroughPointer = rhsExprType && rhsExprType->isPointer() &&
                                      types_.isHandle(valueType) && !types_.isCopyable(valueType);
    if (!isBuiltinCompound && !types_.movesByCopy(valueType) && !handleThroughPointer) return false;

    VReg ptrReg = emitAutoDerefTargetPtr(*binary.left);

    // Compound assignment through the auto-deref pointer: *ptr =
    // *ptr <op> rhs. Load the current pointee, apply the built-in
    // scalar op, store it back. valueType is always a primitive here
    // (built-in compound ops require int/float), so there is no owned
    // resource to save/destroy.
    if (isBuiltinCompound) {
        VReg cur = loadThroughPtr(ptrReg, valueType);
        VReg rv = genExpr(*binary.right, valueType, NO_REG);
        VReg result = emitBuiltinCompoundArith(cur, rv, lexeme, valueType, *binary.right);
        storeThroughPtr(ptrReg, result, valueType);
        freeGpr(ptrReg);
        return true;
    }

    // Generate RHS with expected base type
    VReg rhs = genExpr(*binary.right, valueType, NO_REG);

    // Store through pointer, then deep-copy fields that need it
    bool rhsIsFp = false;
    if (valueType->isAddressCarried()) {
        // Address-carried: rhs is a stack address
        emitMemcpy(ptrReg, rhs, valueType->size);
        // Recurse into fields for deep copy (calls copy ctors where needed)
        emitFieldCopy(ptrReg, rhs, 0, valueType);
    } else if (types_.isFloatingPoint(valueType)) {
        // The OPCODE picks the register class, so a double must be
        // stored with MOVSD even though its size is 8. `emitStore` is
        // size-driven and emits an integer MOV_MR, which post-RA reads
        // its XMM source vreg as the GPR of the same index -- GPR and
        // XMM share the vreg index space. `*out = 42.5` through a
        // `double*` out-param would store whatever that GPR held --
        // the POINTER itself (`mov [rax], rax`) when the allocator
        // gives it the destination's own register.
        emit(isDoubleType(valueType) ? Instr::movsd_mr(ptrReg, 0, rhs)
                                     : Instr::movss_mr(ptrReg, 0, rhs));
        tagLastAccess(valueType);
        rhsIsFp = true;
    } else {
        emitStore(ptrReg, 0, rhs, static_cast<uint8_t>(valueType->size));
        tagLastAccess(valueType);
    }

    // Free in the value's OWN class: freeing an XMM vreg through
    // freeGpr corrupts the other file's free list.
    if (rhsIsFp) { freeXmm(rhs); } else { freeGpr(rhs); }
    freeGpr(ptrReg);
    return true;
}

// genAssignmentOp phase: assignment whose RHS needs a converting constructor.
// Returns true when the assignment was fully emitted here (constructed in place), false otherwise.
bool IRGen::genAssignConvertingCtor(const Node& expr, TypeInfo::ConstPointer targetType) {
    const auto& binary = expr.binary;
    ISymbol lexeme = binary.lexeme;
    bool isPointerAssign = (lexeme == sym::OP_ASSIGN_AT);
    // Check if RHS needs a converting constructor (e.g., char* literal assigned to string variable).
    // If so, destroy the old value and construct directly in-place -- no temp allocation needed.
    auto rhsExprType = getExprType(*binary.right);
    // `p = v` through a pointer lvalue: the target is what `p` points to.
    TypeInfo::ConstPointer lhsExprType = getExprType(*binary.left);
    const bool throughPointer = lhsExprType && lhsExprType->pointsTo(targetType);
    if (lexeme == sym::OP_ASSIGN && !isPointerAssign && targetType && rhsExprType &&
        rhsExprType != targetType && types_.hasConstructor(targetType) &&
        (throughPointer ||
         binary.left->kind == NodeKind::IDENTIFIER ||
         binary.left->kind == NodeKind::INDEX ||
         binary.left->kind == NodeKind::UNARY ||
         binary.left->kind == NodeKind::MEMBER_ACCESS)) {
        auto* ctor = callables_.findConvertingConstructor(targetType, rhsExprType);
        if (ctor) {
            // Get address of the target lvalue
            VReg destReg = NO_REG;
            if (throughPointer) {
                destReg = emitAutoDerefTargetPtr(*binary.left);
            } else if (binary.left->kind == NodeKind::IDENTIFIER) {
                ISymbol name = binary.left->identifier.name;
                auto lookup = lookupVarOrGlobal(name);
                // Storage holding the value itself (a slot or a global), or the address of
                // storage the binding owns (the NRVO return slot: `r = 100` there built a
                // temporary and copied it in, where `r = BigBox(100)` moves). A borrowed
                // address, or a register value, takes the general path.
                const bool owned = lookup.found() && (!lookup.binding().home.holdsAddress() ||
                                                      lookup.binding().own == Own::Owned);
                if (owned) {
                    VReg addr = storageAddress(lookup.binding());
                    if (addr != NO_REG) destReg = addr;
                }
            } else if (binary.left->kind == NodeKind::INDEX && isCallOperator(binary.left->index.resolvedOp)) {
                // operator[] returns T* -- the element address, which owns nothing
                int32_t pointerOwned = INT32_MIN;
                destReg = genIndex(*binary.left, pointerOwned);
            } else if (binary.left->kind == NodeKind::UNARY && binary.left->unary.lexeme == sym::OP_STAR) {
                // *ptr -- evaluate operand to get the address
                destReg = genExpr(*binary.left->unary.operand, nullptr, NO_REG);
            } else if (binary.left->kind == NodeKind::MEMBER_ACCESS || binary.left->kind == NodeKind::INDEX) {
                // A field, or a buffer / pointer element (`buf[0] = 1` of a Handle<3>): the
                // general path's copy is refused for a type with no copy constructor.
                destReg = genLValueAddr(*binary.left);
            }

            if (destReg != NO_REG) {
                // A move ctor takes its source by rvalue-ref (T&&), i.e. by ADDRESS.
                // Pass genArgumentAddress (the source's address) rather than genExpr
                // (its value): emitCtorToAddr would otherwise hand the by-address ctor
                // a VALUE and use it AS the address. This is the field move-assign
                // `field = move(src.field)` case -- e.g. a move ctor's
                // `r.data = move(src.data)`, which would give Array's move ctor the
                // heap pointer as if it were `&Array`. The value path
                // stays for copy / converting ctors, where emitCtorToAddr materialises
                // a value to a temp for a by-address parameter.
                TypeInfo::ConstPointer ctorParamType =
                    ctor->signature.size() > 1 ? ctor->signature[1] : nullptr;
                const bool srcByPtr = ctorParamType && ctorParamType->isRvalueRef();
                TypeInfo::ConstPointer srcArgType = ctorParamType;
                bool srcFromData = false;
                VReg srcReg = srcByPtr ? genArgumentAddress(*binary.right, ctorParamType)
                                       : genConvertSource(*binary.right, rhsExprType, ctor, &srcArgType, &srcFromData);

                // Save the old value, construct the new one in place, then
                // destroy the saved old. Gate on needsCleanup (NOT just
                // hasDestructor): a reference/aggregate target whose cleanup is
                // field-recursive (umap/oset, structs with droppable fields and
                // no user destructor) has hasDestructor()==false but still owns
                // resources -- reassigning it must drop the old contents or they
                // leak. emitMoveAside/emitDestroySavedValue handle both user
                // destructors and field-recursive cleanup, exactly as
                // storeToLValue does; save-first is safe even for a freshly
                // zero-init'd target (destroying a zeroed value is a no-op).
                // Built in a temporary, then moved in, as `x = T(src)` is: the source may read
                // the destination (`ln = subview(ln, 1, n)` views a short string's inline bytes,
                // which building in place zeroed first). The old value is moved aside whether or
                // not the type can be copied (a non-copyable Handle's `h = 2` leaked it when only
                // a copyable one was saved) and destroyed after the new one is built.
                const int32_t newSlot = allocSlotFor(targetType);
                VReg newAddr = allocGprWord();
                emitFrameAddr(newAddr, newSlot);
                emitInlineZero(newAddr, targetType->size);
                emitCtorToAddr(newAddr, ctor, {srcReg}, {srcArgType}, targetType);
                int32_t oldSlot = INT32_MIN;
                if (types_.needsCleanup(targetType)) oldSlot = emitMoveAside(destReg, targetType);
                emitMemcpy(destReg, newAddr, targetType->size);
                freeGpr(newAddr);
                if (oldSlot != INT32_MIN) {
                    emitDestroySavedValue(oldSlot, targetType);
                }
                freeGpr(destReg);
                freeGpr(srcReg);
                return true;
            }
        }
    }
    return false;
}

// Is the RHS a fresh OWNED rvalue (vs a borrow)? Owned: literals, call
// results, and a user-defined unary operator returning a by-value result
// (the std `!` unwrap is a fresh owned value like a CALL). The UNARY
// test must mirror genUnary EXACTLY: genUnary emits an owning call only for
// a non-IR_OP resolvedOp; a built-in IR_OP operator (deref `*ptr`, `-`,
// `!`, `~`) carries a non-null resolvedOp too but is lowered in place, and
// for a >8-byte pointee `*ptr` returns the operand pointer itself -- a
// BORROW. Keying on resolvedOp alone (without the IR_OP exclusion) wrongly
// marks `*ptr` owned, skipping the clone below so storeToLValue shallow-
// memcpies the pointee into the target -> aliasing -> double-free. A by-
// value inferred type further excludes an operator returning a pointer.
bool IRGen::assignRhsIsOwned(const Node& n) {
    if (isOwnedExpression(n.kind)) return true;
    if (n.kind == NodeKind::UNARY)
        return isCallOperator(n.unary.resolvedOp) &&
               n.unary.inferredType != nullptr &&
               !n.unary.inferredType->isPointer();
    // A BINARY operator lowered to a CALL owns its result exactly as the
    // unary case does: `s = a + b` gets a freshly constructed string back.
    // Without this arm it would read as a BORROW, so storeToLValue would
    // deep-copy it into the target and orphan the operator's own temporary.
    //
    // isCallOperator, NOT `resolvedOp != nullptr`, and that difference is
    // load-bearing: the shared effectivelyOwnedExpr accepts any non-null
    // resolvedOp, and a BUILT-IN IR_OP binary carries one while being lowered
    // in place. Marking those owned would make storeToLValue move shallowly
    // out of a borrow (a double free). Hence the narrower gate here rather
    // than a call to the shared helper.
    if (n.kind == NodeKind::BINARY)
        return isCallOperator(n.binary.resolvedOp) &&
               n.binary.inferredType != nullptr &&
               !n.binary.inferredType->isPointer();
    // IF_EXPR is deliberately NOT here: classifying it owned from the node kind
    // is WRONG, because in an assignment the ternary can consume the LHS's own
    // slot as its destination, so the value is already IN the target and moving
    // it again double-frees. It is decided below from what the evaluation actually produced instead.
    return false;
}

// genBinary helper: Built-in assignment operators (=, +=, -=, etc.)
// =========================================================================
VReg IRGen::genAssignmentOp(const Node& expr) {
    CTRACE("genAssignmentOp");
    const auto& binary = expr.binary;
    ISymbol lexeme = binary.lexeme;
    // An assignment is an expression whose value is its target's after the store
    // (`int w = (z = 5) + 1;`, `a = b = 7`). A statement's discards it.
    const bool wantValue = &expr != assignValueUnused_;
    // The value, where the stored register is not at hand: the target read back.
    auto targetValue = [&]() -> VReg {
        return wantValue ? genExpr(*binary.left, getExprType(expr), NO_REG) : NO_REG;
    };

    // Get target type for proper store sizing
    TypeInfo::ConstPointer targetType = getExprType(*binary.left);
    if (!targetType) {
        throw std::runtime_error("IRGen: Assignment target must have inferred type");
    }

    // Check for auto-deref case: assigning to pointer lvalue with base-type
    // value. Type checker sets binary.inferredType to T (the base) whenever
    // it picked the pointer-auto-deref overload (see type_checker.cpp's
    // "Case 1: T* = T*" / "Case 2: T* = T" branches).
    //
    // The same recipe applies to all four LHS shapes (`x = ptr`,
    // `obj.field = ptr`, `arr[i] = ptr`, `*p = ptr`) -- only the way we
    // obtain the destination pointer differs.
    //
    // Built-in COMPOUND assignments (`+=`, `*=`, `&=`, ...) share this path:
    // the auto-deref target's value lives at *ptr, so they load *ptr, apply
    // the op, and store back (the compound branch inside). Skipping them here
    // sends `elem *= k` (elem a register-homed container-for cursor of type
    // T*) down the generic path, which operates on the POINTER value and
    // writes the product back into the cursor register -- corrupting the loop
    // and hanging. `=@`/`+=@`/`-=@` are pointer ops (not value auto-deref) and
    // stay on the generic path.
    bool isBuiltinCompound =
        lexeme != sym::OP_ASSIGN && !sym::isPointerAssignmentOp(lexeme);
    if (lexeme == sym::OP_ASSIGN || isBuiltinCompound) {
        if (genAssignAutoDeref(expr, isBuiltinCompound)) return targetValue();
    }
    // Not emitted there, a store through a pointer lvalue is still one into what it points to.
    if (lexeme == sym::OP_ASSIGN && targetType->pointsTo(binary.inferredType))
        targetType = binary.inferredType;

    // Generate right side value
    // For =@ (pointer assign), don't pass expected type to avoid auto-deref
    bool isPointerAssign = (lexeme == sym::OP_ASSIGN_AT);
    if (genAssignConvertingCtor(expr, targetType)) return targetValue();

    const Value rhsValue = genValue(*binary.right, isPointerAssign ? nullptr : targetType, NO_REG, noDest());
    VReg rhs = rhsValue.reg;
    // the owned slot the right side's producer announced (a ternary that built its value in a
    // slot of its own: ifExprFinish)
    const int32_t rhsSlot = rhsValue.slot;

    // Handle built-in compound assignment - load current value and apply operation
    if (sym::isCompoundAssignmentOp(lexeme)) {
        VReg lhs = genExpr(*binary.left, targetType, NO_REG);

        // `p +=@ n` / `p -=@ n` are pointer arithmetic (element-scaled
        // add/sub of the pointer); everything else is scalar-value compound.
        // Each has its own helper so this dispatch is the only place that
        // knows the two are different.
        if (lexeme == sym::OP_PLUS_ASSIGN_AT || lexeme == sym::OP_MINUS_ASSIGN_AT) {
            rhs = emitPointerCompoundArith(lhs, rhs, lexeme, targetType,
                                           getExprType(*binary.right));
        } else {
            rhs = emitBuiltinCompoundArith(lhs, rhs, lexeme, targetType, *binary.right);
        }
    }

    bool rhsConstructed = assignRhsIsOwned(*binary.right);
    // A TERNARY THAT HANDED BACK AN OWNED REGISTER TEMPORARY. genIfExpr's register
    // merge tracks its result as one pending temporary (every branch owned: a borrowed
    // branch is cloned there), and nothing else owns it -- unlike a call result, drop
    // elaboration does not see the merged register. storeToLValue consumes it and,
    // for a borrow, copies, which would orphan it: one leaked buffer per assignment
    // (`x = c ? make() : a`).
    //
    // A variable destination MOVES it in, the signal genVarDecl reads as
    // initWasOwnedTemp. An address-shaped one (`*p`, `a[i]`, `s.f`) keeps its copy --
    // its move arm is for non-copyable types only -- so the temporary is spilled here
    // and dropped once the copy is made. When the ternary built its value in the
    // target's slot nothing is pending, and the plain copy path stays.
    //
    // OWNED BY EITHER PROTOCOL (takeOwnership): an address-carried ternary that built its value
    // in a slot of its own reports that slot instead, and the value MOVES (storeToLValue consumes
    // the slot). Asked as a pending temporary alone, it read as a borrow and was copied: an
    // internal error for a type with no copy constructor.
    int32_t ternaryTempSlot = INT32_MIN;
    if (!rhsConstructed && binary.right->kind == NodeKind::IF_EXPR && takeOwnership(rhsValue)) {
        if (rhsSlot != INT32_MIN || binary.left->kind == NodeKind::IDENTIFIER) {
            rhsConstructed = true;
        } else {
            ternaryTempSlot = spillToSlot(rhs, targetType, 8);
        }
    }

    // Store to target - dispatch based on lvalue kind. rhsConstructed tells the
    // store whether the value is an owned temp (move) or a borrow (deep-copy).
    // Only two locals are known to be apart by their names. Any other pair may be one
    // value under two names, which no comparison of the expressions tells.
    const bool separate = separateStorage(*binary.left, *binary.right);
    if (kStoreDebug) {
        std::fprintf(stderr,
            "[store] genAssign rhs=%d lvalueKind=%d type='%s' constructed=%d\n",
            static_cast<int>(rhs.num()), (int)binary.left->kind,
            targetType ? targetType->name.c_str() : "(none)", (int)rhsConstructed);
    }
    // A scalar's value is the register stored, copied before the store takes it; anything
    // else is read back from the target after.
    VReg value = NO_REG;
    const bool scalar = types_.isFloatingPoint(targetType) || types_.isIntegral(targetType) ||
                        targetType->unwrap()->isPointer();
    if (wantValue && scalar) {
        if (types_.isFloatingPoint(targetType)) {
            value = allocXmmFor(targetType);
            emit(isDoubleType(targetType) ? Instr::movsd_rr(value, rhs) : Instr::movss_rr(value, rhs));
        } else {
            value = allocGprFor(targetType);
            emit(Instr::mov_rr(value, rhs));
        }
    }
    storeToLValue(*binary.left, rhs, targetType, rhsConstructed, separate, rhsSlot);
    if (ternaryTempSlot != INT32_MIN) {
        VReg tempAddr = allocGprWord();
        emitFrameAddr(tempAddr, ternaryTempSlot);
        emitFieldDestructors(tempAddr, 0, targetType);
        freeGpr(tempAddr);
    }
    if (wantValue && !scalar) return targetValue();
    return value;
}

// =========================================================================
// genBinary helper: Float/double arithmetic and comparison
// =========================================================================
VReg IRGen::genFloatOp(const Node& expr, VReg lhs, VReg rhs,
                       TypeInfo::ConstPointer lhsType, TypeInfo::ConstPointer rhsType,
                       TypeInfo::ConstPointer resultType) {
    const auto& binary = expr.binary;
    ISymbol lexeme = binary.lexeme;

    // For comparisons, resultType is bool — use operand types to pick single vs double precision
    bool isDouble = isDoubleType(resultType) || isDoubleType(lhsType) || isDoubleType(rhsType);
    auto targetFP = isDouble ? types_.builtins().t_double : types_.builtins().t_float;

    // Minted after targetFP so the arithmetic result's precision IS its class.
    // (The comparison path below frees it unused.)
    VReg xd = allocXmmFor(targetFP);

    VReg xs1 = ensureInXmm(lhs, lhsType, targetFP);
    VReg xs2 = ensureInXmm(rhs, rhsType, targetFP);

    if (sym::isValueComparisonOp(lexeme)) {
        const Op holds = emitFpCompare(xs1, xs2, isDouble, lexeme);
        freeXmm(xs1);
        freeXmm(xs2);

        // Result in GPR (0 or 1). resultType is bool on this path, and SETcc
        // writes exactly its one byte.
        VReg rd = allocGprFor(resultType);
        switch (holds) {
            case Op::X86_JA:  emit(Instr::seta_r(rd));  break;
            case Op::X86_JAE: emit(Instr::setae_r(rd)); break;
            case Op::X86_JNE: emit(Instr::setne_r(rd)); break;
            default: throw std::logic_error("genFloatOp: emitFpCompare returned an unexpected condition");
        }

        freeXmm(xd);  // We allocated but didn't use
        return rd;
    }

    return emitFpArith(selectFloatArithOp(lexeme, isDouble), isDouble, xd, lhs, rhs, xs1, xs2);
}

// An FP comparison with IEEE semantics: every ordered relation is FALSE when either side
// is a NaN, and != is TRUE. Emits the compare and returns the Jcc taken exactly when the
// comparison holds. After `ucomis a, b` an unordered result sets CF, ZF and PF together,
// so only `a` (CF and ZF clear) and `ae` (CF clear) exclude it: > and >= test them
// directly, < and <= test them on the SWAPPED pair. `b`/`be`/`e`/`ne` all read an
// unordered compare the wrong way -- `a < b`, `a <= b` and `a == b` would be true and
// `a != b` false against a NaN. == and != need PF as well, which no IR jump or setcc
// reads, so they compare into a mask (VCMPSD EQ_OQ / NEQ_UQ) and test it in a GPR,
// clang's value form; a float mask is 32 bits, read with movd.
Op IRGen::emitFpCompare(VReg lhs, VReg rhs, bool isDouble, ISymbol lexeme) {
    auto ucomis = [&](VReg a, VReg b) {
        emit(isDouble ? Instr::ucomisd_rr(a, b) : Instr::ucomiss_rr(a, b));
    };
    if (lexeme == sym::OP_GT) { ucomis(lhs, rhs); return Op::X86_JA; }
    if (lexeme == sym::OP_GE) { ucomis(lhs, rhs); return Op::X86_JAE; }
    if (lexeme == sym::OP_LT) { ucomis(rhs, lhs); return Op::X86_JA; }
    if (lexeme == sym::OP_LE) { ucomis(rhs, lhs); return Op::X86_JAE; }
    if (lexeme == sym::OP_EQ || lexeme == sym::OP_NE) {
        const auto& b = types_.builtins();
        const VReg mask = allocXmmFor(isDouble ? b.t_double : b.t_float);
        emit(Instr::vcmp_rrri(isDouble, mask, lhs, rhs,
                              lexeme == sym::OP_EQ ? AvxPred::EQ_OQ : AvxPred::NEQ_UQ));
        const VReg bits = allocGprFor(isDouble ? b.t_u64 : b.t_u32);
        emit(isDouble ? Instr::movq_rx(bits, mask) : Instr::movd_rx(bits, mask));
        freeXmm(mask);
        Instruction t = Instr::test_rr(bits, bits);
        t.size = isDouble ? 8 : 4;
        emit(t);
        freeGpr(bits);
        return Op::X86_JNE;
    }
    throw std::logic_error("emitFpCompare: not a comparison operator");
}

// xd = xs1 op xs2, where xs1/xs2 are lhs/rhs already brought into XMM at the target precision
// (ensureInXmm; a converted copy differs from its source). Frees the operands and any conversion
// copies. Coalescing collapses the MOVSD/MOVSS into the op when xd is colored the same as xs1.
VReg IRGen::emitFpArith(Op op, bool isDouble, VReg xd, VReg lhs, VReg rhs, VReg xs1, VReg xs2) {
    if (isDouble) emit(Instr::movsd_rr(xd, xs1));
    else emit(Instr::movss_rr(xd, xs1));
    emit(Instr::sse_rr(op, xd, xd, xs2));

    if (xs1 != lhs) freeXmm(xs1);
    if (xs2 != rhs) freeXmm(xs2);
    freeXmm(lhs);
    freeXmm(rhs);
    return xd;
}

// =========================================================================
// genBinary helper: Integer arithmetic and comparison
// =========================================================================
// An integer operand's value type: a pointer to an integer auto-derefs to it, and const is
// not part of a value. Left on, a `const u8` against a `u8` read as two types and compared
// promoted, as ints: every tag test on a const enum (`opt.tag == V` in a function taking
// `const Optional<T>`) was a 4-byte compare its payload read's 1-byte guard did not match.
static TypeInfo::ConstPointer intOperandValueType(TypeInfo::ConstPointer t, const TypeRegistry& types) {
    t = TypeRegistry::withoutConst(t);
    if (t && t->isPointer() && t->base && types.isIntegral(t->base)) t = TypeRegistry::withoutConst(t->base);
    return t;
}

// The type an integer comparison compares at: C's usual arithmetic conversions of its two
// operands (TypeRegistry::promoteArithmetic, what the same two operands compute in): a u8
// against an int compares as int, a u32 against an int as u32. Comparing at the left
// operand's own type would read `u8(5) > -1` as `5 >u 0xFF` and `u8(5) == 261` as true. Not the
// resolved operator's parameter type either: the resolver may pick a signed overload for a
// u32 against an int literal. Operands that are not both integers (an enum) compare at
// the left one's type.
TypeInfo::ConstPointer IRGen::intCompareType(TypeInfo::ConstPointer lhsType, TypeInfo::ConstPointer rhsType) {
    const TypeInfo::ConstPointer l = intOperandValueType(lhsType, types_);
    const TypeInfo::ConstPointer r = intOperandValueType(rhsType, types_);
    // Two values of one type order the same at that width as promoted: a u8 against a u8
    // unsigned, an i8 against an i8 signed. Widening them would only cost a `movzx` each --
    // and split a compare chain on one byte (`c == 32 || c == 9`) the bit-test fold merges.
    if (!l || !r || !types_.isIntegral(l) || !types_.isIntegral(r) || l == r) return l;
    return types_.promoteArithmetic(l, r);
}

// The type an integer compare against the constant `imm` compares at: the left operand's
// own when `imm` is one of its values (the promoted compare orders the two the same way
// there), else intCompareType.
TypeInfo::ConstPointer IRGen::intCompareTypeImm(TypeInfo::ConstPointer lhsType, TypeInfo::ConstPointer rhsType,
                                                int64_t imm) {
    const TypeInfo::ConstPointer l = intOperandValueType(lhsType, types_);
    if (l && types_.isIntegral(l) && l->size < 8) {
        const int bits = static_cast<int>(8 * l->size);
        const bool fits = types_.isSigned(l) ? imm >= -(int64_t(1) << (bits - 1)) && imm < (int64_t(1) << (bits - 1))
                                             : imm >= 0 && imm < (int64_t(1) << bits);
        if (fits) return l;
    }
    return intCompareType(lhsType, rhsType);
}

VReg IRGen::widenToCompare(VReg v, TypeInfo::ConstPointer from, TypeInfo::ConstPointer cmpType) {
    from = intOperandValueType(from, types_);
    if (!from || !cmpType || !types_.isIntegral(from) || from->size >= cmpType->size) return v;
    const VReg w = emitWidenedValue(v, from);
    if (w != v) freeGpr(v);
    return w;
}

VReg IRGen::genIntegerOp(const Node& expr, VReg lhs, VReg rhs,
                         TypeInfo::ConstPointer cmpType, TypeInfo::ConstPointer resultType) {
    const auto& binary = expr.binary;
    ISymbol lexeme = binary.lexeme;

    // Serves both paths: on a comparison resultType is bool (SETcc's one byte),
    // on arithmetic it is the arithmetic type the ops are truncated to.
    VReg rd = allocGprFor(resultType);

    // Comparison operators, at `cmpType` (intCompareType; the caller widened both sides
    // to it).
    if (sym::isValueComparisonOp(lexeme)) {
        // Set CMP width from cmpType so int / u32 / char comparisons
        // drop REX.W. CMP_RR defaults to size=0 (encoder promotes
        // to 8) -- narrow to the operand's actual size so int-typed
        // compares emit `cmp eN, eM` (2 bytes) instead of `cmp rN, rM`
        // (3 bytes with REX.W).
        {
            Instruction cmp = Instr::cmp_rr(lhs, rhs);
            if (cmpType) cmp.size = static_cast<uint8_t>(std::min<size_t>(cmpType->size, 8));
            emit(cmp);
        }
        freeGpr(lhs);
        freeGpr(rhs);

        bool isSigned = isSignedType(cmpType);

        if (lexeme == sym::OP_LT) {
            emit(isSigned ? Instr::setl_r(rd)
                          : Instr::setb_r(rd));
        } else if (lexeme == sym::OP_LE) {
            emit(isSigned ? Instr::setle_r(rd)
                          : Instr::setbe_r(rd));
        } else if (lexeme == sym::OP_GT) {
            emit(isSigned ? Instr::setg_r(rd)
                          : Instr::seta_r(rd));
        } else if (lexeme == sym::OP_GE) {
            emit(isSigned ? Instr::setge_r(rd)
                          : Instr::setae_r(rd));
        } else if (lexeme == sym::OP_EQ) {
            emit(Instr::sete_r(rd));
        } else if (lexeme == sym::OP_NE) {
            emit(Instr::setne_r(rd));
        }

        return rd;
    }

    // Arithmetic operators -- true 3-address: rd = lhs op rhs, not
    // `mov rd, lhs; op rd, rd, rhs`. The 2-address shape creates TWO defs
    // of `rd` in the pre-SSA IR, and the passes that run before regalloc
    // (LICM, CSE) refuse to touch values with multiple defs as a soundness
    // guard, so `i*n` in an inner loop would never be hoisted. The single
    // def leaves them free to reason; if rd doesn't coalesce with lhs, the
    // SSA-side or legacy regalloc emits the MOV at lowering time.
    Op op = selectArithOp(lexeme, resultType);
    Instruction instr;
    instr.op = op;
    instr.rd = rd;
    instr.rs1 = lhs;
    instr.rs2 = rhs;
    // Sized-int truncation: trim the result to resultType's width so a wrap
    // doesn't leak carry bits into bits 32+ of the 64-bit GPR slot. Without
    // this a subsequent shift / bitwise / compare on the result reads the
    // polluted bits.
    applySizedTrunc(instr, resultType);
    emit(instr);

    freeGpr(lhs);
    freeGpr(rhs);

    return rd;
}

VReg IRGen::genUnary(const Node& expr, const Dest& dest, int32_t& owned) {
    assert(expr.kind == NodeKind::UNARY);
    owned = INT32_MIN;

    const auto& unary = expr.unary;
    ISymbol lexeme = unary.lexeme;

    // Address-of operator needs special handling - get address, not value
    if (lexeme == sym::OP_AMPERSAND) {
        return genLValueAddr(*unary.operand);
    }

    // Check for user-defined operator (resolved by type checker)
    if (isCallOperator(unary.resolvedOp)) {
        // Inline operator expansion
        {
            std::vector<const Node*> argPtrs = {unary.operand.get()};
            if (canExpandInline(unary.resolvedOp, siteArgsOf(unary.resolvedOp, argPtrs)))
                return genInlineExpansion(unary.resolvedOp, argPtrs, dest, owned);
        }

        // User-defined unary operator - emit function call with mangled name
        const CallableInfo* resolved = unary.resolvedOp;

        // Use expected param type for auto-deref (signature[0]=return, [1]=param)
        TypeInfo::ConstPointer expectedType = resolved->signature[1];
        VReg operandReg = genParamArgument(*unary.operand, expectedType, resolved, 0, false);
        TypeInfo::ConstPointer operandType = expectedType ? expectedType : getExprType(*unary.operand);

        // Prepare call arguments (single operand)
        VRegArgs args = {operandReg};
        std::vector<TypeInfo::ConstPointer> argTypes = {operandType};

        // Allocate result register (or hidden return pointer for large types)
        TypeInfo::ConstPointer returnType = resolved->returnType();
        bool resultIsFP;
        VReg rd = emitCallReturning(resolved, args, argTypes, returnType, 0, resultIsFP, dest, owned);

        freeGpr(operandReg);

        return rd;
    }

    // Pointer dereference must NOT auto-deref its operand - it needs the pointer value
    if (lexeme == sym::OP_STAR) {
        // Generate operand without auto-deref (we want the pointer, not its value)
        VReg operand = genExpr(*unary.operand, nullptr, NO_REG);
        TypeInfo::ConstPointer pointeeType = unary.inferredType;
        // For an address-carried pointee the pointer IS the value representation: no
        // load, return the pointer. isAddressCarried, not `size > 8`: a buffer is
        // carried by address at every size, and loading an 8-byte `u8<8>` would hand
        // its CONTENTS on as its address.
        if (pointeeType && pointeeType->isAddressCarried()) {
            return operand;
        }
        if (!pointeeType) {
            throw std::logic_error("IRGen: dereference of a pointer whose pointee type is unknown");
        }
        // loadThroughPtr sign-extends a signed sub-64-bit pointee: codegen treats a GPR
        // as 64-bit, so a zero-extended negative `int` read through a pointer would
        // compare as a huge positive.
        VReg rd = loadThroughPtr(operand, pointeeType);
        freeGpr(operand);
        return rd;
    }

    // Built-in operator - use result type as expected type for auto-deref (e.g., -elem where elem is int*)
    TypeInfo::ConstPointer resultType = unary.inferredType;

    // Unary `+` is its operand's value (the checker allows it on a number only).
    if (lexeme == sym::OP_PLUS) return genExpr(*unary.operand, resultType, NO_REG);

    // A negated FP literal is a constant, not a run-time XOR of the sign bit.
    double negated = 0;
    if (resultType && types_.isFloatingPoint(resultType) && foldFpLiteral(expr, negated))
        return emitFpConst(resultType, negated);

    VReg operand = genExpr(*unary.operand, resultType, NO_REG);
    TypeInfo::ConstPointer type = resultType ? resultType : getExprType(*unary.operand);

    if (lexeme == sym::OP_MINUS) {
        if (type && types_.isFloatingPoint(type)) {
            // IEEE negation flips the sign bit: `x ^ sign`, as clang and gcc emit. NOT
            // `0.0 - x`, which gives +0.0 for +0.0 and quiets a signalling NaN.
            VReg maskReg = emitFpConstBits(type, fpSignBit(type));
            VReg rd = allocXmmFor(type);
            emit(Instr::sse_rr(Op::XORPD_RR, rd, operand, maskReg));
            freeXmm(maskReg);
            freeXmm(operand);
            return rd;
        } else {
            VReg rd = allocGprFor(type);
            emit(Instr::mov_rr(rd, operand));
            auto neg = Instr::neg_r(rd, rd);
            applySizedTrunc(neg, type);
            emit(neg);
            freeGpr(operand);
            return rd;
        }
    } else if (lexeme == sym::OP_NOT) {
        // Logical NOT: compare with 0, set to 1 if equal.
        // Narrow CMP to operand's type width so int / u32 / bool NOTs
        // drop REX.W.
        VReg rd = allocGprFor(types_.builtins().t_bool);   // SETcc's one byte
        {
            Instruction cmp = Instr::cmp_ri(operand, 0);
            auto opType = getExprType(*unary.operand);
            if (opType) cmp.size = static_cast<uint8_t>(std::min<size_t>(opType->size, 8));
            emit(cmp);
        }
        emit(Instr::sete_r(rd));
        freeGpr(operand);
        return rd;
    } else if (lexeme == sym::OP_TILDE) {
        // Bitwise NOT — must trim to operand width so e.g. ~u8(0) is 0xFF,
        // not 0xFFFFFFFFFFFFFFFF cast to int.
        VReg rd = allocGprFor(type);
        emit(Instr::mov_rr(rd, operand));
        auto notI = Instr::not_r(rd, rd);
        applySizedTrunc(notI, type);
        emit(notI);
        freeGpr(operand);
        return rd;
    }

    // `++` / `--` never reach genUnary — they're parsed as
    // NodeKind::PREFIX_INC_DEC / SUFFIX_INC_DEC and dispatched to
    // genIncDec from the main expression
    // switch. Any unrecognized lexeme here is a real bug; passing
    // the operand through silently is a safety net, not a fallback.
    return operand;
}

void IRGen::emitFpStepOne(VReg x, TypeInfo::ConstPointer type, bool increment) {
    bool isD = isDoubleType(type);
    int64_t oneBits = isD ? static_cast<int64_t>(0x3FF0000000000000LL) : static_cast<int64_t>(0x3F800000LL);
    VReg one = allocXmmFor(type);
    VReg g = allocGprWord();   // raw 1.0 bits, on their way to an XMM
    emit(Instr::mov_ri(g, oneBits));
    emit(Instr::movq_xr(one, g));
    freeGpr(g);
    emit(Instr::sse_rr(increment ? (isD ? Op::ADDSD_RR : Op::ADDSS_RR) : (isD ? Op::SUBSD_RR : Op::SUBSS_RR),
                       x, x, one));
    freeXmm(one);
}

// ++/-- on an lvalue. The suffix form yields the value before the step, the prefix form the
// value after it. A pointer op (++@ / @++) steps by the element size.
VReg IRGen::genIncDec(const Node& expr) {
    bool returnOld = expr.kind == NodeKind::SUFFIX_INC_DEC;
    if (!returnOld && expr.kind != NodeKind::PREFIX_INC_DEC) {
        throw std::runtime_error("genIncDec: not an increment/decrement node");
    }
    ISymbol op = expr.incDec.op;
    const Node& operand = *expr.incDec.operand;
    TypeInfo::ConstPointer type = expr.incDec.inferredType;
    bool isIncrement = sym::isIncrementOp(op);
    bool isPointerOp = sym::isPointerIncDecOp(op);

    int64_t delta = 1;
    if (isPointerOp && type && type->kind == TypeInfo::Kind::POINTER) {
        delta = static_cast<int64_t>(type->base->size);
    }
    // `++p` on a T* steps the value p points at (the checker typed it as T); `++@p` steps p.
    TypeInfo::ConstPointer operandType = exprInferredType(operand, types_);
    const bool throughPointer = !isPointerOp && operandType && operandType->unwrap()->isPointer();
    auto operandAddr = [&]() {
        return throughPointer ? emitAutoDerefTargetPtr(operand) : genLValueAddr(operand);
    };

    // Float/double ++/--: add/sub 1.0 in XMM (ADDSD/SUBSD). The integer path
    // below would add 1 to the FP bit pattern. Pointer ops keep the int path.
    if (!isPointerOp && type && types_.isFloatingPoint(type)) {
        bool isD = isDoubleType(type);
        auto copyXmm = [&](VReg dst, VReg src) {
            emit(isD ? Instr::movsd_rr(dst, src) : Instr::movss_rr(dst, src));
        };

        if (operand.kind == NodeKind::IDENTIFIER && !throughPointer) {
            auto lookup = requireVarOrGlobal(operand.identifier.name);
            // Copy the current value out if it is the result, then bump the variable's
            // value and write it back: in place for a register home.
            VarInfo& info = lookup.binding();
            VReg cur = readValue(info);
            VReg oldX = NO_REG;
            if (returnOld) { oldX = allocXmmFor(type); copyXmm(oldX, cur); }
            emitFpStepOne(cur, type, isIncrement);
            writeValue(info, cur);
            return returnOld ? oldX : cur;
        }

        // other lvalue kinds (index / member / deref, or the value a pointer points at)
        VReg addr = operandAddr();
        VReg loaded = allocXmmFor(type);
        emit(isD ? Instr::movsd_rm(loaded, addr, 0) : Instr::movss_rm(loaded, addr, 0));
        VReg stepped = loaded;
        if (returnOld) { stepped = allocXmmFor(type); copyXmm(stepped, loaded); }
        emitFpStepOne(stepped, type, isIncrement);
        emit(isD ? Instr::movsd_mr(addr, 0, stepped) : Instr::movss_mr(addr, 0, stepped));
        if (returnOld) freeXmm(stepped);
        freeGpr(addr);
        return loaded;
    }

    auto emitStep = [&](VReg r) {
        Instruction incdec = isIncrement ? Instr::add_ri(r, r, delta) : Instr::sub_ri(r, r, delta);
        applySizedTrunc(incdec, type);
        emit(incdec);
    };

    if (operand.kind == NodeKind::IDENTIFIER && !throughPointer) {
        auto lookup = requireVarOrGlobal(operand.identifier.name);

        // A register home is bumped in place (readValue hands out the variable's own
        // register, and writing it back is nothing); a slot or a global is loaded and
        // stored. The suffix form saves the original first.
        VarInfo& info = lookup.binding();
        VReg cur = readValue(info);
        VReg originalReg = NO_REG;
        if (returnOld) {
            originalReg = allocGprFor(info.type);
            emit(Instr::mov_rr(originalReg, cur));
        }
        emitStep(cur);
        writeValue(info, cur);
        return returnOld ? originalReg : cur;
    }

    // For other lvalues (array index, member access, dereference, the value a pointer points
    // at), use address
    VReg addrReg = operandAddr();
    size_t size = type ? std::min(type->size, size_t(8)) : 8;

    VReg loaded = allocGprFor(type);
    emitLoad(loaded, addrReg, 0, static_cast<uint8_t>(size), false);
    VReg stepped = loaded;
    if (returnOld) {
        stepped = allocGprFor(type);
        emit(Instr::mov_rr(stepped, loaded));
    }
    emitStep(stepped);

    emitStore(addrReg, 0, stepped, static_cast<uint8_t>(size));
    freeGpr(addrReg);
    if (returnOld) freeGpr(stepped);
    return loaded;
}

// Float to Int conversions (srcReg is an XMM; the result is a GPR).
VReg IRGen::genCastFloatToInt(VReg srcReg, TypeInfo::ConstPointer srcType, TypeInfo::ConstPointer targetType) {
    // Pick the r64 or r32 dest variant based on the target integer
    // width. Target <= 4 bytes (int / u32 / char / bool / i8..i32)
    // uses the r32 CVT (5 bytes for CVTTSS2SI, matching the size-4
    // r32 dest form). Wider targets (size_t / i64 / u64) use r64
    // (6 bytes with REX.W). The r32 form auto-zero-extends the
    // upper 32 into the full r64 so any subsequent MOVSXD in the
    // return-extension path still produces the correct sign-
    // extended value for narrow signed types.
    const bool r32 = (targetType->size <= 4);
    // srcReg is XMM, need to convert to GPR. The class is the CVT's OWN
    // dest width, not targetType's: for a narrow target (i8/i16) the r32
    // CVT still writes 4 signed bytes and the caller truncates afterwards,
    // so claiming 1 or 2 here would spill away bits that are still read.
    VReg dstReg = allocGprWidth(r32 ? 4 : 8, /*isSigned=*/true);
    if (srcType->size == 8) {
        Instruction cvt{r32 ? Op::CVTTSD2SI_R32_RR : Op::CVTTSD2SI_RR};
        cvt.rd = dstReg; cvt.rs1 = srcReg;
        cvt.size = r32 ? 4 : 8;
        emit(cvt);
    } else {
        Instruction cvt{r32 ? Op::CVTTSS2SI_R32_RR : Op::CVTTSS2SI_RR};
        cvt.rd = dstReg; cvt.rs1 = srcReg;
        cvt.size = r32 ? 4 : 8;
        emit(cvt);
    }

    freeXmm(srcReg);

    // CVTSS2SI/CVTSD2SI produce a signed result at the picked width.
    // No masking needed. For explicit narrow types (i8, i16), the
    // caller handles truncation.
    return dstReg;
}

// Int to Float conversions (srcReg is a GPR; the result is an XMM).
VReg IRGen::genCastIntToFloat(VReg srcReg, TypeInfo::ConstPointer srcType, TypeInfo::ConstPointer targetType) {
    // Fast path : SIGNED int32 source can use the r32 CVT variant
    // (`cvtsi2ss xmm, r32`), which reads the source's low 32 bits as
    // signed int32 with no REX.W. That skips the MOVSXD that
    // emitCallReturnExtension would emit to widen the value to i64
    // for the r64 CVT to read correctly -- one instruction and the
    // sign-extend branch diamond disappear from math_fast.log_f's
    // `float(i32(e_int))`.
    //
    // NOT safe for unsigned u32 with value >= 2^31 (r32 CVT reads the
    // high bit as a sign bit) ; those keep the r64 path with the zero-
    // extension. Also not safe for sub-32-bit sources : those need
    // canonicalisation to at least 32 bits first, and the current
    // 64-bit path is fine there (small win, not worth the risk).
    const bool useR32 = srcType->size == 4 && types_.isSigned(srcType);
    if (!useR32) {
        // Canonicalize narrow integer source to a full 64-bit register
        // before CVTSI2SS/CVTSI2SD reads it. The r64 CVTs read their
        // GPR operand at 64-bit width ; a narrow value living in only
        // the low N bits would convert with whatever the high bits
        // happened to be (zero for u32 / sized arith results, garbage
        // for i32 in zero-extended form). Sign-extend signed narrow
        // sources, zero-extend unsigned.
        emitCallReturnExtension(srcReg, srcType);
    }

    // srcReg is GPR, need to convert to XMM
    VReg dstReg = allocXmmFor(targetType);

    if (useR32) {
        if (targetType->size == 8) emit(Instr::cvtsi2sd_r32(dstReg, srcReg));
        else                       emit(Instr::cvtsi2ss_r32(dstReg, srcReg));
    } else if (targetType->size == 8) {
        emit(Instr::cvtsi2sd(dstReg, srcReg));
    } else {
        emit(Instr::cvtsi2ss(dstReg, srcReg));
    }

    freeGpr(srcReg);
    return dstReg;
}

// Float to Float conversions (double <-> float).
VReg IRGen::genCastFloatToFloat(VReg srcReg, TypeInfo::ConstPointer srcType, TypeInfo::ConstPointer targetType) {
    VReg dstReg = allocXmmFor(targetType);

    if (srcType->size == 8 && targetType->size == 4) {
        // double to float: cvtsd2ss
        emit(Instr::cvtsd2ss(dstReg, srcReg));
    } else if (srcType->size == 4 && targetType->size == 8) {
        // float to double: cvtss2sd
        emit(Instr::cvtss2sd(dstReg, srcReg));
    } else {
        // Same size, just move
        emit(Instr::movsd_rr(dstReg, srcReg));
    }

    freeXmm(srcReg);
    return dstReg;
}

// Int to Int conversions (widening/narrowing/reinterpret).
// The value form (coerce-widen-value) or in place; see applyAutoDeref's widening for why the value
// form exists. A narrow value only occupies its low bytes (a call's result, a sub-register op), so
// any wider read needs this.
VReg IRGen::widenFromSource(VReg srcReg, TypeInfo::ConstPointer srcType) {
    static const bool valueForm = kCoerceWidenValue.asBool();
    if (valueForm) return emitWidenedValue(srcReg, srcType);
    emitCallReturnExtension(srcReg, srcType);
    return srcReg;
}

VReg IRGen::genCastIntToInt(VReg srcReg, TypeInfo::ConstPointer srcType, TypeInfo::ConstPointer targetType) {
    bool srcSigned = types_.isSigned(srcType);
    bool tgtSigned = types_.isSigned(targetType);

    // Same-size, same signedness -- no codegen.
    if (targetType->size == srcType->size && srcSigned == tgtSigned) {
        return srcReg;
    }

    // Same-signedness widening from a narrow source. The slot only
    // holds the low N bits of the source value (sized arith leaves
    // high bits undefined / zero from initialization), so widening
    // the read to a larger consumer requires an explicit MOVSX /
    // MOVZX. emitCallReturnExtension picks the right op for the
    // source type's width and signedness.
    if (targetType->size > srcType->size && srcSigned == tgtSigned) {
        return widenFromSource(srcReg, srcType);
    }

    // Widening from a narrower UNSIGNED source to a signed target
    // (e.g. int(u8), int(u8_array[i]), size_t(u16_field)). The
    // generic cross-signedness path below emits a runtime sign-bit
    // test on the low (target.size * 8) bits of the masked value,
    // but for unsigned sources narrower than the target the source
    // value occupies only bits [0, source.size*8), strictly below
    // the target sign bit at (target.size*8 - 1) -- so the branch
    // is unconditionally not-taken. Emit MOVZX directly via the
    // existing helper.
    if (targetType->size > srcType->size && !srcSigned) {
        return widenFromSource(srcReg, srcType);
    }

    // Same-size or widening with different signedness, OR any narrowing.
    // C++20 (P0907) mandates two's-complement, so a cross-signedness
    // cast preserves the bit pattern at the low N bytes; the high
    // (64-N) bits of the slot must be re-extended per the *target*
    // type's signedness so subsequent reads (return slot, widening
    // assign, etc.) interpret the value correctly.
    //
    // Concrete cases this catches:
    //   - u32(0xFFFFFFFF) -> int  must sign-extend to -1
    //     (srcReg as-is holds 0x00000000_FFFFFFFF, read as 4294967295)
    //   - u8(0xFF) -> i8         must sign-extend to -1
    //   - i8(-1) -> u32          must zero-extend to 0xFFFFFFFF
    //     (srcReg as-is holds 0xFFFFFFFF_FFFFFFFF, would read >4G)

    // Cross-signedness to a 64-bit target (e.g. int -> size_t, i32 -> u64, i64 -> u64). Two's
    // complement makes the 64-bit pattern of the source's value the answer, so a 64-bit source is
    // reinterpreted as it is. A narrower one is extended by its own sign first: its register holds
    // only its low bytes (a call's int result sits zero-extended, so `size_t(get())` of a -1 read
    // 0x00000000FFFFFFFF under the JIT).
    if (targetType->size >= 8) {
        return widenFromSource(srcReg, srcType);
    }

    // A narrower source into a target under 64 bits of the other signedness (`u32(c)` of a char,
    // `u16(i8v)`): the same, extended by its own sign first, because the canonicalisation below
    // reads the TARGET's width of the register and an 8-bit add leaves bits 8 and up unset.
    // Without it `u32(c)` of a char 100 + 100 read 0x000000C8 under the JIT, not 0xFFFFFFC8.
    if (targetType->size > srcType->size) {
        srcReg = widenFromSource(srcReg, srcType);
    }

    // Narrowing or narrow-target cross-signedness. Canonicalise the
    // value to full 64-bit representation via a single MOVX_RR : the
    // encoder emits `movzx r64, r{8,16,32}` for unsigned targets,
    // `movsx / movsxd r64, r{8,16,32}` for signed targets. That
    // subsumes both the low-N mask AND the sign extension in one op,
    // where a branch diamond (test + je/jmp/or + labels) plus a mask
    // constant load is 5+ instructions. Hits every `int(u32)` /
    // `i32(u8)` / narrowing cast.
    //
    // 32-bit signed target uses MOVSXD ; 8/16-bit uses MOVSX/MOVZX.
    // The MOVX_RR encoding is picked by (size, FLAG_SIGNED) from its
    // BY_SIZE_SIGNED table cell, same as emitCallReturnExtension above.
    // INTO A FRESH VALUE, never back into the operand. This is the one
    // conversion in this function that CHANGES the number, so writing the
    // result over `srcReg` destroys the source wherever it is still live
    // afterwards. The widening paths above are in-place for exactly the
    // opposite reason -- a widened value is numerically the same, so
    // overwriting the slot preserves it. In place, every narrowing cast
    // whose operand outlives it would be miscompiled:
    //
    //     int t = -1234567;
    //     int u = u8(t);        // `movx rax, al` in place clobbers t
    //     return t + u;         // 242, not -1234446
    // The fresh value is the TARGET type's, so it takes the target's class, not the source's
    // (allocGprLike is for the same value): `u8(c)` of a char holds a zero-extended byte, and
    // with the char's signed class a spill around a clobber reloaded it sign-extended.
    VReg dstReg = allocGprFor(targetType);
    Instruction ext;
    ext.op = Op::MOVX_RR;
    ext.rd = dstReg;
    ext.rs1 = srcReg;
    ext.size = static_cast<uint8_t>(targetType->size);
    if (types_.isSigned(targetType)) ext.setFlag(FLAG_SIGNED);
    emit(ext);
    return dstReg;
}

VReg IRGen::genCastExpr(const Node& expr) {
    assert(expr.kind == NodeKind::CAST_EXPR);

    const auto& cast = expr.castExpr;
    TypeInfo::ConstPointer targetType = cast.targetType;
    TypeInfo::ConstPointer operandType = getExprType(*cast.operand);
    TypeInfo::ConstPointer srcType = operandType;
    assert(srcType && targetType);
    // A payload-less enum is its tag integer (the checker's rule), so it converts as that
    // integer: the tag type it is declared with, u8 when it declares none (ch03).
    if (srcType->isEnum() && !srcType->hasPayload()) {
        srcType = srcType->tagType() ? srcType->tagType() : types_.builtins().t_u8;
    }

    assert((types_.isNumeric(srcType) && types_.isNumeric(targetType)) ||
           (srcType->isPointer() && targetType->isPointer()) ||
           (srcType->isPointer() && targetType->isFunctionPtr()) ||
           (srcType->isPointer() && types_.isIntegral(targetType)));

    // An FP constant cast to FP is that constant: `float(-1.0)` rounds at compile time.
    double fpLit = 0;
    if (types_.isFloatingPoint(targetType) && foldFpLiteral(*cast.operand, fpLit))
        return emitFpConst(targetType, fpLit);

    // Generate the operand
    VReg srcReg = genExpr(*cast.operand, operandType, NO_REG);

    // ADDRESS -> FOREIGN FUNCTION POINTER. The one cast that is not a
    // reinterpretation: it BINDS.
    //
    // The dispatch slot is reserved HERE, at compile time, because it cannot be
    // reserved later -- the table is sized from numFuncIds() and its base is
    // baked into every emitted CALL_INDIRECT, so a funcId minted at run time
    // would have nowhere to live. That is why this is in the compiler and not
    // a library function.
    if (srcType->isPointer() && targetType->isFunctionPtr()) {
        return genForeignPtrBind(*targetType, srcReg);
    }

    // Same type - no conversion needed
    if (srcType == targetType) {
        return srcReg;
    }

    // Pointer-to-pointer cast: no-op (same register, different type)
    if (srcType->isPointer() && targetType->isPointer()) {
        return srcReg;
    }

    // Pointer-to-integer: also a no-op. The type checker has already refused
    // any target narrower than a pointer, so the value is the same 64 bits in
    // the same GPR and only its TYPE changes -- no MOVZX/MOVSX, nothing to
    // extend or truncate.
    if (srcType->isPointer() && types_.isIntegral(targetType)) {
        return srcReg;
    }

    // =========================================================================
    // Float to Int conversions
    // =========================================================================
    if (types_.isFloatingPoint(srcType) && types_.isIntegral(targetType)) {
        return genCastFloatToInt(srcReg, srcType, targetType);
    }

    // =========================================================================
    // Int to Float conversions
    // =========================================================================
    if (types_.isIntegral(srcType) && types_.isFloatingPoint(targetType)) {
        return genCastIntToFloat(srcReg, srcType, targetType);
    }

    // =========================================================================
    // Float to Float conversions (double <-> float)
    // =========================================================================
    if (types_.isFloatingPoint(srcType) && types_.isFloatingPoint(targetType)) {
        return genCastFloatToFloat(srcReg, srcType, targetType);
    }

    // =========================================================================
    // Int to Int conversions (widening/narrowing/reinterpret)
    // =========================================================================
    if (types_.isIntegral(srcType) && types_.isIntegral(targetType)) {
        return genCastIntToInt(srcReg, srcType, targetType);
    }

    throw std::runtime_error("IRGen: Unsupported cast types");
}

// `T()` at a scalar T: its zero, in the register class the type lives in.
VReg IRGen::genZeroValue(TypeInfo::ConstPointer type) {
    if (!types_.hasScalarZero(type))
        throw std::runtime_error(std::string("IRGen: no zero value for '") + type->name.c_str()
                                 + "()' -- the checker admits only scalars here");
    if (types_.isFloatingPoint(type)) return emitFpConstBits(type->unwrap(), 0);
    VReg rd = type->unwrap()->isPointer() ? allocGprWord() : allocGprFor(type->unwrap());
    emit(Instr::mov_ri(rd, 0));
    return rd;
}

// Explicit constructor call: Type(args...)
VReg IRGen::genConstructorCall(const Node& expr, const Dest& dest, int32_t& owned) {
    owned = INT32_MIN;
    const auto& call = expr.call;
    auto structType = expr.constructedType();
    auto* ctor = call.resolvedCallable;

    // A constructor is an ordinary function returning its type, so it takes the same
    // inline decision as any other call.
    {
        std::vector<const Node*> argPtrs;
        for (auto& a : call.args) argPtrs.push_back(a.get());
        if (canExpandInline(ctor, siteArgsOf(ctor, argPtrs)))
            return genInlineExpansion(ctor, argPtrs, dest, owned);
    }

    // If the caller gave a destination (a var-decl NRVO target, a block-expr's
    // value slot, a return NRVO), construct DIRECTLY there rather than into a
    // fresh temp -- mirrors prepareCallResult for regular calls, which returns
    // the destination as the result. Only for size > 8: that is the by-address
    // convention a destination uses (a <= 8 result
    // is returned by value below, so it keeps its own slot + load). Without
    // this, a ctor appearing as a block-expr trailing value (`POD d = { stmt;
    // POD(...) };`) would build into a throwaway temp and the binding read
    // garbage, because a non-CALL var-decl init never reaches genVarDecl's
    // ctor path.
    bool builtInCallerDest = false;
    int32_t structOffset = INT32_MIN;
    VReg selfReg = acquireValueSlot(structType, dest, builtInCallerDest, structOffset);
    emitInlineZero(selfReg, structType->size);

    // Evaluate user args. The new-form ctor signature is `[T, ...args]`,
    // so user arg types live at signature[1..].
    VRegArgs userArgs;
    std::vector<TypeInfo::ConstPointer> userArgTypes;
    for (size_t i = 0; i < call.args.size(); ++i) {
        TypeInfo::ConstPointer paramType = ctor->signature[i + 1];
        userArgs.push_back(genParamArgument(*call.args[i], paramType, ctor, i, false));
        userArgTypes.push_back(paramType);
    }

    emitCtorToAddr(selfReg, ctor, userArgs, userArgTypes, structType);
    for (VReg arg : userArgs) freeGpr(arg);

    // Our slot is the value's owned slot, so the consumer can emit CONSUME_SLOT after
    // taking ownership -- matches the genStructLiteral tail. (`hc = HolderCtor(string("x"))`
    // must consume the HolderCtor temp, not the nested string's.)
    if (!builtInCallerDest && types_.needsCleanup(structType)) {
        owned = structOffset;
    }

    // genExpr return convention: size <= 8 -> value in register,
    // size > 8 -> address. For small types load the value from the
    // slot we just constructed into so callers like storeToLValue
    // (which emitStore the register directly) and arg-passing
    // (which expect the value in the parameter register) get what
    // they expect instead of the slot's address.
    // constructedType is always a struct (both parser sites that build a ctor
    // call require Kind::STRUCT), so this is the size test by another name.
    if (!structType->isAddressCarried()) {
        VReg valueReg = allocGprFor(structType);
        emitLoad(valueReg, selfReg, 0,
                 static_cast<uint8_t>(structType->size), false);
        freeGpr(selfReg);
        return valueReg;
    }

    return selfReg;
}

// A call through an identifier that lowers to something other than a plain CALL:
// comptime intrinsics, destroy, actor send / receive, a constant-size memcpy / memset,
// the enum tag check, runtime intrinsics, and inline expansion.
bool IRGen::tryGenIdentifierCall(const Node& expr, VReg& out, const Dest& dest, int32_t& owned) {
    owned = INT32_MIN;
    const auto& call = expr.call;
    ISymbol name = call.callee->identifier.name;

    // Compile-time type intrinsics via table lookup
    if (std::optional<ComptimeValue> cv = evalComptimeIntrinsic(expr)) {
        const ComptimeValue& val = *cv;
        // A STRING result goes through the rodata path a string literal
        // uses, NOT mov_ri. Baking a `char*` as an immediate would put a
        // host address in the IR, and that address is then serialized
        // into the .pmod -- correct only in the process that folded it.
        // rodata_addr stores an offset, which round-trips.
        if (val.isStr) {
            out = genStringLiteral(val.s);
            return true;
        }
        // Integer results (sizeof<T>, a trait bit, ...) carry no type;
        // take the whole word.
        VReg rd = allocGprWord();
        emit(Instr::mov_ri(rd, val.i));
        out = rd;
        return true;
    }

    if (CallableRegistry::isBitCastCall(expr)) {
        out = genBitCast(expr);
        return true;
    }

    // Handle destroy(T* ptr) -- calls destructor on pointed-to value
    if (name == ISYM("destroy") && call.args.size() == 1) {
        TypeInfo::ConstPointer argType = getExprType(*call.args[0]);
        if (argType && argType->isPointer()) {
            VReg addrReg = genExpr(*call.args[0], nullptr, NO_REG);
            TypeInfo::ConstPointer baseType = argType->base;
            emitFieldOp(addrReg, 0, baseType, FieldOp::DESTROY);
            freeGpr(addrReg);
            out = NO_REG;
            return true;
        }
    }

    // Handle actor send -- type-aware message passing.
    // Fires for either the legacy builtins().actor_send target OR a
    // per-actor `send(actor<X>*, M)` callable resolved by normal overload
    // matching against the entries registerActorIntrinsics installs. The
    // per-actor callable carries no interpreter handler -- IRGen rewrites
    // it to a CALL into __actor_send (genActorSend).
    bool isActorSend = false;
    if (call.resolvedCallable && call.args.size() == 2) {
        if (call.resolvedCallable == callables_.builtins().actor_send) {
            isActorSend = true;
        } else if (call.resolvedCallable->name == ISYM("send")) {
            // First param of the resolved callable is actor<X>* iff this
            // is the per-actor send. signature[0] = return, [1+] = params.
            const auto& sig = call.resolvedCallable->signature;
            if (sig.size() >= 2 && sig[1] && sig[1]->isPointer() &&
                sig[1]->base && sig[1]->base->isActor()) {
                isActorSend = true;
            }
        }
    }
    if (isActorSend) {
        out = genActorSend(expr);
        return true;
    }

    if (tryGenConstMemOp(expr)) {
        out = NO_REG;   // both return void
        return true;
    }
    if (tryGenActorReceive(expr, out, owned)) return true;

    // Handle __enum_tag_check - internal intrinsic used by try_get desugaring
    // __enum_tag_check(enumObj, "VariantName") -> bool
    if (name == ISYM("__enum_tag_check")) {
        out = genEnumTagCheck(call.args);
        return true;
    }

    // TypeChecker resolves calls via CallableRegistry and sets resolvedCallable
    // Route intrinsics to genIntrinsic; user functions/externs are genCall's
    if (call.resolvedCallable && call.resolvedCallable->kind == CallableInfo::ImplKind::INTRINSIC) {
        // Special case for recv(): use expression's inferred type, not __coro_recv's i64 return type
        ISymbol intrinsicName = call.resolvedCallable->name;
        if ((intrinsicName == ISYM("recv") || intrinsicName == ISYM("__coro_recv")) && call.args.empty()) {
            TypeInfo::ConstPointer actualReturnType = getExprType(expr);
            out = genRecvIntrinsic(actualReturnType, owned);
            return true;
        }
        out = genIntrinsic(call.resolvedCallable, call.args);
        return true;
    }

    // Inline expansion: expand body at call site instead of emitting CALL
    if (call.resolvedCallable) {
        std::vector<const Node*> argPtrs;
        // operator() / operator[]: callee is the first argument
        if (call.resolvedCallable->isOperator() &&
            call.resolvedCallable->fixity == Fixity::INDEX) {
            argPtrs.push_back(call.callee.get());
        }
        for (auto& a : call.args) argPtrs.push_back(a.get());
        if (&expr != treTailSelfCall_ &&
            canExpandInline(call.resolvedCallable, siteArgsOf(call.resolvedCallable, argPtrs))) {
            out = genInlineExpansion(call.resolvedCallable, argPtrs, dest, owned);
            return true;
        }
    }
    return false;
}

VReg IRGen::genActorSend(const Node& expr) {
    const auto& call = expr.call;
    // The handle, loaded through when the argument is a slot holding it (a umap iteration's
    // binding), as alive/kill/wait take theirs.
    VReg handleReg = genActorHandleArg(*call.args[0]);
    // Use the formal parameter type from the resolved callable rather
    // than the expression type. The argument may need a converting
    // ctor (e.g. char* literal into a `receives string` actor) -- the
    // expression type is char*, but the message slot the receiver
    // sees is string. Dispatching on argType would skip the size>8
    // marshalling and ownership-transfer paths and pass a raw rodata
    // pointer that the receiver later treats as a string handle.
    // sig = [retType, actor*, M], so M is at index 2.
    const auto& callSig = call.resolvedCallable->signature;
    auto msgType = (callSig.size() >= 3) ? callSig[2] : getExprType(*call.args[1]);
    auto& b = types_.builtins();
    const SentMessage msg = genSentMessage(*call.args[1], msgType, "send");
    VRegArgs argRegs = {handleReg, msg.word, msg.dropFn, msg.boxed};
    std::vector<TypeInfo::ConstPointer> argTypes = {b.t_i64, b.t_i64, b.t_byte_ptr, b.t_i64};
    VReg dummyResult = allocGprWord();   // __actor_send returns nothing
    emit(Instr::call(callables_.builtins().actor_send, argRegs, std::move(argTypes), dummyResult, false, 0, nullptr));
    freeGpr(handleReg);
    freeGpr(msg.word);
    freeGpr(msg.dropFn);
    freeGpr(msg.boxed);
    freeGpr(dummyResult);
    return NO_REG;
}

IRGen::SentMessage IRGen::genSentMessage(const Node& arg, TypeInfo::ConstPointer type, const char* use) {
    SentMessage out;
    const bool boxed = type && type->returnByAddress();
    if (boxed) {
        // Over 8 bytes the word carries an address, and the message must outlive this statement
        // (the receiver takes it later): a heap cell, moved into (the checker marks a named
        // owning source moved), which the receiver empties and frees.
        out.word = moveIntoHeapCell(arg, type);
    } else if (type && types_.isFloatingPoint(type)) {
        // A float or a double: its bits in the word.
        VReg xmmReg = genExpr(arg, type, NO_REG);
        out.word = allocGprWord();   // raw FP bits carried as an int64 message
        if (isFloatType(type)) {
            emit(Instr::movd_rx(out.word, xmmReg));
        } else {
            emit(Instr::movq_rx(out.word, xmmReg));
        }
        freeXmm(xmmReg);
    } else if (type && types_.needsCleanup(type)) {
        // Any OWNING value of <= 8 bytes -- a handle (Array<T>, ...) or an owning buffer
        // (int[]<1>) -- MOVES as its bytes in the word: the source is zeroed and its slot
        // consumed, so the sender and the receiver never both hold it.
        out.word = takeOwnedWord(arg, type);
    } else if (type && type->isBuffer()) {
        // A buffer of <= 8 bytes travels as its BYTES (the receiver copies `size` of them into
        // a slot of its own); its value is its address, which would alias the sender's storage.
        VReg bufAddr = genExpr(arg, type, NO_REG);
        out.word = allocGprWord();
        emitLoad(out.word, bufAddr, 0, static_cast<uint8_t>(type->size), false);
        freeGpr(bufAddr);
    } else {
        out.word = genExpr(arg, type, NO_REG);
    }
    out.dropFn = emitHelperAddr(runtimeDropFn(type, use));
    out.boxed = allocGprFor(types_.builtins().t_i64);
    emit(Instr::mov_ri(out.boxed, boxed ? 1 : 0));
    return out;
}

// memcpy(dst, src, N) / memset(dst, 0, N) with a COMPILE-TIME N lower to
// the inline copy/zero tiers instead of a call.
//
// As for the aggregate copies IRGen generates itself (emitInlineCopy /
// emitInlineZero pick a MEM_COPY / MEM_ZERO tier by size and fall back to a
// real call only for large regions). Otherwise a memcpy WRITTEN IN PHORM
// SOURCE is an ordinary intrinsic CALL, and modules that move a handful of
// bytes at a time pay full call overhead for it: `memory`'s swap<T> is
// THREE of them, and array / string / umap / omap all spell memcpy with a
// sizeof<T>() constant.
//
// Only a constant size folds: a runtime length has no tier to pick and
// has to stay a call. memset additionally requires a ZERO fill, because
// MEM_ZERO is zero-specialized -- it breaks its scratch dependency with
// an xor idiom rather than broadcasting a fill byte.
bool IRGen::tryGenConstMemOp(const Node& expr) {
    const auto& call = expr.call;
    if (!call.resolvedCallable || call.args.size() != 3) return false;
    const bool isCopy = (call.resolvedCallable == callables_.builtins().mem_copy);
    const bool isSet  = (call.resolvedCallable == callables_.builtins().mem_set);
    int64_t nbytes = 0;
    if (!(isCopy || isSet) ||
        !tryFoldConstantInt(call.args[2].get(), &nbytes) || nbytes <= 0) return false;
    int64_t fill = 0;
    const bool zeroFill =
        isSet && tryFoldConstantInt(call.args[1].get(), &fill) && fill == 0;
    if (!isCopy && !zeroFill) return false;
    VReg dstReg = genExpr(*call.args[0], nullptr, NO_REG);
    if (isCopy) {
        VReg srcReg = genExpr(*call.args[1], nullptr, NO_REG);
        emitInlineCopyBytes(dstReg, srcReg, static_cast<size_t>(nbytes));
        freeGpr(srcReg);
    } else {
        emitInlineZero(dstReg, static_cast<size_t>(nbytes));
    }
    freeGpr(dstReg);
    return true;
}

// Per-actor receive lowering. Two shapes registered by
// registerActorIntrinsics, distinguished by signature length:
//   sig=[M, void]              receive() -> M           (untimed)
//   sig=[bool, M*, i64]        receive(M*, i64) -> bool (timed)
bool IRGen::tryGenActorReceive(const Node& expr, VReg& out, int32_t& owned) {
    const auto& call = expr.call;
    bool isActorReceiveUntimed = false;
    bool isActorReceiveTimed = false;
    if (call.resolvedCallable &&
        call.resolvedCallable->name == ISYM("receive")) {
        const auto& sig = call.resolvedCallable->signature;
        auto& b = types_.builtins();
        if (sig.size() == 2 && sig[0] && sig[1] == b.t_void &&
            call.args.size() == 0) {
            isActorReceiveUntimed = true;
        } else if (sig.size() == 3 && sig[1] && sig[1]->isPointer() &&
                    sig[1]->base && !sig[1]->base->isActor() &&
                    sig[2] && types_.isIntegral(sig[2]) &&
                    call.args.size() == 2) {
            isActorReceiveTimed = true;
        }
    }
    if (isActorReceiveUntimed) {
        TypeInfo::ConstPointer messageType =
            call.resolvedCallable->signature[0];
        // The runtime hands back the message word as sent; the result is an OWNED
        // temporary exactly like a coroutine recv()'s, so a discarded receive()
        // drops its message.
        VReg wordReg = allocGprWord();
        emit(Instr::call(callables_.builtins().actor_receive, {}, {},
                         wordReg, false, 0, nullptr));
        out = takeReceivedWord(wordReg, messageType, owned);
        return true;
    }
    if (!isActorReceiveTimed) return false;
    auto& b = types_.builtins();
    TypeInfo::ConstPointer messageType =
        call.resolvedCallable->signature[1]->base;
    VReg outReg = genExpr(*call.args[0], nullptr, NO_REG);
    VReg timeoutReg = genExpr(*call.args[1], nullptr, NO_REG);
    const int32_t wordSlot = allocStack(8, 8);
    VReg wordAddr = allocGprWord();
    emitFrameAddr(wordAddr, wordSlot);
    VReg resultReg = allocGprFor(b.t_bool);
    emit(Instr::call(callables_.builtins().actor_receive_tmo,
                     {wordAddr, timeoutReg},
                     {b.t_byte_ptr, b.t_i64},
                     resultReg, false, 0, nullptr));
    freeGpr(timeoutReg);
    freeGpr(wordAddr);
    // `*out` is a live value the caller owns: on a timeout it is untouched,
    // and only a delivered message replaces it (dropping the old value).
    emit(Instr::cmp_ri(resultReg, 0));
    BasicBlock* gotBlock = createBlock(ISYM("recv_got"));
    BasicBlock* doneBlock = createBlock(ISYM("recv_done"));
    BasicBlock* prevBlock = currentBlock_;
    emit(Instr::jne(gotBlock));
    emit(Instr::jmp(doneBlock));
    addSuccessor(prevBlock, gotBlock);
    addSuccessor(prevBlock, doneBlock);
    setCurrentBlock(gotBlock);
    VReg wordReg = allocGprWord();
    emitLoad(wordReg, physGpr(x64::RBP), wordSlot, 8, false);
    storeReceivedWord(outReg, wordReg, messageType);
    emit(Instr::jmp(doneBlock));
    addSuccessor(gotBlock, doneBlock);
    setCurrentBlock(doneBlock);
    freeGpr(outReg);
    out = resultReg;
    return true;
}

// operator() -- callee is a struct, resolved to an INDEX operator. Emitted as a direct
// call to the operator, with the callee as first arg.
VReg IRGen::genIndexOperatorCall(const Node& expr, const Dest& dest, int32_t& owned) {
    const auto& call = expr.call;
    const CallableInfo* resolved = call.resolvedCallable;
    TypeInfo::ConstPointer selfExpected = resolved->signature[1];
    VReg selfReg = genParamArgument(*call.callee, selfExpected, resolved, 0, false);

    VRegArgs args = {selfReg};
    std::vector<TypeInfo::ConstPointer> argTypes = {selfExpected};

    for (size_t i = 0; i < call.args.size(); ++i) {
        TypeInfo::ConstPointer paramType = resolved->signature[i + 2];
        args.push_back(genParamArgument(*call.args[i], paramType, resolved, i + 1, false));
        argTypes.push_back(paramType);
    }

    TypeInfo::ConstPointer returnType = resolved->returnType();
    bool resultIsFP;
    VReg rd = emitCallReturning(resolved, args, argTypes, returnType, 0, resultIsFP, dest, owned);

    for (auto r : args) freeGpr(r);
    return rd;
}

const std::vector<TypeInfo::ConstPointer>& IRGen::validateCallSignature(
        const Node& expr, TypeInfo::ConstPointer& calleeType) {
    const auto& call = expr.call;
    if (!calleeType || !types_.isCallable(calleeType)) {
        // Where, and what: an internal error naming no call is one nobody can find.
        const Node& callee = *call.callee;
        std::string what = callee.kind == NodeKind::IDENTIFIER ? std::string("'") + callee.identifier.name.c_str() + "'"
                                                               : std::string("a callee of node kind ") + std::to_string(static_cast<int>(callee.kind));
        throw std::runtime_error("IRGen::genCall: callee " + what + " (of type '" +
                                 (calleeType ? std::string(calleeType->name.c_str()) : std::string("none")) +
                                 "') is not a callable type, at line " + std::to_string(expr.line) + " in '" +
                                 (currentFunc_ ? std::string(currentFunc_->name.c_str()) : std::string("?")) + "'");
    }
    // Unwrap before reading the signature, for the same reason the type checker
    // does: `isCallable` looks THROUGH a const wrapper, so a `const closure(...)`
    // -- what a callable FIELD read through a const receiver yields -- arrives as
    // CONST_(CLOSURE) whose own `fields` is empty, and `signature[1]` read off the
    // wrapper would index an EMPTY vector.
    //
    // Thrown, not asserted: an assert is stripped under NDEBUG, and throwing reports
    // which invariant broke in every build.
    calleeType = calleeType->unwrap();
    const auto& signature = calleeType->fields.types;
    // signature[0] is return, signature[1..n] are params; t_void param means no args
    if (signature.size() < 2) {
        const CallableInfo* rc = call.resolvedCallable;
        throw std::runtime_error(
            "IRGen::genCall: callable '" + std::string(calleeType->name.c_str()) +
            "' has a " + std::to_string(signature.size()) +
            "-element signature, need >= 2 [returnType, firstParam]; callee=" +
            (call.callee && call.callee->kind == NodeKind::IDENTIFIER
                 ? std::string(call.callee->identifier.name.c_str()) : std::string("<expr>")) +
            " resolvedCallable=" +
            (rc ? std::string(rc->mangledName.c_str()) + " kind=" +
                      std::to_string(static_cast<int>(rc->kind)) + " sig=" +
                      std::to_string(rc->signature.size())
                : std::string("null")) +
            " in=" + (currentFunc_ ? currentFunc_->name.c_str() : "<none>"));
    }
    size_t expectedArgCount = signature.size() - 1;
    if (!signature[1]) {
        throw std::runtime_error(
            "IRGen::genCall: signature[1] is null -- use t_void for no-param functions");
    }
    if (expectedArgCount == 1 && signature[1]->name == sym::TYPE_VOID) {
        expectedArgCount = 0;
    }
    if (call.args.size() != expectedArgCount) {
        throw std::runtime_error(
            "IRGen::genCall: " + std::to_string(call.args.size()) + " argument(s) for a callable "
            "expecting " + std::to_string(expectedArgCount));
    }
    return signature;
}

// For indirect calls and closure calls, evaluate the callee FIRST and save to a fresh register
// This prevents the pointer from being clobbered during arg setup
void IRGen::genCalleePointers(const Node& expr, bool isDirectCall, bool isClosureCall,
                              VReg& funcPtrReg, VReg& envPtrReg) {
    const auto& call = expr.call;
    if (isClosureCall) {
        // Closure call: closure is a 24-byte heap struct { func_ptr, env_ptr, env_size }
        // accessed via thin pointer. If the callee is a pointer-to-closure (auto-ref
        // parameter), dereference first to get the actual thin pointer.
        VReg closureReg = genExpr(*call.callee, nullptr, NO_REG);
        auto rawCalleeType = getExprType(*call.callee);   // before unwrap(): may be a pointer
        if (rawCalleeType && rawCalleeType->isPointer() && rawCalleeType->base &&
            rawCalleeType->base->isCallable()) {
            VReg derefReg = allocGprWord();   // the closure's thin pointer
            emitLoad(derefReg, closureReg, 0, 8, false);
            closureReg = derefReg;
        }

        // Extract function pointer from closure+0
        funcPtrReg = allocGprWord();
        emitLoad(funcPtrReg, closureReg, 0, 8, false);

        // Extract environment pointer from closure+8
        envPtrReg = allocGprWord();
        emitLoad(envPtrReg, closureReg, 8, 8, false);

        // Don't free closureReg - might be in use elsewhere
    } else if (!isDirectCall) {
        VReg srcReg = genExpr(*call.callee, nullptr, NO_REG);
        funcPtrReg = allocGprWord();
        emit(Instr::mov_rr(funcPtrReg, srcReg));
        // Don't free srcReg - it might be a parameter register we're still using
    }
}

// Generate arguments into virtual registers and collect types
// For hasDestructor types, pass address (by-reference) unless calling extern
void IRGen::genCallArguments(const Node& expr,
                             const std::vector<TypeInfo::ConstPointer>& signature,
                             VRegArgs& argRegs,
                             std::vector<TypeInfo::ConstPointer>& argTypes) {
    const auto& call = expr.call;
    bool isExternCall = call.resolvedCallable && call.resolvedCallable->kind == CallableInfo::ImplKind::EXTERN;

    // The arguments get no destination: the call's own is genCall's argument, which
    // only prepareCallResult sees.
    if (call.args.empty()) {
        // For no-arg calls, use t_void sentinel (matches signature format)
        argTypes.push_back(types_.builtins().t_void);
    } else {
        for (size_t i = 0; i < call.args.size(); ++i) {
            const auto& arg = call.args[i];
            TypeInfo::ConstPointer paramType = signature[i + 1];
            argRegs.push_back(genParamArgument(*arg, paramType, call.resolvedCallable, i,
                                               isExternCall));
            argTypes.push_back(paramType);
        }
    }
    // Arguments are done; the call's own destination is genCall's argument.
}

VReg IRGen::genCall(const Node& expr, const Dest& dest, int32_t& owned) {
    PROFILE("IRGen::genCall");
    assert(expr.kind == NodeKind::CALL);
    owned = INT32_MIN;

    const auto& call = expr.call;

    // Handle explicit constructor call: Type(args...), and `T()` at a scalar T, which has
    // no constructor to call (checkExprCallConstructor).
    if (expr.isConstructorCall && call.resolvedCallable) return genConstructorCall(expr, dest, owned);
    if (const TypeInfo::ConstPointer built = expr.constructedType();
        built && built->kind != TypeInfo::Kind::STRUCT)
        return genZeroValue(built);

    // Check if this is an intrinsic call
    if (call.callee->kind == NodeKind::IDENTIFIER) {
        VReg out = NO_REG;
        if (tryGenIdentifierCall(expr, out, dest, owned)) return out;
    }

    // Check for operator() -- callee is a struct, resolved to an INDEX operator
    if (call.resolvedCallable && call.resolvedCallable->isOperator() &&
        call.resolvedCallable->fixity == Fixity::INDEX)
        return genIndexOperatorCall(expr, dest, owned);

    // Get expected parameter types for auto-deref from callee's callable type
    // fields.types[0] = return type, fields.types[1..n] = param types
    TypeInfo::ConstPointer calleeType = getExprType(*call.callee);
    const auto& signature = validateCallSignature(expr, calleeType);

    // Determine if this is a direct call (resolvedCallable set) or indirect (function pointer/closure)
    bool isDirectCall = call.resolvedCallable != nullptr;
    bool isClosureCall = calleeType->isClosure();
    VReg funcPtrReg = NO_REG;
    VReg envPtrReg = NO_REG;  // For closures: environment pointer
    genCalleePointers(expr, isDirectCall, isClosureCall, funcPtrReg, envPtrReg);

    VRegArgs argRegs;
    std::vector<TypeInfo::ConstPointer> argTypes;
    genCallArguments(expr, signature, argRegs, argTypes);

    // Allocate virtual register for result (if non-void)
    TypeInfo::ConstPointer returnType = call.inferredType;
    bool resultIsFP;
    // beginCall. The environment pointer is inserted below, between beginCall
    // and finishCall -- which is exactly why they are separate.
    //
    // Pass the RESOLVED callee when there is one: nullptr skips the
    // intrinsic/native check, so an intrinsic reached through this path would
    // have its aggregate arguments split out from under it.
    CallConv conv = beginCall(isDirectCall ? call.resolvedCallable : nullptr,
                              argRegs, argTypes, returnType, dest);
    VReg resultReg = conv.result;
    resultIsFP = conv.resultIsFP;

    // For closure calls, prepend the environment pointer to arguments
    // (after hidden return pointer if any, but before regular args)
    if (isClosureCall && envPtrReg != NO_REG) {
        // Insert env pointer at the front, or after the hidden return pointer
        // when one was actually prepended. `returnByAddress` alone is NOT that test:
        // a SysV aggregate of 9..16 bytes comes back in registers and has no
        // hidden pointer, so keying on size would insert the environment one
        // slot too late and shift every argument.
        const bool hasSretPtr = returnType && returnType->returnByAddress() &&
                                !(nativeAggregates_ && sysv::returnsInRegisterPair(types_, returnType));
        size_t insertPos = hasSretPtr ? 1 : 0;
        argRegs.insert(argRegs.begin() + insertPos, envPtrReg);
        argTypes.insert(argTypes.begin() + insertPos, types_.builtins().t_byte_ptr);
    }

    // Emit CALL with virtual registers - lowering will handle physical register moves
    // For calls returning droppable types, track scope for DropElaboration.
    // needsCleanup (not just hasDestructor) so types that rely on field-
    // recursive cleanup (umap, oset, etc.) are also scope-tracked.
    int64_t scopeId = (returnType && types_.needsCleanup(returnType)) ? currentScopeId() : -1;

    if (isDirectCall) {
        // Direct call - use resolvedCallable for dispatch
        emit(Instr::call(call.resolvedCallable, argRegs, std::move(argTypes), resultReg,
                        resultIsFP, scopeId, nullptr));
        // Mark variadic extern calls so JIT emitter can mirror XMM args to GPRs
        if (call.resolvedCallable->kind == CallableInfo::ImplKind::EXTERN &&
            call.resolvedCallable->externFunc && call.resolvedCallable->externFunc->isVariadic) {
            currentBlock_->instructions.back().setFlag(FLAG_CALL_VARIADIC);
        }
    } else {
        // Indirect call through function pointer (funcPtrReg was computed earlier)
        emit(Instr::call_indirect(funcPtrReg, argRegs, std::move(argTypes), resultReg,
                                  resultIsFP, returnType));
        freeGpr(funcPtrReg);
    }

    resultReg = finishCall(conv, returnType);  // lazy: interp canonicalizes at the boundary, JIT reads narrow
    owned = conv.owned;

    // Argument virtual registers are not needed after the call
    for (auto reg : argRegs) {
        freeGpr(reg);
    }

    // Track result as a temporary that needs cleanup if not consumed.
    //
    // Only for SMALL (≤8 byte) returns: those live in `resultReg` directly
    // and have no stack slot — drop-elab can't see them, so dropTemporaries()
    // at statement end is the only cleanup path. For LARGE (>8 byte) returns
    // prepareCallResult already called allocOwnedSlot which emits STACK_ALLOC,
    // and drop-elab tracks that slot's lifetime. Calling trackTemporary here
    // for the large case would duplicate the cleanup: dropTemporaries() emits
    // an inline destroy at statement end AND drop-elab emits its own DROP at
    // scope end. Both walk the same bytes (e.g. an enum's variant payload),
    // freeing the same heap allocation twice (e.g. `take(make_box())` where
    // `Box` is a needsCleanup composite >8 bytes).
    trackTemporaryIfUnowned(resultReg, returnType);

    return resultReg;
}

// The state genIfExpr's phases share.
// HOW A TERNARY'S BRANCHES BECOME ONE VALUE, decided once from the result type and whether
// the caller gave a destination (explicit_destinations.md). One table, not a predicate per
// site: three predicates chose it before (ifExprSynthDestSlot, ownedToDest,
// cloneBorrowedBranch), and a merge picked by two of them disagreeing was eff2f7027.
enum class TernaryMerge : uint8_t {
    Xmm,             // a float/double: MOVSD/MOVSS into one XMM, matching genFloatOp
    Register,        // a plain register value: MOV into one register
    RegisterOwned,   // an owning register value (an Array handle, a struct holding one): each
                     // branch's owned value MOVES into the register, a borrow is cloned first
                     // (moved, `S b = c ? make() : a;` would own a's buffer twice), and the
                     // register is tracked once after the merge
    IntoDest,        // passed by pointer (an owning or > 8-byte value): each branch is built
                     // in, moved into or copied into ONE slot -- the caller's destination, or
                     // the ternary's own when the type is carried by address
    Reference,       // a T&& (`c ? move(a) : move(b)`): the chosen address, owning nothing
};

static TernaryMerge ternaryMergeOf(const TypeRegistry& types, TypeInfo::ConstPointer t, bool callerDest) {
    if (!t) return TernaryMerge::Register;
    // Each arm is a reference to a value its receiver moves from, as from a plain `move(a)`.
    // Cloned as an owning value, the clone was tracked as a T&& temporary and dropped as one,
    // which has no destructor.
    if (t->isRvalueRef()) return TernaryMerge::Reference;
    if (types.isFloatingPoint(t)) return TernaryMerge::Xmm;
    // A single register moves only ONE word, so a value that passes by pointer -- an owning
    // value that must deep-copy or move, OR a > 8-byte POD aggregate like string_view returned
    // by address -- goes into the one slot. The SAME `passByPointer` classification as argument
    // passing: a `needsCleanup`-only gate would miss `cond ? arr[k] : string_view("")`. Without
    // a destination the ternary makes its own, but only for a type carried by address: an
    // <= 8-byte owning handle is a register value, and the slot's address would be taken as it.
    if (types.passByPointer(t) && (callerDest || t->isAddressCarried())) return TernaryMerge::IntoDest;
    if (types.needsCleanup(t)) return TernaryMerge::RegisterOwned;
    return TernaryMerge::Register;
}

struct IfExprRun {
    VReg savedDestSlot = NO_REG;
    TypeInfo::ConstPointer savedDestType = nullptr;   // the type that destination is storage for
    bool resultIsD = false;
    VReg resultReg = NO_REG;
    TypeInfo::ConstPointer resultType = nullptr;
    TernaryMerge merge = TernaryMerge::Register;
    bool resultIsOwnedTemp = false;
    int32_t synthSlot = INT32_MIN;   // the result slot ifExprSynthDestSlot made, if it made one
};

// Makes the by-pointer result slot HERE when the caller supplied no destination (see below).
void IRGen::ifExprSynthDestSlot(IfExprRun& run, const Node& expr) {
    // NO CALLER DESTINATION + A BY-POINTER RESULT: make one, HERE, before the
    // branches exist.
    //
    // Otherwise each branch allocates its own result slot inside its own block,
    // and those blocks do not DOMINATE the merge -- so drop elaboration
    // correctly refuses to drop them (a drop at the merge would run on whichever
    // path did not allocate) and nothing drops them at all: every branch temp
    // leaks.
    //
    // Allocating here avoids that by construction: this block dominates both
    // branches and the merge, both branches materialise into the ONE slot
    // (TernaryMerge::IntoDest), and drop elaboration has a single slot to drop on
    // every path. It is the same reasoning `allocOwnedSlot` gives for anchoring a
    // zero-init in the scope's begin-block.
    //
    // Only for an address-carried result (ternaryMergeOf): this hands back the
    // slot's ADDRESS, and a consumer takes the VReg as an address only when the
    // type is carried by address -- an <= 8-byte owning handle (Array, umap, a
    // closure) passes by pointer but lives in a register, and taken as the VALUE
    // the address would be spilled and passed to the copy ctor one indirection
    // too deep (an 8-byte `u8[]` from `e ? bf(..) : bf(..)`).
    //
    // The slot is OURS, not the caller's: the consumer still has to move or copy
    // out of it (its owned slot, genIfExpr), the distinction `acquireValueSlot`
    // draws with `builtInCallerDest`.
    TypeInfo::ConstPointer mergeType = expr.ifExpr.resultType;
    if (run.merge == TernaryMerge::IntoDest && run.savedDestSlot == NO_REG) {
        // Reported as the ternary's owned slot only once the merge has filled it
        // (genIfExpr), so no branch can take it.
        const int32_t slot = allocOwnedSlot(mergeType);
        run.synthSlot = slot;
        VReg slotAddr = allocGprWord();
        emitFrameAddr(slotAddr, slot);
        run.savedDestSlot = slotAddr;
        run.savedDestType = mergeType;
    }
}

// Picks the result register for the merge run.merge chose.
void IRGen::ifExprSetupMerge(IfExprRun& run, const Node& expr) {
    // Use result type for auto-deref of branches.
    run.resultType = expr.ifExpr.resultType;
    // An XMM for Xmm: a GPR resultReg + mov_rr would round-trip the bits through a GPR and
    // mis-merge nested FP ternaries (the inner ternary's value lost).
    run.resultIsD = run.resultType && isDoubleType(run.resultType);
    run.resultReg = run.merge == TernaryMerge::Xmm ? allocXmmFor(run.resultType) : allocGprFor(run.resultType);
    run.resultIsOwnedTemp = false;
}

// Merges one branch's value into resultReg (Xmm, Register, RegisterOwned, Reference), cloning a
// borrowed value when the result owns.
void IRGen::ifExprMergeScalarBranch(IfExprRun& run, const Value& branch) {
    VReg branchReg = branch.reg;
    const bool xmm = run.merge == TernaryMerge::Xmm;
    // If a branch produces an owned temporary (e.g. `cond ? f(args) : g(args)`
    // where f/g return a needsCleanup value), its cleanup must NOT be left in
    // pendingTemporaries_ tagged to the branch's register: dropTemporaries()
    // runs at statement end in the *merge* block, so the not-taken branch's
    // register (still holding whatever it held before -- a parameter, a
    // constant...) would be DROPped as if it were the temp, freeing garbage.
    // Instead, transfer ownership of each branch temp into resultReg (which the
    // mov above already aliases) and track resultReg once after the merge.
    // resultReg is live in the merge block and holds the value of whichever
    // branch actually ran, so the single DROP there is correct.
    //
    // OWNED BY EITHER PROTOCOL (takeOwnership): a pending temporary, or an owned slot -- an
    // #inline call's result, the library's postfix `!` among them. Asked as a pending
    // temporary alone, an inline arm read as a borrow and was cloned: an internal error for a
    // type with no copy constructor, a silent copy (and the slot's own drop) for one with. A
    // slot taken here is CONSUMED: resultReg, tracked after the merge, owns the value now.
    bool owned = !xmm && takeOwnership(branch);
    if (owned && branch.slot != INT32_MIN) emit(Instr::consume_slot(branch.slot));
    if (!owned && run.merge == TernaryMerge::RegisterOwned) {
        branchReg = emitCloneValue(branchReg, run.resultType);   // consumes the borrow's reg
        owned = true;
    }
    if (xmm) emit(run.resultIsD ? Instr::movsd_rr(run.resultReg, branchReg) : Instr::movss_rr(run.resultReg, branchReg));
    else emit(Instr::mov_rr(run.resultReg, branchReg));
    if (owned) run.resultIsOwnedTemp = true;
    if (xmm) freeXmm(branchReg); else freeGpr(branchReg);
}

// Materializes one branch's value directly into the one slot (IntoDest): nothing when it was
// built there, a MOVE of a dying temporary, a deep COPY of a borrow (so the source stays
// valid -- no shared-heap double-free).
void IRGen::ifExprMaterializeOwnedIntoDest(IfExprRun& run, const Value& branch) {
    const VReg branchReg = branch.reg;
    if (branch.held == Held::InDest) {
        consumeTemporary(branchReg);
        freeGpr(branchReg);
        return;
    }
    // owned by either protocol (takeOwnership: an #inline arm's value is its slot's)
    const bool isTemp = takeOwnership(branch);
    const int32_t branchOwnedSlot = branch.slot;
    if (isTemp && branchOwnedSlot != INT32_MIN) {
        // A dying temporary owns its bytes -- MOVE them (shallow byte copy).
        emitMemcpy(run.savedDestSlot, branchReg, run.resultType->size);
        // AND RECORD THE TRANSFER. `consumeTemporary` only removes the value
        // from IRGen's own pending list; the slot still carries a
        // STACK_ALLOC that drop elaboration will honour, so without a
        // CONSUME_SLOT the destination and this slot both free the same
        // bytes.
        emit(Instr::consume_slot(branchOwnedSlot));
    } else if (isTemp) {
        // AN OWNED TEMP WHOSE PRODUCER REPORTED NO SLOT. There is nothing
        // to name in a CONSUME_SLOT, so the transfer cannot be recorded, and
        // a shallow move would leave the destination and the temp's own slot
        // both owning one buffer. Deep-copy instead: the destination gets its
        // own bytes and the temp stays a normal droppable value. Moved, the
        // destination would read bytes the temp's drop has freed: an
        // unrecordable transfer is the one case that must not be a move.
        copyValueIntoSlot(run.savedDestSlot, branchReg, run.resultType);
    } else {
        // A borrow/lvalue: deep-copy so the source stays valid (copy ctor if
        // present, else structural) via the shared copy-with-fallback.
        copyValueIntoSlot(run.savedDestSlot, branchReg, run.resultType);
    }
    freeGpr(branchReg);
}

// Generates one branch of the ternary in its own block and jumps to the end block.
void IRGen::ifExprGenBranch(IfExprRun& run, const Node& branch, BasicBlock* block, BasicBlock* endBlock) {
    setCurrentBlock(block);
    // Each branch's value IS the ternary's, so the destination is each branch's in turn.
    const Value value = genValue(branch, run.resultType, NO_REG, Dest{run.savedDestSlot, run.savedDestType});
    if (run.merge == TernaryMerge::IntoDest) ifExprMaterializeOwnedIntoDest(run, value);
    else ifExprMergeScalarBranch(run, value);
    emit(Instr::jmp(endBlock));
    // Use currentBlock_ (not the branch's own block) because genExpr may have changed it
    // (e.g., nested ternary creates new blocks and sets currentBlock_ to its endBlock)
    addSuccessor(currentBlock_, endBlock);
}

// Continues at the end block and returns the ternary's value (the dest slot or resultReg).
VReg IRGen::ifExprFinish(IfExprRun& run, BasicBlock* endBlock) {
    // Continue at end. If a caller-provided destination was given and both
    // branches went into it, the merge result IS the destination, which the
    // caller sees as its value being the destination itself (built in place).
    setCurrentBlock(endBlock);
    if (run.merge == TernaryMerge::IntoDest) {
        // Each branch materialized its value directly into the dest slot, so the
        // result IS the dest: the caller skips its own copy (the var is tracked
        // for cleanup by the caller). Free the unused scalar-merge register.
        freeGpr(run.resultReg);
        return run.savedDestSlot;
    }
    // Same rule as the call-result site above, via the same helper: a >8-byte
    // result is already owned by its STACK_ALLOC slot, and tracking it as a
    // temporary too would double-free once drop elaboration emits that slot's DROP.
    if (run.resultIsOwnedTemp) trackTemporaryIfUnowned(run.resultReg, run.resultType);
    return run.resultReg;
}

VReg IRGen::genIfExpr(const Node& expr, const Dest& dest, int32_t& owned) {
    assert(expr.kind == NodeKind::IF_EXPR);
    owned = INT32_MIN;

    const auto& ifExpr = expr.ifExpr;

    // Branch-NRVO: given a destination, each branch constructs its value DIRECTLY
    // there (no merge-time copy); ifExprGenBranch forwards it to each branch in turn.
    IfExprRun run;
    run.savedDestSlot = dest.addr;
    run.savedDestType = dest.type;
    run.merge = ternaryMergeOf(types_, ifExpr.resultType, dest.addr != NO_REG);

    ifExprSynthDestSlot(run, expr);

    // Create blocks
    auto thenBlock = createBlock(ISYM("ifexpr.then"));
    auto elseBlock = createBlock(ISYM("ifexpr.else"));
    auto endBlock = createBlock(ISYM("ifexpr.end"));

    // The destination is the branches' only: the condition is generated with none
    // (`return r! ? a : b` once built the `!`'s error into the return slot).
    genCondBranch(*ifExpr.condition, elseBlock, false);
    addSuccessor(currentBlock_, elseBlock);

    // Explicit jump to then block (interpreter doesn't auto-fallthrough)
    emit(Instr::jmp(thenBlock));
    addSuccessor(currentBlock_, thenBlock);

    ifExprSetupMerge(run, expr);

    // Then branch
    ifExprGenBranch(run, *ifExpr.thenBranch, thenBlock, endBlock);

    // Else branch
    ifExprGenBranch(run, *ifExpr.elseBranch, elseBlock, endBlock);

    const VReg result = ifExprFinish(run, endBlock);
    // A slot the ternary made for itself holds the finished value once the merge has filled
    // it, so a binding that MOVES it out consumes it, as a call's result slot; unclaimed, drop
    // elaboration drops it. Reported as a borrow, a binding that could not take its home through
    // the ternary deep-copied it and the slot was dropped too: a move-only payload copied
    // bitwise and destroyed twice. A merged register or the caller's destination owns none.
    owned = run.merge == TernaryMerge::IntoDest ? run.synthSlot : INT32_MIN;
    return result;
}

// `a && b` / `a || b` as a 0/1 bool, b evaluated only when a does not decide it: for &&, a false
// a goes straight to false; for ||, a true a goes straight to true. Then b's truth is the result.
VReg IRGen::genShortCircuit(const Node& expr, bool isAnd) {
    assert(expr.kind == NodeKind::BINARY);

    const auto& binary = expr.binary;

    auto evalBBlock = createBlock(isAnd ? ISYM("and.evalB") : ISYM("or.evalB"));
    auto trueBlock = createBlock(isAnd ? ISYM("and.true") : ISYM("or.true"));
    auto falseBlock = createBlock(isAnd ? ISYM("and.false") : ISYM("or.false"));
    auto endBlock = createBlock(isAnd ? ISYM("and.end") : ISYM("or.end"));

    // Allocate result register (the branches write a 0/1 bool into it)
    VReg resultReg = allocGprFor(types_.builtins().t_bool);

    // Each test branches when FALSE: for &&, a false a is the answer; for ||, a false a
    // means b decides, and a true one is the answer.
    if (isAnd) {
        genCondBranch(*binary.left, falseBlock, false);
        addSuccessor(currentBlock_, falseBlock);
        emit(Instr::jmp(evalBBlock));
        addSuccessor(currentBlock_, evalBBlock);
    } else {
        genCondBranch(*binary.left, evalBBlock, false);
        addSuccessor(currentBlock_, evalBBlock);
        emit(Instr::jmp(trueBlock));
        addSuccessor(currentBlock_, trueBlock);
    }

    // evalB block: b decides
    setCurrentBlock(evalBBlock);
    genCondBranch(*binary.right, falseBlock, false);
    addSuccessor(currentBlock_, falseBlock);

    // b was true, so result is true
    emit(Instr::jmp(trueBlock));
    addSuccessor(currentBlock_, trueBlock);

    // trueBlock: result = 1
    setCurrentBlock(trueBlock);
    emit(Instr::mov_ri(resultReg, 1));
    emit(Instr::jmp(endBlock));
    addSuccessor(trueBlock, endBlock);

    // falseBlock: result = 0
    setCurrentBlock(falseBlock);
    emit(Instr::mov_ri(resultReg, 0));
    emit(Instr::jmp(endBlock));
    addSuccessor(falseBlock, endBlock);

    // Continue at end
    setCurrentBlock(endBlock);
    return resultReg;
}


void IRGen::emitStoreValueToAddr(VReg addrReg, VReg valueReg,
                                 TypeInfo::ConstPointer type, size_t typeSize,
                                 OldValuePolicy policy, int32_t& pendingSlot) {
    // Every store path hands over an address-carried value by ADDRESS (see irgen.h).
    const bool srcIsAddr = type && type->isAddressCarried();
    auto consumePending = [&]() {
        if (pendingSlot != INT32_MIN) {
            emit(Instr::consume_slot(pendingSlot));
            pendingSlot = INT32_MIN;
        }
    };

    if (kStoreDebug) {
        std::fprintf(stderr,
            "[store]   tail type='%s' size=%zu srcIsAddr=%d policy=%d buffer=%d "
            "valueReg=%d\n",
            type ? type->name.c_str() : "(none)", typeSize, (int)srcIsAddr,
            (int)policy, type ? (int)type->isBuffer() : 0, static_cast<int>(valueReg.num()));
    }

    // Floats first: the value is in an XMM register, so neither the store below
    // nor the memcpy applies.
    if (isFloatType(type)) {
        emit(Instr::movss_mr(addrReg, 0, valueReg));
        tagLastAccess(type);
        freeXmm(valueReg);
        return;
    }
    if (isDoubleType(type)) {
        emit(Instr::movsd_mr(addrReg, 0, valueReg));
        tagLastAccess(type);
        freeXmm(valueReg);
        return;
    }

    int32_t oldSlot = INT32_MIN;
    if (type && policy == OldValuePolicy::SaveAndDestroy &&
        types_.needsCleanup(type) && types_.needsConstruction(type)) {
        oldSlot = allocStack(static_cast<int32_t>(typeSize),
                             static_cast<int32_t>(type->alignment));
        if (srcIsAddr) {
            VReg oldSlotAddr = allocGprWord();
            emitFrameAddr(oldSlotAddr, oldSlot);
            emitMemcpy(oldSlotAddr, addrReg, typeSize);
            freeGpr(oldSlotAddr);
        } else {
            VReg tmp = allocGprFor(type);
            emitLoad(tmp, addrReg, 0, static_cast<uint8_t>(typeSize), false);
            emitStore(physGpr(x64::RBP), oldSlot, tmp, static_cast<uint8_t>(typeSize));
            freeGpr(tmp);
        }
    } else if (type && policy == OldValuePolicy::DestroyInPlace &&
               types_.needsCleanup(type)) {
        emitFieldDestructors(addrReg, 0, type);
    }

    if (srcIsAddr) {
        emitMemcpy(addrReg, valueReg, typeSize);
        if (type && types_.needsConstruction(type)) {
            emitFieldCopy(addrReg, valueReg, 0, type);
        } else {
            // The memcpy aliased the source temp's bytes into the destination,
            // so the temp must not also be dropped at scope exit.
            consumePending();
        }
        freeGpr(valueReg);
    } else {
        emitStore(addrReg, 0, valueReg, static_cast<uint8_t>(typeSize));
        if (type && types_.needsConstruction(type)) {
            // emitFieldCopy needs an ADDRESS for the source, and the value is
            // in a register, so it gets a slot of its own to be copied from.
            const int32_t srcOff = spillToSlot(valueReg, type, 8);
            freeGpr(valueReg);
            VReg srcAddr = allocGprWord();
            emitFrameAddr(srcAddr, srcOff);
            emitFieldCopy(addrReg, srcAddr, 0, type);
            freeGpr(srcAddr);
        } else {
            freeGpr(valueReg);
            consumePending();
        }
    }

    if (oldSlot != INT32_MIN) {
        VReg oldAddr = allocGprWord();
        emitFrameAddr(oldAddr, oldSlot);
        emitFieldDestructors(oldAddr, 0, type);
        freeGpr(oldAddr);
    }
}

// See the declaration.
bool IRGen::emitStoreValueHead(VReg addrReg, VReg valueReg,
                               TypeInfo::ConstPointer type, bool separate,
                               [[maybe_unused]] OldValuePolicy policy,
                               const char* chain) {
    // The owned-temp move is NOT here: it is a lambda over storeToLValue's
    // valueConstructed / valueReg / pendingSlot, and dragging those in would
    // mean an eight-parameter function or a new state struct to carry them.
    // One repeated line at four call sites is the cheaper trade; the other
    // twenty-five are shared.
    if (assignsViaCopyCtor(type)) {
        // Cleanup type WITH a copy ctor (a string element of an Array<string>,
        // say).
        traceStoreArm(chain, "copy-ctor", type);
        assignCopy(addrReg, valueReg, type, separate);
        return true;
    }
    if (emitCopyConstruct(addrReg, valueReg, type)) {
        // Handled by a copy/default constructor -- a deep copy, and the source
        // temp stays valid for its scope-exit drop.
        traceStoreArm(chain, "copy-construct", type);
        return true;
    }
    // There is no second lowering of a destructor-bearing copy here (clone, DROP the
    // destination, memcpy over it): the arm above copies through the type's copy
    // ctor, and two lowerings would make correctness depend on which arm a type
    // lands in. `emitCopyConstruct` refuses a needsCleanup type (it throws rather
    // than handing one back), and `hasDestructor` IMPLIES needsCleanup, so anything
    // destructor-bearing has been copied through its ctor or has failed loudly.
    if (type && types_.hasDestructor(type)) {
        // A destructor-bearing type, of ANY size, which reached here with no copy
        // constructor to assign through. That is not a shape the language
        // produces: the type checker REFUSES to copy-assign a type with
        // a destructor and no copy ctor ("Cannot copy-assign type 'T'..."), and
        // an owned temp of a non-copyable type was already moved above. So
        // arriving here means IRGen and the type checker disagree -- in
        // practice, a copy ctor that exists but did not resolve.
        //
        // No fallback (load eight bytes, DROP them, store eight back): that is
        // only correct if the type's whole representation IS an eight-byte
        // handle, and there is no correct generic answer -- it can only paper
        // over the disagreement. Nor an on-demand memberwise copy here, which
        // would hide a lifecycle member that only some paths can resolve.
        //
        // WHICH predicate disagreed, not just that two of them did -- the same
        // question emitCopyConstruct's guard asks, so it is the same description.
        // The case is intermittent, so the one run that fails has to carry the
        // answer.
        throw std::runtime_error(
            describeUnservedCopyCtor(type, "storeToLValue") +
            ". The type checker rejects this shape, so the copy ctor exists and "
            "failed to resolve -- see IRGen::serveCopyCtor.");
    }
    return false;
}

// See the declaration.
bool IRGen::assignsViaCopyCtor(TypeInfo::ConstPointer type) {
    bool r = type && types_.needsCleanup(type) && serveCopyCtor(type) != nullptr;
    // A type that HAS a copy ctor but whose resolution failed: the store then falls
    // to a lower arm and is correct only by which one it lands in. Report it.
    //
    // NOT reported: a type whose trait is simply not set yet. A SYNTHESIZED copy
    // ctor is registered during lifecycle synthesis, so a store lowered before
    // that sees hasCopyConstructor()==false and takes the structural field-wise
    // copy instead -- which is precisely what the synthesized ctor would have
    // done, so the two are equivalent by construction (e.g.
    // `*ptr = UMapBucket<string,string>`: needsCleanup=1, hasCopyCtor=0).
    if (kStoreDebug && !r && type && types_.hasCopyConstructor(type) &&
        types_.needsCleanup(type)) {
        std::fprintf(stderr,
            "[store]   UNRESOLVED-copyctor type='%s' cached=%p linked=%d\n",
            type->name.c_str(), (const void*)type->copyCtor,
            type->copyCtor ? (int)(linkedFunction(type->copyCtor) != nullptr) : -1);
    }
    return r;
}

// Name the arm a chain took, so PHORM_STORE_DEBUG reports a decision rather
// than a location: "the wrong arm ran" is not visible from the IR without
// knowing which arm emitted it.
void IRGen::traceStoreArm(const char* chain, const char* arm,
                          TypeInfo::ConstPointer type) {
    if (!kStoreDebug) return;
    std::fprintf(stderr, "[store] %-14s -> %-18s type='%s' size=%zu\n",
                 chain, arm, type ? type->name.c_str() : "(none)",
                 type ? type->size : 0);
}

bool IRGen::emitAssignOwning(VReg destAddr, VReg valueReg, TypeInfo::ConstPointer type,
                             bool valueConstructed, bool separate) {
    if (valueConstructed) {
        // An owned value is MOVED in; deep-copying it would orphan its buffer. The
        // caller stores it.
        emitFieldDestructors(destAddr, 0, type);
        return true;
    }
    // A borrow lives on, so the destination gets its own copy, built straight into
    // place: no temporary to clone into and then move.
    assignCopy(destAddr, valueReg, type, separate);
    freeGpr(valueReg);
    return false;
}

// See the declaration.
bool IRGen::separateStorage(const Node& a, const Node& b) {
    if (a.kind != NodeKind::IDENTIFIER || b.kind != NodeKind::IDENTIFIER) return false;
    const int32_t slotA = ownedHomeSlot(a);
    const int32_t slotB = ownedHomeSlot(b);
    return slotA != kNoStackSlot && slotB != kNoStackSlot && slotA != slotB;
}

// Does `lv` name bytes inside an enum's payload (`e.B`, or `e.B.x` of a struct payload)?
// Those bytes change type with the variant, so a store to them must not carry a
// type-based alias tag. A dereference leaves the enum's storage, so the walk stops there.
bool IRGen::lvalueIsInEnumPayload(const Node& lv) {
    const Node* n = &lv;
    while (n->kind == NodeKind::MEMBER_ACCESS) {
        TypeInfo::ConstPointer t = getExprType(*n->memberAccess.object);
        if (!t) return false;
        t = t->unwrap();
        if (t->isPointer() && t->base) t = t->base->unwrap();
        if (t->isEnum()) return true;
        n = n->memberAccess.object.get();
    }
    return false;
}

void IRGen::storeToLValue(const Node& lvalue, VReg valueReg, TypeInfo::ConstPointer type, bool valueConstructed, bool separate,
                          int32_t valueOwnedSlot) {
    // A store into an enum payload stays untagged (lvalueIsInEnumPayload).
    struct UntypedStores {
        int* depth;
        ~UntypedStores() { if (depth) --*depth; }
    } untyped{lvalueIsInEnumPayload(lvalue) ? &untypedAccessDepth_ : nullptr};
    if (untyped.depth) ++untypedAccessDepth_;

    // Ownership transfers to the lvalue - consume any temporary tracking
    consumeTemporary(valueReg);

    // The RHS's owned slot (`valueOwnedSlot`: a struct/enum/buffer literal or
    // explicit constructor call that left a STACK_ALLOC'd temp behind, as its
    // Value said). Cloning paths leave the temp alone -- scope-exit drop still
    // runs on the fresh source copy. Shallow-transfer paths (memcpy/store with
    // no emitCopyConstruct / emitCloneValue / emitFieldCopy) alias the temp's
    // bytes into the destination, so they must emit a CONSUME_SLOT to prevent
    // drop elaboration from double-dropping.
    int32_t pendingSlot = valueOwnedSlot;
    auto consumePending = [&]() {
        if (pendingSlot != INT32_MIN) {
            emit(Instr::consume_slot(pendingSlot));
            pendingSlot = INT32_MIN;
        }
    };

    // An owned TEMPORARY on the rhs moves into the destination: drop the old
    // value, adopt the temp's bytes, and consume its slot so drop elaboration
    // doesn't double-drop -- emitAssignOwning's rule, which the identifier and
    // global destinations already apply. Copyable or not: otherwise `p.c =
    // Counted(v)` would copy the temporary and then destroy it, for nothing.
    auto tryMoveOwnedTempInto = [&](VReg addrReg) -> bool {
        if (!valueConstructed || !type || types_.movesByCopy(type)) return false;
        emitAssignOwning(addrReg, valueReg, type, valueConstructed, separate);
        storeThroughPtr(addrReg, valueReg, type);
        consumePending();
        return true;
    };

    size_t typeSize = type ? type->size : 8;

    // ONE store through an address, for all four address-shaped lvalues (`arr[i]` with
    // and without operator[], `*p`, `s.f`): move an owned temp in, else the shared
    // head arms, else the shared tail. What genuinely differs per chain is only its name (for PHORM_STORE_DEBUG) and the
    // OldValuePolicy, which the head and tail already take. Frees addrReg.
    auto storeThroughAddress = [&](VReg addrReg, const char* chain, OldValuePolicy policy) {
        if (tryMoveOwnedTempInto(addrReg)) {
            traceStoreArm(chain, "move-owned-temp", type);
        } else if (!emitStoreValueHead(addrReg, valueReg, type, separate, policy, chain)) {
            traceStoreArm(chain, "tail", type);
            emitStoreValueToAddr(addrReg, valueReg, type, typeSize, policy, pendingSlot);
        }
        freeGpr(addrReg);
    };

    // `p = v` through a pointer lvalue of any shape: what it points to is a live value, and the
    // RHS may be that same value.
    TypeInfo::ConstPointer lvalueType = getExprType(lvalue);
    if (lvalueType && lvalueType->pointsTo(type)) {
        storeThroughAddress(emitAutoDerefTargetPtr(lvalue), "AUTODEREF", OldValuePolicy::SaveAndDestroy);
        return;
    }

    switch (lvalue.kind) {
        case NodeKind::IDENTIFIER: {
            // Direct assignment to variable (register or stack)
            ISymbol name = lvalue.identifier.name;
            auto lookup = requireVarOrGlobal(name);

            if (lookup.isGlobal() && lookup.global->isConst) {
                throw std::runtime_error("IRGen: Cannot assign to const global: " + std::string(name.c_str()));
            }
            VarInfo& info = lookup.binding();

            // An owning variable with storage, local or global: through the storage's
            // address, which for a slot-homed pointer parameter is the pointer the slot
            // holds, not the slot. In the VALUE type `type`, not the record's: a `T&&`
            // parameter's record is typed `T&&`, its storage holds a T.
            if (type && types_.needsCleanup(type)) {
                VReg destAddr = storageAddress(info);
                if (destAddr != NO_REG) {
                    const bool moved = emitAssignOwning(destAddr, valueReg, type,
                                                        valueConstructed, separate);
                    freeGpr(destAddr);
                    if (moved) {
                        writeValue(info, valueReg);
                        consumePending();
                    }
                    break;
                }
                // An owning variable held in a register has nothing to drop through and
                // no storage to copy into. None is built: an owning local with a copy
                // ctor is slot-homed, an owning parameter arrives by pointer, and handle
                // locals (closures, coroutines) get slots too.
                throw std::logic_error(std::string("IRGen: assignment to owning variable '") +
                                       name.c_str() + "' of type '" + type->name.c_str() +
                                       "' held in a register");
            }

            writeValue(info, valueReg);

            // If the RHS was an owned temp (struct literal, constructor call,
            // converting-constructor result), its bytes now alias the
            // variable's slot. Consume it so drop elaboration doesn't
            // double-drop at scope exit.
            consumePending();

            break;
        }

        case NodeKind::INDEX: {
            const auto& indexData = lvalue.index;

            // User-defined operator[] returning pointer — call operator, store through pointer
            // Use same deep-copy dispatch as non-resolvedOp path below.
            if (isCallOperator(indexData.resolvedOp)) {
                // An element written through operator[] (it returns T*) holds a live
                // value, and the RHS may be that same element: SaveAndDestroy.
                //
                // A BUFFER is carried by ADDRESS at every size -- genIdentifier hands
                // back a frame address for one, not its bytes -- so it is memcpy'd,
                // exactly as in the other chains. The small-store arm would write the
                // source POINTER into the element as an 8-byte value, so the element
                // would ALIAS the source.
                int32_t pointerOwned = INT32_MIN;   // a T*, which owns nothing
                storeThroughAddress(genIndex(lvalue, pointerOwned), "INDEX[op]",
                                    OldValuePolicy::SaveAndDestroy);
                break;
            }

            // Array/container element: a live element, and the RHS may alias it.
            storeThroughAddress(genLValueAddr(lvalue), "INDEX", OldValuePolicy::SaveAndDestroy);
            break;
        }

        case NodeKind::UNARY: {
            // Dereference assignment: *ptr = val
            if (lvalue.unary.lexeme == sym::OP_STAR) {
                // NO old-value teardown here, deliberately (OldValuePolicy::None):
                // `*ptr = v` is also how a freshly allocated slot receives its first
                // value (push), so the destination may be uninitialized and
                // destroying it would tear down garbage.
                storeThroughAddress(genExpr(*lvalue.unary.operand, nullptr, NO_REG),
                                    "UNARY[*p]", OldValuePolicy::None);
            } else {
                throw std::runtime_error("IRGen: Invalid unary lvalue");
            }
            break;
        }

        case NodeKind::MEMBER_ACCESS: {
            // Struct field assignment: p.x = val. A struct field holds a live value.
            // It is destroyed IN PLACE before the store rather than saved first
            // (DestroyInPlace): changing when a field's destructor runs is a semantic
            // change. The arms
            // that reach it need neither a copy ctor nor cleanup in practice, since a
            // cleanup type without a copy ctor is rejected at copy-assignment.
            storeThroughAddress(genLValueAddr(lvalue), "MEMBER", OldValuePolicy::DestroyInPlace);
            break;
        }

        default:
            // The `=` auto-deref path handles computed pointer expressions
            // before reaching here (genAssignmentOp -> emitAutoDerefTargetPtr),
            // so the shapes that land on this throw are genuine non-lvalues --
            // most commonly `=@` against a temporary pointer expression
            // (`buf +@ i =@ p`): there is no slot to rebind.
            throw std::runtime_error(
                "IRGen: assignment target is not an lvalue (node kind " +
                std::to_string(static_cast<int>(lvalue.kind)) +
                "). A computed pointer expression supports '=' "
                "(store through, auto-deref) but not '=@' -- a temporary "
                "pointer has no slot to rebind.");
    }
}

VReg IRGen::genLValueAddr(const Node& lvalue) {
    // Returns a register containing the memory address of the lvalue
    // Only for memory-based lvalues (INDEX, MEMBER_ACCESS, dereference, stack vars)
    // NOT for register-based identifiers

    switch (lvalue.kind) {
        case NodeKind::IDENTIFIER: {
            auto lookup = requireVarOrGlobal(lvalue.identifier.name);
            return addressOf(lookup.binding());
        }

        case NodeKind::INDEX: {
            const auto& indexData = lvalue.index;

            // User-defined operator[] returning a pointer — call operator, return the pointer
            if (isCallOperator(indexData.resolvedOp)) {
                // Call the operator -- it returns a pointer (T*), which owns nothing
                int32_t pointerOwned = INT32_MIN;
                VReg ptrReg = genIndex(lvalue, pointerOwned);
                // genIndex returns the operator's result; if it's a pointer, that's our address
                return ptrReg;
            }

            TypeInfo::ConstPointer containerType = getExprType(*indexData.array);

            TypeInfo::ConstPointer elemType = indexData.inferredType;
            size_t elemSize = elemType ? elemType->size : 8;

            // Get container address.
            // For buffer containers accessed via member chains (e.g., b[0].xy[0]),
            // use genLValueAddr to get the real address instead of a temp copy.
            bool isBufferContainer = containerType && containerType->isBuffer();
            bool isLvalueExpr = (indexData.array->kind == NodeKind::IDENTIFIER ||
                                 indexData.array->kind == NodeKind::INDEX ||
                                 indexData.array->kind == NodeKind::MEMBER_ACCESS);
            VReg arrayReg = (isBufferContainer && isLvalueExpr)
                ? genLValueAddr(*indexData.array)
                : genExpr(*indexData.array, nullptr, NO_REG);

            // The LValue path widens too: a[i] = ... and int t = a[i] each
            // construct the address separately.
            VReg indexReg = genIndexValue(*indexData.indices[0]);

#ifdef _DEBUG
            // Debug-only: Bounds check for buffer types (compile-time known size)
            if (isBufferContainer) {
                size_t count = containerType->elementCount();
                emit(Instr::debug_bounds_check(indexReg, static_cast<int64_t>(count)));
            }
#endif

            const VReg addr = emitElementAddress(arrayReg, indexReg, elemSize);
            noteBufferElement(addr, containerType, elemSize);
            noteFieldElement(addr, arrayReg, containerType, elemSize);
            return addr;
        }

        case NodeKind::UNARY: {
            // Dereference: *ptr - the address is just the pointer value
            if (lvalue.unary.lexeme == sym::OP_STAR) {
                return genExpr(*lvalue.unary.operand, nullptr, NO_REG);
            }
            throw std::runtime_error(std::string("IRGen: the address of a unary '") + lvalue.unary.lexeme.c_str()
                                     + "' expression at line " + std::to_string(lvalue.line) + ", column "
                                     + std::to_string(lvalue.column) + ": only a dereference has one");
        }

        case NodeKind::MEMBER_ACCESS: {
            // Struct field address: &(p.x)
            const auto& ma = lvalue.memberAccess;
            ISymbol fieldName = ma.member;

            // Get object type. Keep the RAW type first: an rvalue-ref (T&&) base
            // holds the ADDRESS of its referent, exactly like a pointer, so its
            // member must be addressed via the ref's VALUE (genExpr), not by taking
            // &slot. unwrap() erases the &&, so a naive path treats a `T&&` base as a
            // by-value struct and dereferences it (e.g. a move ctor's
            // `field = move(src.field)` on a `T&&` param).
            TypeInfo::ConstPointer rawObjType = getExprType(*ma.object);
            if (!rawObjType) {
                throw std::runtime_error("IRGen: Member access object has no type");
            }
            const bool objIsRvalueRef = rawObjType->isRvalueRef();
            TypeInfo::ConstPointer objType = rawObjType->unwrap();

            // Address of the accessed object, shared by the enum-payload and
            // struct-field paths below. `byAddress` is true when the object's VALUE
            // already holds the referent's address -- a pointer-to-aggregate or an
            // rvalue-ref (T&&) base -- so genExpr yields the address directly.
            // Otherwise the object is a value: an addressable lvalue (named var /
            // element / *ptr / field) has its address taken via genLValueAddr (the one
            // place that centralises borrowed / pointer-param / spill-cache handling),
            // and an rvalue temporary is materialised to a stack slot. One helper for
            // both paths, so a rule like the rvalue-ref one above lives in one place.
            auto objectBaseAddr = [&](bool byAddress) -> VReg {
                if (byAddress) {
                    return genExpr(*ma.object, nullptr, NO_REG);
                }
                switch (ma.object->kind) {
                    case NodeKind::IDENTIFIER:
                    case NodeKind::INDEX:
                    case NodeKind::MEMBER_ACCESS:
                        return genLValueAddr(*ma.object);
                    case NodeKind::UNARY:
                        // Only a dereference names storage. Any other unary result --
                        // `f()!.field`, the unwrapped value of a Result -- is a temporary,
                        // and takes the rvalue path below like a call result.
                        if (ma.object->unary.lexeme == sym::OP_STAR) {
                            return genLValueAddr(*ma.object);
                        }
                        break;
                    default:
                        break;
                }
                // Rvalue temporary (e.g. a call result): a >8-byte aggregate comes back
                // as a stack address; a small one comes back in a register and is
                // spilled to a temp so its member has an address to read from.
                return addressOfValue(genExpr(*ma.object, nullptr, NO_REG), objType);
            };

            // The POINTEE needs unwrapping, not just the object. `objType` was
            // unwrapped above, but a `const T*` is a POINTER whose base is
            // CONST_(T), so carrying `objType->base` forward keeps the wrapper
            // and the raw `kind` test further down would see CONST_ rather than
            // STRUCT (as at the other member access site in this file): every
            // `b.field` through a `const bitset*` would die as "Member access on
            // non-struct type".
            TypeInfo::ConstPointer objPointee = nullptr;
            if (objType->isPointer() && objType->base) {
                objPointee = objType->base->unwrap();
            }

            // Check for enum payload access (lvalue)
            TypeInfo::ConstPointer enumType = objType;
            bool isPointerToEnum = false;
            if (objPointee && objPointee->isEnum()) {
                enumType = objPointee;
                isPointerToEnum = true;
            } else if (objIsRvalueRef && objType->isEnum()) {
                // T&& base: value is the referent's address -> read the payload from it.
                isPointerToEnum = true;
            }
            if (enumType->isEnum()) {
                int expectedTag = enumType->getVariantTag(fieldName);
                if (expectedTag < 0) {
                    throw std::runtime_error("IRGen: Unknown enum variant in lvalue: " + std::string(fieldName.c_str()));
                }
                TypeInfo::ConstPointer payloadType = enumType->getVariantPayload(fieldName);
                if (!TypeInfo::isRealPayload(payloadType)) {
                    throw std::runtime_error("IRGen: Variant has no payload in lvalue: " + std::string(fieldName.c_str()));
                }

                // Get the enclosing enum's address so we can read the payload.
                VReg enumAddrReg = objectBaseAddr(isPointerToEnum);

                // Skip runtime tag check for unions (no tag)
                if (!enumType->isUnion()) {
                    size_t tagSize = enumType->tagType() ? enumType->tagBytes() : 1;
                    emitVariantTagCheck(enumAddrReg, enumType, tagSize, expectedTag);
                }

                size_t payloadOffset = enumType->payloadOffset();
                VReg resultReg = allocGprWord();   // address of the payload
                emit(Instr::lea_r(resultReg, enumAddrReg, static_cast<int32_t>(payloadOffset)));
                if (enumType->isUnion()) noteUnionArm(resultReg, isPointerToEnum ? NO_REG : enumAddrReg, enumType);
                freeGpr(enumAddrReg);
                return resultReg;
            }

            // Auto-dereference: if object is pointer-to-struct, get base type
            TypeInfo::ConstPointer structType = objType;
            bool isPointerToStruct = false;
            if (objPointee && objPointee->kind == TypeInfo::Kind::STRUCT) {
                structType = objPointee;
                isPointerToStruct = true;
            } else if (objIsRvalueRef && objType->kind == TypeInfo::Kind::STRUCT) {
                // T&& base: its value IS the referent's address (like a pointer to the
                // struct), so use genExpr(object) as the base address below rather than
                // taking &slot or spilling the ref value as if it were the struct.
                isPointerToStruct = true;
            }

            if (structType->kind != TypeInfo::Kind::STRUCT) {
                throw std::runtime_error("IRGen: Member access on non-struct type");
            }

            // Find field by name
            const auto& fields = structType->fields;
            size_t fieldOffset = 0;
            size_t fieldAt = 0;
            bool found = false;

            for (size_t i = 0; i < fields.names.size(); ++i) {
                if (fields.names[i] == fieldName) {
                    fieldOffset = fields.offsets[i];
                    fieldAt = i;
                    found = true;
                    break;
                }
            }

            if (!found) {
                throw std::runtime_error("IRGen: Unknown field: " + std::string(fieldName.c_str()));
            }

            // Base address of the struct object (shared helper: a pointer-to-struct
            // or rvalue-ref base comes back by value; an addressable lvalue routes
            // through genLValueAddr's centralised borrowed/pointer-param/spill-cache
            // handling; an rvalue temporary is materialised to a stack slot).
            VReg baseAddrReg = objectBaseAddr(isPointerToStruct);

            // Compute field address: base + offset. This `lea [base + const]`
            // is loop-invariant whenever `base` is, for ANY constant offset —
            // LICM hoists it (see isSafeToHoist's LEA_R allowance for non-frame
            // bases), so the canonical `obj.field` load in a hot loop lifts to
            // the preheader regardless of which field it is.
            VReg fieldAddrReg = allocGprWord();
            emit(Instr::lea_r(fieldAddrReg,
                             baseAddrReg,
                             static_cast<int32_t>(fieldOffset)));
            freeGpr(baseAddrReg);
            noteFieldAddr(fieldAddrReg, isPointerToStruct ? NO_REG : baseAddrReg, structType, fieldAt);
            return fieldAddrReg;
        }

        default:
            throw std::runtime_error("IRGen: Unsupported lvalue kind for address");
    }
}

VReg IRGen::takeOwnershipSmallHandle(const Node& arg, TypeInfo::ConstPointer type) {
    // Move a size <= 8 needsCleanup value out of `arg` so the caller does
    // not own it any more (takeOwnedWord). Steps:
    //   1. Take the argument's owned-temp slot (a literal expression's) with
    //      its address (genArgumentAddressOwned).
    //   2. Get the source address — for an identifier this is the lvalue
    //      slot's LEA; for an owned temp it allocates a fresh slot.
    //   3. Load the handle value out into a fresh register.
    //   4. memset the source slot to zero so a later drop-elab destructor
    //      call on it derefs a null handle and no-ops.
    //   5. Emit CONSUME_SLOT for whichever of (identifier slot, owned-temp
    //      slot) applies — belt-and-suspenders for drop-elab paths that
    //      track the alloc directly rather than the bytes.
    //   6. Emit MOVE_OWNERSHIP for the loaded register (drop-elab paths
    //      that track register-form temporaries).
    // Returns the loaded VReg, ready to hand to whatever takes ownership
    // next (mailbox send, monitor entry, etc.).
    // A register-carried owner only: an owning buffer of 8 bytes is address-carried, and
    // its 8 bytes are its elements, not a handle to them.
    if (!type || type->isAddressCarried() || !types_.needsCleanup(type)) {
        throw std::runtime_error(
            "IRGen: takeOwnershipSmallHandle requires a register-carried cleanup type, got '" +
            std::string(type ? type->name.c_str() : "(null)") + "'");
    }
    return takeOwnedWord(arg, type);
}

// `monitor` and `monitor_by_id` differ only in how the target handle is evaluated; this is the
// rest, which each spelled out.
VReg IRGen::emitMonitorInstall(VReg handleReg, const Node& closureArg,
                               TypeInfo::ConstPointer closureType, const CallableInfo* thunk) {
    // Take ownership of the closure: the monitor entry now owns the 24-byte heap struct, so the
    // caller's slot must hand it over (the CONSUME_SLOTs come from takeOwnershipSmallHandle). Same
    // pattern as send() for size<=8 handle types. Without it the supervisor's scope-exit drop
    // double-frees the closure the monitor entry already freed via its thunk on target death.
    VReg closureReg = takeOwnershipSmallHandle(closureArg, closureType);
    VReg watcherReg = allocGprWord();   // actor handle
    {
        VRegArgs selfArgs;
        std::vector<TypeInfo::ConstPointer> selfArgTypes = {types_.builtins().t_void};
        emit(Instr::call(callables_.builtins().actor_self, selfArgs, std::move(selfArgTypes),
                         watcherReg, false, 0, nullptr));
    }
    VReg thunkAddrReg = allocGprWord();   // code pointer
    emit(Instr::func_addr(thunk, thunkAddrReg));

    VReg resultReg = allocGprWord();      // monitor ref (i64)
    VRegArgs instArgs = {handleReg, watcherReg, thunkAddrReg, closureReg};
    std::vector<TypeInfo::ConstPointer> instArgTypes = {
        types_.builtins().t_i64, types_.builtins().t_i64,
        types_.builtins().t_i64, types_.builtins().t_i64};
    emit(Instr::call(callables_.builtins().actor_monitor_install, instArgs,
                     std::move(instArgTypes), resultReg, false, 0, nullptr));

    freeGpr(handleReg);
    freeGpr(watcherReg);
    freeGpr(thunkAddrReg);
    freeGpr(closureReg);
    return resultReg;
}

VReg IRGen::takeOwnedWord(const Node& arg, TypeInfo::ConstPointer type) {
    if (!type || type->returnByAddress() || !types_.needsCleanup(type)) {
        throw std::runtime_error(
            "IRGen: takeOwnedWord requires an owning type of <= 8 bytes, got '" +
            std::string(type ? type->name.c_str() : "(null)") + "'");
    }

    // A TEMPORARY is moved whole: take its value and retire every owner it has. The
    // statement-temp tracker holds it by its REGISTER, which the address path below
    // never sees -- it spills to a fresh slot and zeroes that -- so `send(a, mk())`
    // would hand the handle to the receiver and then drop it at the statement's end.
    if (!arg.isLValue()) {
        const Value value = genValue(arg, type, NO_REG, noDest());
        VReg valueReg = value.reg;
        consumeTemporary(valueReg);
        if (value.held == Held::Slot) emit(Instr::consume_slot(value.slot));
        if (type->isAddressCarried()) {
            // An owning buffer temporary: its value is the address of its owned slot,
            // consumed above, so its bytes are simply taken.
            VReg bytes = allocGprWord();
            emitLoad(bytes, valueReg, 0, static_cast<uint8_t>(type->size), false);
            freeGpr(valueReg);
            return bytes;
        }
        VReg movedReg = allocGprLike(valueReg);
        emit(Instr::move_ownership(movedReg, valueReg));
        freeGpr(movedReg);
        return valueReg;
    }

    const int32_t identStackOff = identifierFrameSlot(&arg);
    int32_t ownedSlot = INT32_MIN;
    VReg srcAddrReg = genArgumentAddressOwned(arg, type, ownedSlot);

    VReg valueReg = type->isAddressCarried() ? allocGprWord() : allocGprFor(type);
    emitLoad(valueReg, srcAddrReg, 0,
             static_cast<uint8_t>(type->size),
             types_.isSigned(type));

    // Zero the source slot so a stray drop-elab destructor on it
    // dereferences a null pointer and no-ops.
    emitInlineZero(srcAddrReg, type->size);
    freeGpr(srcAddrReg);

    // CONSUME_SLOT for whichever slot the source was bound to.
    if (identStackOff != INT32_MIN) {
        emit(Instr::consume_slot(identStackOff));
    }
    if (ownedSlot != INT32_MIN && ownedSlot != identStackOff) {
        emit(Instr::consume_slot(ownedSlot));
    }

    // A buffer's bytes are not a register-form owner; there is nothing to mark.
    if (type->isAddressCarried()) return valueReg;

    // MOVE_OWNERSHIP marker for register-form drop-elab tracking.
    VReg movedReg = allocGprLike(valueReg);
    emit(Instr::move_ownership(movedReg, valueReg));
    freeGpr(movedReg);

    return valueReg;
}

VReg IRGen::genConsumedArgumentAddress(const Node& arg, TypeInfo::ConstPointer type) {
    if (!type || !types_.needsCleanup(type)) {
        throw std::runtime_error(
            "IRGen: genConsumedArgumentAddress requires an owning type, got '" +
            std::string(type ? type->name.c_str() : "(null)") + "'");
    }
    // Up to 8 bytes: takeOwnedWord already retires every owner (a temporary's
    // register, its owned slot; a variable's slot, zeroed). Park the value in a fresh,
    // untracked slot whose address the receiver moves from.
    if (!type->returnByAddress()) {
        VReg bytes = takeOwnedWord(arg, type);
        VReg slot = allocStackSlot(8, 8);   // holds LEA &slot
        emitStore(slot, 0, bytes, static_cast<uint8_t>(type->size));
        freeGpr(bytes);
        return slot;
    }
    // Over 8 bytes the receiver moves straight out of the caller's storage. Retire the
    // slot a named local is bound to and a temporary's owned slot, and mark the
    // register-form owner moved, so drop elaboration drops neither afterwards.
    const int32_t identStackOff = identifierFrameSlot(&arg);
    int32_t argOwnedSlot = INT32_MIN;
    VReg srcReg = genArgumentAddressOwned(arg, type, argOwnedSlot);

    markMovedFrom(arg, srcReg);
    if (identStackOff != INT32_MIN) emit(Instr::consume_slot(identStackOff));
    if (argOwnedSlot != INT32_MIN && argOwnedSlot != identStackOff) {
        emit(Instr::consume_slot(argOwnedSlot));
    }
    return srcReg;
}

VReg IRGen::moveIntoHeapCell(const Node& arg, TypeInfo::ConstPointer type) {
    if (!type || !types_.passByPointer(type)) {
        throw std::runtime_error(
            "IRGen: moveIntoHeapCell requires a type its receiver takes by pointer, got '" +
            std::string(type ? type->name.c_str() : "(null)") + "'");
    }
    auto& b = types_.builtins();
    // At least a word: a receiver reads a cell of a small type as one.
    VReg sizeReg = allocGprFor(b.t_size_t);
    emit(Instr::mov_ri(sizeReg, static_cast<int64_t>(std::max(type->size, size_t(8)))));
    VReg cellReg = allocGprWord();   // heap address of the moved value
    emit(Instr::call(callables_.builtins().mem_alloc, {sizeReg}, {b.t_size_t}, cellReg, false, 0, nullptr));
    freeGpr(sizeReg);

    // A non-owning value is its bytes, copied: the sender keeps it.
    if (!types_.needsCleanup(type)) {
        VReg srcReg = genArgumentAddress(arg, type);
        emitMemcpy(cellReg, srcReg, type->size);
        freeGpr(srcReg);
        return cellReg;
    }
    VReg srcReg = genConsumedArgumentAddress(arg, type);
    emitMoveValue(cellReg, srcReg, type);
    freeGpr(srcReg);
    return cellReg;
}

const CallableInfo* IRGen::runtimeDropFn(TypeInfo::ConstPointer type, const char* use) {
    if (!type || !types_.needsCleanup(type)) return nullptr;
    const CallableInfo* dtor = type->unwrap()->destructor_;
    if (!dtor) {
        throw std::runtime_error(std::string("IRGen: ") + use + " of '" +
                                 std::string(type->name.c_str()) +
                                 "', which needs cleanup but has no destructor");
    }
    return dtor;
}

VReg IRGen::takeHeapCell(VReg cell, TypeInfo::ConstPointer type, int32_t& owned) {
    const int32_t slot = allocOwnedSlot(type);
    owned = ownedSlotOf(slot, type);
    VReg addr = allocGprWord();
    emitFrameAddr(addr, slot);
    emitEmptyHeapCellInto(addr, cell, type);
    return addr;
}

void IRGen::emitEmptyHeapCellInto(VReg dst, VReg cell, TypeInfo::ConstPointer type) {
    emitMemcpy(dst, cell, type->size);
    emit(Instr::call(callables_.builtins().mem_free, {cell}, {types_.builtins().t_byte_ptr},
                     NO_REG, false, 0, nullptr));
    freeGpr(cell);
}

VReg IRGen::takeReceivedWord(VReg word, TypeInfo::ConstPointer type, int32_t& owned) {
    owned = INT32_MIN;
    if (!type) return word;
    if (types_.isFloatingPoint(type)) {
        VReg fprReg = allocXmmFor(type);
        emit(Instr::movq_xr(fprReg, word));
        freeGpr(word);
        return fprReg;
    }
    // A buffer of <= 8 bytes arrives as its bytes (see send) and is homed in a slot,
    // whose address is its value; a value over 8 bytes arrives in a heap cell.
    if (type->isBuffer() && !type->returnByAddress()) return homeBytesInOwnedSlot(word, type, owned);
    if (type->returnByAddress()) return takeHeapCell(word, type, owned);
    trackTemporaryIfUnowned(word, type);
    return word;
}

void IRGen::storeReceivedWord(VReg dst, VReg word, TypeInfo::ConstPointer type) {
    if (types_.needsCleanup(type)) emitFieldOp(dst, 0, type, FieldOp::DESTROY);
    if (type->returnByAddress()) {
        emitEmptyHeapCellInto(dst, word, type);
        return;
    }
    emitStore(dst, 0, word, static_cast<uint8_t>(type->size));
    freeGpr(word);
}

VReg IRGen::homeBytesInOwnedSlot(VReg bytes, TypeInfo::ConstPointer type, int32_t& owned) {
    const int32_t slot = allocOwnedSlot(type);
    owned = ownedSlotOf(slot, type);
    emitStore(physGpr(x64::RBP), slot, bytes, static_cast<uint8_t>(type->size));
    freeGpr(bytes);
    VReg addr = allocGprWord();
    emitFrameAddr(addr, slot);
    return addr;
}

VReg IRGen::genArgumentAddress(const Node& arg, TypeInfo::ConstPointer paramType) {
    // A borrow: a temporary's slot stays drop-tracked, so who owns it is not asked.
    int32_t owned = INT32_MIN;
    return genArgumentAddressOwned(arg, paramType, owned);
}

VReg IRGen::genArgumentAddressOwned(const Node& arg, TypeInfo::ConstPointer paramType, int32_t& owned) {
    owned = INT32_MIN;
    // For by-reference parameter passing: compute address of the argument
    //
    // For lvalues (IDENTIFIER, INDEX, MEMBER_ACCESS): use genLValueAddr
    // For temporaries (CALL, literal, etc.): evaluate, store to temp, return address

    // For types needing cleanup, pass the lvalue address directly (borrow semantics).
    // For large POD value types (e.g., POD struct >8 bytes, POD buffer),
    // we must copy to a temp slot so callee modifications don't affect caller.
    bool isBorrowed = paramType && types_.needsCleanup(paramType);

    switch (arg.kind) {
        case NodeKind::MOVE_EXPR: {
            // move() of a POD is a plain copy: passed as its
            // value is, so a callee writing its parameter leaves the source as it was. One whose
            // copy is forbidden is moved into a temporary, and its source is empty.
            if (arg.moveExpr.value && types_.movesByCopy(getExprType(*arg.moveExpr.value)))
                return genArgumentAddressOwned(*arg.moveExpr.value, paramType, owned);
            if (arg.moveExpr.value && !types_.needsCleanup(getExprType(*arg.moveExpr.value))) {
                if (paramType && paramType->unwrap() != getExprType(arg)->unwrap())
                    return genTemporaryArgumentAddress(arg, paramType, isBorrowed, owned);   // converts
                return genMovePlainAddr(*arg.moveExpr.value);
            }
            // move(x) — pass the address of the source slot.
            //
            // Ownership transfers only when the callee actually TAKES it: an
            // rvalue-ref (T&&) parameter is callee-owned and dropped by the
            // callee (genFunctionParams marks T&& as the one by-ref param that
            // is NOT isBorrowed). For those, MOVE_OWNERSHIP suppresses the
            // caller's drop because the callee's parameter now owns the bytes.
            //
            // For a BORROWED parameter — the default for needsCleanup types,
            // where the caller owns and the callee only reads — the callee
            // cannot receive ownership, so move() degrades to a plain borrow
            // and the CALLER keeps the drop (identical to passing `x` without
            // move()). Emitting MOVE_OWNERSHIP there would consume the caller's
            // drop while the borrowing callee never drops it, orphaning the value
            // -- a leak only visible without inlining (the inlined move ctor
            // would otherwise materialise an owned copy the caller's scope
            // drops).
            //
            // Accepts any lvalue: IDENTIFIER, MEMBER_ACCESS (obj.field), INDEX
            // (arr[i]), and `*ptr`. For container-slot and struct-field moves
            // we have no name-based use-after-move tracking — the type checker
            // accepts those without markAsMoved, and runtime safety comes from
            // the memset the eventual move ctor / memcpy-fallback applies.
            if (arg.moveExpr.value && arg.moveExpr.value->isLValue()) {
                // FORWARDING an already-T&& source onward. Its own value IS the
                // address of the referred object, so genLValueAddr would hand the
                // callee the address of the parameter SLOT -- a T** where it expects
                // a T*, and the move ctor would steal from the slot rather than from
                // the object. (Reachable because `move()` of a `T&&` collapses to
                // `T&&` in registerRvalueRef.)
                VReg addr = genReferentAddr(*arg.moveExpr.value);
                if (paramType && paramType->isRvalueRef()) return markMovedFrom(*arg.moveExpr.value, addr);
                // Borrowed parameter: caller retains ownership and its drop.
                return addr;
            }
            throw std::runtime_error("IRGen: move() argument must be an lvalue");
        }
        case NodeKind::IDENTIFIER:
        case NodeKind::INDEX:
        case NodeKind::MEMBER_ACCESS: {
            if (isBorrowed) {
                auto argType = getExprType(arg);
                // Auto-deref: the argument is a T* and paramType a T, so its value is
                // the address of a T. A variable, a field and an element alike:
                // genLValueAddr would give the address the pointer is stored at, a T**.
                if (argType && argType->pointsTo(paramType)) {
                    return genExpr(arg, nullptr, NO_REG);
                }
                // Converting construction needed: the lvalue's type differs from the
                // param and a converting ctor exists (e.g. a `char*` field flowing into
                // a `string` param). Borrowing the raw lvalue address would hand the
                // callee the *unconverted* source (a char* where a string is expected).
                // Fall through to the temp path in genTemporaryArgumentAddress, which builds the converted value
                // and returns its address. Excludes the T*→T auto-deref shape (handled
                // above / by the pointer-arg paths).
                if (!argNeedsConversion(types_, callables_, paramType, argType)) {
                    // Borrow semantics - pass address of original
                    return genLValueAddr(arg);
                }
                // else: converting construction — fall through to default
            }
            // Fall through to default: copy to temp slot (value semantics)
            [[fallthrough]];
        }

        default:
            return genTemporaryArgumentAddress(arg, paramType, isBorrowed, owned);
    }
}

VReg IRGen::genTemporaryArgumentAddress(const Node& arg, TypeInfo::ConstPointer paramType,
                                        bool isBorrowed, int32_t& owned) {
    // A plain value bound to its `T&&` is passed as a temporary of its own: a T, with T's size
    // and constructors, not the reference's.
    if (paramType && paramType->isRvalueRef() && !isBorrowed) paramType = paramType->base;

    // UNARY dereference (*ptr) of a borrowed type: the pointer value IS the
    // address of the pointee, so evaluate the operand for borrow semantics.
    // For an address-carried pointee that is exactly what genExpr(*ptr)
    // returns (genUnary); for any other it skips the load genUnary would do.
    // Only when *ptr already IS the parameter's type, as the lvalue case in
    // genArgumentAddress requires: a `*pp` of `char**` into a `string` parameter needs the converting
    // construction below, and borrowing would hand the callee `pp` as the string.
    if (isBorrowed &&
        arg.kind == NodeKind::UNARY &&
        arg.unary.lexeme == sym::OP_STAR &&
        !argNeedsConversion(types_, callables_, paramType, getExprType(arg))) {
        return genExpr(*arg.unary.operand, nullptr, NO_REG);
    }

    // Temporary expression - evaluate and store to temp stack slot
    // Auto-deref: arg is T* but param expects T -- evaluate the pointer,
    // which is already the address of the pointee for borrow semantics.
    auto argType = getExprType(arg);
    if (isBorrowed && argType && argType->pointsTo(paramType)) {
        return genExpr(arg, nullptr, NO_REG);
    }

    // Check for converting constructor: arg type differs from param type
    // (e.g., char* arg to string param). The type checker already validated this.
    // Skip for structurally compatible callable types (closure/lambda/function_ptr
    // from different modules have different TypeInfo* but identical signatures).
    bool callableCompat = paramType && argType && argType != paramType &&
        argType->isCallable() && paramType->isCallable() &&
        types_.isCompatibleWith(argType, paramType);

    // `arg` is a `T*` and the parameter is a by-value `T` -- the same
    // shape the inline binder handles above, reached when the callee is
    // NOT inlined. The borrow case returned the pointer directly further
    // up (gated on `isBorrowed`); this is the value case, which must
    // COPY, and the copy in copyArgumentToTempSlot already knows how.
    //
    // `isBorrowed` is `needsCleanup(paramType)` while the ABI decision is
    // `passByPointer(paramType)`, and for a large POD those disagree --
    // Rect is needsCleanup=0, size=16, passByPtr=1. So a by-pointer POD
    // parameter would reach the converting-constructor search below and
    // fail on a call the type checker had already accepted.
    bool argIsPointerToParam = paramType && argType && !isBorrowed &&
        argType->pointsTo(paramType);

    // ADDING CONST IS NOT A CONVERSION. `const T` and `T` are the same
    // bytes, so a `const T` parameter takes the argument as-is; there is
    // no constructor to find and looking for one throws.
    //
    // Only types with NO cleanup reach here to be caught by it: a
    // needsCleanup argument takes the borrowed path in genArgumentAddress and never
    // arrives. A non-owning view such as `const span<int>` (constructible but with
    // no destructor) is the case.
    //
    // DROPPING it at a BY-VALUE parameter is the same bytes too: the callee
    // gets a copy, and the type checker accepts it (e.g. a `const string_view`
    // key read through a `const umap` passed to a non-inlined `==`).
    bool differsOnlyInConst = paramType && argType &&
        ((paramType->isConst() && paramType->base == argType) ||
         (argType->isConst() && argType->base == paramType));

    if (paramType && argType && argType != paramType && !callableCompat &&
        !argIsPointerToParam && !differsOnlyInConst &&
        types_.hasConstructor(paramType)) {
        // Look the constructor up on the UNWRAPPED parameter type. A
        // converting constructor is registered against `string`, never
        // against `const string` -- const is a qualifier, not a
        // separately constructible type -- so the qualified lookup would
        // find nothing for a string literal passed to a `const string`
        // parameter. (`hasConstructor` above already unwraps.)
        auto ctorTarget = paramType->unwrap();
        auto* ctor = callables_.findConstructor(ctorTarget, {argType});
        if (!ctor && argType->isRvalueRef()) {
            // T&& decay fallback: no move constructor found, pass as borrowed
            return genLValueAddr(arg);
        }
        if (!ctor) throw std::runtime_error(
            "IRGen: No converting constructor from '" + std::string(argType->name.c_str()) +
            "' to '" + std::string(paramType->name.c_str()) + "' (argument at line " +
            std::to_string(arg.line) + ":" + std::to_string(arg.column) + " in '" +
            (currentFunc_ ? std::string(currentFunc_->name.c_str()) : std::string("?")) +
            "')");
        VReg srcReg = genExpr(arg, argType, NO_REG);
        return emitConvertingConstruct(ctor, ctorTarget, argType, srcReg, NO_REG, owned);
    }

    return copyArgumentToTempSlot(arg, paramType, isBorrowed, argIsPointerToParam, owned);
}

VReg IRGen::copyArgumentToTempSlot(const Node& arg, TypeInfo::ConstPointer paramType,
                                   bool isBorrowed, bool argIsPointerToParam, int32_t& owned) {
    // For the `T*` -> by-value `T` shape, hand the copy below what it
    // expects: an ADDRESS for the large path (which memcpys from one),
    // and the VALUE itself for the small path (which stores one).
    VReg valueReg;
    // Address-carried (> 8 bytes, or a buffer of ANY size): the argument's
    // register holds an ADDRESS, and all three decisions below follow from that.
    // A `size > 8` test would spill an 8-byte buffer's address as if it were the
    // value, and the callee would get a pointer to a pointer.
    const bool argByAddress = paramType && paramType->isAddressCarried();
    int32_t valueOwned = INT32_MIN;   // the argument value's own slot (a pointer's: none)
    if (argIsPointerToParam) {
        VReg srcPtr = genExpr(arg, nullptr, NO_REG);
        if (argByAddress) {
            valueReg = srcPtr;
        } else {
            valueReg = allocGprWord();
            emitLoad(valueReg, srcPtr, 0, static_cast<uint8_t>(paramType->size),
                     /*isSigned=*/false);
            freeGpr(srcPtr);
        }
    } else {
        const Value value = genValue(arg, paramType, NO_REG, noDest());
        valueReg = value.reg;
        valueOwned = value.slot;
    }

    size_t valueSize = paramType ? paramType->size : 8;
    size_t valueAlign = paramType ? paramType->alignment : 8;

    // Borrowed (needsCleanup) large types: genExpr already returned the
    // address of the value -- a CALL result slot, literal staging area,
    // etc. -- and the callee treats it as a borrow. Passing that address
    // directly means there is ONE owner of the heap data: whichever slot
    // drop elaboration already tracks. Copying to a temp would create a
    // shallow duplicate of the heap state with no scope-end drop,
    // leaking the original slot's payload.
    if (isBorrowed && argByAddress) {
        owned = valueOwned;
        return valueReg;
    }

    // One owner for a register-carried value too, where a slot has it (an inlined call's
    // result): the parameter is that slot. Of a copy, a body that takes the value
    // (`push(v, mk())` empties its `T&&`) or replaces it would leave the slot to drop the
    // bytes it had.
    if (isBorrowed && valueOwned != INT32_MIN) {
        owned = valueOwned;
        freeGpr(valueReg);
        VReg ownedAddr = allocGprWord();
        emitFrameAddr(ownedAddr, valueOwned);
        return ownedAddr;
    }

    // A register-carried OWNED TEMPORARY passed to a borrowed parameter -- `f(mk())`
    // with `f(S s)` -- is homed in an OWNED slot, which takes it over: the callee
    // borrows that slot, may assign to its parameter (`s = g(s)` destroys the old
    // value through it and stores the new), and the slot's scope-exit drop frees
    // whatever the slot holds then. A plain temp would leave the call result owned
    // by its REGISTER, so after such an assignment the caller would drop the stale
    // register value -- freed already by the callee -- and leak the new one.
    // takeTemporary hands the value over from IRGen's statement-end drop; the
    // store into the owned slot consumes drop elaboration's call-result
    // allocation (its struct-marker rule).
    const Node* takenMaker = pendingMakerOf(valueReg);
    if (isBorrowed && !argByAddress && takeTemporary(valueReg)) {
        const size_t audited = frameAudit_.temps.size();
        const int32_t home = allocOwnedSlot(paramType);
        rehomedTemporary(audited, takenMaker);   // the slot is the caller's to drop, not a consumable
        emitStore(physGpr(x64::RBP), home, valueReg, static_cast<uint8_t>(valueSize));
        freeGpr(valueReg);
        VReg ownedAddr = allocGprWord();
        emitFrameAddr(ownedAddr, home);
        return ownedAddr;
    }

    // A temp stack slot for the value
    int32_t tempOffset = 0;
    if (!argByAddress && paramType) {
        // Small value: valueReg contains the value itself
        tempOffset = spillToSlot(valueReg, paramType, static_cast<int32_t>(valueAlign));
        freeGpr(valueReg);
    } else if (!argByAddress) {
        tempOffset = allocStack(static_cast<int32_t>(valueSize), static_cast<int32_t>(valueAlign));
        emitStore(physGpr(x64::RBP), tempOffset, valueReg, static_cast<uint8_t>(valueSize));
        freeGpr(valueReg);
    } else {
        tempOffset = allocSlotAligned(paramType, static_cast<int32_t>(valueAlign));
        emitSlotLayoutMarker(tempOffset, paramType);
        // Large value (e.g., string 16 bytes): valueReg contains address of source
        // Copy data from source to temp slot
        VReg destReg = allocGprWord();
        emitFrameAddr(destReg, tempOffset);

        // Copy data from source address to temp slot via memcpy
        emitMemcpy(destReg, valueReg, valueSize);
        freeGpr(destReg);
        freeGpr(valueReg);
    }

    // Return address of temp slot
    VReg addrReg = allocGprWord();   // address
    emitFrameAddr(addrReg, tempOffset);
    return addrReg;
}

VReg IRGen::genPointerOp(const Node& expr) {
    assert(expr.kind == NodeKind::BINARY);

    const auto& binary = expr.binary;
    ISymbol lexeme = binary.lexeme;

    // Generate operands without auto-deref
    VReg lhs = genExprRaw(*binary.left);
    VReg rhs = genExprRaw(*binary.right);

    // One vreg serves all three shapes this function emits -- a pointer, a
    // pointer difference, and a SETcc bool -- so it takes the widest: a word.
    VReg rd = allocGprWord();

    // Determine operation
    if (lexeme == sym::OP_PLUS_AT) {
        // Pointer addition: ptr + offset * sizeof(element)
        TypeInfo::ConstPointer lhsType = getExprType(*binary.left);
        size_t elemSize = 1;
        // `pointee()`, not `->base`: the latter reads the CONST wrapper's base
        // (the pointer) rather than what the pointer points at, so a const
        // receiver would scale by sizeof(T*).
        if (lhsType) {
            if (auto pt = lhsType->pointee()) { elemSize = pt->size; }
        }
        emitScaledPointerArith(rd, lhs, rhs, getExprType(*binary.right), elemSize, true);
    } else if (lexeme == sym::OP_MINUS_AT) {
        TypeInfo::ConstPointer lhsType = getExprType(*binary.left);
        TypeInfo::ConstPointer rhsType = getExprType(*binary.right);
        size_t elemSize = 1;
        if (lhsType) {
            if (auto pt = lhsType->pointee()) { elemSize = pt->size; }
        }

        if (rhsType && rhsType->isPointer()) {
            // ptr - ptr: subtract then divide by element size
            emit(Instr::sub_rr(rd, lhs, rhs));
            if (elemSize > 1) {
                if ((elemSize & (elemSize - 1)) == 0) {
                    // Power-of-2: arithmetic shift right
                    int shift = 0;
                    size_t sz = elemSize;
                    while (sz > 1) { shift++; sz >>= 1; }
                    emit(Instr::sar_ri(rd, rd, static_cast<uint8_t>(shift)));
                } else {
                    // Non-power-of-2: signed division. 3-address: rd = rd / divisor.
                    VReg divisor = allocGprWord();   // 64-bit IDIV operand
                    emit(Instr::mov_ri(divisor, static_cast<int64_t>(elemSize)));
                    emit(Instr::idiv_rr(rd, rd, divisor));
                    freeGpr(divisor);
                }
            }
        } else {
            // ptr - int: scale offset by element size, then subtract.
            emitScaledPointerArith(rd, lhs, rhs, rhsType, elemSize, false);
        }
    } else if (lexeme == sym::OP_PERCENT_AT) {
        // The address modulo n, in bytes: no scale.
        const VReg n = widenSignedIndex(rhs, getExprType(*binary.right));
        emit(Instr::umod_rr(rd, lhs, n));
        if (n != rhs) freeGpr(n);
    } else if (lexeme == sym::OP_EQ_AT || lexeme == sym::OP_NE_AT ||
               lexeme == sym::OP_LT_AT || lexeme == sym::OP_LE_AT ||
               lexeme == sym::OP_GT_AT || lexeme == sym::OP_GE_AT) {
        // Pointer comparison
        emit(Instr::cmp_rr(lhs, rhs));

        if (lexeme == sym::OP_EQ_AT) emit(Instr::sete_r(rd));
        else if (lexeme == sym::OP_NE_AT) emit(Instr::setne_r(rd));
        else if (lexeme == sym::OP_LT_AT) emit(Instr::setb_r(rd));
        else if (lexeme == sym::OP_LE_AT) emit(Instr::setbe_r(rd));
        else if (lexeme == sym::OP_GT_AT) emit(Instr::seta_r(rd));
        else if (lexeme == sym::OP_GE_AT) emit(Instr::setae_r(rd));
    } else {
        throw std::runtime_error("IRGen: Unknown pointer operator: " + std::string(lexeme.c_str()));
    }

    freeGpr(lhs);
    freeGpr(rhs);
    return rd;
}

const IRGen::GlobalInfo* IRGen::compileTimeConstBufferOf(const Node& array) {
    const GlobalInfo* g = globalBoundBy(array);
    if (!g || !g->staticData || g->isThreadlocal || !g->type || !g->type->isBuffer()) return nullptr;
    return g;
}

bool IRGen::readsUnwrittenConst(const GlobalInfo& g) const {
    return g.isConst && !g.isThreadlocal && !writesConstGlobals_;
}

const IRGen::GlobalInfo* IRGen::unwrittenConstBufferOf(const Node& array) {
    const GlobalInfo* g = globalBoundBy(array);
    if (!g || !g->type || !g->type->isBuffer() || !readsUnwrittenConst(*g)) return nullptr;
    return g;
}

void IRGen::markConstReads(size_t from) {
    auto& instrs = currentBlock_->instructions;
    bool any = false;
    for (size_t i = from; i < instrs.size(); ++i)
        if (isMemLoad(instrs[i].op)) { instrs[i].setFlag(FLAG_READS_CONST); any = true; }
    if (!any) throw std::logic_error("markConstReads: a const global's read emitted no load");
}

VReg IRGen::foldConstBufferRead(const Node& expr) {
    static const bool foldConstGlobals = kFoldConstGlobal.asBool();   // the same fold, per element
    if (!foldConstGlobals) return NO_REG;
    const auto& ix = expr.index;
    if (!ix.array || ix.indices.size() != 1) return NO_REG;
    const TypeInfo::ConstPointer elem = ix.inferredType;
    const auto& b = types_.builtins();
    if (!elem || elem->size > 8 || !(types_.isNumeric(elem) || elem == b.t_bool || elem == b.t_char)) return NO_REG;
    const GlobalInfo* g = compileTimeConstBufferOf(*ix.array);
    if (!g) return NO_REG;
    int64_t k = 0;
    if (!tryFoldConstantInt(ix.indices[0].get(), &k) || k < 0 ||
        static_cast<size_t>(k) >= g->type->unwrap()->elementCount())
        return NO_REG;
    int64_t raw = 0;
    std::memcpy(&raw, g->staticData->data() + g->offset + static_cast<size_t>(k) * elem->size, elem->size);
    return emitScalarConst(elem, raw);
}

VReg IRGen::genIndex(const Node& expr, int32_t& owned) {
    PROFILE("IRGen::genIndex");
    assert(expr.kind == NodeKind::INDEX);
    owned = INT32_MIN;

    const auto& indexData = expr.index;

    // Check for user-defined operator[] (resolved by type checker)
    if (isCallOperator(indexData.resolvedOp)) {
        const CallableInfo* resolved = indexData.resolvedOp;

        // Inline operator expansion (mirrors genUserDefinedBinaryOp /
        // genUserDefinedUnaryOp / the general CALL path). Without this, an
        // `Array<T>::operator[]` marked INLINE by the auto-inliner still gets
        // emitted as a real CALL at every `arr[i]` site.
        {
            std::vector<const Node*> argPtrs;
            argPtrs.push_back(indexData.array.get());
            for (const auto& idx : indexData.indices) {
                argPtrs.push_back(idx.get());
            }
            if (canExpandInline(resolved, siteArgsOf(resolved, argPtrs)))
                return genInlineExpansion(resolved, argPtrs, noDest(), owned);   // an INDEX builds in none
        }

        TypeInfo::ConstPointer selfExpected = resolved->signature[1];
        VReg selfReg = genParamArgument(*indexData.array, selfExpected, resolved, 0, false);

        VRegArgs args = {selfReg};
        std::vector<TypeInfo::ConstPointer> argTypes = {selfExpected};

        for (size_t i = 0; i < indexData.indices.size(); ++i) {
            TypeInfo::ConstPointer paramType = resolved->signature[i + 2];
            args.push_back(genParamArgument(*indexData.indices[i], paramType, resolved, i + 1,
                                            false));
            argTypes.push_back(paramType);
        }

        // Prepare result — handles hidden return pointer for large types
        TypeInfo::ConstPointer returnType = resolved->returnType();
        bool resultIsFP = false;
        VReg rd = emitCallReturning(resolved, args, argTypes, returnType, 0, resultIsFP, noDest(), owned);

        freeGpr(selfReg);
        for (size_t i = 1; i < args.size(); ++i)
            freeGpr(args[i]);

        return rd;
    }

    // Get element type from inferred type
    TypeInfo::ConstPointer elemType = indexData.inferredType;
    if (!elemType) {
        throw std::runtime_error("IRGen: Array index must have inferred element type");
    }
    if (VReg folded = foldConstBufferRead(expr); folded != NO_REG) return folded;
    size_t elemSize = elemType->size;

    // The buffer's address
    VReg arrayReg = genExpr(*indexData.array, nullptr, NO_REG);

    VReg indexReg = genIndexValue(*indexData.indices[0]);

#ifdef _DEBUG
    // Debug-only: Bounds check for buffer types (compile-time known size)
    {
        auto bufType = getExprType(*indexData.array);
        if (bufType && bufType->isBuffer()) {
            size_t count = bufType->elementCount();
            emit(Instr::debug_bounds_check(indexReg, static_cast<int64_t>(count)));
        }
    }
#endif

    // Calculate element address: thin_ptr + (index * elemSize)
    VReg addrReg = emitElementAddress(arrayReg, indexReg, elemSize);
    noteBufferElement(addrReg, getExprType(*indexData.array), elemSize);
    noteFieldElement(addrReg, arrayReg, getExprType(*indexData.array), elemSize);

    // Load element from address (or return address for large types)
    VReg resultReg;
    if (!types_.isFloatingPoint(elemType) && (elemType->isBuffer() || elemSize > 8)) {
        // Buffer or large type - return address, don't load value
        resultReg = addrReg;  // Don't free, return it directly
    } else {
        resultReg = loadThroughPtr(addrReg, elemType);
        freeGpr(addrReg);
        // An element of a const global: memory nothing here writes (FLAG_READS_CONST), so no
        // store aliases this load -- a table gather beside a loop's stores.
        if (unwrittenConstBufferOf(*indexData.array)) {
            Instruction& ld = currentBlock_->instructions.back();
            if (!isScalarAccessOp(ld.op) || !isMemLoad(ld.op))
                throw std::logic_error(std::string("genIndex: a const element's load is not the last "
                                       "instruction: ") + renderInstr(ld));
            ld.setFlag(FLAG_READS_CONST);
        }
    }

    // Note: We do NOT clone here. Cloning happens at ownership transfer points
    // (genVarDecl, storeToLValue, genReturn) to avoid unnecessary copies when
    // just reading (e.g., len(arr[0]) or arr[0][0]).

    return resultReg;
}

bool IRGen::memberObjectNamesStorage(const Node& object) {
    switch (object.kind) {
        case NodeKind::IDENTIFIER:
            return true;
        case NodeKind::UNARY:
            return object.unary.lexeme == sym::OP_STAR;
        case NodeKind::INDEX:
            return namesStorage(object);
        case NodeKind::MEMBER_ACCESS: {
            if (!object.memberAccess.object) return false;
            TypeInfo::ConstPointer t = getExprType(*object.memberAccess.object);
            if (t && t->unwrap()->isPointer()) return true;   // auto-deref: the pointee is storage
            return memberObjectNamesStorage(*object.memberAccess.object);
        }
        default:
            return false;
    }
}

VReg IRGen::registerValueRoot(const Node& object, size_t& offset) {
    switch (object.kind) {
        case NodeKind::IDENTIFIER: {
            auto lookup = lookupVarOrGlobal(object.identifier.name);
            if (!lookup.local || lookup.local->home.kind != HomeKind::RegValue) return NO_REG;
            // Only a value that ARRIVED in a register: one of this function's own parameters.
            // An inlined callee's parameter is a copy of a value with a slot behind it (a qword
            // loaded from the caller's struct), and SRA takes that copy apart field by field,
            // a float field in its own class. A shift out of the qword hides the fields from
            // it, and a loop over such structs stops vectorizing.
            const VReg held = lookup.local->home.reg;
            const auto& arrived = currentFunc_->paramVirtRegs;
            const auto& fromXmm = currentFunc_->xmmWholeParamValues;
            const bool own = std::find(arrived.begin(), arrived.end(), held) != arrived.end() ||
                             std::find(fromXmm.begin(), fromXmm.end(), held) != fromXmm.end();
            return own ? held : NO_REG;
        }
        case NodeKind::MEMBER_ACCESS: {
            if (!object.memberAccess.object) return NO_REG;
            TypeInfo::ConstPointer outer = getExprType(*object.memberAccess.object);
            if (!outer) return NO_REG;
            outer = outer->unwrap();
            if (outer->kind != TypeInfo::Kind::STRUCT) return NO_REG;   // through a pointer, or an enum's payload
            const VReg root = registerValueRoot(*object.memberAccess.object, offset);
            if (root == NO_REG) return NO_REG;
            const auto& fields = outer->fields;
            for (size_t i = 0; i < fields.names.size(); ++i) {
                if (fields.names[i] != object.memberAccess.member) continue;
                offset += fields.offsets[i];
                return root;
            }
            throw std::runtime_error("IRGen::registerValueRoot: unknown field '" +
                                     std::string(object.memberAccess.member.c_str()) + "' of " +
                                     outer->name.c_str());
        }
        default:
            return NO_REG;
    }
}

VReg IRGen::genMember(const Node& expr) {
    PROFILE("IRGen::genMember");
    assert(expr.kind == NodeKind::MEMBER_ACCESS);

    const auto& ma = expr.memberAccess;
    ISymbol fieldName = ma.member;

    // Get object type (unwrap const/rvalue-ref)
    TypeInfo::ConstPointer objType = getExprType(*ma.object);
    if (!objType) {
        throw std::runtime_error("IRGen: Member access object has no type");
    }
    objType = objType->unwrap();

    // The POINTEE needs unwrapping too, not just the top level. `unwrap()` above
    // strips a const on the object itself (`const Plain`), but a parameter
    // written `const Plain* p` is a POINTER whose base is `CONST_(Plain)` -- so
    // both kind checks below would see CONST_ rather than STRUCT/ENUM and every
    // `p.field` on it would die as "Member access on non-struct/non-enum type".
    TypeInfo::ConstPointer pointee = nullptr;
    if (objType->isPointer() && objType->base) {
        pointee = objType->base->unwrap();
    }

    // Check for enum type (or pointer to enum)
    TypeInfo::ConstPointer enumType = objType;
    bool isPointerToEnum = false;
    if (pointee && pointee->kind == TypeInfo::Kind::ENUM) {
        enumType = pointee;
        isPointerToEnum = true;
    }

    if (enumType->kind == TypeInfo::Kind::ENUM) {
        // Enum member access: .tag or .VariantName
        return genEnumMemberAccess(expr, enumType, isPointerToEnum);
    }

    // Auto-dereference: if object is pointer-to-struct, get the base type
    TypeInfo::ConstPointer structType = objType;
    bool isPointerToStruct = false;
    if (pointee && pointee->kind == TypeInfo::Kind::STRUCT) {
        structType = pointee;
        isPointerToStruct = true;
    }

    if (structType->kind != TypeInfo::Kind::STRUCT) {
        throw std::runtime_error("IRGen: Member access on non-struct/non-enum type");
    }

    // Find field by name
    const auto& fields = structType->fields;
    TypeInfo::ConstPointer fieldType = nullptr;
    size_t fieldOffset = 0;
    size_t fieldAt = 0;

    for (size_t i = 0; i < fields.names.size(); ++i) {
        if (fields.names[i] == fieldName) {
            fieldType = fields.types[i];
            fieldOffset = fields.offsets[i];
            fieldAt = i;
            break;
        }
    }

    if (!fieldType) {
        throw std::runtime_error("IRGen: Unknown field: " + std::string(fieldName.c_str()));
    }

    // A struct held as a value in a register gives up a field by shift and width. Read
    // through an address it would first be spilled to a slot of its own, once per read.
    if (!isPointerToStruct && !structType->isAddressCarried() && !fieldType->isAddressCarried()) {
        size_t objectOffset = 0;
        const VReg root = registerValueRoot(*ma.object, objectOffset);
        if (root != NO_REG) return fieldOfRegisterValue(root, objectOffset + fieldOffset, fieldType);
    }

    // Get the struct address
    VReg baseAddrReg;

    if (isPointerToStruct) {
        // Object is a pointer - generate it and use as address
        baseAddrReg = genExpr(*ma.object, nullptr, NO_REG);
    }
    else if (ma.object->kind == NodeKind::IDENTIFIER) {
        // Direct struct variable access
        ISymbol varName = ma.object->identifier.name;
        auto lookup = lookupVarOrGlobal(varName);

        if (!lookup.found()) {
            throw std::runtime_error(
                std::string("IRGen: unresolved base variable in member access in "
                            "function '") +
                (currentFunc_ ? std::string(currentFunc_->name.c_str())
                              : std::string("<top-level>")) +
                "' — the object being accessed is not a local, parameter, "
                "capture, or global.");
        }

        baseAddrReg = addressForRead(lookup.binding());
    }
    else if ((ma.object->kind == NodeKind::INDEX || ma.object->kind == NodeKind::MEMBER_ACCESS) &&
             !structType->isAddressCarried() && memberObjectNamesStorage(*ma.object)) {
        // A register-sized struct IN STORAGE (`p[i].a` over an 8-byte V2, `s.inner.a`): read the
        // field at the element's own address, as a store to it already does. genExpr would load
        // the whole element, spill it to a fresh slot and read the field back -- a store and a
        // load per access, and a non-affine store that kept loops over such arrays from
        // vectorizing.
        baseAddrReg = genLValueAddr(*ma.object);
    }
    else if (ma.object->kind == NodeKind::INDEX) {
        // Array element - get element address then access field
        // genIndex returns the loaded value, we need the address
        // For now, generate the index and treat result as address for large structs
        // or spill for small structs
        // a small struct comes back as its value, spilled for an address; a large one as its address
        baseAddrReg = addressOfValue(genExpr(*ma.object, nullptr, NO_REG), structType);
    }
    else if (ma.object->kind == NodeKind::MEMBER_ACCESS) {
        // Nested member access - recursive
        // The inner member access will return a value or address
        baseAddrReg = addressOfValue(genExpr(*ma.object, nullptr, NO_REG), structType);
    }
    else {
        // Other expressions (call results, etc.) - generate and potentially spill
        // Reading a field BORROWS the temporary: it stays owned by its slot and dies with the
        // statement (a field read reports no owned slot, so `h = mk().h` consumes nothing).
        VReg objReg = genExpr(*ma.object, nullptr, NO_REG);
        baseAddrReg = addressOfValue(objReg, structType);
    }

    // Compute field address and load value
    size_t fieldSize = fieldType->size;
    const VReg placeReg = isPointerToStruct ? NO_REG : baseAddrReg;   // for the field tag (fieldTagAt)
    VReg resultReg;

    if (types_.isFloatingPoint(fieldType)) {
        // Float/double fields need XMM register and appropriate load instruction
        resultReg = allocXmmFor(fieldType);
        if (isDoubleType(fieldType)) {
            emit(Instr::movsd_rm(resultReg, baseAddrReg, static_cast<int32_t>(fieldOffset)));
        } else {
            emit(Instr::movss_rm(resultReg, baseAddrReg, static_cast<int32_t>(fieldOffset)));
        }
        tagLastAccess(fieldType);
        tagLastFieldAccess(placeReg, structType, fieldAt);
    } else if (fieldType->isAddressCarried()) {
        // Buffer or large field - return address (LEA)
        resultReg = allocGprWord();
        emit(Instr::lea_r(resultReg,
                         baseAddrReg,
                         static_cast<int32_t>(fieldOffset)));
        noteFieldAddr(resultReg, placeReg, structType, fieldAt);
    } else {
        // Load field value directly with displacement
        resultReg = allocGprFor(fieldType);
        emitLoad(resultReg, baseAddrReg, static_cast<int32_t>(fieldOffset), static_cast<uint8_t>(fieldSize), types_.isSigned(fieldType));
        tagLastAccess(fieldType);
        if (isScalarAccessOp(currentBlock_->instructions.back().op)) tagLastFieldAccess(placeReg, structType, fieldAt);
    }

    freeGpr(baseAddrReg);

    // Note: We do NOT clone here. Cloning happens at ownership transfer points
    // (genVarDecl, storeToLValue, genReturn) to avoid unnecessary copies when
    // just reading (e.g., len(s.arr) or s.arr[0]).

    return resultReg;
}

VReg IRGen::genEnumMemberAccess(const Node& expr, TypeInfo::ConstPointer enumType, bool isPointer) {
    const auto& ma = expr.memberAccess;
    ISymbol memberName = ma.member;

    // Check if this is .tag access
    bool isTagAccess = (memberName == ISYM("tag"));

    if (isTagAccess && enumType->isUnion()) {
        throw std::runtime_error("IRGen: union has no tag");
    }

    // Get the enum's tag type
    TypeInfo::ConstPointer tagType = enumType->base;  // base points to tag type (u8, u16, etc.)
    size_t tagSize = tagType ? tagType->size : 1;

    // Does this enum have any payloads?
    bool hasPayload = enumType->hasPayload();

    // Get the enum value/address
    VReg enumReg;

    if (isPointer) {
        // Object is pointer to enum - generate it as address
        enumReg = genExpr(*ma.object, nullptr, NO_REG);
    }
    else if (ma.object->kind == NodeKind::IDENTIFIER) {
        // Direct enum variable access
        auto lookup = lookupVarOrGlobal(ma.object->identifier.name);
        if (!lookup.found()) {
            throw std::runtime_error(
                std::string("IRGen: unresolved base variable in enum member access "
                            "in function '") +
                (currentFunc_ ? std::string(currentFunc_->name.c_str())
                              : std::string("<top-level>")) +
                "' — the value before '::'/'.' is not a known variable.");
        }

        const VarInfo& info = lookup.binding();
        if (!hasPayload) {
            if (!isTagAccess) {
                throw std::runtime_error("IRGen: Cannot access payload on simple enum");
            }
            // A payload-less enum's whole value IS its tag, wherever it lives.
            return readValue(info);
        }
        enumReg = addressForRead(info);
    }
    else {
        // Other expressions - generate and potentially spill
        VReg objReg = genExpr(*ma.object, nullptr, NO_REG);

        if (!hasPayload) {
            // Simple enum - objReg contains the tag value
            if (isTagAccess) {
                return objReg;  // Tag is the value
            }
            throw std::runtime_error("IRGen: Cannot access payload on simple enum");
        }

        // a small enum with a payload is its value, spilled for an address; a large one its address
        enumReg = addressOfValue(objReg, enumType);
    }

    // Now enumReg contains address of enum value

    if (isTagAccess) {
        // Load tag from offset 0
        if (kVarscopeDebug) {
            fprintf(stderr, "[ENUM] tag access: enum='%s' tagSize=%zu enumReg=%d isPointer=%d\n",
                    enumType->name.c_str(), tagSize, static_cast<int>(enumReg.num()), isPointer);
        }
        VReg resultReg = allocGprFor(enumType->tagType());
        emitLoad(resultReg, enumReg, 0,
                                  static_cast<uint8_t>(tagSize), false);
        freeGpr(enumReg);
        return resultReg;
    }

    // Payload access: .VariantName
    // First, verify the variant exists and has a payload
    int expectedTag = enumType->getVariantTag(memberName);
    if (expectedTag < 0) {
        throw std::runtime_error("IRGen: Unknown enum variant: " + std::string(memberName.c_str()));
    }

    TypeInfo::ConstPointer payloadType = enumType->getVariantPayload(memberName);
    if (!TypeInfo::isRealPayload(payloadType)) {
        throw std::runtime_error("IRGen: Variant has no payload: " + std::string(memberName.c_str()));
    }

    // Generate runtime check: if tag != expectedTag, call error handler
    // Skip for unions — no tag to check, direct payload access
    if (!enumType->isUnion()) {
        emitVariantTagCheck(enumReg, enumType, tagSize, expectedTag);
    }

    size_t payloadOffset = enumType->payloadOffset();

    VReg resultReg = emitEnumPayloadLoad(enumReg, payloadOffset, payloadType);
    // Only an arm that came back as its address: a loaded one's value is no place in the union.
    if (enumType->isUnion() && enumPayloadIsAddress(payloadType))
        noteUnionArm(resultReg, isPointer ? NO_REG : enumReg, enumType);

    freeGpr(enumReg);

    // Note: We do NOT clone here. Cloning happens at ownership transfer points
    // (genVarDecl, storeToLValue, genReturn) to avoid unnecessary copies when
    // just reading (e.g., len(opt.Some) or opt.Some[0]).

    return resultReg;
}

VReg IRGen::genEnumTagCheck(const NodeList& args) {
    // __enum_tag_check(enumObj, "VariantName") -> bool
    // Returns true if enumObj.tag == EnumType::VariantName
    // Used by try_get desugaring.

    if (args.size() != 2) {
        throw std::runtime_error("IRGen: __enum_tag_check requires exactly 2 arguments");
    }

    // Get the enum object's type. THROUGH A POINTER too: member access auto-derefs, so the
    // checker accepts `try_get(q.square, &v)` for `Shape* q`, and the desugar's temporary is
    // then the pointer -- whose value is the enum's address.
    TypeInfo::ConstPointer argType = getExprType(*args[0]);
    const bool throughPointer = argType && argType->isPointer() && argType->base &&
                                argType->base->isEnum();
    TypeInfo::ConstPointer enumType = throughPointer ? argType->base : argType;
    if (!enumType || !enumType->isEnum()) {
        throw std::runtime_error("IRGen: __enum_tag_check first argument must be an enum");
    }
    enumType = enumType->unwrap();

    if (enumType->isUnion()) {
        throw std::runtime_error("IRGen: __enum_tag_check not supported on unions");
    }

    // Second arg is a string literal with variant name
    if (args[1]->kind != NodeKind::STRING_LITERAL) {
        throw std::runtime_error("IRGen: __enum_tag_check second argument must be a string literal");
    }
    ISymbol variantName = args[1]->stringLiteral.value;
    int expectedTag = enumType->getVariantTag(variantName);
    if (expectedTag < 0) {
        throw std::runtime_error("IRGen: Unknown variant in __enum_tag_check: " + std::string(variantName.c_str()));
    }

    TypeInfo::ConstPointer tagType = enumType->base;  // u8, u16, etc.
    size_t tagSize = tagType ? tagType->size : 1;
    bool hasPayload = enumType->hasPayload();

    // Get the actual tag value
    VReg actualTagReg;

    if (throughPointer) {
        // The tag is at offset 0 of the pointee, with or without payloads.
        VReg enumAddrReg = genExpr(*args[0], nullptr, NO_REG);
        actualTagReg = allocGprFor(enumType->tagType());
        emitLoad(actualTagReg, enumAddrReg, 0, static_cast<uint8_t>(tagSize), false);
        freeGpr(enumAddrReg);
    } else if (!hasPayload) {
        // Simple enum - the value IS the tag
        actualTagReg = genExpr(*args[0], nullptr, NO_REG);
    } else {
        // Enum with payloads - need to load tag from memory
        // First get the enum's address
        VReg enumAddrReg;

        if (args[0]->kind == NodeKind::IDENTIFIER) {
            auto lookup = lookupVarOrGlobal(args[0]->identifier.name);
            if (!lookup.found()) {
                throw std::runtime_error(
                    std::string("IRGen: unresolved variable in __enum_tag_check in "
                                "function '") +
                    (currentFunc_ ? std::string(currentFunc_->name.c_str())
                                  : std::string("<top-level>")) +
                    "' — the enum operand is not a known variable.");
            }
            // Through a slot's stored pointer too: the slot of a pointer parameter
            // holds the enum's address, as genEnumMemberAccess reads it.
            enumAddrReg = addressForRead(lookup.binding());
        } else {
            // Other expression - generate it
            VReg objReg = genExpr(*args[0], nullptr, NO_REG);
            // By the referent: a `T&&` enum (from move()) evaluates to the enum's
            // address, as an address-carried enum does. peer: genSwitchStmt.
            enumAddrReg = addressOfValue(objReg, enumType);
        }

        // Load tag from offset 0
        actualTagReg = allocGprFor(enumType->tagType());
        emitLoad(actualTagReg, enumAddrReg, 0,
                                  static_cast<uint8_t>(tagSize), false);
        freeGpr(enumAddrReg);
    }

    // Compare actual tag with expected tag and produce bool result
    // Use CMP + SETE pattern
    emit(Instr::cmp_ri(actualTagReg, static_cast<int64_t>(expectedTag)));
    freeGpr(actualTagReg);

    VReg resultReg = allocGprFor(types_.builtins().t_bool);   // SETcc's one byte
    emit(Instr::sete_r(resultReg));

    return resultReg;
}

VReg IRGen::genStructLiteral(const Node& expr, const Dest& dest, int32_t& owned) {
    owned = INT32_MIN;
    assert(expr.kind == NodeKind::STRUCT_LITERAL);

    const auto& sl = expr.structLiteral;

    // Get struct type from inferred type
    TypeInfo::ConstPointer structType = sl.inferredType;
    if (!structType || structType->kind != TypeInfo::Kind::STRUCT) {
        throw std::runtime_error("IRGen: Struct literal must have inferred struct type");
    }

    const auto& fields = structType->fields;
    size_t numFields = sl.fieldValues.size();

    if (numFields != fields.names.size()) {
        throw std::runtime_error("IRGen: Struct literal field count mismatch");
    }

    // Acquire the slot to build into: the caller's destination when given
    // (a var-decl NRVO / block-expr value / return NRVO -- otherwise a struct
    // literal used as a block-expr trailing value would build into a throwaway
    // temp and the binding read garbage), else a fresh owned temp whose STACK_ALLOC
    // marker, reported as the value's owned slot, lets an immediate consumer emit
    // CONSUME_SLOT. See acquireValueSlot; shared with the ctor / enum-variant
    // producers so none of them can drop the destination on the floor.
    bool builtInCallerDest = false;
    int32_t structOffset = INT32_MIN;
    VReg structAddrReg = acquireValueSlot(structType, dest, builtInCallerDest, structOffset);

    // Store each field value at its offset
    for (size_t i = 0; i < numFields; ++i) {
        const Node& fieldExpr = *sl.fieldValues[i];
        TypeInfo::ConstPointer fieldType = fields.types[i];
        size_t fieldOffset = fields.offsets[i];
        size_t fieldSize = fieldType->size;

        // Generate the field value, with who owns it.
        const Value field = genValue(fieldExpr, fieldType, NO_REG, noDest());
        VReg fieldReg = field.reg;
        const int32_t fieldOwnedSlot = field.slot;

        // For needsCleanup fields that are borrowed (not owned), create clones
        // so they can be safely freed later without double-free.
        // Owned values (literals, calls) don't need cloning - they're already unique.
        // needsCleanup() covers both types with user destructors AND types that
        // transitively contain destructor fields (e.g., umap has Array field with dtor).
        bool cloned = false;
        if (fieldType && types_.needsCleanup(fieldType)) {
            if (!producedOwned(fieldExpr, field)) {
                fieldReg = emitCloneValue(fieldReg, fieldType);
                cloned = true;
            }
        }

        // Store at struct address + field offset - ownership transfers to struct
        consumeTemporary(fieldReg);

        if (types_.isFloatingPoint(fieldType)) {
            // Float/double fields need XMM store instructions
            VReg destAddrReg = allocGprWord();
            emit(Instr::lea_r(destAddrReg, structAddrReg, static_cast<int32_t>(fieldOffset)));
            if (isDoubleType(fieldType)) {
                emit(Instr::movsd_mr(destAddrReg, 0, fieldReg));
            } else {
                emit(Instr::movss_mr(destAddrReg, 0, fieldReg));
            }
            freeGpr(destAddrReg);
        } else if (fieldType->isBuffer()) {
            // Buffer field: fieldReg is an address to inline data, copy via memcpy
            VReg destReg = allocGprWord();
            emit(Instr::lea_r(destReg, structAddrReg, static_cast<int32_t>(fieldOffset)));
            emitMemcpy(destReg, fieldReg, fieldSize);
            freeGpr(destReg);
        } else if (!fieldType->isAddressCarried()) {
            emitStore(structAddrReg, static_cast<int32_t>(fieldOffset), fieldReg, static_cast<uint8_t>(fieldSize));
        } else {
            // Large field (>8 bytes) - fieldReg contains address, memcpy
            VReg destReg = allocGprWord();
            emit(Instr::lea_r(destReg, structAddrReg,
                             static_cast<int32_t>(fieldOffset)));
            emitMemcpy(destReg, fieldReg, fieldSize);
            freeGpr(destReg);
        }

        freeGpr(fieldReg);

        // If the field expression produced an owned temp (struct literal,
        // constructor call, …), the field bytes now live inside our
        // struct — the temp's slot aliases ours and must not be dropped
        // separately. Emit CONSUME_SLOT for it. Skip when we cloned the
        // value into the field (deep copy produced an independent value
        // that has no pending temp) or when the field was borrowed.
        if (!cloned && fieldOwnedSlot != INT32_MIN) {
            emit(Instr::consume_slot(fieldOwnedSlot));
        }
    }

    // Struct literals are pure field assignment -- no implicit default-ctor
    // invocation here. To run the default ctor the user writes T(), a
    // regular function call, which arrives via the genCall path, not
    // through genStructLiteral.
    //
    // Critical: a call here would cause infinite recursion for
    // any ctor whose body is `return T{...};` — `return T{...}` lowers
    // through genStructLiteral, which would call T()'s default ctor,
    // whose body is itself `return T{...}` (see array.phorm).

    // Our slot is the value's owner, so the consumer can emit CONSUME_SLOT after taking
    // ownership (e.g. genVarDecl binding us to a variable). If our type doesn't need
    // cleanup, allocOwnedSlot didn't emit STACK_ALLOC and there's nothing to consume. When
    // we built straight into the caller's destination there is no throwaway temp (the
    // caller already owns / drop-tracks that slot).
    if (!builtInCallerDest && types_.needsCleanup(structType)) {
        owned = structOffset;
    }

    // For small structs (≤8 bytes), load the value into a register and return
    // For large structs, return the address
    if (!structType->isAddressCarried()) {
        VReg resultReg = allocGprFor(structType);
        emitLoad(resultReg, physGpr(x64::RBP), structOffset,
                                  static_cast<uint8_t>(structType->size), false);
        freeGpr(structAddrReg);
        return resultReg;
    } else {
        // Return address for large structs
        return structAddrReg;
    }
}

VReg IRGen::genEnumVariant(const Node& expr, const Dest& dest, int32_t& owned) {
    owned = INT32_MIN;
    assert(expr.kind == NodeKind::ENUM_VARIANT_EXPR);

    const auto& ev = expr.enumVariantExpr;

    // Get enum type from inferred type — resolve #return_type placeholder
    TypeInfo::ConstPointer enumType = ev.inferredType;
    if (enumType == types_.builtins().t_caller_return_type) {
        // Resolve placeholder to caller's return type from inline context
        if (inlineStack_.empty()) {
            throw std::runtime_error("IRGen: #return_type used outside #inline expansion");
        }
        enumType = inlineStack_.back().callerReturnType;
        if (!enumType || enumType->kind != TypeInfo::Kind::ENUM) {
            throw std::runtime_error("IRGen: #return_type resolves to non-enum type: " +
                                     std::string(enumType ? enumType->name.c_str() : "null"));
        }
    }
    if (!enumType || enumType->kind != TypeInfo::Kind::ENUM) {
        throw std::runtime_error("IRGen: Enum variant must have inferred enum type");
    }

    // Get variant tag value
    int tag = enumType->getVariantTag(ev.variantName);
    if (tag < 0) {
        throw std::runtime_error("IRGen: Unknown enum variant: " + std::string(ev.variantName.c_str()));
    }

    // Get payload type (t_void if no payload for this variant)
    TypeInfo::ConstPointer payloadType = enumType->getVariantPayload(ev.variantName);

    // Check if this enum type has any payloads (determines memory layout)
    bool enumHasPayload = enumType->hasPayload();

    if (!enumHasPayload) {
        // Simple enum (no payloads in any variant) - just return tag value in register
        VReg resultReg = allocGprFor(enumType);
        emit(Instr::mov_ri(resultReg, static_cast<int64_t>(tag)));
        return resultReg;
    }

    // Acquire the slot: the caller's destination when advertised (build there,
    // consume it, return -- genReturn detects valueReg == hiddenRetPtrVReg and
    // skips the copy), else a fresh owned temp whose STACK_ALLOC marker lets the
    // caller consume it. Shared with the ctor / struct-literal producers via
    // acquireValueSlot -- keeping the direct-return contract in one place.
    bool builtInCallerDest = false;
    int32_t enumOffset = INT32_MIN;
    VReg enumAddrReg = acquireValueSlot(enumType, dest, builtInCallerDest, enumOffset);
    // storeEnumTagAndPayload consumes the payload's own owned slot (its Value's), never ours.
    storeEnumTagAndPayload(expr, enumType, payloadType, tag, enumAddrReg);
    if (builtInCallerDest) {
        return enumAddrReg;
    }

    // Our temp slot is the value's owner, which a consumer takes.
    if (types_.needsCleanup(enumType)) {
        owned = enumOffset;
    }

    // For small enums (<=8 bytes), load value into register
    if (!enumType->isAddressCarried()) {
        VReg resultReg = allocGprFor(enumType);
        emitLoad(resultReg, physGpr(x64::RBP), enumOffset,
                                  static_cast<uint8_t>(enumType->size), false);
        freeGpr(enumAddrReg);
        return resultReg;
    }
    return enumAddrReg;
}

void IRGen::storeEnumTagAndPayload(const Node& expr, TypeInfo::ConstPointer enumType,
                                   TypeInfo::ConstPointer payloadType, int tag, VReg enumAddrReg) {
    const auto& ev = expr.enumVariantExpr;

    // Every byte this variant does not write is ZEROED: the padding between tag and
    // payload, and the rest of the payload area past the active arm. An enum copy moves
    // the whole payload area in bulk, so a byte left as it was travels with every copy --
    // a destination slot's old contents (reassigning `Fg(1)` over a `Family(string)` would
    // leave the string's heap pointer behind), or the interpreter's 0xCC stack poison. A
    // #run value freezes those bytes into pmod RODATA, which would then differ on every
    // compile.
    auto zeroRange = [&](size_t from, size_t to) {
        if (to <= from) return;
        VReg at = allocGprWord();
        emit(Instr::lea_r(at, enumAddrReg, static_cast<int32_t>(from)));
        emitInlineZero(at, to - from);
        freeGpr(at);
    };
    const size_t activeBytes =
        (TypeInfo::isRealPayload(payloadType) && ev.payload) ? payloadType->size : 0;
    // The tag and the padding after it as ONE store: the tag zero-extended to the payload's
    // offset when that is a store width. Written as a byte and then zeroed as dword + word +
    // byte, a later eight-byte load of the head (every whole-enum copy) would span four
    // stores and could not be forwarded -- the stall natural alignment removes from the
    // payload. Wider padding (a 16-aligned payload) keeps the zeroing.
    const size_t tagBytes = enumType->tagBytes();
    const size_t payloadOff = enumType->payloadOffset();
    const bool tagCoversPadding =
        tagBytes > 0 && payloadOff > tagBytes && (payloadOff == 2 || payloadOff == 4 || payloadOff == 8);
    if (!tagCoversPadding) zeroRange(tagBytes, payloadOff);
    zeroRange(payloadOff + activeBytes, enumType->size);

    // Store tag at offset 0 -- skip for unions (no tag)
    if (tagBytes > 0) {
        const size_t storeBytes = tagCoversPadding ? payloadOff : tagBytes;
        // A full-width register when the store is wider than the tag: its upper bytes are the
        // padding's zeros.
        VReg tagReg = tagCoversPadding ? allocGprWord() : allocGprFor(enumType->tagType());
        emit(Instr::mov_ri(tagReg, static_cast<int64_t>(tag)));
        emitStore(enumAddrReg, 0, tagReg, static_cast<uint8_t>(storeBytes));
        freeGpr(tagReg);
    }

    // Store payload if this variant has one
    if (TypeInfo::isRealPayload(payloadType) && ev.payload) {
        storeEnumPayload(*ev.payload, payloadType, enumType->payloadOffset(), enumAddrReg);
    }
}

void IRGen::storeEnumPayload(const Node& payload, TypeInfo::ConstPointer payloadType,
                             size_t payloadOffset, VReg enumAddrReg) {
    size_t payloadSize = payloadType->size;

    if (tryMoveConstructEnumPayload(payload, payloadType, payloadOffset, enumAddrReg)) {
        return;
    }

    const Value payloadValue = genValue(payload, payloadType, NO_REG, noDest());
    VReg payloadReg = payloadValue.reg;
    const int32_t payloadOwnedSlot = payloadValue.slot;

    // A borrowed needsCleanup payload is copied (sharing it would free it twice), and the
    // copy is built in the payload itself. The value copied from is untouched: its slot,
    // if it has one, still owns it.
    if (types_.needsCleanup(payloadType) && !producedOwned(payload, payloadValue)) {
        VReg destReg = allocGprWord();
        emit(Instr::lea_r(destReg, enumAddrReg, static_cast<int32_t>(payloadOffset)));
        emitCloneInto(destReg, payloadReg, payloadType);
        freeGpr(destReg);
        return;
    }

    consumeTemporary(payloadReg);

    // OWNERSHIP MOVES TO THE ENUM, and for a value that never had a SLOT
    // this is the only thing that says so. The owned-slot consume further
    // down transfers an owned temp by its OFFSET, which reaches every payload
    // big enough to live in one -- and misses exactly the thin pointer types,
    // whose whole point is fitting in a register. `ThinArray<T>`, a closure
    // handle: `prepareCallResult` gives a <= 8-byte call return no slot at
    // all, so drop elaboration tracks it by its RESULT REGISTER, and the
    // payload's Value names no slot with nothing wrong.
    //
    // Without this, drop elaboration would drop the register's allocation at
    // scope exit while the enum's own destructor frees the same pointer:
    // `R::ok(two())` would DOUBLE FREE. (`xs = two(); R::ok(xs)` takes the
    // CLONE path above: a named local is not an owned expression.)
    //
    // MOVE_OWNERSHIP is the register-level counterpart of CONSUME_SLOT and
    // lowers to a plain MOV_RR, so it costs a register copy and changes
    // nothing about the value. `consumeTemporary` just above is NOT the
    // same thing: it settles `dropTemporaries`, the statement-level
    // tracker, which is a different owner from drop elaboration.
    //
    // Emitted HERE, before the stores below, because several of those
    // branches `freeGpr(payloadReg)` and the register has to still be live.
    if (types_.needsCleanup(payloadType) && !payloadType->isAddressCarried()) {
        VReg moved = allocGprLike(payloadReg);
        emit(Instr::move_ownership(moved, payloadReg));
        freeGpr(moved);
    }

    if (types_.isFloatingPoint(payloadType)) {
        VReg destAddrReg = allocGprWord();
        emit(Instr::lea_r(destAddrReg, enumAddrReg, static_cast<int32_t>(payloadOffset)));
        if (isDoubleType(payloadType)) {
            emit(Instr::movsd_mr(destAddrReg, 0, payloadReg));
        } else {
            emit(Instr::movss_mr(destAddrReg, 0, payloadReg));
        }
        freeGpr(destAddrReg);
        freeGpr(payloadReg);
    } else if (payloadType->isBuffer()) {
        VReg destReg = allocGprWord();
        emit(Instr::lea_r(destReg, enumAddrReg, static_cast<int32_t>(payloadOffset)));
        emitMemcpy(destReg, payloadReg, payloadSize);
        freeGpr(destReg);
        freeGpr(payloadReg);
    } else if (payloadSize <= 8) {
        // genExpr's return convention (see genCall's ctor path) is:
        // size <= 8 -> VALUE in a register, size > 8 -> address. A
        // <=8-byte struct ctor call therefore already hands us the
        // struct's bytes in payloadReg -- store them straight into the
        // payload. (Treating it as a slot LEA and re-loading would, for a
        // struct holding one pointer, deref the pointer and store the
        // *pointee*: `E::V(Box(5))` -> payload.data == 5.)
        emitStore(enumAddrReg, static_cast<int32_t>(payloadOffset), payloadReg, static_cast<uint8_t>(payloadSize));
        freeGpr(payloadReg);
    } else {
        VReg destReg = allocGprWord();
        emit(Instr::lea_r(destReg, enumAddrReg, static_cast<int32_t>(payloadOffset)));
        emitMemcpy(destReg, payloadReg, payloadSize);
        freeGpr(destReg);
        freeGpr(payloadReg);
    }

    // Payload bytes now live inside the enum slot. If the
    // payload expression produced an owned temp (struct
    // literal, converting-constructor result, etc.), that
    // temp aliases the enum payload. Consume it so drop
    // elaboration doesn't double-drop.
    if (payloadOwnedSlot != INT32_MIN) emit(Instr::consume_slot(payloadOwnedSlot));
}

bool IRGen::tryMoveConstructEnumPayload(const Node& payload, TypeInfo::ConstPointer payloadType,
                                        size_t payloadOffset, VReg enumAddrReg) {
    size_t payloadSize = payloadType->size;

    // Move-construct the payload directly into the enum slot when:
    //   (a) explicit move(x) -- requested by user
    //   (b) implicit: payload is an IDENTIFIER of a needsCleanup type,
    //       a move ctor exists, AND no copy ctor exists. When both
    //       exist, copy takes precedence (C++ semantics): the user is
    //       binding an lvalue, they expect an independent copy.
    //       When only move is available, implicit-move is the only
    //       safe option -- otherwise we'd produce a shallow copy that
    //       double-frees at scope exit.
    // In both cases we take the lvalue address of the source so the
    // move ctor can null it in place.
    const Node* moveSource = nullptr;
    if (payload.kind == NodeKind::MOVE_EXPR && payload.moveExpr.value) {
        moveSource = payload.moveExpr.value.get();
    } else if (payload.kind == NodeKind::IDENTIFIER &&
               types_.needsCleanup(payloadType) &&
               !payloadType->copyCtor) {
        moveSource = &payload;
    }
    if (moveSource && types_.needsCleanup(payloadType)) {
        // serveMoveCtor, not a raw findConstructor: under a per-module
        // compile the payload type carries HAS_MOVE_CTOR while the ci
        // has not been served across the per-Runtime wall, so the
        // search answers no and this falls through to the shallow
        // clone in storeEnumPayload -- whose own comment says it "accept[s] the
        // shallow-copy behavior" precisely BECAUSE it assumes this
        // branch handled move-only types. A miss here is what makes
        // that assumption false, so the resolver belongs on this side
        // of it too.
        const CallableInfo* moveCtor = serveMoveCtor(payloadType);
        if (moveCtor) {
            VReg destAddr = allocGprWord();
            emit(Instr::lea_r(destAddr, enumAddrReg, static_cast<int32_t>(payloadOffset)));
            emitInlineZero(destAddr, payloadSize);
            VReg srcAddr = genLValueAddr(*moveSource);
            // moveCtor's user arg is T&& (rvalue ref to source);
            // signature is [T, T&&], so user-arg type is sig[1].
            emitCtorToAddr(destAddr, moveCtor, {srcAddr},
                            {moveCtor->signature[1]}, payloadType);
            markMovedFrom(*moveSource, srcAddr);
            freeGpr(srcAddr);
            freeGpr(destAddr);
            return true;
        }
    }
    return false;
}

VReg IRGen::genBufferLiteral(const Node& expr, int32_t& owned) {
    owned = INT32_MIN;
    TypeInfo::ConstPointer bufType = expr.bufferLiteral.inferredType;

    if (!bufType)
        throw std::runtime_error(std::string("IRGen: a buffer literal reached IRGen with no inferred "
                                             "type, at line ") + std::to_string(expr.line) + " column "
                                 + std::to_string(expr.column) + " in function '"
                                 + (currentFunc_ ? currentFunc_->name.c_str() : "(none)") + "'");
    bufType = bufType->unwrap();

    // bufType is always a buffer (T<N>) here, so its element type is its base.
    TypeInfo::ConstPointer elemType = bufType->base;

    // The buffer owns N independent cleanup elements (deep-copied borrows + transferred temps):
    // an owned temp, its slot from allocOwnedSlot like every other one. Drop elaboration drops
    // each element at its scope's exit, and a consumer that takes ownership (binding it to a
    // variable) can CONSUME_SLOT to cancel that drop. allocOwnedSlot zeroes the slot at its
    // scope's begin, which dominates every exit of the scope: zeroed here, where it is made, a
    // literal in a ternary arm left its zero-init in that arm, which does not dominate the
    // scope's end, and drop elaboration refused the drop (uge's `json_obj({...})` in a ternary
    // in a loop leaked its elements). It also emits the layout marker the non-cleanup case
    // needs (a buffer literal's temp is indexed like any other buffer).
    const bool elemNeedsCleanup = elemType && types_.needsCleanup(elemType);
    const int32_t offset = elemNeedsCleanup
        ? allocOwnedSlot(bufType)
        : allocSlotFor(bufType);
    if (elemNeedsCleanup) owned = offset;
    VReg bufAddrReg = allocGprWord();
    emitFrameAddr(bufAddrReg, offset);

    // Zero the entire buffer where it is built as well: its stores are per element.
    emitInlineZero(bufAddrReg, bufType->size);
    storeBufferLiteralElements(expr, bufType, bufAddrReg);
    if (!elemNeedsCleanup) emitSlotLayoutMarker(offset, bufType);

    return bufAddrReg;
}

VReg IRGen::genConvertSource(const Node& init, TypeInfo::ConstPointer initType, const CallableInfo* ctor,
                              TypeInfo::ConstPointer* argType, bool* fromData) {
    *argType = initType;
    static const bool trace = kTraceConvertSource.asBool();
    TypeInfo::ConstPointer param = ctor && ctor->signature.size() > 1 ? ctor->signature[1] : nullptr;
    std::vector<char> image;
    const char* why = nullptr;
    std::string rowsWhy;   // `why`'s text, from constRowsImage
    // Read-only: a buffer of const elements, which is also what a const buffer is (as in C).
    if (!param) why = "the constructor has no source parameter";
    else if (!param->isBuffer()) why = "the source parameter is not a buffer";
    else if (!param->base || !param->base->isConst()) why = "the source parameter's elements are writable";
    else if (param->base->unwrap()->isStruct()) {
        if (!constRowsImage(init, &image, &rowsWhy)) why = rowsWhy.c_str();
    } else constBufferLiteralImage(types_, init, &image, &why);
    *fromData = !why;
    if (trace)
        std::fprintf(stderr, "[convert-source] %s line %d: %s -> %s%s%s\n",
                     currentFunc_ ? currentFunc_->name.c_str() : "<none>", init.line,
                     ctor ? ctor->mangledName.c_str() : "<no ctor>",
                     why ? "built" : "read-only data", why ? ": " : "", why ? why : "");
    if (!why) {
        const size_t off = ir_->rodata.getDataOffset(image.data(), image.size());
        VReg rd = allocGprWord();
        emit(Instr::rodata_addr(rd, static_cast<int32_t>(off)));
        return rd;
    }
    // The source is the constructor's ARGUMENT, generated with no destination like any other
    // argument. And it is passed as any argument is (genParamArgument), arriving at the
    // parameter's type: `Holder h = p` of a large `p` gave Holder(Big v) the caller's own
    // storage, which the constructor then wrote, where `Holder h = Holder(p)` passes it a copy;
    // and `WrapS w = "hello"` reaches WrapS(string) through string(char*), which only the
    // argument path built.
    VReg source = NO_REG;
    if (param) {
        source = genParamArgument(init, param, ctor, 0, false);
        *argType = param;
    } else {
        source = genExpr(init, initType, NO_REG);
    }
    return source;
}

// ONE ELEMENT STORE for a buffer literal, wherever its buffer lives -- a literal temp here, and
// genVarDecl's `T<N> b = [...]` -- so both get the deep copy below (without it `string<2> b =
// [s, s]` would alias s's heap block twice and double-free).
void IRGen::storeBufferLiteralElements(const Node& literal, TypeInfo::ConstPointer bufType,
                                       VReg bufAddrReg) {
    const auto& elements = literal.bufferLiteral.elements;
    TypeInfo::ConstPointer elemType = bufType->base;
    size_t numElements = elements.size();
    size_t elemSize = elemType->size;
    size_t bufferCount = bufType->elementCount();
    bool elemNeedsCleanup = types_.needsCleanup(elemType);

    for (size_t i = 0; i < numElements && i < bufferCount; ++i) {
        const Node& elemExpr = *elements[i];
        // An owned temp (struct/enum literal, converting-ctor result, ...) is a Held::Slot:
        // its bytes are transferred into the buffer (shallow), and we CONSUME its slot so
        // drop elab doesn't drop both. A borrowed lvalue must be DEEP-copied so the buffer
        // owns an independent element. The slot is THIS element's (genValue), never a
        // sibling's -- the converted temp of an earlier argument (`f([1, 2], [3, 4])`),
        // which the element would then consume, so nothing would drop that Array.
        const Value elem = genValue(elemExpr, elemType, NO_REG, noDest());
        VReg elemReg = elem.reg;
        const bool isOwnedTemp = elem.held == Held::Slot;
        consumeTemporary(elemReg);

        int32_t elemOff = static_cast<int32_t>(i * elemSize);

        // The element's address inside the buffer, for the stores that take one.
        auto elementAddress = [&]() -> VReg {
            VReg destElem = allocGprWord();
            emit(Instr::mov_rr(destElem, bufAddrReg));
            if (elemOff != 0) {
                VReg offReg = allocGprWord();
                emit(Instr::mov_ri(offReg, elemOff));
                emit(Instr::add_rr(destElem, destElem, offReg));
                freeGpr(offReg);
            }
            return destElem;
        };

        if (isFloatType(elemType)) {
            emit(Instr::movss_mr(bufAddrReg, elemOff, elemReg));
            freeXmm(elemReg);
        } else if (isDoubleType(elemType)) {
            emit(Instr::movsd_mr(bufAddrReg, elemOff, elemReg));
            freeXmm(elemReg);
        } else if (elemNeedsCleanup && !isOwnedTemp) {
            // Borrowed lvalue of a cleanup type. A shallow store would alias
            // the source's heap pointer; dropping the buffer would then
            // double-free against the source's own scope-exit drop.
            // Deep-copy so the buffer owns an independent element.
            VReg destElem = elementAddress();
            if (!emitCopyConstruct(destElem, elemReg, elemType)) {
                // No copy/default ctor: memcpy bytes then deep-copy fields.
                // (emitCopyConstruct frees elemReg only on success.)
                if (!elemType->isAddressCarried()) {
                    emitStore(destElem, 0, elemReg, static_cast<uint8_t>(elemSize));
                    const int32_t tmpOff = spillToSlot(elemReg, elemType, 8);
                    freeGpr(elemReg);
                    VReg srcReg = allocGprWord();
                    emitFrameAddr(srcReg, tmpOff);
                    emitFieldCopy(destElem, srcReg, 0, elemType);
                    freeGpr(srcReg);
                } else {
                    emitMemcpy(destElem, elemReg, elemSize);
                    emitFieldCopy(destElem, elemReg, 0, elemType);
                    freeGpr(elemReg);
                }
            }
            freeGpr(destElem);
        } else if (elemType->isAddressCarried()) {
            // Moved in by bytes, through the tier-selected copy every other caller uses (an
            // inline copy up to the vector tier, a call above it). A buffer element is carried
            // by address whatever its size: `int<2><2> a = [[1, 2], [3, 4]]` stored each row's
            // address when this tested size > 8.
            VReg destElem = elementAddress();
            emitMemcpy(destElem, elemReg, elemSize);
            freeGpr(destElem);
            freeGpr(elemReg);
        } else {
            emitStore(bufAddrReg, elemOff, elemReg, static_cast<uint8_t>(elemSize));
            freeGpr(elemReg);
        }

        // Owned-temp element: its bytes now alias the buffer slot. Consume
        // its slot so drop elab doesn't drop the original temp too.
        if (isOwnedTemp) emit(Instr::consume_slot(elem.slot));
    }
}

// ============================================================================
// Type-Specific Instruction Selection
// ============================================================================

void IRGen::applySizedTrunc(Instruction& instr, TypeInfo::ConstPointer type) {
    if (!type || type->size >= 8) return;
    // x86 has no `imul r8, r8`. A dword one has the same low byte, all a byte's readers take.
    const bool byteMul = instr.op == Op::IMUL_RR && type->size == 1;
    instr.size = byteMul ? 4 : static_cast<uint8_t>(type->size);
    if (isSignedType(type)) {
        instr.setFlag(FLAG_SIGNED);
    }
}

Op IRGen::selectArithOp(ISymbol lexeme, TypeInfo::ConstPointer type) {
    bool isSigned = isSignedType(type);

    // Use x86-style RR ops (rd/rs1/rs2 encoding) instead of SSA-style ops
    if (lexeme == sym::OP_PLUS) return Op::ADD_RR;
    if (lexeme == sym::OP_MINUS) return Op::SUB_RR;
    if (lexeme == sym::OP_STAR) return Op::IMUL_RR;
    if (lexeme == sym::OP_SLASH) return isSigned ? Op::IDIV_RR : Op::UDIV_RR;
    if (lexeme == sym::OP_PERCENT) return isSigned ? Op::IMOD_RR : Op::UMOD_RR;
    if (lexeme == sym::OP_AMPERSAND) return Op::AND_RR;
    if (lexeme == sym::OP_PIPE) return Op::OR_RR;
    if (lexeme == sym::OP_CARET) return Op::XOR_RR;
    if (lexeme == sym::OP_LSHIFT) return Op::SHL_RR;
    if (lexeme == sym::OP_RSHIFT) return isSigned ? Op::SAR_RR : Op::SHR_RR;

    throw std::runtime_error("IRGen: Unknown arithmetic operator: " + std::string(lexeme.c_str()));
}

Op IRGen::selectFloatArithOp(ISymbol lexeme, bool isDouble) {
    if (lexeme == sym::OP_PLUS)  return isDouble ? Op::ADDSD_RR : Op::ADDSS_RR;
    if (lexeme == sym::OP_MINUS) return isDouble ? Op::SUBSD_RR : Op::SUBSS_RR;
    if (lexeme == sym::OP_STAR)  return isDouble ? Op::MULSD_RR : Op::MULSS_RR;
    if (lexeme == sym::OP_SLASH) return isDouble ? Op::DIVSD_RR : Op::DIVSS_RR;

    throw std::runtime_error("IRGen: Unknown float arithmetic operator: " + std::string(lexeme.c_str()));
}

ISymbol IRGen::baseArithLexeme(ISymbol compoundLexeme) {
    if (compoundLexeme == sym::OP_PLUS_ASSIGN)    return sym::OP_PLUS;
    if (compoundLexeme == sym::OP_MINUS_ASSIGN)   return sym::OP_MINUS;
    if (compoundLexeme == sym::OP_STAR_ASSIGN)    return sym::OP_STAR;
    if (compoundLexeme == sym::OP_SLASH_ASSIGN)   return sym::OP_SLASH;
    if (compoundLexeme == sym::OP_PERCENT_ASSIGN) return sym::OP_PERCENT;
    if (compoundLexeme == sym::OP_AND_ASSIGN)     return sym::OP_AMPERSAND;
    if (compoundLexeme == sym::OP_OR_ASSIGN)      return sym::OP_PIPE;
    if (compoundLexeme == sym::OP_XOR_ASSIGN)     return sym::OP_CARET;
    if (compoundLexeme == sym::OP_LSHIFT_ASSIGN)  return sym::OP_LSHIFT;
    if (compoundLexeme == sym::OP_RSHIFT_ASSIGN)  return sym::OP_RSHIFT;

    throw std::runtime_error("IRGen: not a scalar compound assignment: " + std::string(compoundLexeme.c_str()));
}

// Signedness by TRAIT, not by name -- as isFloatType/isDoubleType below, and
// for the same reason. A list of names misses every registered primitive whose
// spelling is not in it:
//
//   - the C-compat integers `short` / `long` / `longlong` and their unsigned
//     twins `uchar` / `ushort` / `ulong` / `ulonglong` carry the
//     SIGNED_INT / UNSIGNED_INT trait sets. isSignedType feeds comparison
//     signedness, load sign-extension and cast signedness, so a miss makes
//     `long a = -1; a < 1` an UNSIGNED compare that evaluates to false.
//
//   - `const T`: registerConst interns the name "const int", which matches
//     nothing. The registry trait helpers unwrap const; a name test cannot.
//
// Only the primitive registrations ever set INTEGRAL, so the trait test is
// exactly "builtin integer primitive".
bool IRGen::isSignedType(TypeInfo::ConstPointer type) {
    if (!type) return true;  // Default to signed
    return types_.isIntegral(type) && types_.isSigned(type);
}

bool IRGen::isUnsignedType(TypeInfo::ConstPointer type) {
    if (!type) return false;
    if (types_.isIntegral(type)) return !types_.isSigned(type);
    // bool is neither INTEGRAL nor NUMERIC (it is not arithmetically
    // integer-like), so it has to be named -- same shape as the Syntax
    // exception in genRunBlock. It is unsigned for every use here.
    TypeInfo::ConstPointer base = type->isConst() ? type->base : type;
    return base && base->name == sym::TYPE_BOOL;
}

// 32-bit IEEE 754 FP (float / f32) -- by trait + size, not by name:
// the type registry registers `f32` as a distinct TypeInfo* with
// the same FLOATING_POINT trait + size, and a name test would send
// it off the FP path (CVTSI2SD on cast, GPR routing on returns, etc).
bool IRGen::isFloatType(TypeInfo::ConstPointer type) {
    return type && types_.isFloatingPoint(type) && type->size == 4;
}

// 64-bit IEEE 754 FP (double / f64), by trait + size as isFloatType
// (the timer intrinsics return f64).
bool IRGen::isDoubleType(TypeInfo::ConstPointer type) {
    return type && types_.isFloatingPoint(type) && type->size == 8;
}

bool IRGen::isIntegerType(TypeInfo::ConstPointer type) {
    return isSignedType(type) || isUnsignedType(type);
}

bool IRGen::isPointerType(TypeInfo::ConstPointer type) {
    return type && type->isPointer();
}

// ============================================================================
// Intrinsic Code Generation
// ============================================================================

// Special handler for recv() with actual return type (not __coro_recv's i64)
VReg IRGen::genRecvIntrinsic(TypeInfo::ConstPointer actualReturnType, int32_t& owned) {
    // __coro_recv returns raw bits in a GPR -- declared i64, so a full word
    // whatever the coroutine's message type turns out to be.
    VReg gprReg = allocGprWord();
    VRegArgs recvArgs = {};
    std::vector<TypeInfo::ConstPointer> recvArgTypes = {};
    emit(Instr::call(callables_.builtins().coro_recv, recvArgs, std::move(recvArgTypes), gprReg, false, 0, nullptr));
    // The result is OWNED, so whatever consumes it takes it and an unconsumed one is
    // dropped.
    return takeReceivedWord(gprReg, actualReturnType, owned);
}

std::pair<VReg, TypeInfo::ConstPointer> IRGen::resolveExecutableHandle(const Node& arg) {
    TypeInfo::ConstPointer argType = getExprType(arg);

    // Peel pointer levels to find the executable the argument ultimately names.
    // One level is the ordinary case since the intrinsics take a borrow; more
    // than one arrives the same way it does for actors (a container iteration
    // binding a `coroutine<T>*` element as `coroutine<T>**`).
    int derefs = 0;
    TypeInfo::ConstPointer execType = argType;
    while (execType && execType->isPointer() && execType->base) {
        execType = execType->base;
        ++derefs;
    }
    if (!execType || !execType->isCoroutine()) {
        return {NO_REG, nullptr};
    }

    VReg reg = genExpr(arg, nullptr, NO_REG);
    for (int i = 0; i < derefs; ++i) {
        VReg loaded = allocGprWord();   // one pointer level peeled off
        emit(Instr::mov_rm(loaded, reg, 0));
        freeGpr(reg);
        reg = loaded;
    }
    return {reg, execType};
}

VReg IRGen::genFpMathIntrinsic(ISymbol name, TypeInfo::ConstPointer type,
                               const NodeList& args) {
    enum class Kind { Sqrt, Fma, Round, Fabs, Copysign };
    Kind kind;
    int mode = 0;   // ROUNDSD's: 0 nearest-even, 1 floor, 2 ceil, 3 truncate
    if (name == ISYM("__sqrt")) kind = Kind::Sqrt;
    else if (name == ISYM("__fma")) kind = Kind::Fma;
    else if (name == ISYM("__roundeven")) kind = Kind::Round;
    else if (name == ISYM("__floor")) { kind = Kind::Round; mode = 1; }
    else if (name == ISYM("__ceil")) { kind = Kind::Round; mode = 2; }
    else if (name == ISYM("__trunc")) { kind = Kind::Round; mode = 3; }
    else if (name == ISYM("__fabs")) kind = Kind::Fabs;
    else if (name == ISYM("__copysign")) kind = Kind::Copysign;
    else return NO_REG;
    const bool f64 = isDoubleType(type);
    VRegArgs x;
    for (const auto& a : args) x.push_back(genExpr(*a, type, NO_REG));
    const int64_t sign = fpSignBit(type);
    const int64_t magnitude = f64 ? ~sign : (~sign & int64_t(0xFFFFFFFF));
    VReg rd = allocXmmFor(type);
    switch (kind) {
        case Kind::Sqrt:
            emit(Instr::sse_rr(f64 ? Op::SQRTSD_RR : Op::SQRTSS_RR, rd, x[0], NO_REG));
            break;
        case Kind::Round: {
            Instruction r = Instr::sse_rr(f64 ? Op::ROUNDSD_RRI : Op::ROUNDSS_RRI, rd, x[0], NO_REG);
            r.imm = mode | 8;   // 8: an inexact result raises no precision exception
            emit(r);
            break;
        }
        case Kind::Fma: {   // _fma(a, b, c) = a * b + c, one rounding
            Instruction f = Instr::sse_rr(f64 ? Op::FMA_SD_RRR : Op::FMA_SS_RRR, rd, x[2], x[0]);
            f.rs3 = x[1];
            f.size = 8;
            emit(f);
            break;
        }
        case Kind::Fabs: {
            VReg m = emitFpConstBits(type, magnitude);
            emit(Instr::sse_rr(Op::ANDPD_RR, rd, x[0], m));
            freeXmm(m);
            break;
        }
        case Kind::Copysign: {   // x's magnitude, y's sign
            VReg mm = emitFpConstBits(type, magnitude);
            VReg ms = emitFpConstBits(type, sign);
            VReg mag = allocXmmFor(type);
            VReg sgn = allocXmmFor(type);
            emit(Instr::sse_rr(Op::ANDPD_RR, mag, x[0], mm));
            emit(Instr::sse_rr(Op::ANDPD_RR, sgn, x[1], ms));
            emit(Instr::sse_rr(Op::ORPD_RR, rd, mag, sgn));
            freeXmm(mm); freeXmm(ms); freeXmm(mag); freeXmm(sgn);
            break;
        }
    }
    for (VReg v : x) freeXmm(v);
    return rd;
}

// The built-in bit_cast<T>(v): one register move, so a reinterpret of a constant folds and a
// vector loop can widen one. MOVD is the 32-bit move and zero-extends, matching a u32 / float
// held in a 64-bit register.
VReg IRGen::genBitCast(const Node& expr) {
    const Node& arg = *expr.call.args[0];
    const TypeInfo::ConstPointer from = getExprType(arg)->unwrap();
    const TypeInfo::ConstPointer to = expr.call.inferredType;
    const VReg src = genExpr(arg, from, NO_REG);
    if (types_.isFloatingPoint(to)) {
        const VReg result = allocXmmFor(to);
        emit(Instr::lift_xr(result, src, static_cast<uint8_t>(to->size)));
        freeGpr(src);
        return result;
    }
    const VReg result = allocGprFor(to);
    if (from->isPointer()) {   // the same register, read as an integer
        emit(Instr::mov_rr(result, src));
        freeGpr(src);
        return result;
    }
    emit(from->size == 8 ? Instr::movq_rx(result, src) : Instr::movd_rx(result, src));
    freeXmm(src);
    return result;
}

// =========================================================================
// Inline trivial intrinsics for buffers and strings
// =========================================================================
bool IRGen::tryGenBufferIntrinsic(ISymbol name, const IntrinsicArgs& args, VReg& out) {
    if (args.size() == 1) {
        TypeInfo::ConstPointer argType = getExprType(*args[0]);

        // Buffer intrinsics: len, empty (compile-time constants)
        if (argType && argType->isBuffer()) {
            size_t count = argType->elementCount();
            if (name == ISYM("len")) {
                VReg resultReg = allocGprFor(types_.builtins().t_size_t);
                emit(Instr::mov_ri(resultReg, static_cast<int64_t>(count)));
                out = resultReg;
                return true;
            }
            if (name == ISYM("empty")) {
                VReg resultReg = allocGprFor(types_.builtins().t_bool);
                emit(Instr::mov_ri(resultReg, count == 0 ? 1 : 0));
                out = resultReg;
                return true;
            }
            if (name == ISYM("begin")) {
                // begin(buf) -> buffer address
                out = genExpr(*args[0], nullptr, NO_REG);
                return true;
            }
            if (name == ISYM("end")) {
                // end(buf) -> buffer address + total size
                VReg ptrReg = genExpr(*args[0], nullptr, NO_REG);
                VReg sizeReg = allocGprWord();   // byte offset added to a pointer
                emit(Instr::mov_ri(sizeReg, static_cast<int64_t>(argType->size)));
                emit(Instr::add_rr(ptrReg, ptrReg, sizeReg));
                freeGpr(sizeReg);
                out = ptrReg;
                return true;
            }
            if (name == ISYM("back")) {
                // back(buf) -> buffer address + total size - elemSize
                VReg ptrReg = genExpr(*args[0], nullptr, NO_REG);
                size_t elemSize = argType->base->size;
                VReg offReg = allocGprWord();   // byte offset added to a pointer
                emit(Instr::mov_ri(offReg, static_cast<int64_t>(argType->size - elemSize)));
                emit(Instr::add_rr(ptrReg, ptrReg, offReg));
                freeGpr(offReg);
                out = ptrReg;
                return true;
            }
        }

        // Container intrinsics (len, empty) for umap/omap/uset/oset are provided
        // by std functions and handled through the normal function call path.
    }

    // Buffer intrinsics with 2 args: find(buf, val), contains(buf, val)
    if (args.size() == 2) {
        TypeInfo::ConstPointer firstArgType = getExprType(*args[0]);
        if (firstArgType && firstArgType->isBuffer() &&
            (name == ISYM("find") || name == ISYM("contains"))) {
            out = genBufferFind(args, firstArgType, name == ISYM("find"));
            return true;
        }
    }
    return false;
}

// find(buf, val) / contains(buf, val), inlined as a small loop so both interpreter and
// JIT produce identical native code with no dependency on per-instruction type metadata.
VReg IRGen::genBufferFind(const IntrinsicArgs& args, TypeInfo::ConstPointer firstArgType,
                          bool isFindNotContains) {
    size_t count = firstArgType->elementCount();
    size_t elemSize = firstArgType->base ? firstArgType->base->size : 8;
    bool elemSigned = firstArgType->base ? types_.isSigned(firstArgType->base) : false;

    VReg baseReg = genArgumentAddress(*args[0], firstArgType);
    VReg valReg = genExpr(*args[1], nullptr, NO_REG);

    // The loop below compares idx against count with a full-width
    // CMP_RR + JAE, and `find` returns a size_t index (or NPOS).
    VReg idxReg = allocGprWord();
    emit(Instr::mov_ri(idxReg, 0));

    VReg resultReg = allocGprWord();

    auto condBlock = createBlock(ISYM("buf_find.cond"));
    auto bodyBlock = createBlock(ISYM("buf_find.body"));
    auto advanceBlock = createBlock(ISYM("buf_find.advance"));
    auto foundBlock = createBlock(ISYM("buf_find.found"));
    auto notFoundBlock = createBlock(ISYM("buf_find.notfound"));
    auto doneBlock = createBlock(ISYM("buf_find.done"));

    emit(Instr::jmp(condBlock));
    addSuccessor(currentBlock_, condBlock);

    // Condition: idx < count
    setCurrentBlock(condBlock);
    VReg countReg = allocGprWord();
    emit(Instr::mov_ri(countReg, static_cast<int64_t>(count)));
    emit(Instr::cmp_rr(idxReg, countReg));
    freeGpr(countReg);
    emit(Instr::jae(notFoundBlock));  // unsigned: idx >= count -> not found
    emit(Instr::jmp(bodyBlock));
    addSuccessor(condBlock, bodyBlock);
    addSuccessor(condBlock, notFoundBlock);

    // Body: load element, compare
    setCurrentBlock(bodyBlock);
    VReg elemAddrReg = allocGprWord();
    if (elemSize == 1) {
        // addr = base + idx (no multiply needed)
        emit(Instr::mov_rr(elemAddrReg, baseReg));
        emit(Instr::add_rr(elemAddrReg, elemAddrReg, idxReg));
    } else {
        // addr = base + idx * elemSize
        VReg scaledIdx = allocGprWord();   // byte offset
        emit(Instr::mov_ri(scaledIdx, static_cast<int64_t>(elemSize)));
        emit(Instr::imul_rr(scaledIdx, scaledIdx, idxReg));
        emit(Instr::mov_rr(elemAddrReg, baseReg));
        emit(Instr::add_rr(elemAddrReg, elemAddrReg, scaledIdx));
        freeGpr(scaledIdx);
    }
    VReg elemReg = allocGprFor(firstArgType->base);
    emitLoad(elemReg, elemAddrReg, 0, static_cast<uint8_t>(elemSize), elemSigned);
    freeGpr(elemAddrReg);
    emit(Instr::cmp_rr(elemReg, valReg));
    freeGpr(elemReg);
    emit(Instr::je(foundBlock));
    emit(Instr::jmp(advanceBlock));
    addSuccessor(bodyBlock, foundBlock);
    addSuccessor(bodyBlock, advanceBlock);

    // Advance: its own block, so `found` reads the index the compare matched rather
    // than the incremented one (no def may follow a conditional jump).
    setCurrentBlock(advanceBlock);
    VReg oneReg = allocGprWord();
    emit(Instr::mov_ri(oneReg, 1));
    emit(Instr::add_rr(idxReg, idxReg, oneReg));
    freeGpr(oneReg);
    emit(Instr::jmp(condBlock));
    addSuccessor(advanceBlock, condBlock);

    // Found
    setCurrentBlock(foundBlock);
    if (isFindNotContains) {
        emit(Instr::mov_rr(resultReg, idxReg));
    } else {
        emit(Instr::mov_ri(resultReg, 1));
    }
    emit(Instr::jmp(doneBlock));
    addSuccessor(foundBlock, doneBlock);

    // Not found
    setCurrentBlock(notFoundBlock);
    if (isFindNotContains) {
        emit(Instr::mov_ri(resultReg, -1));
    } else {
        emit(Instr::mov_ri(resultReg, 0));
    }
    emit(Instr::jmp(doneBlock));
    addSuccessor(notFoundBlock, doneBlock);

    setCurrentBlock(doneBlock);
    freeGpr(idxReg);
    freeGpr(baseReg);
    freeGpr(valReg);
    return resultReg;
}

// The status queries need only the handle value, not the yield type, so they
// share one wrapper. An argument that is not an executable shape at all falls
// back to a plain genExpr: these arms key off the intrinsic name alone, and
// resolveExecutableHandle emits nothing when it declines.
VReg IRGen::genCoroHandleArg(const Node& argNode) {
    auto [reg, execType] = resolveExecutableHandle(argNode);
    return execType ? reg : genExpr(argNode, nullptr, NO_REG);
}

// __coro_status(coro): the i64 status. A word, because dead/suspended/running then
// overwrite it with a SETcc bool and a spill between the two must keep the whole status.
VReg IRGen::emitCoroStatusCall(const Node& argNode) {
    VReg coroReg = genCoroHandleArg(argNode);
    VReg statusReg = allocGprWord();   // intrinsic declared to return i64
    VRegArgs statusArgs = {coroReg};
    std::vector<TypeInfo::ConstPointer> statusArgTypes = {types_.builtins().t_i64};
    emit(Instr::call(callables_.builtins().coro_status, statusArgs, std::move(statusArgTypes), statusReg, false, -1, nullptr));
    freeGpr(coroReg);
    return statusReg;
}

// =========================================================================
// Coroutine/Generator Intrinsics
// Map source-level intrinsics to internal implementations
// =========================================================================
bool IRGen::tryGenCoroutineIntrinsic(ISymbol name, const IntrinsicArgs& args, VReg& out) {
    if (name == ISYM("resume") && args.size() == 1) {
        out = genCoroResume(args);
        return true;
    }

    // status(coro) -> __coro_status(coro)
    if (name == ISYM("status") && args.size() == 1) {
        out = emitCoroStatusCall(*args[0]);
        return true;
    }

    // dead/suspended/running(coro) -> __coro_status(coro) == that ExecutableStatus
    if (args.size() == 1 && (name == ISYM("dead") || name == ISYM("suspended") || name == ISYM("running"))) {
        ExecutableStatus want = name == ISYM("dead") ? ExecutableStatus::Dead
                              : name == ISYM("suspended") ? ExecutableStatus::Suspended
                              : ExecutableStatus::Running;
        VReg statusReg = emitCoroStatusCall(*args[0]);
        emit(Instr::cmp_ri(statusReg, static_cast<int64_t>(want)));
        emit(Instr::sete_r(statusReg));
        out = statusReg;
        return true;
    }

    // send(coro, value) -> __coro_send(coro, value)
    if (name == ISYM("send") && args.size() == 2) {
        out = genCoroSend(args);
        return true;
    }

    // Note: generators have no hasNext/next intrinsics -- they use resume(),
    // which returns ExecutableResult<T>, same as coroutines.
    return false;
}

// resume(coro/gen) -> ExecutableResult<T>
// Calls __coro_resume(handle, result_ptr, payload_offset, payload_size) which writes
// the tagged result directly into the caller-provided stack slot.
VReg IRGen::genCoroResume(const IntrinsicArgs& args) {
    // Get the handle value and the coroutine/generator type behind it. The
    // argument may be the handle itself or a `coroutine<T>*` borrow.
    auto [coroReg, execType] = resolveExecutableHandle(*args[0]);
    if (!execType) {
        throw std::runtime_error("resume() on non-coroutine/generator type");
    }
    TypeInfo::ConstPointer yieldType = execType->yieldType();
    if (!yieldType) {
        throw std::runtime_error("resume() on non-coroutine/generator type");
    }

    // Get ExecutableResult<T> type from the type registry
    auto resultType = types_.registerExecutableResult(yieldType);
    size_t payloadOffset = resultType->payloadOffset();
    size_t payloadSize = yieldType->size;

    // Allocate stack slot for ExecutableResult<T>
    VReg resultSlot = allocStackSlot(static_cast<int32_t>(resultType->size),
                                      static_cast<int32_t>(resultType->alignment));

    // Call __coro_resume(handle, result_ptr, payload_offset, payload_size)
    VReg offsetReg = allocGprFor(types_.builtins().t_i64);
    VReg sizeReg = allocGprFor(types_.builtins().t_i64);
    emit(Instr::mov_ri(offsetReg, static_cast<int64_t>(payloadOffset)));
    emit(Instr::mov_ri(sizeReg, static_cast<int64_t>(payloadSize)));

    VRegArgs resumeArgs = {coroReg, resultSlot, offsetReg, sizeReg};
    std::vector<TypeInfo::ConstPointer> resumeArgTypes = {
        types_.builtins().t_i64, types_.builtins().t_byte_ptr,
        types_.builtins().t_i64, types_.builtins().t_i64
    };
    emit(Instr::call(callables_.builtins().coro_resume, resumeArgs, std::move(resumeArgTypes), NO_REG, false, -1, nullptr));
    freeGpr(coroReg);
    freeGpr(offsetReg);
    freeGpr(sizeReg);

    // resultSlot now contains the full ExecutableResult<T>.
    // For small enums (<= 8 bytes), load the value into a register to
    // follow the genExpr convention (value in reg, not pointer).
    if (!resultType->isAddressCarried()) {
        VReg valueReg = allocGprFor(resultType);
        emitLoad(valueReg, resultSlot, 0,
                              static_cast<uint8_t>(resultType->size), false);
        freeGpr(resultSlot);
        return valueReg;
    }
    return resultSlot;
}

// Whether `t` is an actor handle reached through a pointer (actor<X>**, as a container's
// iteration binds it), past a `const` at either level. isPointer() unwraps const and `base`
// does not, so the test written on `t->base` took the handle `actor<X>* const` -- a field read
// through a `const S*` -- for a slot, and loaded through the handle: the actor's first word was
// sent the message, or, since handles are ids, an access violation.
static bool isActorHandleSlot(TypeInfo::ConstPointer t) {
    if (!t) return false;
    t = t->unwrap();
    if (t->kind != TypeInfo::Kind::POINTER || !t->base) return false;
    TypeInfo::ConstPointer inner = t->base->unwrap();
    return inner->kind == TypeInfo::Kind::POINTER && inner->base && inner->base->isActor();
}

// An actor handle argument: auto-deref actor<X>** -> actor<X>*, the one-level load the
// call site needs when it passes actor<X>**.
VReg IRGen::genActorHandleArg(const Node& argNode) {
    VReg reg = genExpr(argNode, nullptr, NO_REG);
    if (isActorHandleSlot(getExprType(argNode))) {
        VReg deref = allocGprWord();   // actor<X>* loaded from a slot
        emit(Instr::mov_rm(deref, reg, 0));
        freeGpr(reg);
        reg = deref;
    }
    return reg;
}

VReg IRGen::emitActorHandleCall(const CallableInfo* target, const IntrinsicArgs& args,
                                bool hasResult) {
    VRegArgs callArgs = {genActorHandleArg(*args[0])};
    for (size_t i = 1; i < args.size(); ++i)
        callArgs.push_back(genExpr(*args[i], nullptr, NO_REG));
    // The intrinsics are declared to return i64; one without a result still needs a
    // register for the call to write, discarded here.
    VReg resultReg = allocGprWord();
    std::vector<TypeInfo::ConstPointer> callArgTypes(callArgs.size(), types_.builtins().t_i64);
    emit(Instr::call(target, callArgs, std::move(callArgTypes), resultReg, false, 0, nullptr));
    for (VReg r : callArgs) freeGpr(r);
    if (hasResult) return resultReg;
    freeGpr(resultReg);
    return NO_REG;
}

// ---------------------------------------------------------------------
// Per-actor builtins: alive / kill / wait_for_actor / monitor / demonitor
// ---------------------------------------------------------------------
// registerActorIntrinsics installs (actor<X>*, ...) overloads of these
// names. Overload resolution picks them up -- including auto-deref of
// actor<X>** at the call site (e.g. umap iteration's `for docs: k, v`
// binds v as V*, and V is already actor<X>*, so v is actor<X>**). The
// resolved callable's intrinsicHandler is nullptr, so IRGen MUST
// rewrite the call here. We trigger off the *resolved callable's*
// signature (sig[1] is the actor pointer, possibly reached via auto-
// deref from the call-site arg) rather than the call-site arg type --
// that's how send (genCall's tryGenIdentifierCall) does it. genActorHandleArg does the
// one-level deref load when the call site passes actor<X>**.
bool IRGen::tryGenActorIntrinsic(const CallableInfo* resolved, ISymbol name,
                                 const IntrinsicArgs& args, VReg& out) {
    const auto& sig = resolved->signature;
    const bool firstParamIsActorPtr = sig.size() >= 2 && sig[1] && sig[1]->isPointer() &&
                                      sig[1]->base && sig[1]->base->isActor();
    const auto& b = callables_.builtins();
    if (firstParamIsActorPtr) {
        if (name == ISYM("alive") && args.size() == 1) {
            out = emitActorHandleCall(b.actor_alive, args, true);
            return true;
        }
        if (name == ISYM("kill") && args.size() == 1) {
            out = emitActorHandleCall(b.actor_kill, args, false);
            return true;
        }
        if (name == ISYM("wait_for_actor") && args.size() == 2) {
            out = emitActorHandleCall(b.actor_wait, args, true);
            return true;
        }
        if (name == ISYM("actor_exit_reason") && args.size() == 1) {
            out = emitActorHandleCall(b.actor_exit_reason, args, true);
            return true;
        }
        if (name == ISYM("actor_preemption_count") && args.size() == 1) {
            out = emitActorHandleCall(b.actor_preemption_count, args, true);
            return true;
        }
    }

    // monitor(actor<T>* target, closure(i64,ExitReason,string) -> M) -> i64
    //
    // Synthesise a per-call-site thunk that the runtime calls on target
    // death (or synchronously here, if target is already Dead) — it
    // invokes the user closure, packs M, sends to the watcher, drops
    // the closure. Then emit the install call:
    //   __actor_monitor_install(target, watcher=__actor_self(),
    //                            FUNC_ADDR(thunk), closureValue) -> ref
    if (name == ISYM("monitor") && args.size() == 2 && firstParamIsActorPtr) {
        if (sig.size() == 3 && sig[2] && sig[2]->isClosure()) {
            TypeInfo::ConstPointer closureType = sig[2];
            // The CLOSURE ARGUMENT's position identifies this call site, and is stable across
            // IRGen instances where a per-IRGen counter is not -- see genMonitorThunkFn.
            const CallableInfo* thunk = genMonitorThunkFn(closureType,
                                                          args[1]->line, args[1]->column);
            if (!thunk) {
                // Synthesis failed (no string ctor / malformed closure
                // type). Fall through to the generic indirect path --
                // it'll trip the asserts and surface a real diagnostic
                // instead of silently producing a half-installed monitor.
            } else {
                out = emitMonitorInstall(genActorHandleArg(*args[0]), *args[1], closureType, thunk);
                return true;
            }
        }
    }

    // monitor_by_id(i64 target_handle, closure(...) -> void) -> i64
    //
    // Same lowering as `monitor` above except the target is already
    // an i64 -- skip genActorHandleArg. The thunk synth, closure
    // ownership transfer, watcher = __actor_self() resolution,
    // and __actor_monitor_install call are otherwise identical.
    if (name == ISYM("monitor_by_id") && args.size() == 2) {
        if (sig.size() == 3 && sig[2] && sig[2]->isClosure()) {
            TypeInfo::ConstPointer closureType = sig[2];
            // Same call-site position rather than a counter, for the reason above.
            const CallableInfo* thunk = genMonitorThunkFn(closureType,
                                                          args[1]->line, args[1]->column);
            if (thunk) {
                VReg handleReg = genExpr(*args[0], nullptr, NO_REG);   // already i64
                out = emitMonitorInstall(handleReg, *args[1], closureType, thunk);
                return true;
            }
        }
    }

    if (name == ISYM("demonitor") && args.size() == 2 && firstParamIsActorPtr) {
        out = genActorDemonitor(args);
        return true;
    }
    return false;
}

// demonitor(actor<T>* target, i64 ref) -> bool
//
//   __actor_demonitor(target, ref, &outClosureSlot) -> bool
//   if returned true: phorm_destroy_closure(&outClosureSlot)
//
// The runtime hands the closure value back via the out-param
// because monitor() transferred ownership to the entry; demonitor
// is the one path that takes ownership back, so it's responsible
// for the cleanup. The closure type's destructor handles the env
// generically (env_size + env_drop_fn live in the closure handle).
VReg IRGen::genActorDemonitor(const IntrinsicArgs& args) {
    VReg handleReg = genActorHandleArg(*args[0]);
    VReg refReg = genExpr(*args[1], nullptr, NO_REG);

    // Slot for outClosureValue.
    VReg slotReg = allocStackSlot(8, 8);
    int32_t slotOff = stackOffset_;
    emitInlineZero(slotReg, 8);

    VReg resultReg = allocGprWord();   // intrinsic declared to return i64
    {
        VRegArgs dArgs = {handleReg, refReg, slotReg};
        std::vector<TypeInfo::ConstPointer> dArgTypes = {
            types_.builtins().t_i64,
            types_.builtins().t_i64,
            types_.builtins().t_byte_ptr};
        emit(Instr::call(callables_.builtins().actor_demonitor, dArgs,
                         std::move(dArgTypes), resultReg, false, 0, nullptr));
    }

    // If the demonitor succeeded, drop the closure stored in the
    // slot. phorm_destroy_closure is no-op when *slot is zero, which
    // also covers the not-found path (slot was zero-initialised
    // above). So we don't need an explicit branch on resultReg.
    (void)slotOff;
    {
        VRegArgs dropArgs = {slotReg};
        std::vector<TypeInfo::ConstPointer> dropArgTypes = {
            types_.builtins().t_byte_ptr};
        emitVoidCall(callables_.builtins().destroy_closure,
                     dropArgs, std::move(dropArgTypes), 0);
    }

    freeGpr(handleReg);
    freeGpr(refReg);
    freeGpr(slotReg);
    return resultReg;
}

// send(coro, value) -> __coro_send(coro, value)
// For large value types (> 8 bytes), pass pointer to the value
VReg IRGen::genCoroSend(const IntrinsicArgs& args) {
    // Get the coroutine's message type for implicit conversion (e.g., char* -> string)
    // Actor send never reaches here -- genCall rewrites it to __actor_send.
    auto [coroReg, coroType] = resolveExecutableHandle(*args[0]);
    if (!coroType) {
        throw std::runtime_error("send() on non-coroutine type");
    }
    TypeInfo::ConstPointer expectedMsgType = coroType->messageType();
    TypeInfo::ConstPointer valueType = expectedMsgType ? expectedMsgType : getExprType(*args[1]);
    // SEND MOVES an owning message: the coroutine owns what its recv returns (the checker marks
    // a sent variable moved), and the runtime drops one nobody receives (the coroutine dies
    // first, or this send is rejected).
    const SentMessage msg = genSentMessage(*args[1], valueType, "send");
    VRegArgs sendArgs = {coroReg, msg.word, msg.dropFn, msg.boxed};
    std::vector<TypeInfo::ConstPointer> sendArgTypes = {
        types_.builtins().t_i64, types_.builtins().t_i64,
        types_.builtins().t_byte_ptr, types_.builtins().t_i64};
    emit(Instr::call(callables_.builtins().coro_send, sendArgs, std::move(sendArgTypes), NO_REG, false, -1, nullptr));
    freeGpr(coroReg);
    freeGpr(msg.word);
    freeGpr(msg.dropFn);
    freeGpr(msg.boxed);
    return NO_REG;  // void return
}

VReg IRGen::genIntrinsic(const CallableInfo* resolved, const NodeList& args) {
    ISymbol name = resolved->name;
    TypeInfo::ConstPointer returnType = resolved->returnType();

    VReg out = NO_REG;
    if (const VReg r = genFpMathIntrinsic(name, returnType, args); r != NO_REG) return r;
    if (tryGenBufferIntrinsic(name, args, out)) return out;
    if (tryGenActorIntrinsic(resolved, name, args, out)) return out;
    if (tryGenCoroutineIntrinsic(name, args, out)) return out;

    // Generate arguments into virtual registers
    // Get expected parameter types from signature for auto-deref
    // signature[0] = return type, signature[1..n] = parameter types
    const auto& signature = resolved->signature;
    VRegArgs argRegs;
    std::vector<TypeInfo::ConstPointer> argTypes;
    for (size_t i = 0; i < args.size(); ++i) {
        // Pass expected type for auto-deref (e.g., loop variable T* -> T)
        TypeInfo::ConstPointer expectedType = (i + 1 < signature.size()) ? signature[i + 1] : nullptr;
        argRegs.push_back(genExpr(*args[i], expectedType, NO_REG));
        argTypes.push_back(getExprType(*args[i]));
    }

    // Determine if intrinsic returns a value
    bool hasResult = returnType && returnType->name != sym::TYPE_VOID;

    // Allocate virtual register for result if needed
    VReg resultReg = NO_REG;
    if (hasResult) {
        // stampCallReturnCanon below advertises returnType's width on the CALL,
        // and every call-completion boundary canonicalizes to it -- so the
        // register holds a returnType-class value, not the callee's raw bytes.
        if (types_.isFloatingPoint(returnType)) {
            resultReg = allocXmmFor(returnType);
        } else {
            resultReg = allocGprFor(returnType);
        }
    }

    // Use mangled name from resolved callable (already type-specific)
    // Emit CALL with virtual registers - lowering/interpreter handles the rest
    Instruction callInstr = Instr::call(resolved, argRegs, std::move(argTypes), resultReg,
                                        returnType && types_.isFloatingPoint(returnType), 0, nullptr);

    emit(std::move(callInstr));
    // Deliberately NOT beginCall/finishCall. This is genIntrinsic: the callee
    // is a C++ handler reading the interpreter's register file directly, with
    // its own convention. Putting it through prepareCallResult would prepend a
    // hidden return pointer the handler never reads. The narrow-int stamp is
    // still wanted, hence the bare call with an empty record.
    stampCallReturnCanon(returnType, PendingAggRet{});

    // Free argument registers
    for (auto reg : argRegs) {
        freeGpr(reg);
    }

    return resultReg;
}

// ============================================================================
// Instruction Emission
// ============================================================================

void IRGen::emit(Instruction instr) {
    assert(currentBlock_ != nullptr);
    if (!callableOwnedBy(instr.callTarget(), callables_)) {
        throwForeignCallable(instr.callTarget(), callables_, std::string("IRGen::emit in '")
            + (currentFunc_ ? currentFunc_->name.c_str() : "?") + "'");
    }

    // Track max outgoing args for stack frame allocation
    if (isCallOp(instr.op)) {
        size_t numArgs = instr.callArgs.size();
        if (numArgs > x64::NUM_PARAM_REGS) {
            size_t overflowArgs = numArgs - x64::NUM_PARAM_REGS;
            maxOutgoingArgs_ = std::max(maxOutgoingArgs_, overflowArgs);
        }
    }

    // `trace-tbaa`: every scalar access, with where it came from. tagLastAccess
    // prints the tag under it, so an access with no tag line is untagged.
    static const bool traceTbaa = kTraceTbaa.asBool();
    if (traceTbaa && isScalarAccessOp(instr.op)) {
        std::string chain;
        for (const Node* n : genNodes_) {
            if (!chain.empty()) chain += '>';
            chain += nodeKindName(n->kind);
        }
        const int line = genNodes_.empty() ? 0 : genNodes_.back()->line;
        std::fprintf(stderr, "[tbaa] %s L%d %s: %s\n",
                     currentFunc_ ? currentFunc_->name.c_str() : "?", line,
                     chain.empty() ? "(no expression)" : chain.c_str(),
                     renderInstr(instr).c_str());
    }

    // Every access path ends here, the stores' several among them, so the buffer mark is
    // decided once for all of them.
    if (!bufferElemBytes_.empty() && (isScalarAccessOp(instr.op) || instr.op == Op::MOV_MI))
        markInBuffer(instr);
    if (!fieldAddrs_.empty()) {
        if (isScalarAccessOp(instr.op) || instr.op == Op::MOV_MI) tagFieldAccess(instr);
        const VReg written = InstrAccess::getDef(instr);
        if (written != NO_REG) fieldAddrs_.erase(written);
    }

    currentBlock_->instructions.push_back(std::move(instr));
}

// A scalar load or store: the accesses IRGen tags with a type-based alias class.
bool IRGen::isScalarAccessOp(Op op) {
    switch (op) {
        case Op::MOV_RM: case Op::MOVX_RM: case Op::MOV_MR:
        case Op::MOVSD_RM: case Op::MOVSD_MR: case Op::MOVSS_RM: case Op::MOVSS_MR:
            return true;
        default:
            return false;
    }
}

// Does a value of `type` need a narrow->64 canonicalization, and at what width?
// One home for the width rule, shared by the in-place and value forms below.
bool IRGen::narrowCanonSize(TypeInfo::ConstPointer type, uint8_t& outSize) {
    if (!type || !types_.isIntegral(type)) return false;
    if (type->size >= 8) return false;
    if (type->size != 1 && type->size != 2 && type->size != 4) return false;
    outSize = static_cast<uint8_t>(type->size);
    return true;
}

void IRGen::emitCallReturnExtension(VReg rd, TypeInfo::ConstPointer returnType) {
    uint8_t w = 0;
    if (rd == NO_REG || !narrowCanonSize(returnType, w)) return;
    Instruction ext;
    ext.op = Op::MOVX_RR;
    ext.rd = rd;
    ext.rs1 = rd;
    ext.size = w;
    if (types_.isSigned(returnType)) ext.setFlag(FLAG_SIGNED);
    emit(ext);
}

// The VALUE form of the canonicalization above, for ARRAY INDICES.
//
// WHY AN INDEX MIGHT NOT BE WIDENED IN PLACE. `emitCallReturnExtension` writes
// rd == rs1, so after the first array access the indexed VARIABLE'S OWN value IS
// the widened one, and later arithmetic on that variable reads THROUGH the
// extension. In a probe loop that puts the widen inside the CARRIED dependency
// chain:
//
//     v79 (phi) -> movx v80 -> mov v85 -> add +1 -> and mask -> v99 -> v79
//
// so the next iteration's increment waits on the extension -- a latency cost, not
// a correctness one, since sign-extension is value-preserving. gcc keeps the
// narrow recurrence in %eax and widens into a separate %rdx whose uses are all
// address operands.
//
// OFF BY DEFAULT (PHORM_IDX_WIDEN_VALUE), because it measures a regression: the
// carried chain becomes `inc ebx / and ebx` with the widen hanging off it in a
// separate register, which is gcc's shape, and it still loses (hmap_mixed
// +1.42%, qsort_int +12.76%). It fires on EVERY signed array index in the
// program, while the win only exists where the index is a loop-carried value
// that keeps being updated narrowly; everywhere else it adds a live value and
// defeats the scale fold. Making it pay needs a per-site test: apply it only
// when the index is a PHI whose narrow form is live across the back edge.
//
// It is also a DEFECT DETECTOR. The in-place widen writes rd == rs1, so the
// widened value keeps ONE name by accident. Turning this on gives it a SECOND
// name, and every pass that compares values by VREG IDENTITY rather than by
// value silently stops firing -- a latent defect that is live at defaults the
// moment anything else introduces a second name (unrolling, strength reduction
// and CSE all do). So a regression measured under this flag is evidence about
// the COMPILER, not about the flag.
VReg IRGen::emitWidenedValue(VReg src, TypeInfo::ConstPointer indexType) {
    uint8_t w = 0;
    if (src == NO_REG || !narrowCanonSize(indexType, w)) return src;
    VReg dst = allocGprWord();
    Instruction ext;
    ext.op = Op::MOVX_RR;
    ext.rd = dst;
    ext.rs1 = src;
    ext.size = w;
    if (types_.isSigned(indexType)) ext.setFlag(FLAG_SIGNED);
    emit(ext);
    return dst;
}

// x86 scales the FULL 64-bit index register, and a narrow op leaves its result
// zero-extended: an int32 -1 sits as 0x00000000FFFFFFFF, so `[base + index*4]`
// lands at `base + 16 GiB` instead of `base - 4`. The address-mode fold
// (amMatchIndex) also folds an ADD_RI/SUB_RI on the index into disp, which is
// only right on a correctly widened 64-bit offset. The interpreter reads a
// narrow value at its declared width and does not need this; the JIT does.
VReg IRGen::widenSignedIndex(VReg indexReg, TypeInfo::ConstPointer indexType) {
    static const bool valueWiden = kIdxWidenValue.asBool();
    if (!indexType || !types_.isSigned(indexType)) return indexReg;
    if (valueWiden) return emitWidenedValue(indexReg, indexType);
    emitCallReturnExtension(indexReg, indexType);
    return indexReg;
}

VReg IRGen::genIndexValue(const Node& index) {
    TypeInfo::ConstPointer written = getExprType(index);
    TypeInfo::ConstPointer readType = written ? written->readAs() : written;
    VReg reg = genExpr(index, readType != written ? readType : nullptr, NO_REG);
    return widenSignedIndex(reg, readType);
}

VReg IRGen::emitElementAddress(VReg arrayReg, VReg indexReg, size_t elemSize) {
    VReg offsetReg;
    if (elemSize == 1) {
        offsetReg = indexReg;
    } else if (elemSize == 2 || elemSize == 4 || elemSize == 8 || elemSize == 16) {
        // 3-address: offsetReg = indexReg << shift. Folding into a single
        // SHL_RI (instead of MOV_RR + SHL_RI offset,offset,K) lets
        // ConstProp see indexReg's reaching def directly -- e.g. `arr[0]`
        // folds the entire index*elemSize computation to a constant.
        // A byte offset that gets added to an address: full-width.
        offsetReg = allocGprWord();
        const uint8_t shift = (elemSize == 2) ? 1 : (elemSize == 4) ? 2 : (elemSize == 8) ? 3 : 4;
        emit(Instr::shl_ri(offsetReg, indexReg, shift));
        freeGpr(indexReg);
    } else {
        // General case: offsetReg = indexReg * sizeReg (3-address).
        offsetReg = allocGprWord();
        VReg sizeReg = allocGprWord();
        emit(Instr::mov_ri(sizeReg, static_cast<int64_t>(elemSize)));
        emit(Instr::imul_rr(offsetReg, indexReg, sizeReg));
        freeGpr(indexReg);
        freeGpr(sizeReg);
    }

    VReg addrReg = allocGprWord();   // address
    emit(Instr::add_rr(addrReg, arrayReg, offsetReg));
    freeGpr(arrayReg);
    if (offsetReg != indexReg) {
        freeGpr(offsetReg);
    }
    return addrReg;
}

// Lazy return extension. Rather than emit a MOVX after every
// narrow-int-returning CALL (a dead sext for the JIT, which
// reads the result narrowly), STAMP the just-emitted CALL with the return
// canonicalization width (size) + FLAG_SIGNED. The interpreter re-canonicalizes
// the return at the C++/JIT boundary (callJitCode) using this stamp -- an
// extern/runtime callee may leave garbage upper bits per the x86-64 ABI (the
// io_poll_tag case). Phorm callees self-canonicalize on their RETURN path, so a
// stamp there is a harmless no-op re-canonicalization. Same size/signedness
// rule as emitCallReturnExtension.
void IRGen::stampCallReturnCanon(TypeInfo::ConstPointer returnType, PendingAggRet aggRet) {
    // Complete a SysV register-aggregate call, in this order:
    //   CALL              -- defines nothing; value is in RAX:RDX / XMM0:XMM1
    //   LEA dest, [slot]  -- our own temp only; so nothing lived across the call
    //   MOV [dest+n], reg -- one store per eightbyte
    //
    // Clearing callResult is what stops the CALL claiming a def it does not
    // produce. Everything after it is ordinary IR -- an address defined by a
    // LEA and read by stores -- which every pass and both allocators already
    // handle.
    //
    // An address kept IN callResult as a use would span the call, and an
    // allocator can give such a cross-call operand RAX (`mov [rax], rax` over
    // the value just returned). An address that never spans the call cannot be
    // mis-coloured that way.
    if (aggRet.active && currentBlock_ && !currentBlock_->instructions.empty()) {
        Instruction& aggCall = currentBlock_->instructions.back();
        if (isCallOp(aggCall.op)) {
            aggCall.setCallResult(NO_REG);
            // The LEA goes between the call and the stores when the slot is
            // ours, so the address is materialised AFTER the call and nothing
            // has to survive it.
            if (aggRet.ownSlot) {
                // Copy out, THEN materialise our slot's address, THEN store --
                // the LEA sits between the halves so nothing has to survive the
                // call. Same two helpers as the other branch, so a change to
                // either half cannot apply to only one of these paths.
                VReg staged[2];
                emitAggregateReturnCopyOut(aggRet.type, staged);
                emitFrameAddr(aggRet.dest, aggRet.slotOffset);
                emitAggregateReturnStoreTo(aggRet.dest, aggRet.type, staged);
            } else {
                emitAggregateReturnStores(aggRet.dest, aggRet.type);
            }
            return;   // the narrow-int stamp below is for scalar returns only
        }
    }

    if (!returnType || !types_.isIntegral(returnType) || returnType->size >= 8) return;
    if (returnType->size != 1 && returnType->size != 2 && returnType->size != 4) return;
    if (!currentBlock_ || currentBlock_->instructions.empty()) return;
    Instruction& call = currentBlock_->instructions.back();
    if (call.op != OpRegistry::CALL && call.op != OpRegistry::CALL_INDIRECT) return;
    call.size = static_cast<uint8_t>(returnType->size);
    if (types_.isSigned(returnType)) call.setFlag(FLAG_SIGNED);
}

BasicBlock* IRGen::createBlock(ISymbol label) {
    auto block = std::make_unique<BasicBlock>(label);
    BasicBlock* ptr = block.get();
    currentFunc_->blocks.push_back(std::move(block));
    return ptr;
}

void IRGen::setCurrentBlock(BasicBlock* block) {
    currentBlock_ = block;
}

void IRGen::addSuccessor(BasicBlock* from, BasicBlock* to) {
    from->successors.push_back(to);
    to->predecessors.push_back(from);
}

// ============================================================================
// Auto-Dereference Support
// ============================================================================

VReg IRGen::applyAutoDeref(VReg srcReg, TypeInfo::ConstPointer srcType,
                                TypeInfo::ConstPointer expectedType,
                                VReg destAddr, int32_t& owned) {
    // If no expected type or types match, no deref needed
    if (!expectedType || !srcType || srcType == expectedType) {
        return srcReg;
    }

    // If srcType is pointer and expectedType matches its base, emit load.
    // Unwrap const on the pointee so a `const T*` (a `for c : const v`
    // container binder) derefs like a plain `T*` -- else it's read as its raw
    // pointer address in value contexts (`s += v`).
    // Exception: u8* is the generic pointer type — any pointer converts to u8*
    // without dereferencing (like void* in C). u8** → u8* is a pointer cast, not deref.
    // EXACT pointee match, or a deref the CHECKER already approved: `compatibility` admits
    // a pointer wherever its pointee converts, so `int*` where `size_t` is wanted
    // type-checks as "deref then widen", and testing only the exact match would emit no
    // load and hand on the ADDRESS.
    // Which derefs complete in place is TypeRegistry::derefLoadsInPlace, shared with the
    // checker's assignment between two pointers. A pointer read as a pointer (a pointer to a
    // pointer into a pointer the pointee binds, adding const) loads the pointer's own value.
    TypeInfo::ConstPointer pointee = srcType->pointee();
    if (types_.derefLoadsInPlace(srcType, expectedType)) {
        const bool wideningDeref = !srcType->pointsTo(expectedType) && !expectedType->isPointer();
        if (wideningDeref) {
            // Loaded at the POINTEE's width and signedness, never the target's: sizing by
            // the target would read 8 bytes out of a 4-byte int.
            VReg rd = allocGprFor(expectedType);
            emitLoad(rd, srcReg, 0, static_cast<uint8_t>(pointee->size),
                     types_.isSigned(pointee));
            tagLastAccess(pointee);
            freeGpr(srcReg);
            return rd;
        }
        // For address-carried types (>8 bytes like strings, and a buffer of any size) the
        // pointer IS the address we need - no dereferencing required.
        if (expectedType->isAddressCarried()) {
            return srcReg;
        }
        // Not address-carried, so a scalar or a small value: one load at its own width.
        VReg rd = loadThroughPtr(srcReg, expectedType);
        freeGpr(srcReg);
        return rd;
    }

    // Implicit type conversion via converting constructor
    if (types_.hasConstructor(expectedType)) {
        auto* ctor = callables_.findConvertingConstructor(expectedType, srcType);
        if (ctor) {
            // Rvalue-ref conversion (e.g. `move(a)` passed where Array<T> is
            // expected): genExprRaw returned the 8-byte *value* of the
            // source, but the move ctor's `T&&` parameter needs an *address*
            // of an lvalue it can read from and null. Spill the value to a
            // temp stack slot and pass the slot's address so `&src` inside
            // the ctor body dereferences real backing memory.
            if (srcType && srcType->isRvalueRef() && srcType->base) srcReg = addressOfValue(srcReg, srcType->base);
            // A constructor found by conversion-aware scoring takes a parameter the source itself
            // converts to (`return name;` of a `const char* name` where a Holder is wanted reaches
            // Holder(string) through string(const char*)): the source is converted to the
            // parameter first, as the declaration path's argument is (genConvertSource), or the
            // constructor reads the char* as a string. The parameter's temporary is a borrow,
            // dropped at its scope's end.
            TypeInfo::ConstPointer param = ctor->signature.size() > 1 ? ctor->signature[1] : nullptr;
            if (param && types_.hasConstructor(param) && callables_.findConvertingConstructor(param, srcType)) {
                int32_t paramOwned = INT32_MIN;
                srcReg = applyAutoDeref(srcReg, srcType, param, NO_REG, paramOwned);
                srcType = param;
            }
            // The converted value is what the consumer gets; the source stays its scope's.
            VReg destReg = emitConvertingConstruct(ctor, expectedType, srcType, srcReg, destAddr, owned);
            // emitConvertingConstruct returns the destination *address*.
            // Callers of genExpr for ≤8-byte types expect the *value* in
            // a register (large types use the address directly). Load the
            // constructed value so the calling convention stays consistent.
            if (destAddr == NO_REG && !expectedType->isAddressCarried()) {
                VReg val = allocGprFor(expectedType);
                emitLoad(val, destReg, 0, static_cast<uint8_t>(expectedType->size),
                         types_.isSigned(expectedType));
                freeGpr(destReg);
                return val;
            }
            return destReg;
        }
    }

    // Numeric widening to a floating-point target. The type checker permits
    // int->float/double and float->double implicitly (narrowing requires an
    // explicit cast, lowered as CAST_EXPR before reaching here). In a generic
    // body a cross-type-param assignment such as `V1 v = e[i].v` (V1=double,
    // V2=int) arrives here as int->double with no conversion node attached:
    // V1 and V2 looked compatible while abstract, so the type checker never
    // marked a conversion, and genExprRaw produced the integer in a GPR.
    // Bridge it to the FP register via ensureInXmm (cvtsi2sd / cvtss2sd) —
    // otherwise the consumer (e.g. the float var-decl path) would MOVSD a
    // stale XMM and read garbage. Integer->integer widening needs no bridge:
    // the value already sits sign/zero-extended in its GPR.
    if (types_.isFloatingPoint(expectedType) && srcType &&
        (types_.isIntegral(srcType) || types_.isFloatingPoint(srcType))) {
        return ensureInXmm(srcReg, srcType, expectedType);
    }

    // Composite : auto-deref THEN widen. Actual is `T*` and expected is a
    // DIFFERENT numeric U where T widens to U (e.g. `float*` -> `double`
    // from `for float[] : x { log(x); }`). The earlier `srcType->base ==
    // expectedType` branch only handles the pointee EQUAL to expected ;
    // the numeric-widen branch above only handles a bare numeric source.
    // Neither fires for the composed case, and `compatibility()` DID
    // score it (cost 2 auto-deref + 5 widen = 7), so IRGen has to
    // physically realize the composition here. Load the pointee then
    // widen through ensureInXmm.
    //
    // Guard : also exclude the u8*-generic-ptr case that the deref-only
    // branch bypasses -- u8* is treated as an escape-hatch pointer, not
    // as a typed pointer to an int/char we should deref.
    if (srcType && srcType->isPointer() && srcType->base &&
        types_.isFloatingPoint(expectedType) && srcType->base != expectedType &&
        srcType != types_.builtins().t_byte_ptr &&
        (types_.isIntegral(srcType->base) || types_.isFloatingPoint(srcType->base))) {
        // Load *src into a register whose class matches the pointee type (a GPR
        // integer is sign/zero-extended per its signedness).
        VReg loaded = loadThroughPtr(srcReg, srcType->base);
        freeGpr(srcReg);
        // Widen the loaded pointee value from `srcType->base` to `expectedType`
        // via ensureInXmm (handles both int->FP via cvtsi2s* and FP->FP via
        // cvtss2sd / cvtsd2ss).
        return ensureInXmm(loaded, srcType->base, expectedType);
    }

    // A change of signedness into a target narrower than 64 bits (`u8 b = c` of a char, `u32 u = i`,
    // `int i = u` of a u32, `u32 w = i8v`): the register holds the SOURCE's form, a char sign-extended,
    // where the target's is another, a u8 zero-extended, and code reading the target trusts its form
    // (widenSignedIndex does not widen an unsigned index). Converted as the explicit cast converts it,
    // so writing the conversion and leaving it implicit are one conversion. An unsigned source widened
    // into a wider target is the widening below: extending by the source is already the target's form.
    if (types_.isIntegral(srcType) && types_.isIntegral(expectedType) &&
        types_.isSigned(srcType) != types_.isSigned(expectedType) && expectedType->size < 8 &&
        !(!types_.isSigned(srcType) && expectedType->size > srcType->size)) {
        return genCastIntToInt(srcReg, srcType, expectedType);
    }

    // Integer widening from a narrower source (implicit up-convert : i8 -> int,
    // u8 -> size_t, u16 -> i32, ...). The value only occupies its low
    // srcType->size bytes : sized x86 arith writes just the operand-width
    // sub-register (`add al, 1` leaves EAX's high 24 bits stale), so a wider
    // consumer that reads the full register -- or a later MOVSXD/MOVZX keyed off
    // the WIDER type -- sees garbage in the high bits. Re-extend from the SOURCE
    // width and signedness now, exactly as genCast's same-signedness widening
    // path does for explicit casts. Interpreter-only runs never hit this
    // because the interpreter canonicalizes every sized-int result to full
    // 64-bit width ; the JIT does not, so `i8 t = i8(127)+i8(1); int r = t;`
    // would read r == 128 instead of -128 under -O0 (movsxd reading the stale EAX).
    //
    // INTO A FRESH REGISTER (coerce-widen-value). `srcReg` is often a VARIABLE's
    // own register -- a local, or an inlined parameter bound to the caller's
    // variable -- and widening it in place redefines that variable at the use. A
    // loop-invariant `u8 first` compared against an `int` inside a loop then has a
    // def in the loop, so SSA gives it a phi there and it is not invariant any more.
    // The fresh register leaves the variable alone.
    if (types_.isIntegral(srcType) && types_.isIntegral(expectedType) &&
        expectedType->size > srcType->size && srcType->size < 8) {
        return widenFromSource(srcReg, srcType);
    }

    // An AGGREGATE of another type where a struct is wanted, and nothing above converted it:
    // the checker accepted a conversion IRGen cannot find. Passing the address on as the
    // struct's reads the other type's bytes as the struct (`a = G`, `const u32<3> G`, would copy
    // the buffer as an Array: an absurd capacity from two elements).
    {
        const TypeInfo* src = TypeRegistry::withoutConst(srcType);
        if (src && src->isRvalueRef()) src = TypeRegistry::withoutConst(src->base);   // a move
        const TypeInfo* want = TypeRegistry::withoutConst(expectedType);
        if (src && want && src != want && want->isStruct() && (src->isBuffer() || src->isStruct()))
            throw std::runtime_error(std::string("IRGen: no conversion makes '") + expectedType->name.c_str() +
                                     "' from '" + srcType->name.c_str() +
                                     "', though the type checker accepted one");
    }
    return srcReg;
}

// The per-kind switch lives beside the node definitions it reads, as the free
// function exprInferredType (ast.cpp), so the TYPE CHECKER can read back what it
// stamps instead of duplicating its cases or re-running checkExpr.
// This stays as IRGen's spelling of it.
TypeInfo::ConstPointer IRGen::getExprType(const Node& expr) {
    return exprInferredType(expr, types_);
}
