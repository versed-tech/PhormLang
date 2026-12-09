// String Interning Benchmarks
// Compares two approaches:
// 1. Symbol (pointer-based) - pointer + length, like LLVM StringRef but interned
// 2. ISymbol (index-based) - u32 index into arena, like Rust's rustc Symbol
//
// References:
// - LLVM StringRef: https://llvm.org/doxygen/classllvm_1_1StringRef.html
// - Rust Symbol: https://github.com/rust-lang/rust/blob/master/compiler/rustc_span/src/symbol.rs
// - V8 AstRawString: https://v8.dev/blog/background-compilation
// - Fast Rust Interner: https://matklad.github.io/2020/03/22/fast-simple-rust-interner.html

#include <transphorm/ISymbol.h>
#include <transphorm/mix_hash.h>

#include <conphorm/catch.hpp>

#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <random>
#include <string>
#include <cstring>
#include <mutex>          // std::unique_lock (libstdc++ <shared_mutex> does not pull it in)
#include <shared_mutex>
#include <iostream>
#include <iomanip>

// ============================================================================
// Symbol Implementation (Pointer-based, like LLVM but with interning)
// Baseline for comparison
// ============================================================================

class Symbol {
public:
    constexpr Symbol() noexcept : ptr_(&empty_), len_(0) {}

    static Symbol intern(const char* str, size_t len);
    static Symbol intern(const char* str) {
        return intern(str, str ? strlen(str) : 0);
    }

    const char* c_str() const noexcept { return ptr_; }
    size_t size() const noexcept { return len_; }
    bool empty() const noexcept { return len_ == 0; }

    // O(1) pointer equality
    bool operator==(Symbol other) const noexcept { return ptr_ == other.ptr_; }
    bool operator!=(Symbol other) const noexcept { return ptr_ != other.ptr_; }
    bool operator<(Symbol other) const noexcept { return ptr_ < other.ptr_; }

    // MurmurHash3 finalizer on pointer
    size_t hash() const noexcept { return mix_hash(reinterpret_cast<size_t>(ptr_)); }

private:
    const char* ptr_;
    uint32_t len_;

    static constexpr char empty_ = '\0';

    constexpr Symbol(const char* ptr, size_t len) noexcept
        : ptr_(ptr), len_(static_cast<uint32_t>(len)) {}

    friend struct SymbolPool;
};

struct SymbolPool {
    std::shared_mutex mutex;
    std::unordered_map<std::string_view, const char*> map;
    std::vector<std::unique_ptr<char[]>> blocks;

    Symbol intern(const char* str, size_t len) {
        if (!str || len == 0) return Symbol();

        std::string_view key(str, len);

        {
            std::shared_lock lock(mutex);
            auto it = map.find(key);
            if (it != map.end()) {
                return Symbol(it->second, len);
            }
        }

        std::unique_lock lock(mutex);
        auto it = map.find(key);
        if (it != map.end()) {
            return Symbol(it->second, len);
        }

        auto buf = std::make_unique<char[]>(len + 1);
        std::memcpy(buf.get(), str, len);
        buf[len] = '\0';

        const char* interned = buf.get();
        blocks.push_back(std::move(buf));
        map.emplace(std::string_view(interned, len), interned);

        return Symbol(interned, len);
    }

    void clear() {
        std::unique_lock lock(mutex);
        map.clear();
        blocks.clear();
    }
};

static SymbolPool& symbolPool() {
    static SymbolPool p;
    return p;
}

Symbol Symbol::intern(const char* str, size_t len) {
    return symbolPool().intern(str, len);
}

namespace std {
    template<> struct hash<Symbol> {
        size_t operator()(Symbol s) const noexcept { return s.hash(); }
    };
}

// ============================================================================
// Benchmark Utilities
// ============================================================================

// Generate realistic identifier-like strings
std::vector<std::string> generateIdentifiers(size_t count, unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::vector<std::string> result;
    result.reserve(count);

    // Common prefixes like real code
    const char* prefixes[] = {
        "var_", "func_", "type_", "arg_", "local_", "global_", "tmp_",
        "get_", "oset_", "is_", "has_", "do_", "make_", "create_"
    };
    const size_t numPrefixes = sizeof(prefixes) / sizeof(prefixes[0]);

    // Common suffixes
    const char* suffixes[] = {
        "", "_t", "_ptr", "_ref", "_idx", "_val", "_count", "_size"
    };
    const size_t numSuffixes = sizeof(suffixes) / sizeof(suffixes[0]);

    for (size_t i = 0; i < count; ++i) {
        std::string id = prefixes[rng() % numPrefixes];
        id += std::to_string(rng() % 1000);
        id += suffixes[rng() % numSuffixes];
        result.push_back(std::move(id));
    }

    return result;
}

// Generate strings with controlled duplication rate
std::vector<std::string> generateWithDuplicates(
    const std::vector<std::string>& unique,
    size_t totalCount,
    double duplicateRate,
    unsigned seed = 123
) {
    std::mt19937 rng(seed);
    std::vector<std::string> result;
    result.reserve(totalCount);

    size_t uniqueIdx = 0;
    for (size_t i = 0; i < totalCount; ++i) {
        if (uniqueIdx < unique.size() &&
            (result.empty() || (rng() % 100) >= (duplicateRate * 100))) {
            result.push_back(unique[uniqueIdx++]);
        } else if (!result.empty()) {
            // Pick a random existing string (duplicate)
            result.push_back(result[rng() % result.size()]);
        } else {
            result.push_back(unique[uniqueIdx++]);
        }
    }

    return result;
}

template<typename F>
double measureMicroseconds(F&& func, int iterations = 1) {
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; ++i) {
        func();
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    return static_cast<double>(duration.count()) / iterations;
}

// ============================================================================
// Benchmarks
// ============================================================================

TEST_CASE("Benchmark: Symbol vs ISymbol Interning", "[.benchmark][interning]") {
    // Test parameters
    const size_t UNIQUE_COUNT = 5000;
    const size_t TOTAL_COUNT = 50000;
    const double DUPLICATE_RATE = 0.7;  // 70% duplicates (realistic for compiler)
    const int LOOKUP_ITERATIONS = 10;

    std::cout << "\n========================================\n";
    std::cout << "Symbol vs ISymbol Benchmark\n";
    std::cout << "========================================\n";
    std::cout << "Unique strings: " << UNIQUE_COUNT << "\n";
    std::cout << "Total operations: " << TOTAL_COUNT << "\n";
    std::cout << "Duplicate rate: " << (DUPLICATE_RATE * 100) << "%\n";
    std::cout << "Lookup iterations: " << LOOKUP_ITERATIONS << "\n\n";

    // Generate test data
    auto uniqueStrings = generateIdentifiers(UNIQUE_COUNT);
    auto testStrings = generateWithDuplicates(uniqueStrings, TOTAL_COUNT, DUPLICATE_RATE);

    // Clear pools before benchmark
    symbolPool().clear();
    /* ISymbol pool persists */;  // Reset ISymbol pool

    // ========================================================================
    // Benchmark 1: Interning Speed
    // ========================================================================
    std::cout << "--- Interning Speed ---\n";

    std::vector<Symbol> symbolInterned;
    std::vector<ISymbol> isymbolInterned;

    symbolInterned.reserve(TOTAL_COUNT);
    isymbolInterned.reserve(TOTAL_COUNT);

    // Symbol interning
    symbolPool().clear();
    double symbolInternTime = measureMicroseconds([&]() {
        symbolInterned.clear();
        for (const auto& s : testStrings) {
            symbolInterned.push_back(Symbol::intern(s.c_str(), s.size()));
        }
    });

    // ISymbol interning
    /* ISymbol pool persists */;
    double isymbolInternTime = measureMicroseconds([&]() {
        isymbolInterned.clear();
        for (const auto& s : testStrings) {
            isymbolInterned.push_back(ISymbol::intern(s.c_str(), s.size()));
        }
    });

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Symbol::intern:          " << std::setw(10) << symbolInternTime << " us\n";
    std::cout << "  ISymbol::intern:         " << std::setw(10) << isymbolInternTime << " us\n";
    std::cout << "\n";

    // ========================================================================
    // Benchmark 2: HashMap Insert
    // ========================================================================
    std::cout << "--- HashMap Insert (interned keys) ---\n";

    // Re-intern for consistent state
    symbolPool().clear();
    /* ISymbol pool persists */;
    symbolInterned.clear();
    isymbolInterned.clear();

    for (const auto& s : testStrings) {
        symbolInterned.push_back(Symbol::intern(s.c_str(), s.size()));
        isymbolInterned.push_back(ISymbol::intern(s.c_str(), s.size()));
    }

    std::unordered_map<Symbol, int> symbolMap;
    std::unordered_map<ISymbol, int> isymbolMap;

    double symbolInsertTime = measureMicroseconds([&]() {
        symbolMap.clear();
        for (size_t i = 0; i < symbolInterned.size(); ++i) {
            symbolMap[symbolInterned[i]] = static_cast<int>(i);
        }
    });

    double isymbolInsertTime = measureMicroseconds([&]() {
        isymbolMap.clear();
        for (size_t i = 0; i < isymbolInterned.size(); ++i) {
            isymbolMap[isymbolInterned[i]] = static_cast<int>(i);
        }
    });

    std::cout << "  Symbol:                  " << std::setw(10) << symbolInsertTime << " us\n";
    std::cout << "  ISymbol:                 " << std::setw(10) << isymbolInsertTime << " us\n";
    std::cout << "\n";

    // ========================================================================
    // Benchmark 3: HashMap Lookup
    // ========================================================================
    std::cout << "--- HashMap Lookup (" << LOOKUP_ITERATIONS << " iterations) ---\n";

    // Re-populate maps
    symbolMap.clear();
    isymbolMap.clear();
    for (size_t i = 0; i < symbolInterned.size(); ++i) {
        symbolMap[symbolInterned[i]] = static_cast<int>(i);
        isymbolMap[isymbolInterned[i]] = static_cast<int>(i);
    }

    volatile int sink = 0;  // Prevent optimization

    double symbolLookupTime = measureMicroseconds([&]() {
        int sum = 0;
        for (const auto& s : symbolInterned) {
            auto it = symbolMap.find(s);
            if (it != symbolMap.end()) sum += it->second;
        }
        sink = sum;
    }, LOOKUP_ITERATIONS);

    double isymbolLookupTime = measureMicroseconds([&]() {
        int sum = 0;
        for (const auto& s : isymbolInterned) {
            auto it = isymbolMap.find(s);
            if (it != isymbolMap.end()) sum += it->second;
        }
        sink = sum;
    }, LOOKUP_ITERATIONS);

    std::cout << "  Symbol:                  " << std::setw(10) << symbolLookupTime << " us\n";
    std::cout << "  ISymbol:                 " << std::setw(10) << isymbolLookupTime << " us\n";
    std::cout << "\n";

    // ========================================================================
    // Benchmark 4: Equality Comparison
    // ========================================================================
    std::cout << "--- Equality Comparison (1M comparisons) ---\n";

    const size_t COMPARE_COUNT = 1000000;
    std::mt19937 rng(999);

    // Pre-generate random index pairs
    std::vector<std::pair<size_t, size_t>> comparePairs;
    comparePairs.reserve(COMPARE_COUNT);
    for (size_t i = 0; i < COMPARE_COUNT; ++i) {
        comparePairs.emplace_back(rng() % symbolInterned.size(), rng() % symbolInterned.size());
    }

    volatile bool bsink = false;

    double symbolEqualTime = measureMicroseconds([&]() {
        bool result = false;
        for (const auto& [i, j] : comparePairs) {
            result ^= (symbolInterned[i] == symbolInterned[j]);
        }
        bsink = result;
    });

    double isymbolEqualTime = measureMicroseconds([&]() {
        bool result = false;
        for (const auto& [i, j] : comparePairs) {
            result ^= (isymbolInterned[i] == isymbolInterned[j]);
        }
        bsink = result;
    });

    std::cout << "  Symbol (ptr compare):    " << std::setw(10) << symbolEqualTime << " us\n";
    std::cout << "  ISymbol (idx compare):   " << std::setw(10) << isymbolEqualTime << " us\n";
    std::cout << "\n";

    // ========================================================================
    // Memory Usage
    // ========================================================================
    std::cout << "--- Memory (per interned value) ---\n";
    std::cout << "  sizeof(Symbol):          " << std::setw(10) << sizeof(Symbol) << " bytes (ptr + len)\n";
    std::cout << "  sizeof(ISymbol):         " << std::setw(10) << sizeof(ISymbol) << " bytes (index only)\n";
    std::cout << "\n";

    std::cout << "========================================\n\n";

    // The test always passes - it's just for benchmarking
    REQUIRE(true);
}

// ============================================================================
// Interpreter Dispatch Benchmarks
// ============================================================================
// Compares different instruction dispatch strategies:
// 1. Switch dispatch - traditional switch statement
// 2. Computed goto - GCC/Clang extension (direct threading)
// 3. Function pointer table - portable alternative to computed goto
//
// References:
// - "The Structure and Performance of Efficient Interpreters" (Ertl & Gregg)
// - LuaJIT's dispatch: http://lua-users.org/wiki/LuaJitOptimization
// - CPython's computed goto: https://bugs.python.org/issue4753

// Simple bytecode instruction set for benchmarking
enum class BytecodeOp : uint8_t {
    NOP = 0,
    LOAD_IMM,    // reg = imm
    ADD,         // reg[d] = reg[a] + reg[b]
    SUB,         // reg[d] = reg[a] - reg[b]
    MUL,         // reg[d] = reg[a] * reg[b]
    INC,         // reg[d]++
    DEC,         // reg[d]--
    JMP,         // goto offset
    JZ,          // if reg[d] == 0 goto offset
    HALT,        // stop execution
    NUM_OPS
};

struct BytecodeInstr {
    BytecodeOp op;
    uint8_t d;       // destination register
    uint8_t a;       // source register a
    uint8_t b;       // source register b
    int32_t imm;     // immediate value / jump offset
};

// Check for computed goto support
#if defined(__GNUC__) || defined(__clang__)
    #define HAVE_COMPUTED_GOTO 1
#else
    #define HAVE_COMPUTED_GOTO 0
#endif

// MSVC x64 ASM dispatch (defined in dispatch_asm.asm)
#if defined(_MSC_VER) && defined(_M_X64)
    #define HAVE_ASM_DISPATCH 1
    extern "C" int64_t runAsmDispatch(const BytecodeInstr* program, size_t length);
#else
    #define HAVE_ASM_DISPATCH 0
#endif

// ============================================================================
// Switch-based Dispatch (baseline)
// ============================================================================
int64_t runSwitchDispatch(const std::vector<BytecodeInstr>& program) {
    int64_t regs[16] = {0};
    size_t pc = 0;

    while (pc < program.size()) {
        const BytecodeInstr& instr = program[pc];

        switch (instr.op) {
            case BytecodeOp::NOP:
                pc++;
                break;
            case BytecodeOp::LOAD_IMM:
                regs[instr.d] = instr.imm;
                pc++;
                break;
            case BytecodeOp::ADD:
                regs[instr.d] = regs[instr.a] + regs[instr.b];
                pc++;
                break;
            case BytecodeOp::SUB:
                regs[instr.d] = regs[instr.a] - regs[instr.b];
                pc++;
                break;
            case BytecodeOp::MUL:
                regs[instr.d] = regs[instr.a] * regs[instr.b];
                pc++;
                break;
            case BytecodeOp::INC:
                regs[instr.d]++;
                pc++;
                break;
            case BytecodeOp::DEC:
                regs[instr.d]--;
                pc++;
                break;
            case BytecodeOp::JMP:
                pc = static_cast<size_t>(static_cast<int64_t>(pc) + instr.imm);
                break;
            case BytecodeOp::JZ:
                if (regs[instr.d] == 0) {
                    pc = static_cast<size_t>(static_cast<int64_t>(pc) + instr.imm);
                } else {
                    pc++;
                }
                break;
            case BytecodeOp::HALT:
                return regs[0];
            default:
                pc++;
                break;
        }
    }
    return regs[0];
}

// ============================================================================
// Computed Goto Dispatch (GCC/Clang only)
// ============================================================================
#if HAVE_COMPUTED_GOTO

int64_t runComputedGotoDispatch(const std::vector<BytecodeInstr>& program) {
    int64_t regs[16] = {0};
    const BytecodeInstr* ip = program.data();

    // Label address table
    static void* dispatchTable[] = {
        &&L_NOP,
        &&L_LOAD_IMM,
        &&L_ADD,
        &&L_SUB,
        &&L_MUL,
        &&L_INC,
        &&L_DEC,
        &&L_JMP,
        &&L_JZ,
        &&L_HALT
    };

    #define DISPATCH() goto *dispatchTable[static_cast<uint8_t>(ip->op)]
    #define NEXT() do { ip++; DISPATCH(); } while(0)

    DISPATCH();

L_NOP:
    NEXT();

L_LOAD_IMM:
    regs[ip->d] = ip->imm;
    NEXT();

L_ADD:
    regs[ip->d] = regs[ip->a] + regs[ip->b];
    NEXT();

L_SUB:
    regs[ip->d] = regs[ip->a] - regs[ip->b];
    NEXT();

L_MUL:
    regs[ip->d] = regs[ip->a] * regs[ip->b];
    NEXT();

L_INC:
    regs[ip->d]++;
    NEXT();

L_DEC:
    regs[ip->d]--;
    NEXT();

L_JMP:
    ip += ip->imm;
    DISPATCH();

L_JZ:
    if (regs[ip->d] == 0) {
        ip += ip->imm;
        DISPATCH();
    }
    NEXT();

L_HALT:
    return regs[0];

    #undef DISPATCH
    #undef NEXT
}

#endif // HAVE_COMPUTED_GOTO

// ============================================================================
// Function Pointer Table Dispatch
// ============================================================================
// Release: Uses recursive calls (each handler calls next via macro)
// Debug: Uses iterative loop to avoid stack overflow

struct FPTContext {
    int64_t regs[16];
    const BytecodeInstr* ip;
    const BytecodeInstr* end;
    bool halted;
#ifdef NDEBUG
    void(**handlers)(FPTContext&);
#endif
};

using HandlerFn = void(*)(FPTContext&);

#ifdef NDEBUG
// Release build - use recursive version

#define FPT_NEXT(ctx) do { \
    (ctx).ip++; \
    if ((ctx).ip < (ctx).end && !(ctx).halted) \
        (ctx).handlers[static_cast<uint8_t>((ctx).ip->op)](ctx); \
} while(0)

#define FPT_DISPATCH(ctx) do { \
    if ((ctx).ip < (ctx).end && !(ctx).halted) \
        (ctx).handlers[static_cast<uint8_t>((ctx).ip->op)](ctx); \
} while(0)

static void fpt_nop(FPTContext& ctx) { FPT_NEXT(ctx); }
static void fpt_load_imm(FPTContext& ctx) { ctx.regs[ctx.ip->d] = ctx.ip->imm; FPT_NEXT(ctx); }
static void fpt_add(FPTContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] + ctx.regs[ctx.ip->b]; FPT_NEXT(ctx); }
static void fpt_sub(FPTContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] - ctx.regs[ctx.ip->b]; FPT_NEXT(ctx); }
static void fpt_mul(FPTContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] * ctx.regs[ctx.ip->b]; FPT_NEXT(ctx); }
static void fpt_inc(FPTContext& ctx) { ctx.regs[ctx.ip->d]++; FPT_NEXT(ctx); }
static void fpt_dec(FPTContext& ctx) { ctx.regs[ctx.ip->d]--; FPT_NEXT(ctx); }
static void fpt_jmp(FPTContext& ctx) { ctx.ip += ctx.ip->imm; FPT_DISPATCH(ctx); }
static void fpt_jz(FPTContext& ctx) {
    if (ctx.regs[ctx.ip->d] == 0) { ctx.ip += ctx.ip->imm; FPT_DISPATCH(ctx); }
    else { FPT_NEXT(ctx); }
}
#else
// Debug build - use iterative version to avoid stack overflow

static void fpt_nop(FPTContext& ctx) { ctx.ip++; }
static void fpt_load_imm(FPTContext& ctx) { ctx.regs[ctx.ip->d] = ctx.ip->imm; ctx.ip++; }
static void fpt_add(FPTContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] + ctx.regs[ctx.ip->b]; ctx.ip++; }
static void fpt_sub(FPTContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] - ctx.regs[ctx.ip->b]; ctx.ip++; }
static void fpt_mul(FPTContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] * ctx.regs[ctx.ip->b]; ctx.ip++; }
static void fpt_inc(FPTContext& ctx) { ctx.regs[ctx.ip->d]++; ctx.ip++; }
static void fpt_dec(FPTContext& ctx) { ctx.regs[ctx.ip->d]--; ctx.ip++; }
static void fpt_jmp(FPTContext& ctx) { ctx.ip += ctx.ip->imm; }
static void fpt_jz(FPTContext& ctx) {
    if (ctx.regs[ctx.ip->d] == 0) { ctx.ip += ctx.ip->imm; }
    else { ctx.ip++; }
}

#endif // NDEBUG

static void fpt_halt(FPTContext& ctx) { ctx.halted = true; }

static HandlerFn fptHandlers[] = {
    fpt_nop, fpt_load_imm, fpt_add, fpt_sub, fpt_mul,
    fpt_inc, fpt_dec, fpt_jmp, fpt_jz, fpt_halt
};

int64_t runFunctionPointerDispatch(const std::vector<BytecodeInstr>& program) {
    FPTContext ctx{};
    ctx.ip = program.data();
    ctx.end = program.data() + program.size();
    ctx.halted = false;
#ifdef NDEBUG
    ctx.handlers = fptHandlers;
    FPT_DISPATCH(ctx);
#else
    // Iterative dispatch loop - no recursion
    while (ctx.ip < ctx.end && !ctx.halted) {
        fptHandlers[static_cast<uint8_t>(ctx.ip->op)](ctx);
    }
#endif
    return ctx.regs[0];
}

#ifdef NDEBUG
#undef FPT_NEXT
#undef FPT_DISPATCH
#endif

// ============================================================================
// Tail-Call Dispatch
// ============================================================================
// Release: Uses recursive calls relying on TCO (tail-call optimization)
// Debug: Uses iterative loop to avoid stack overflow (TCO disabled in debug)

#ifdef NDEBUG
// Release build - use recursive TCO version

struct TCContext;
using TCHandler = int64_t(*)(TCContext&);

struct TCContext {
    int64_t regs[16];
    const BytecodeInstr* ip;
    const BytecodeInstr* end;
    TCHandler* handlers;
};

static int64_t tc_dispatch(TCContext& ctx);

static int64_t tc_nop(TCContext& ctx) { ctx.ip++; return tc_dispatch(ctx); }
static int64_t tc_load_imm(TCContext& ctx) { ctx.regs[ctx.ip->d] = ctx.ip->imm; ctx.ip++; return tc_dispatch(ctx); }
static int64_t tc_add(TCContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] + ctx.regs[ctx.ip->b]; ctx.ip++; return tc_dispatch(ctx); }
static int64_t tc_sub(TCContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] - ctx.regs[ctx.ip->b]; ctx.ip++; return tc_dispatch(ctx); }
static int64_t tc_mul(TCContext& ctx) { ctx.regs[ctx.ip->d] = ctx.regs[ctx.ip->a] * ctx.regs[ctx.ip->b]; ctx.ip++; return tc_dispatch(ctx); }
static int64_t tc_inc(TCContext& ctx) { ctx.regs[ctx.ip->d]++; ctx.ip++; return tc_dispatch(ctx); }
static int64_t tc_dec(TCContext& ctx) { ctx.regs[ctx.ip->d]--; ctx.ip++; return tc_dispatch(ctx); }
static int64_t tc_jmp(TCContext& ctx) { ctx.ip += ctx.ip->imm; return tc_dispatch(ctx); }
static int64_t tc_jz(TCContext& ctx) {
    if (ctx.regs[ctx.ip->d] == 0) ctx.ip += ctx.ip->imm;
    else ctx.ip++;
    return tc_dispatch(ctx);
}
static int64_t tc_halt(TCContext& ctx) { return ctx.regs[0]; }

static TCHandler tcHandlers[] = {
    tc_nop, tc_load_imm, tc_add, tc_sub, tc_mul,
    tc_inc, tc_dec, tc_jmp, tc_jz, tc_halt
};

static int64_t tc_dispatch(TCContext& ctx) {
    if (ctx.ip >= ctx.end) return ctx.regs[0];
    return ctx.handlers[static_cast<uint8_t>(ctx.ip->op)](ctx);
}

int64_t runTailCallDispatch(const std::vector<BytecodeInstr>& program) {
    TCContext ctx{};
    ctx.ip = program.data();
    ctx.end = program.data() + program.size();
    ctx.handlers = tcHandlers;
    return tc_dispatch(ctx);
}

#else
// Debug build - use iterative version to avoid stack overflow

int64_t runTailCallDispatch(const std::vector<BytecodeInstr>& program) {
    int64_t regs[16] = {0};
    const BytecodeInstr* ip = program.data();
    const BytecodeInstr* end = program.data() + program.size();

    while (ip < end) {
        switch (static_cast<uint8_t>(ip->op)) {
            case 0: ip++; break;  // NOP
            case 1: regs[ip->d] = ip->imm; ip++; break;  // LOAD_IMM
            case 2: regs[ip->d] = regs[ip->a] + regs[ip->b]; ip++; break;  // ADD
            case 3: regs[ip->d] = regs[ip->a] - regs[ip->b]; ip++; break;  // SUB
            case 4: regs[ip->d] = regs[ip->a] * regs[ip->b]; ip++; break;  // MUL
            case 5: regs[ip->d]++; ip++; break;  // INC
            case 6: regs[ip->d]--; ip++; break;  // DEC
            case 7: ip += ip->imm; break;  // JMP
            case 8: if (regs[ip->d] == 0) ip += ip->imm; else ip++; break;  // JZ
            case 9: return regs[0];  // HALT
            default: ip++; break;
        }
    }
    return regs[0];
}

#endif // NDEBUG

// ============================================================================
// ASM Dispatch Table (for MASM x64)
// ============================================================================
#if HAVE_ASM_DISPATCH
// The ASM dispatch references this table by symbol name
// It contains addresses of handler labels within the ASM code
// We define it here but it's actually populated by the ASM module's internal labels
// For the benchmark, we just use the C function wrapper
#endif

// ============================================================================
// Program Generators
// ============================================================================

// Generate a loop that sums numbers: sum = 0; for i = N downto 1: sum += i
std::vector<BytecodeInstr> generateSumLoop(int64_t n) {
    std::vector<BytecodeInstr> prog;
    // r0 = sum (result), r1 = i (counter)
    // [0] LOAD_IMM r0 = 0
    // [1] LOAD_IMM r1 = n
    // [2] JZ r1, +4 -> [6] HALT
    // [3] ADD r0 = r0 + r1
    // [4] DEC r1
    // [5] JMP -3 -> [2] JZ
    // [6] HALT
    prog.push_back({BytecodeOp::LOAD_IMM, 0, 0, 0, 0});          // [0] r0 = 0
    prog.push_back({BytecodeOp::LOAD_IMM, 1, 0, 0, static_cast<int32_t>(n)}); // [1] r1 = n
    // loop:
    prog.push_back({BytecodeOp::JZ, 1, 0, 0, 4});                // [2] if r1 == 0 goto end
    prog.push_back({BytecodeOp::ADD, 0, 0, 1, 0});               // [3] r0 += r1
    prog.push_back({BytecodeOp::DEC, 1, 0, 0, 0});               // [4] r1--
    prog.push_back({BytecodeOp::JMP, 0, 0, 0, -3});              // [5] goto loop (5 + -3 = 2)
    // end:
    prog.push_back({BytecodeOp::HALT, 0, 0, 0, 0});              // [6]
    return prog;
}

// Generate arithmetic-heavy straight-line code
std::vector<BytecodeInstr> generateArithmeticCode(size_t count) {
    std::vector<BytecodeInstr> prog;
    prog.push_back({BytecodeOp::LOAD_IMM, 0, 0, 0, 1});
    prog.push_back({BytecodeOp::LOAD_IMM, 1, 0, 0, 2});
    prog.push_back({BytecodeOp::LOAD_IMM, 2, 0, 0, 3});

    std::mt19937 rng(42);
    for (size_t i = 0; i < count; ++i) {
        BytecodeOp op = static_cast<BytecodeOp>((rng() % 3) + 2); // ADD, SUB, MUL
        uint8_t d = rng() % 8;
        uint8_t a = rng() % 8;
        uint8_t b = rng() % 8;
        prog.push_back({op, d, a, b, 0});
    }
    prog.push_back({BytecodeOp::HALT, 0, 0, 0, 0});
    return prog;
}

// Generate mixed code with branches
std::vector<BytecodeInstr> generateMixedCode(size_t iterations) {
    std::vector<BytecodeInstr> prog;
    // Nested loops doing work
    // [0]  LOAD_IMM r0 = 0
    // [1]  LOAD_IMM r1 = iterations
    // [2]  JZ r1, +10 -> [12] HALT
    // [3]  LOAD_IMM r2 = 10
    // [4]  JZ r2, +6 -> [10] outer_dec
    // [5]  ADD r3 = r1 + r2
    // [6]  MUL r4 = r3 * r2
    // [7]  ADD r0 = r0 + r4
    // [8]  DEC r2
    // [9]  JMP -5 -> [4] inner loop
    // [10] DEC r1
    // [11] JMP -9 -> [2] outer loop
    // [12] HALT
    prog.push_back({BytecodeOp::LOAD_IMM, 0, 0, 0, 0});                              // [0] r0 = 0
    prog.push_back({BytecodeOp::LOAD_IMM, 1, 0, 0, static_cast<int32_t>(iterations)}); // [1] r1 = outer
    // outer:
    prog.push_back({BytecodeOp::JZ, 1, 0, 0, 10});               // [2] if r1 == 0 goto end
    prog.push_back({BytecodeOp::LOAD_IMM, 2, 0, 0, 10});         // [3] r2 = 10
    // inner:
    prog.push_back({BytecodeOp::JZ, 2, 0, 0, 6});                // [4] if r2 == 0 goto outer_dec
    prog.push_back({BytecodeOp::ADD, 3, 1, 2, 0});               // [5] r3 = r1 + r2
    prog.push_back({BytecodeOp::MUL, 4, 3, 2, 0});               // [6] r4 = r3 * r2
    prog.push_back({BytecodeOp::ADD, 0, 0, 4, 0});               // [7] r0 += r4
    prog.push_back({BytecodeOp::DEC, 2, 0, 0, 0});               // [8] r2--
    prog.push_back({BytecodeOp::JMP, 0, 0, 0, -5});              // [9] goto inner (9 + -5 = 4)
    // outer_dec:
    prog.push_back({BytecodeOp::DEC, 1, 0, 0, 0});               // [10] r1--
    prog.push_back({BytecodeOp::JMP, 0, 0, 0, -9});              // [11] goto outer (11 + -9 = 2)
    // end:
    prog.push_back({BytecodeOp::HALT, 0, 0, 0, 0});              // [12]
    return prog;
}

// Runs `program` through every dispatch strategy, REQUIRING each to return what the switch
// dispatcher does (and, when `expected` is given, that value -- the ASM dispatcher too,
// when `checkAsm`: its ADD/SUB/MUL are simplified, so straight-line arithmetic may differ),
// then times each `iterations` times and prints the times with the switch speedup.
static void compareDispatchStrategies(const std::vector<BytecodeInstr>& program,
                                      const int64_t* expected, bool checkAsm, int iterations) {
    const int64_t want = expected ? *expected : runSwitchDispatch(program);
    REQUIRE(runSwitchDispatch(program) == want);
    REQUIRE(runFunctionPointerDispatch(program) == want);
    REQUIRE(runTailCallDispatch(program) == want);
#if HAVE_COMPUTED_GOTO
    REQUIRE(runComputedGotoDispatch(program) == want);
#endif

    auto timeOf = [&](auto run) {
        return measureMicroseconds([&]() {
            volatile int64_t r = run();
            (void)r;
        }, iterations);
    };
    double switchTime = timeOf([&]() { return runSwitchDispatch(program); });
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  Switch dispatch:         " << std::setw(10) << switchTime << " us\n";
    // One strategy's line: its time and the speedup over switch.
    auto report = [&](const char* label, double t) {
        std::cout << std::setprecision(2);
        std::cout << label << std::setw(10) << t << " us";
        std::cout << " (" << std::setprecision(1) << (switchTime / t) << "x)\n";
    };
    report("  Function pointer:        ", timeOf([&]() { return runFunctionPointerDispatch(program); }));
    report("  Tail-call dispatch:      ", timeOf([&]() { return runTailCallDispatch(program); }));
#if HAVE_COMPUTED_GOTO
    report("  Computed goto:           ", timeOf([&]() { return runComputedGotoDispatch(program); }));
#endif
#if HAVE_ASM_DISPATCH
    if (checkAsm) REQUIRE(runAsmDispatch(program.data(), program.size()) == want);
    report("  ASM computed jump:       ",
           timeOf([&]() { return runAsmDispatch(program.data(), program.size()); }));
#else
    (void)checkAsm;
#endif
    std::cout << "\n";
}

TEST_CASE("Benchmark: Interpreter Dispatch Strategies", "[.benchmark][dispatch]") {
    std::cout << "\n========================================\n";
    std::cout << "Interpreter Dispatch Benchmark\n";
    std::cout << "========================================\n";
#if HAVE_COMPUTED_GOTO
    std::cout << "Computed goto: AVAILABLE (GCC/Clang)\n";
#else
    std::cout << "Computed goto: NOT AVAILABLE (MSVC)\n";
#endif
    std::cout << "\n";

    const int ITERATIONS = 5;

    // ========================================================================
    // Test 1: Simple counting loop (branch-heavy)
    // ========================================================================
    {
        std::cout << "--- Test 1: Sum loop (N=1,000,000) ---\n";
        std::cout << "Pattern: tight loop with conditional branch\n\n";

        const int64_t expected = 500000500000LL; // sum of 1..1000000
        compareDispatchStrategies(generateSumLoop(1000000), &expected, true, ITERATIONS);
    }

    // ========================================================================
    // Test 2: Straight-line arithmetic (no branches)
    // ========================================================================
    {
        std::cout << "--- Test 2: Arithmetic (1,000,000 ops) ---\n";
        std::cout << "Pattern: straight-line ADD/SUB/MUL, no branches\n\n";

        // Just verify it runs (result is deterministic but complex)
        compareDispatchStrategies(generateArithmeticCode(1000000), nullptr, false, ITERATIONS);
    }

    // ========================================================================
    // Test 3: Mixed code (nested loops, arithmetic)
    // ========================================================================
    {
        std::cout << "--- Test 3: Nested loops (100,000 outer) ---\n";
        std::cout << "Pattern: nested loops with arithmetic\n\n";

        compareDispatchStrategies(generateMixedCode(100000), nullptr, false, ITERATIONS);
    }

    std::cout << "========================================\n";
    std::cout << "Notes:\n";
    std::cout << "- Switch: Central dispatch, CPU predicts via BTB\n";
    std::cout << "- Computed goto: Each handler jumps directly to next (GCC/Clang)\n";
    std::cout << "- ASM computed jump: Same as goto, hand-written x64 (MSVC)\n";
    std::cout << "- Function ptr: Indirect call per instruction\n";
    std::cout << "- Tail-call: Relies on compiler TCO (may stack overflow)\n";
    std::cout << "========================================\n\n";

    REQUIRE(true);
}

TEST_CASE("Benchmark: Hash Distribution Quality", "[.benchmark][interning]") {
    std::cout << "\n========================================\n";
    std::cout << "Hash Distribution Quality\n";
    std::cout << "========================================\n";

    const size_t NUM_STRINGS = 10000;
    const size_t NUM_BUCKETS = 1024;  // Simulate hash table with 1024 buckets

    auto strings = generateIdentifiers(NUM_STRINGS);

    // Intern all strings
    symbolPool().clear();
    /* ISymbol pool persists */;

    std::vector<Symbol> symbolInterned;
    std::vector<ISymbol> isymbolInterned;

    for (const auto& s : strings) {
        symbolInterned.push_back(Symbol::intern(s.c_str(), s.size()));
        isymbolInterned.push_back(ISymbol::intern(s.c_str(), s.size()));
    }

    // Count bucket distribution
    auto countDistribution = [&](const std::vector<size_t>& hashes) {
        std::vector<int> buckets(NUM_BUCKETS, 0);
        for (size_t h : hashes) {
            buckets[h % NUM_BUCKETS]++;
        }

        int minCount = *std::min_element(buckets.begin(), buckets.end());
        int maxCount = *std::max_element(buckets.begin(), buckets.end());
        double mean = static_cast<double>(hashes.size()) / NUM_BUCKETS;

        double variance = 0;
        for (int c : buckets) {
            variance += (c - mean) * (c - mean);
        }
        variance /= NUM_BUCKETS;
        double stddev = std::sqrt(variance);

        return std::make_tuple(minCount, maxCount, stddev);
    };

    std::vector<size_t> symbolHashes, isymbolHashes;

    for (size_t i = 0; i < NUM_STRINGS; ++i) {
        symbolHashes.push_back(symbolInterned[i].hash());
        isymbolHashes.push_back(std::hash<ISymbol>{}(isymbolInterned[i]));
    }

    auto [symbolMin, symbolMax, symbolStddev] = countDistribution(symbolHashes);
    auto [isymbolMin, isymbolMax, isymbolStddev] = countDistribution(isymbolHashes);

    double idealStddev = std::sqrt(static_cast<double>(NUM_STRINGS) / NUM_BUCKETS);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Bucket distribution (" << NUM_STRINGS << " strings, " << NUM_BUCKETS << " buckets):\n";
    std::cout << "  Ideal stddev: " << idealStddev << "\n\n";

    std::cout << "  Symbol:                  min=" << std::setw(3) << symbolMin
              << " max=" << std::setw(3) << symbolMax
              << " stddev=" << std::setw(6) << symbolStddev << "\n";
    std::cout << "  ISymbol:                 min=" << std::setw(3) << isymbolMin
              << " max=" << std::setw(3) << isymbolMax
              << " stddev=" << std::setw(6) << isymbolStddev << "\n";

    std::cout << "\n========================================\n\n";

    REQUIRE(true);
}
