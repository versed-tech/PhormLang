#include <conphorm/tools.h>

#include <platphorm/actor_runtime.h>        // actorReductionBudget (budgetScale)
#include <platphorm/context_switch.h>       // drainJitStackPools
#include <platphorm/cpu_features.h>         // CpuidWords (cpuTestV3Words)
#include <platphorm/flag_registry.h>        // FlagRegistry::clearRawDefines
#include <platphorm/runtime_helpers.h>      // phorm_live_alloc_count / _bytes, phorm_dump_allocs

#include <transphorm/ast.h>
#include <transphorm/basic_block.h>     // BasicBlock (attachAndBuild)
#include <transphorm/comptime_defines.h>   // ComptimeDefineRegistry (RestoreDefinesOnExit dtor)
#include <transphorm/interpreter.h>
#include <transphorm/ir_core.h>         // Function (intFunction)
#include <transphorm/module_loader.h>      // ModuleLoader (compileModuleFromSource fixture)
#include <transphorm/op_registry.h>        // OpRegistry::DROP / CALL (isDropSite)
#include <transphorm/phorm_flags.h>          // kModulesPath, ssaRegallocAtOptLevel
#include <transphorm/phorm_runtime.h>
#include <transphorm/program_image.h>
#include <transphorm/symbols.h>
#include <transphorm/target_isa.h>         // targetIsa: runsAtLevel
#include <transphorm/type_registry.h>   // builtins().t_int (intFunction)

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>                // LoopAnalysis (instructionsInLoopsAfterO2)
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>                  // runPipeline (requirePipelineVerifies)
#include <transphorm/cfg/transforms/ssa_construct.h>
#include <transphorm/cfg/transforms/ssa_validate.h>
#include <transphorm/cfg/verify.h>                    // phorm_verify collector

#include <conphorm/catch.hpp>                            // requireRunsClean / requireRunsCleanNoLeak

#include <algorithm>
#include <cstdio>
#include <cstring>     // std::memcpy (cpuTestV3Words)
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <regex>
#include <atomic>
#include <system_error>
#include <utility>
#include <vector>
#if defined(_WIN32)
#include <io.h>        // _dup / _dup2 / _fileno / _close (OutputCapture)
#include <winsock2.h>  // allocTestPort probe bind
#include <ws2tcpip.h>
#include <process.h>   // _getpid
#pragma comment(lib, "ws2_32.lib")
#undef ERROR           // wingdi.h's, which DiagnosticSeverity::ERROR would expand
#else
#include <cerrno>      // ESRCH (testProcessAlive)
#include <signal.h>    // kill (testProcessAlive)
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#endif

std::unique_ptr<Program> parseProgram(Runtime& rt, const Strng& source,
                                      const std::string& sourceName, ISymbol moduleName) {
    rt.precompileImports(std::string(source.c_str()));
    return rt.parse(source, sourceName, moduleName);
}

std::string allDiagnostics(Runtime& rt) {
    std::string all;
    for (const auto& d : rt.diag.all()) { all += d.message.c_str(); all += "\n"; }
    return all;
}

bool diagnosticsHave(const std::string& all, const char* text) {
    UNSCOPED_INFO("diagnostics: " << all);
    return all.find(text) != std::string::npos;
}

void typeCheckProgram(Runtime& rt, const Strng& source) {
    auto ast = parseProgram(rt, source, "<input>", ISymbol{});
    REQUIRE(ast != nullptr);
    rt.typeCheck(*ast);
}

void requireTypeChecks(std::initializer_list<const char*> bodies, const char* prelude, bool refused) {
    for (const char* body : bodies) {
        Runtime rt;
        typeCheckProgram(rt, Strng(prelude) + body + " function main() -> int { return 0; }");
        INFO(body);
        REQUIRE(rt.diag.hasErrors() == refused);
    }
}

Function* findFunctionByName(IR* ir, const char* baseName) {
    for (auto& func : ir->functions) {
        if (func && std::string(func->name.c_str()).starts_with(baseName))
            return func.get();
    }
    return nullptr;
}

bool functionHasCall(Function* func, const char* callee) {
    ISymbol target = ISymbol::intern(callee);
    for (const auto& block : func->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == OpRegistry::CALL && instr.funcName == target)
                return true;
        }
    }
    return false;
}

IR* generateTestIR(Runtime& rt, const char* source) {
    return rt.generateIR(source, g_testOptLevel);
}

bool testUsesSsaRegalloc() {
    return ssaRegallocAtOptLevel(static_cast<int>(g_testOptLevel));
}

bool testAutoInlines() {
    return autoInlineAtOptLevel(static_cast<int>(g_testOptLevel));
}

IR* runZeroThenIR(Runtime& irRt, const char* source) {
    auto result = Runtime().run(Strng(source), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    return generateTestIR(irRt, source);
}

void runTestPipeline(Runtime& rt, IR* ir) {
    REQUIRE(ir != nullptr);
    rt.runPipeline(*ir, g_testOptLevel);
    REQUIRE(ir->mainFunction != nullptr);
}

std::unique_ptr<CFG> buildCFGForMain(Runtime& rt, const char* source) {
    IR* ir = generateTestIR(rt, source);
    if (!ir || !ir->mainFunction) return nullptr;
    return CFG::build(*ir->mainFunction);
}

std::string repoRoot() {
    std::string here = __FILE__;                 // <root>/conphorm/tools.cpp
    for (char& c : here) if (c == '\\') c = '/';
    const auto pos = here.rfind("/conphorm/");
    if (pos == std::string::npos)
        throw std::runtime_error("repoRoot: no /conphorm/ in this file's path " + here);
    return here.substr(0, pos + 1);
}

std::string readRepoFile(const char* relPath) {
    const std::string path = repoRoot() + relPath;
    std::ifstream in(path, std::ios::binary);
    INFO("reading " << path);
    REQUIRE(in.good());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

const char* const kSumLoopMain = R"(
        function main() -> int {
            int sum = 0;
            for 0..int(10) : i { sum = sum + i; }
            return sum;
        }
    )";

const char* const kWhileSumMain = R"(
        function main() -> int {
            int sum = 0;
            int i = 0;
            while (i < 10) {
                sum = sum + i;
                i = i + 1;
            }
            return sum;
        }
    )";

const char* const kCountToTenMain = R"(
        function main() -> int {
            int i = 0;
            while (i < 10) {
                i = i + 1;
            }
            return i;
        }
    )";

const char* const kDeadTempLoopMain = R"(
        function main() -> int {
            int sum = 0;
            int i = 0;
            while (i < 10) {
                int temp = i * 2;
                sum = sum + i;
                i = i + 1;
            }
            return sum;
        }
    )";

std::string nestedLoopMain(const char* innerSum) {
    return std::string(R"(
        function main() -> int {
            int sum = 0;
            int i = 0;
            while (i < 5) {
                int j = 0;
                while (j < 5) {
                    sum = )") + innerSum + R"(;
                    j = j + 1;
                }
                i = i + 1;
            }
            return sum;
        }
    )";
}

const char* const kReturnLocalMain = R"(
        function main() -> int {
            int x = 10;
            return x;
        }
    )";

// The opening of a main declaring locals a, b, c, ... (`n` of them), each `argc + i` when
// `fromArgc`, else the constant `i`, counting from 1. `sum` receives "a + b + ...".
static std::string localsMainOpening(int n, bool fromArgc, std::string& sum) {
    std::string src = fromArgc ? "\n        function main(int argc, char** argv) -> int {\n"
                               : "\n        function main() -> int {\n";
    for (int i = 0; i < n; ++i) {
        const std::string name(1, static_cast<char>('a' + i));
        src += "            int " + name + " = " + (fromArgc ? "argc + " : "") + std::to_string(i + 1) + ";\n";
        sum += (i ? " + " : "") + name;
    }
    return src;
}

std::string sumOfLocalsMain(int n, bool fromArgc) {
    std::string sum;
    const std::string src = localsMainOpening(n, fromArgc, sum);
    return src + "            return " + sum + ";\n        }\n";
}

std::string constLocalsMain(int n, const char* rest) {
    std::string sum;
    return localsMainOpening(n, false, sum) + rest + "\n        }\n";
}

const char* const kCdot4Fn = R"(
    #noinline function cdot4(const double* x, const double* y, i64 n) -> double {
        double s0 = 0.0; double s1 = 0.0; double s2 = 0.0; double s3 = 0.0;
        i64 i = 0;
        while (i < n) {
            s0 += x[i] * y[i];         s1 += x[i + 1] * y[i + 1];
            s2 += x[i + 2] * y[i + 2]; s3 += x[i + 3] * y[i + 3];
            i += 4;
        }
        return (s0 + s1) + (s2 + s3);
    })";

std::string spawnClonedStringsProgram(int iterations, const char* waitForIt) {
    return std::string(R"(
        import array;
        import memory;
        import string;
        actor worker(string[] data) {
            if (len(data) > size_t(0)) {
                string first = data[0];
                if (len(first) == size_t(0)) { return; }
            }
        }
        function main() -> int {
            string[] src = [
                string("one longer than sso"),
                string("two longer than sso"),
            ];
            int i = 0;
            while (i < )") + std::to_string(iterations) + R"() {
                actor<worker>* a = spawn(worker, clone(src));
                )" + waitForIt + R"(
                ++i;
            }
            return 0;
        }
    )";
}

const char* const kDiamondMain = R"(
        function main() -> int {
            int x = 0;
            if (x > 0) { x = 1; } else { x = 2; }
            return x;
        }
    )";

const char* const kForIfTotalMain = R"(
        function main() -> int {
            int total = 0;
            for 0..int(5) : i {
                if (i > 2) { total = total + i; }
                else       { total = total + 1; }
            }
            return total;
        }
    )";

const char* const kIntAndFloatMain = R"(
        function main() -> int {
            int i = 1;
            float f = 2.5;
            return i + int(f);
        }
    )";

const char* const kOrderedPointDecls = R"(
        struct Point { int x; int y; };
        operator < (Point a, Point b) -> bool {
            if (a.x < b.x) { return true; }
            if (a.x > b.x) { return false; }
            return a.y < b.y;
        })";

const char* const kPointEqualsDecl = R"(
        operator == (Point a, Point b) -> bool {
            return a.x == b.x && a.y == b.y;
        })";

const char* const kHashedPointDecls = R"(
        struct Point { int x; int y; };
        function hash(Point p) -> size_t {
            return p.x * 31 + p.y;
        })";

const char* const kXPlusOneMain = R"(
        function main() -> int {
            int x = 5;
            return x + 1;
        }
    )";

const char* const kAddFiveMain = R"(
        function main() -> int {
            int x = 10;
            int y = x + 5;
            return y;
        }
    )";

const char* const kIfElseResultMain = R"(
        function main() -> int {
            int x = 10;
            int result = 0;
            if (x > 5) {
                result = x + 1;
            } else {
                result = x - 1;
            }
            return result;
        }
    )";

const char* const kLoopWithBranchMain = R"(
        function main() -> int {
            int result = 0;
            int i = 0;
            while (i < 5) {
                if (i > 2) {
                    result = result + i * 2;
                } else {
                    result = result + i;
                }
                i = i + 1;
            }
            return result;
        }
    )";

const char* const kStraightLineMain = R"(
        function main() -> int {
            int x = 1;
            int y = 2;
            return x + y;
        }
    )";

std::unique_ptr<CFG> buildSsaCfg(Runtime& rt, const char* source) {
    return constructSsa(rt, buildCFGForMain(rt, source));
}

std::unique_ptr<CFG> handBuiltCfg(Function& fn) {
    std::unique_ptr<CFG> cfg = CFG::build(fn);
    REQUIRE(cfg);
    cfg->rebuildEdges();
    return cfg;
}

std::unique_ptr<Function> intFunction(Runtime& rt, const char* name,
                                      std::initializer_list<const char*> params) {
    const TypeInfo* intType = rt.types.builtins().t_int;
    auto fn = std::make_unique<Function>(ISymbol::intern(name), intType);
    for (const char* p : params) {
        fn->params.push_back({ISymbol::intern(p), intType});
        fn->paramVirtRegs.push_back(fn->mintGpr(8, false));
    }
    fn->frameNumRegisters = 64;
    return fn;
}

void mintGprs(Function& fn, std::initializer_list<VReg*> outs) {
    for (VReg* out : outs) *out = fn.mintGpr(8, false);
}

std::unique_ptr<CFG> attachAndBuild(Function& fn,
                                    std::initializer_list<std::unique_ptr<BasicBlock>*> blocks) {
    REQUIRE(blocks.size() > 0);
    fn.entryBlock = (*blocks.begin())->get();
    for (std::unique_ptr<BasicBlock>* b : blocks) fn.blocks.push_back(std::move(*b));
    return handBuiltCfg(fn);
}

CFGBlock* blockNamed(CFG& cfg, const char* label) {
    for (auto& b : cfg.blocks)
        if (b->irBlock->label == ISymbol::intern(label)) return b.get();
    return nullptr;
}

CFGBlock* firstPhiBlock(CFG& cfg) {
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const auto& ins = blk->irBlock->instructions;
        if (!ins.empty() && ins[0].op == OpRegistry::PHI) return blk.get();
    }
    return nullptr;
}

void requirePipelineVerifies(Runtime& rt, CFG& cfg, OptLevel level) {
    phorm_verify::begin();
    runPipeline(rt.callables, cfg, optLevelToConfig(level));
    const size_t nViolations = phorm_verify::results().size();
    const std::string report = phorm_verify::formatReport();
    phorm_verify::end();
    INFO(report);
    CHECK(nViolations == 0);
}

std::unique_ptr<CFG> constructSsa(Runtime& rt, std::unique_ptr<CFG> cfg) {
    if (!cfg) return nullptr;
    AnalysisManager am(rt.callables);
    constructSsa(*cfg, am);
    return cfg;
}

void constructSsa(CFG& cfg, AnalysisManager& am) {
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    SsaConstructor ssa;
    ssa.run(cfg, am);
    requireValidSsa(cfg);
}

void requireValidSsa(const CFG& cfg) {
    const std::string err = validateSsa(cfg);
    INFO("validateSsa: " << err);
    REQUIRE(err.empty());
}

size_t countPhis(const CFG& cfg) {
    size_t n = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& instr : blk->irBlock->instructions)
            if (instr.op == OpRegistry::PHI) ++n;
    }
    return n;
}

std::string pressureKernelSource(int nAcc) {
    std::ostringstream src;
    src << "#noinline function pressure(int n) -> double {\n";
    for (int i = 0; i < nAcc; ++i) src << "    double a" << i << " = 0.0;\n";
    src << "    for 0..n : i {\n";
    src << "        double x = double(i);\n";
    for (int i = 0; i < nAcc; ++i) src << "        a" << i << " = a" << i << " + x * " << (i + 1) << ".0;\n";
    src << "    }\n";
    src << "    return ";
    for (int i = 0; i < nAcc; ++i) src << (i > 0 ? " + " : "") << "a" << i;
    src << ";\n}\n";
    src << "function main() -> int { return int(pressure(10)); }\n";
    return src.str();
}

void requireLegFlag(const char* flag, int want, const char* leg) {
    const Flag* f = FlagRegistry::instance().find(flag);
    if (!f) FAIL("requireLegFlag: no flag named '" << flag << "'");
    const int have = f->isBool() ? (f->asBool() ? 1 : 0) : f->asInt();
    if (have != want)
        FAIL("needs --flag " << flag << "=" << want << " (the gate's " << leg << " leg sets it); this "
             "process has " << have << ". A configuration failure, not a regression: run it with its "
             "hidden tag and the flag set.");
}

// The vertical tree over `count` lanes from `first`, `step` apart: its two halves are the
// even and the odd positions of that run, so the top level pairs lane k with k + count/2.
std::string laneTree(int first, int step, int count) {
    if (count == 1) return "s[" + std::to_string(first) + "]";
    return "(" + laneTree(first, step * 2, count / 2) + " + " + laneTree(first + step, step * 2, count / 2) + ")";
}

std::string laneDotSource(const char* name, const char* elem, int lanes, const char* halfStep,
                          LaneExit exit) {
    const bool halfLoop = halfStep[0] != '\0';
    std::ostringstream src;
    src << "#noinline function " << name << "(i64 n, const " << elem << "* x, const " << elem << "* y) -> "
        << elem << " {\n"
        << "    " << elem << "<" << lanes << "> s;\n"
        << "    const i64 lanes = " << lanes << ";\n"
        << "    const i64 m = n - n % lanes;\n"
        << "    i64 i = 0;\n"
        << "    while (i < m) {\n"
        << "        for 0..lanes : k { s[k] += x[i + k] * y[i + k]; }\n"
        << "        i += lanes;\n"
        << "    }\n";
    if (halfLoop)
        src << "    const i64 half = " << lanes / 2 << ";\n"
            << "    " << halfStep << " (n - i >= half) {\n"
            << "        for 0..half : k { s[k] += x[i + k] * y[i + k]; }\n"
            << "        i += half;\n"
            << "    }\n";
    if (exit == LaneExit::Tree)
        src << "    " << elem << " sum = " << laneTree(0, 1, lanes) << ";\n";
    else
        src << "    " << elem << " sum = s[0];\n"
            << "    for 1..lanes : k { sum += s[k]; }\n";
    src << "    for " << (halfLoop ? "i" : "m") << "..n : j { sum += x[j] * y[j]; }\n"
        << "    return sum;\n"
        << "}\n";
    return src.str();
}

std::string laneDotMain(const char* name, const char* elem) {
    std::ostringstream src;
    src << "function main() -> int {\n"
        << "    " << elem << "<200> x;\n"
        << "    " << elem << "<200> y;\n"
        << "    for 0..200 : i {\n"
        << "        x[i] = " << elem << "(i % 7);\n"
        << "        y[i] = 2.0;\n"
        << "    }\n"
        << "    return " << name << "(200, &x[0], &y[0]) == 1188.0 ? 0 : 1;\n"
        << "}\n";
    return src.str();
}

std::unique_ptr<CFG> buildCFGForFunction(Runtime& rt, const char* source, const char* funcName) {
    IR* ir = generateTestIR(rt, source);
    if (!ir) {
        fprintf(stderr, "buildCFGForFunction: generateTestIR returned null\n");
        return nullptr;
    }
    ISymbol target = ISymbol::intern(funcName);
    for (auto& func : ir->functions) {
        if (func && func->name == target) {
            return CFG::build(*func);
        }
    }
    // Fall through: treat funcName as an unmangled prefix and find the
    // first function whose mangled name starts with "<funcName>@".
    std::string prefix = std::string(funcName) + "@";
    for (auto& func : ir->functions) {
        if (!func) continue;
        std::string fname(func->name.c_str());
        if (fname.compare(0, prefix.size(), prefix) == 0) {
            return CFG::build(*func);
        }
    }
    fprintf(stderr, "buildCFGForFunction: '%s' (idx=%u) not found. Available:\n", funcName, target.index());
    for (auto& func : ir->functions) {
        if (func) fprintf(stderr, "  '%s' (idx=%u)\n", func->name.c_str(), func->name.index());
    }
    return nullptr;
}

std::unique_ptr<CFG> cfgAfterO2(Runtime& rt, const char* source, const char* funcName) {
    auto cfg = buildCFGForFunction(rt, source, funcName);
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    // The loops of the code as the pipeline left it, not of the CFG it started from.
    auto after = CFG::build(*cfg->function);
    REQUIRE(after);
    AnalysisManager am(rt.callables);
    am.getResult<LoopAnalysis>(*after);
    return after;
}

int instructionsInLoopsAfterO2(const char* source, const char* funcName,
                               const std::function<bool(const Instruction&)>& counts) {
    Runtime rt;
    auto after = cfgAfterO2(rt, source, funcName);
    int n = 0;
    for (auto& b : after->blocks) {
        if (!b->reachable || !b->irBlock || !b->loop) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (counts(in)) ++n;
    }
    return n;
}

TypeInfo::ConstPointer stringTypeOf(Runtime& rt) {
    return rt.types.get(ISYM("string"), ISYM("string"));
}

// The dump requests' one body: `kind` of `source`, with `searchPath` on the module path
// when not empty and the imported modules' functions when `includeImported`.
std::string codeDumpRun(const std::string& source, const char* kind, const std::string& searchPath,
                        bool includeImported) {
    Runtime rt;
    if (!searchPath.empty()) rt.addModuleSearchPath(searchPath);
    rt.codeDumpRequest.kind = kind;
    rt.codeDumpRequest.includeImported = includeImported;
    if (rt.run(Strng(source.c_str(), source.size()), g_testOptLevel)) return rt.codeDump();
    std::string err = "ERROR:\n";
    for (const auto& d : rt.diag.all())
        if (d.severity == DiagnosticSeverity::ERROR) { err += "  "; err += d.message.c_str(); err += "\n"; }
    return err;
}

std::string codeDumpOf(const std::string& source, const char* kind) {
    return codeDumpRun(source, kind, std::string(), false);
}

std::string codeDumpOf(const std::string& source, const char* kind, const std::string& searchPath) {
    return codeDumpRun(source, kind, searchPath, false);
}

std::string codeDumpWithImportsOf(const std::string& source, const char* kind) {
    return codeDumpRun(source, kind, std::string(), true);
}

std::string asmOfZeroExit(const std::string& src) {
    {
        Runtime rt;
        auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        REQUIRE(r.has_value());
        REQUIRE(*r == 0);
    }
    Runtime rt;
    rt.codeDumpRequest.kind = "asm";
    REQUIRE(rt.run(Strng(src.c_str(), src.size()), g_testOptLevel).has_value());
    return rt.codeDump();
}

std::string functionAsm(const std::string& dump, const char* prefix) {
    const size_t at = dump.find(std::string("===== ") + prefix);
    if (at == std::string::npos) return std::string();
    const size_t end = dump.find("=====", dump.find('\n', at));
    return dump.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

size_t countOf(const std::string& text, const char* needle) {
    size_t n = 0;
    for (size_t p = text.find(needle); p != std::string::npos; p = text.find(needle, p + 1)) ++n;
    return n;
}

size_t vectorProductsIn(const std::string& listing, const char* sfx) {
    const std::string fused = std::string("vfmadd231") + sfx + " " + targetVecReg();
    const std::string mul = std::string("vmul") + sfx + " " + targetVecReg();
    return countOf(listing, fused.c_str()) + countOf(listing, mul.c_str());
}

size_t pointerCallsIn(const std::string& listing) {
    size_t n = 0;
    for (size_t from = 0; from < listing.size();) {
        size_t end = listing.find('\n', from);
        if (end == std::string::npos) end = listing.size();
        const std::string line = listing.substr(from, end - from);
        from = end + 1;
        const size_t at = line.find_first_not_of(" \t");
        if (at == std::string::npos || line.compare(at, 5, "call ") != 0) continue;
        if (line.compare(at + 5, 5, "rel32") == 0) continue;   // direct: always named
        if (line.find("name=") == std::string::npos) ++n;
    }
    return n;
}

bool runsAtLevel(int level) {
    if (targetIsa().level == level) return true;
    WARN("written for x86-64-v" << level << "; this process targets v" << targetIsa().level
         << " (the v" << level << " legs run it)");
    return false;
}

bool runsAtVectorBits(int bits) {
    if (targetIsa().vectorBits == bits) return true;
    WARN("written for " << bits << "-bit vectors; this process builds " << targetIsa().vectorBits
         << " (the " << bits << "-bit legs run it)");
    return false;
}

int targetLanes(int elemBytes) {
    return targetIsa().vectorBits / 8 / elemBytes;
}

const char* targetVecReg() {
    return targetIsa().vectorBits == 512 ? "zmm" : "ymm";
}

size_t countOpAt(int level, const std::string& text, const char* vexForm, const char* evexForm) {
    return countOf(text, vexForm) + (level >= 4 ? countOf(text, evexForm) : 0);
}

std::string innermostLoopLines(const std::string& fnAsm) {
    std::vector<std::string> ls;
    {
        std::istringstream lines(fnAsm);
        for (std::string l; std::getline(lines, l);) ls.push_back(l);
    }
    std::vector<std::pair<size_t, size_t>> spans;
    for (size_t j = 0; j < ls.size(); ++j) {
        const size_t arrow = ls[j].find("-> ");
        if (arrow == std::string::npos) continue;
        const std::string target = ls[j].substr(arrow + 3) + ":";
        for (size_t t = 0; t < j; ++t)
            if (ls[t] == target) spans.push_back({t, j});
    }
    std::vector<bool> inLoop(ls.size(), false);
    for (const auto& [t, j] : spans) {
        const bool holdsOne = std::any_of(spans.begin(), spans.end(), [&](const std::pair<size_t, size_t>& s) {
            return s != std::make_pair(t, j) && s.first >= t && s.second <= j;
        });
        if (!holdsOne)
            for (size_t k = t; k <= j; ++k) inLoop[k] = true;
    }
    std::string out;
    for (size_t i = 0; i < ls.size(); ++i)
        if (inLoop[i]) out += ls[i] + "\n";
    return out;
}

// ============================================================================
// IR Inspection Utilities
// ============================================================================

// Check if IR contains a CALL to the specified function
bool hasCall(const IR& ir, ISymbol funcName) {
    for (const auto& func : ir.functions) {
        if (!func) continue;
        for (const auto& block : func->blocks) {
            for (const auto& instr : block->instructions) {
                if (instr.op == OpRegistry::CALL && instr.funcName == funcName) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Check if IR contains a specific opcode
bool hasOp(const IR& ir, Op op) {
    for (const auto& func : ir.functions) {
        if (!func) continue;
        for (const auto& block : func->blocks) {
            for (const auto& instr : block->instructions) {
                if (instr.op == op) {
                    return true;
                }
            }
        }
    }
    return false;
}

// Check if main function's IR contains a CALL to the specified function.
// `funcName` may be the full mangled name OR an unmangled prefix; the latter
// matches any CALL whose mangled name starts with "<funcName>@", which keeps
// tests insulated from changes to the mangle format.
bool mainHasCall(const IR& ir, ISymbol funcName) {
    if (!ir.mainFunction) return false;
    std::string prefix = std::string(funcName.c_str()) + "@";
    for (const auto& block : ir.mainFunction->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op != OpRegistry::CALL) continue;
            if (instr.funcName == funcName) return true;
            std::string fname(instr.funcName.c_str());
            if (fname.compare(0, prefix.size(), prefix) == 0) return true;
        }
    }
    return false;
}

// Check if main function's IR contains a specific opcode
bool mainHasOp(const IR& ir, Op op) {
    if (!ir.mainFunction) return false;
    for (const auto& block : ir.mainFunction->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == op) {
                return true;
            }
        }
    }
    return false;
}

// Count occurrences of a CALL to the specified function
size_t countCalls(const IR& ir, ISymbol funcName) {
    size_t count = 0;
    for (const auto& func : ir.functions) {
        if (!func) continue;
        for (const auto& block : func->blocks) {
            for (const auto& instr : block->instructions) {
                if (instr.op == OpRegistry::CALL && instr.funcName == funcName) {
                    ++count;
                }
            }
        }
    }
    return count;
}

// Count occurrences of a specific opcode
size_t countOps(const IR& ir, Op op) {
    size_t count = 0;
    for (const auto& func : ir.functions) {
        if (!func) continue;
        for (const auto& block : func->blocks) {
            for (const auto& instr : block->instructions) {
                if (instr.op == op) {
                    ++count;
                }
            }
        }
    }
    return count;
}

// Find first instruction matching predicate, returns nullptr if not found
const Instruction* findInstr(const IR& ir, std::function<bool(const Instruction&)> predicate) {
    for (const auto& func : ir.functions) {
        if (!func) continue;
        for (const auto& block : func->blocks) {
            for (const auto& instr : block->instructions) {
                if (predicate(instr)) {
                    return &instr;
                }
            }
        }
    }
    return nullptr;
}

// Iterate over all instructions in IR
void forEachInstr(const IR& ir, std::function<void(const Instruction&)> callback) {
    for (const auto& func : ir.functions) {
        if (!func) continue;
        for (const auto& block : func->blocks) {
            for (const auto& instr : block->instructions) {
                callback(instr);
            }
        }
    }
}

// ============================================================================
// Legacy Macros (for backward compatibility)
// ============================================================================

#define MAKE_PARSER(source) \
    phorm::Runtime _rt; \
    Parser p(source, _rt.ctx, _rt.diag)

#define PARSER_WITH_DIAG(varname, source) \
    phorm::Runtime _rt_##varname; \
    Parser varname(source, _rt_##varname.ctx, _rt_##varname.diag)

// ============================================================================
// Trace Capture Helpers - Count EXECUTED instructions (not just IR sites)
// ============================================================================

// Execute IR with tracing and capture the trace output
std::string executeWithTrace(IR& ir) {
    // Stream layer: the interpreter trace goes through std::cout, which Catch2
    // has already diverted under -r xml.
    OutputCapture capture(OutputCapture::Out, OutputCapture::Layer::Stream);
    ProgramImage image;
    Interpreter interp(ir, image);
    interp.run(true);  // Enable instruction tracing
    return capture.out();
}

// Count executed instructions matching a pattern in trace output using regex
int countExecutedPattern(const std::string& trace, const std::string& pattern) {
    std::regex re(pattern);
    auto begin = std::sregex_iterator(trace.begin(), trace.end(), re);
    auto end = std::sregex_iterator();
    return static_cast<int>(std::distance(begin, end));
}

// Count executed DROP instructions in trace output. The canonical renderer
// (renderInstr) emits DROP as the asm-comment marker `; drop type=<idx>`
// (jit_emitter_self.cpp).
int countExecutedDrops(const std::string& trace) {
    // Either drop form: a DROP, or its explicit CALL -- see droppedType.
    return countExecutedPattern(trace, R"(; drop type=|; drop-call)");
}

int executedDropCount(IR& ir) {
    return countExecutedDrops(executeWithTrace(ir));
}

int countExecutedDropsOf(const std::string& trace, const std::string& typeName) {
    // A DROP renders `; drop type=<id> (<T>)`; its explicit CALL renders the destructor's
    // name, `__dtor_<T>` (glue) or `destructor@<T>*` (user form), then `; drop-call`.
    const std::string t = std::regex_replace(typeName, std::regex(R"([.*+?^${}()|\[\]\\])"), R"(\$&)");
    return countExecutedPattern(trace,
        "; drop type=\\d+ \\(" + t + "\\)|(__dtor_" + t + "|destructor@" + t + "\\*)  ; drop-call");
}

bool isDropSite(const Instruction& in) {
    return in.op == OpRegistry::DROP || (in.op == OpRegistry::CALL && in.hasFlag(FLAG_DROP_CALL));
}

TypeInfo::ConstPointer droppedType(const Instruction& in) {
    if (!isDropSite(in)) return nullptr;
    if (in.op == OpRegistry::DROP) return in.dropType();
    {
        const CallableInfo* dtor = in.callTarget;
        if (!dtor || dtor->signature.size() < 2 || !dtor->signature[1] || !dtor->signature[1]->isPointer())
            return nullptr;
        return dtor->signature[1]->base;
    }
}

// Count executed SCOPE_BEGIN instructions in trace output
int countExecutedScopeBegin(const std::string& trace) {
    return countExecutedPattern(trace, R"(\bSCOPE_BEGIN\b)");
}

// Count executed SCOPE_END instructions in trace output
int countExecutedScopeEnd(const std::string& trace) {
    return countExecutedPattern(trace, R"(\bSCOPE_END\b)");
}

// ============================================================================
// Output Capture Helpers
// ============================================================================

RunResult runCaptured(Runtime& rt, const char* source, OptLevel level) {
    // Stream layer: Phorm `print()` output goes through std::cout.
    OutputCapture capture(OutputCapture::Out, OutputCapture::Layer::Stream);
    auto result = rt.run(source, level);
    return { result, capture.out() };
}

LeakMeasuredRun runMeasuringLeaks(const Strng& source, OptLevel level) {
    const bool tracker = phorm_alloc_tracker_enabled();
    const int64_t beforeCount = tracker ? phorm_live_alloc_count() : 0;
    const int64_t beforeBytes = tracker ? phorm_live_alloc_bytes() : 0;
    LeakMeasuredRun r;
    {
        Runtime rt;
        try {
            r.value = rt.run(source, level);
        } catch (const std::exception& e) {
            r.error = e.what();
        }
    }
    // A pooled fiber stack from a coroutine or actor run flows back through rawFreeStack ->
    // phorm_free_aligned only when the pools drain; without it the first coroutine/actor of a new
    // stack size class reads as a live allocation. Safe: run() has waited for its actors.
    drainJitStackPools();
    if (tracker) {
        r.deltaCount = phorm_live_alloc_count() - beforeCount;
        r.deltaBytes = phorm_live_alloc_bytes() - beforeBytes;
        if (r.deltaCount != 0 || r.deltaBytes != 0) phorm_dump_allocs();
    }
    return r;
}

void requireRunsCleanNoLeak(const Strng& source, int64_t expectedReturn) {
    LeakMeasuredRun r = runMeasuringLeaks(source, g_testOptLevel);
    INFO("run error: " << r.error);
    INFO("live alloc delta: " << r.deltaCount << " count, " << r.deltaBytes << " bytes");
    REQUIRE(r.value.has_value());
    REQUIRE(r.value.value() == expectedReturn);
    REQUIRE(r.deltaCount == 0);
    REQUIRE(r.deltaBytes == 0);
}

void requireRunsClean(const Strng& source, int64_t expectedReturn) {
    Runtime rt;
    auto result = rt.run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == expectedReturn);
}

RestoreDefinesOnExit::~RestoreDefinesOnExit() {
    FlagRegistry::instance().clearRawDefines();           // drop any test-added --define specs
    ComptimeDefineRegistry::instance().rebuildFromFlags();   // -> host PLATFORM only (canonical)
}

// ============================================================================
// Output capture
// ============================================================================

#if defined(_WIN32)
#define PHORM_DUP    _dup
#define PHORM_DUP2   _dup2
#define PHORM_FILENO _fileno
#define PHORM_CLOSE  _close
#define PHORM_GETPID _getpid
#else
#define PHORM_DUP    dup
#define PHORM_DUP2   dup2
#define PHORM_FILENO fileno
#define PHORM_CLOSE  close
#define PHORM_GETPID getpid
#endif

namespace {
    // Flush every layer that can hold buffered text for this stream, so nothing
    // written before a redirect/restore lands on the wrong side of it. std::cout
    // buffers independently of the stdout FILE*, hence both.
    void flushStream(FILE* stream) {
        if (stream == stdout) std::cout.flush();
        if (stream == stderr) std::cerr.flush();
        std::fflush(stream);
    }
}

OutputCapture::OutputCapture(int streams, Layer layer)
    : streams_(streams), layer_(layer) {
    auto begin = [this](FILE* stream, std::ostream& cppStream, const char* tag, Redirect& r) {
        if (layer_ == Layer::Stream) {
            r.oldBuf = cppStream.rdbuf(r.buffer.rdbuf());
            return;
        }
        // Unique per capture AND per process. A fixed name is shared mutable
        // state: two conphorm runs on one machine land on the same file, and a
        // child process that inherits the redirected descriptor holds it open
        // past our own restore. Either way one side reads another run's text or
        // cannot clean up.
        static std::atomic<unsigned long long> captureSeq{0};
        r.path = (testTempDir() /
                  (std::string("phorm_capture_") + tag + "_" +
                   std::to_string(static_cast<long long>(PHORM_GETPID())) + "_" +
                   std::to_string(captureSeq.fetch_add(1)) + ".txt")).string();
        flushStream(stream);
        r.savedFd = PHORM_DUP(PHORM_FILENO(stream));
        if (r.savedFd < 0) {
            throw std::runtime_error(std::string("OutputCapture: could not duplicate the ")
                                     + tag + " descriptor");
        }
        if (!std::freopen(r.path.c_str(), "w", stream)) {
            PHORM_CLOSE(r.savedFd);
            r.savedFd = -1;
            throw std::runtime_error(std::string("OutputCapture: could not redirect ")
                                     + tag + " to " + r.path);
        }
    };
    // If the second redirect throws, the first is already live -- unwind it here
    // rather than leaving the suite's stdout diverted.
    try {
        if (streams_ & Out) begin(stdout, std::cout, "stdout", out_);
        if (streams_ & Err) begin(stderr, std::cerr, "stderr", err_);
    } catch (...) {
        stop();
        throw;
    }
}

// Restore both streams and collect what was written. Idempotent: the accessors
// call it, and the dtor calls it again on an already-stopped capture.
void OutputCapture::stop() {
    auto end = [](FILE* stream, std::ostream& cppStream, Redirect& r) {
        if (r.oldBuf) {                       // Stream layer
            cppStream.rdbuf(r.oldBuf);
            r.oldBuf = nullptr;
            r.text = r.buffer.str();
            return;
        }
        if (r.savedFd < 0) return;            // Descriptor layer (or nothing to do)
        flushStream(stream);
        {
            std::ifstream in(r.path, std::ios::binary);
            if (in) {
                r.text.assign(std::istreambuf_iterator<char>(in),
                              std::istreambuf_iterator<char>());
            }
        }
        PHORM_DUP2(r.savedFd, PHORM_FILENO(stream));
        PHORM_CLOSE(r.savedFd);
        r.savedFd = -1;
        // Best effort. This is temp-file cleanup, and failing to unlink says
        // nothing about the test that was running -- yet the throwing overload
        // would turn a still-open handle into a spurious FAILED, intermittently
        // and in whichever test happens to be capturing at the time. stop() is also
        // reached from the destructor, where throwing is worse still.
        std::error_code removeEc;
        std::filesystem::remove(r.path, removeEc);
    };
    end(stdout, std::cout, out_);
    end(stderr, std::cerr, err_);
}

std::string OutputCapture::out() { stop(); return out_.text; }
std::string OutputCapture::err() { stop(); return err_.text; }

OutputCapture::~OutputCapture() { stop(); }

// ============================================================================
// Module fixtures
// ============================================================================

namespace {
    // Module sources written by compileModuleFromSource must OUTLIVE that call -- the module is later
    // imported as a source-backed unit (the loader resolves it by front-ending its .phorm / warm-loading the
    // fresh pmod beside the source), so the .phorm can't be deleted inline. Register each and remove them
    // all at process exit; the paths are deterministic (rewritten per compile), so duplicates are fine.
    struct TempSourceRegistry {
        std::vector<std::string> paths;
        ~TempSourceRegistry() { for (const auto& p : paths) std::filesystem::remove(p); }
    };
    TempSourceRegistry g_tempSources;
}

// Mimics main.cpp's compileModule(). Clears the ModuleLoader cache first so the std library is freshly
// loaded into a local Runtime.
bool compileModuleFromSource(const char* source, const char* moduleName,
                             const std::string& outputPath, OptLevel optLevel) {
    (void)outputPath;   // v2 derives the pmod path from the module's source + opt level; the arg is kept
                        // for the caller's TempFile cleanup, which targets that same canonical path.
    // Write source to a temp .phorm file, then compile via the production path.
    std::string tempDir = testTempDir().string();
    std::string sourcePath = tempDir + "/" + moduleName + ".phorm";
    {
        std::ofstream f(sourcePath);
        f << source;
    }
    // Keep the .phorm on disk: a module is imported as a SOURCE-backed unit (the importer resolves a
    // module by front-ending its source or warm-loading its fresh pmod alongside that source, exactly as
    // std does). Deleting the source would leave an orphan .pmod with no .phorm, which the store-driven
    // resolve cannot satisfy ("Cannot find module"). Defer cleanup to process exit (g_tempSources) instead.
    g_tempSources.paths.push_back(sourcePath);

    ModuleLoader::clear();
    ModuleLoader::setOptLevel(static_cast<int>(optLevel));   // ParallelCompiler::compile reads getOptLevel()
    ModuleLoader::addSearchPath(tempDir);
    if (!kModulesPath.asStr().empty()) {
        ModuleLoader::addSearchPath(kModulesPath.asStr());
    }

    // Drive the parallel-first compiler on a one-line program that imports the module: precompileImports
    // compiles the import closure (this module + its own deps) and writes each pmod to disk. A compile
    // failure throws
    // (ParallelCompiler captures the first error and rethrows on this thread) -> return false.
    Runtime rt;
    rt.addModuleSearchPath(tempDir);
    if (!kModulesPath.asStr().empty()) {
        rt.addModuleSearchPath(kModulesPath.asStr());
    }
    try {
        rt.precompileImports(std::string("import ") + moduleName + ";");
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

// ============================================================================
// Test TCP ports (see tools.h for why not fixed literals)
// ============================================================================

namespace {

// True if `port` can be bound right now. Deliberately does NOT set
// SO_REUSEADDR: the question is "can a normal listener take this port", and
// SO_REUSEADDR would answer yes for a port still held in TIME_WAIT by someone
// else, which is exactly the case we want to skip. Binds INADDR_ANY, the widest
// address a listener can bind: free there implies free on loopback, but a port
// free on loopback can still be held on another interface, and then the probe
// would say yes and an all-interfaces listen() fail. (A bind without listen() raises
// no firewall prompt.)
//
// With `keep`, a successful bind is left open for the life of the process: that is
// the block lease allocTestPort takes.
bool bindPort(int port, bool keep) {
#if defined(_WIN32)
    // Winsock may not be started yet in this TU's process context; test
    // binaries that never touch sockets otherwise still call this.
    WSADATA wsa;
    static const bool started = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    if (!started) return true;   // can't probe; caller falls back to the guess
    SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return true;
#else
    int s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return true;
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<unsigned short>(port));
    const bool ok = ::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
    if (ok && keep) return true;   // held until the process exits
#if defined(_WIN32)
    ::closesocket(s);
#else
    ::close(s);
#endif
    return ok;
}

bool portIsFree(int port) { return bindPort(port, false); }

} // namespace

// Port band for test listeners: 20000..32767, deliberately BELOW the OS
// ephemeral range on both platforms.
//
// Windows' default dynamic range starts at 49152 (`netsh int ipv4 show
// dynamicport tcp` -> 49152 + 16384) and the Linux default is 32768..60999, so
// a port above 32767 could ALSO be assigned by the OS as an outbound ephemeral
// port. These tests connect() outbound, so the collision is with traffic the
// test itself generates, and it lands on a listener we already picked. That is
// exactly the failure io_select encodes as K=1, "something actually wrote to
// this socket". 12768 keeps the band under 32768.
static constexpr int kTestPortBase = 20000;
static constexpr int kTestPortSpan = 12768;   // 20000..32767

// Whether process `pid` still runs (a process we may not signal still runs).
static bool testProcessAlive(int pid) {
#if defined(_WIN32)
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;
    const bool alive = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
    CloseHandle(h);
    return alive;
#else
    return ::kill(static_cast<pid_t>(pid), 0) == 0 || errno != ESRCH;
#endif
}

// Removes the phorm_test_<pid> directories of processes that no longer run. A run that dies
// (a crash, a signal, a killed gate leg) never reaches removeTestTempDir, and each leaves its
// AOT images behind: a gate with crashing legs filled a 30 GB tmpfs, and later legs' links
// failed with "No space left on device".
static void sweepDeadTestTempDirs(const std::filesystem::path& sysTemp) {
    std::error_code ec;
    for (std::filesystem::directory_iterator it(sysTemp, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.rfind("phorm_test_", 0) != 0) continue;
        int pid = 0;
        if (std::sscanf(name.c_str() + 11, "%d", &pid) != 1 || pid <= 0 || testProcessAlive(pid)) continue;
        std::error_code rmEc;
        std::filesystem::remove_all(it->path(), rmEc);   // best effort, as removeTestTempDir
    }
}

// Resolved once, by the first caller. See the header for why a per-process
// directory rather than a shared one.
static std::filesystem::path computeTestTempDir() {
    std::error_code ec;
    const std::filesystem::path sysTemp = std::filesystem::temp_directory_path(ec);
    if (ec || sysTemp.empty()) return std::filesystem::path(".");

#if defined(_WIN32)
    const int pid = static_cast<int>(_getpid());
#else
    const int pid = static_cast<int>(::getpid());
#endif
    char leaf[64];
    std::snprintf(leaf, sizeof(leaf), "phorm_test_%d", pid);

    sweepDeadTestTempDirs(sysTemp);
    const std::filesystem::path mine = sysTemp / leaf;
    std::filesystem::create_directories(mine, ec);
    // Creation failing is not worth failing a run over: answer with the system temp
    // directory. The cost is losing per-process isolation, so concurrent runs
    // contend -- a degradation, not a wrong answer.
    if (ec) return sysTemp;
    return mine;
}

const std::filesystem::path& testTempDir() {
    // Function-local static: thread-safe initialisation, since the first caller may
    // be any of several test threads.
    static const std::filesystem::path dir = computeTestTempDir();
    return dir;
}

int budgetScale() { return std::max(1, actorReductionBudget() / 2000); }

void removeTestTempDir() {
    const std::filesystem::path& dir = testTempDir();
    // Only ever remove a directory this code could have created. Without the name
    // check, computeTestTempDir's fallback would turn this into
    // `remove_all("<the system temp directory>")`, which is not a risk worth taking for a
    // cleanup convenience.
    if (dir.filename().string().rfind("phorm_test_", 0) != 0) return;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);   // best effort; a live file just stays
}

void searchModuleDir(Runtime& rt, const std::filesystem::path& dir) {
    rt.addModuleSearchPath(dir.string());
    ModuleLoader::clear();
}

// Ports per leased block (see allocTestPort): the first is the lease, the rest are
// handed out. A whole conphorm run takes well under this many.
static constexpr int kTestPortBlock = 256;

int allocTestPort() {
    // A block of the band LEASED to this process: its first port is bound and held for
    // the life of the process, so no other conphorm process can claim the same block,
    // and every port handed out comes from inside it. The probe can only say a port was
    // free when it looked; once blocks are leased nothing else that follows this
    // protocol looks there. Without the lease, concurrent gate legs walking overlapping
    // regions from PID-derived bases can both probe one port free, and the second
    // listen() fails (SO_EXCLUSIVEADDRUSE) -- io_select's bind-failure code 91.
    static const int blockBase = []() {
#if defined(_WIN32)
        const int pid = static_cast<int>(_getpid());
#else
        const int pid = static_cast<int>(::getpid());
#endif
        const int blocks = kTestPortSpan / kTestPortBlock;
        const int first = (pid * 977) % blocks;   // where to start looking, nothing more
        for (int k = 0; k < blocks; ++k) {
            const int b = kTestPortBase + ((first + k) % blocks) * kTestPortBlock;
            if (bindPort(b, true)) return b;
        }
        throw std::runtime_error("allocTestPort: every port block is leased by another process");
    }();
    static std::atomic<int> cursor{0};

    // Walk the block; a port still in TIME_WAIT from an earlier test is skipped.
    // Bounded so a pathologically busy host fails loudly rather than spinning.
    for (int attempt = 0; attempt < 500; ++attempt) {
        const int offset = cursor.fetch_add(1, std::memory_order_relaxed);
        const int port = blockBase + 1 + offset % (kTestPortBlock - 1);
        if (portIsFree(port)) return port;
    }
    throw std::runtime_error("allocTestPort: no free TCP port found in 500 attempts");
}

std::string withPort(const char* source, int port) {
    const std::string token = "__PORT__";
    const std::string value = std::to_string(port);
    std::string out(source);
    for (size_t at = out.find(token); at != std::string::npos;
         at = out.find(token, at + value.size())) {
        out.replace(at, token.size(), value);
    }
    return out;
}

std::string withFreshPort(const char* source) {
    return withPort(source, allocTestPort());
}

Strng freshPortSource(const char* source) {
    const std::string s = withFreshPort(source);
    return Strng(s.c_str(), s.size());
}

Strng portedSource(const char* source, int port) {
    const std::string s = withPort(source, port);
    return Strng(s.c_str(), s.size());
}

CpuidWords cpuTestV3Words(const char* vendor, uint32_t l1Eax) {
    CpuidWords w;
    std::memcpy(w.vendor, vendor, sizeof(w.vendor));
    w.maxLeaf = 0x1F;
    w.maxExtLeaf = 0x80000008u;
    w.l1Eax = l1Eax;
    // CMOV, CX8, FPU, FXSR, MMX, SSE, SSE2
    w.l1Edx = cpuTestBit(15) | cpuTestBit(8) | cpuTestBit(0) | cpuTestBit(24) | cpuTestBit(23) |
              cpuTestBit(25) | cpuTestBit(26);
    w.e1Edx = cpuTestBit(11);                                      // SYSCALL
    // SSE3, SSSE3, FMA, CX16, SSE4.1, SSE4.2, MOVBE, POPCNT, OSXSAVE, AVX, F16C
    w.l1Ecx = cpuTestBit(0) | cpuTestBit(9) | cpuTestBit(12) | cpuTestBit(13) | cpuTestBit(19) |
              cpuTestBit(20) | cpuTestBit(22) | cpuTestBit(23) | cpuTestBit(27) | cpuTestBit(28) |
              cpuTestBit(29);
    w.e1Ecx = cpuTestBit(0) | cpuTestBit(5);                       // LAHF/SAHF, LZCNT
    w.l7Ebx = cpuTestBit(3) | cpuTestBit(5) | cpuTestBit(8);       // BMI1, AVX2, BMI2
    w.xcr0 = 0x7;                                                  // x87, SSE, YMM
    return w;
}

CpuidWords cpuTestV4Words(const char* vendor, uint32_t l1Eax) {
    CpuidWords w = cpuTestV3Words(vendor, l1Eax);
    // AVX512F, AVX512DQ, AVX512CD, AVX512BW, AVX512VL
    w.l7Ebx |= cpuTestBit(16) | cpuTestBit(17) | cpuTestBit(28) | cpuTestBit(30) | cpuTestBit(31);
    w.xcr0 = 0xE7;                                                 // + opmask, ZMM_Hi256, Hi16_ZMM
    return w;
}
