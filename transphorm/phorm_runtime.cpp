#include <transphorm/phorm_runtime.h>

#include <platphorm/alloc_sites.h>      // mem-report: name the stacks holding live memory
#include <platphorm/flag_registry.h>    // optimization pass gates (SKIP_* family)
#include <platphorm/flat_map.h>
#include <platphorm/image_run.h>        // phorm_teardown_kept_memory_runs, phorm_run_phase
#include <platphorm/jit_debug.h>
#include <platphorm/phorm_trace.h>      // getCurrentThreadId: the pipelining claim's owner
#include <platphorm/profile_scope.h>
#include <platphorm/runtime_helpers.h>
#include <platphorm/signal_runtime.h>   // phorm_signal_process_init (SIGPIPE -> EPIPE)
#include <platphorm/thread_runtime.h>
#include <platphorm/tls_runtime.h>       // phorm_tls_reserve_slots

#include <transphorm/actor_charging.h>        // ChargingBuilt / ChargingRecord, the charging retargets
#include <transphorm/actor_stack_analysis.h>  // compile-time actor fiber-stack budget check
#include <transphorm/aot_image.h>
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/compile_timing.h>
#include <transphorm/comptime_arena.h>   // TemplateStore (per-compile quote-template reset)
#include <transphorm/const_row_builder.h> // ConstRowBuilder: releaseCompileState frees them
#include <transphorm/crash_diagnostics.h> // crash_diag::install (process-wide SEH/minidump/watchdog)
#include <transphorm/emit_pass_timer.h>
#include <transphorm/executable_path.h>
#include <transphorm/inline_debug.h>     // [transport] trace for concrete inline bodies
#include <transphorm/interpreter.h>
#include <transphorm/ir_core.h>          // actorChargeTrace
#include <transphorm/irgen.h>           // synthesizeFrameDestructors for suspend cleanup
#include <transphorm/macro_debug.h>
#include <transphorm/module_debug.h>
#include <transphorm/module_format.h>
#include <transphorm/module_loader.h>
#include <transphorm/module_reader.h>   // readSection: a cached charging build's record
#include <transphorm/module_writer.h>
#include <transphorm/op_registry.h>
#include <transphorm/parser.h>
#include <transphorm/phorm_flags.h> // kSsaRegalloc / kOmitFp / the SKIP_* pass gates
#include <transphorm/program_image.h>    // runProgramImage
#include <transphorm/purity_analysis.h>       // per-callee purity / termination inference
#include <transphorm/read_file.h>
#include <transphorm/registry_debug.h>
#include <transphorm/type_checker.h>
#include <transphorm/use_tally.h>   // import-use report at the backend mark
#include <transphorm/work_stealing_pool.h>  // compilePoolDispatch (Loop A on the WS pool)

#include <transphorm/cfg/drop_callees.h>   // dropImpliedCallees
#include <transphorm/cfg/pass_outcome.h>   // printPassOutcomes
#include <transphorm/cfg/pipeline.h>
#include <transphorm/cfg/transforms/super_instr_fuse.h>

#include <filesystem>     // stale-pmod removal when the front end fails
#include <system_error>   // std::error_code for the non-throwing remove()
#include <sstream>
#include <chrono>
#include <algorithm>
#include <climits>        // INT_MAX
#include <cstring>
#include <cstdint>        // SIZE_MAX: printPassMap's uncapped list
#include <map>
#include <cstdio>
#include <cstdlib>
#include <thread>         // PHORM_COMPILE_TIMINGS Loop A probe : per-func worker id
#include <mutex>          // Loop A per-pass contention probe
#include <atomic>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Format a nanosecond duration as milliseconds with 1 decimal and thousand
// separators on the integer part, e.g. 1234567890 ns -> "1,234.6".
// Installs the on-demand native-entry-table builder for the duration of one
// program run, and takes it back down afterwards.
//
// `c_callback` needs a native entry point for a funcId. A JIT run already has
// the table; an interpreter run has none, because nothing wanted native entry
// points before callbacks did. Building it lazily keeps the cost on programs
// that actually hand a function to C. The scope exists because the builder
// captures an Interpreter that is a local of the run: without it the hook would
// outlive its subject and fire into freed memory on the next program.
struct NativeEntryBuilderScope {
    explicit NativeEntryBuilderScope(Interpreter& interp) {
        phorm_set_native_entry_builder(
            [&interp]() { interp.jitBuildTrampolineTable(); });
    }
    ~NativeEntryBuilderScope() {
        phorm_set_native_entry_builder(nullptr);
    }
};

static std::string fmtMs(uint64_t ns) {
    uint64_t tenths = (ns + 50000ULL) / 100000ULL;   // ns -> 0.1 ms, rounded
    uint64_t whole = tenths / 10;
    unsigned frac = static_cast<unsigned>(tenths % 10);
    std::string digits = std::to_string(whole), grouped;
    int cnt = 0;
    for (int i = static_cast<int>(digits.size()) - 1; i >= 0; --i) {
        grouped.push_back(digits[i]);
        if (++cnt % 3 == 0 && i > 0) grouped.push_back(',');
    }
    std::reverse(grouped.begin(), grouped.end());
    grouped.push_back('.');
    grouped.push_back(static_cast<char>('0' + frac));
    return grouped;
}

// Render key->value pairs as a compact multi-column ASCII grid instead of one
// "name    value" line each. Keys are left-aligned, values (pre-formatted) are
// right-aligned. Fills COLUMN-major (down, then across) so a value-sorted list
// still reads top-to-bottom largest-first within each column. The column count
// is chosen to fit `targetWidth` (minus the indent), then rebalanced so the last
// column isn't left nearly empty. `indent` leads every row.
static void printKvGrid(FILE* out,
                        const std::vector<std::pair<std::string, std::string>>& pairs,
                        const char* indent, int targetWidth) {
    if (pairs.empty()) return;
    size_t keyW = 0, valW = 0;
    for (const auto& [k, v] : pairs) {
        keyW = std::max(keyW, k.size());
        valW = std::max(valW, v.size());
    }
    const int kvGap  = 2;   // spaces between a key and its value
    const int colGap = 3;   // spaces between adjacent columns
    const int cellW  = static_cast<int>(keyW) + kvGap + static_cast<int>(valW);
    const int avail  = targetWidth - static_cast<int>(std::string(indent).size());
    int cols = std::max(1, (avail + colGap) / (cellW + colGap));
    cols = std::min<int>(cols, static_cast<int>(pairs.size()));
    const int rows = static_cast<int>((pairs.size() + cols - 1) / cols);
    cols = static_cast<int>((pairs.size() + rows - 1) / rows);   // rebalance
    const std::string sep(colGap, ' ');
    for (int r = 0; r < rows; ++r) {
        fputs(indent, out);
        for (int c = 0; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(c) * rows + r;   // column-major
            if (idx >= pairs.size()) break;
            const bool lastCol = (c + 1 == cols) ||
                                 (static_cast<size_t>(c + 1) * rows + r >= pairs.size());
            fprintf(out, "%-*s%*s%s",
                    static_cast<int>(keyW), pairs[idx].first.c_str(),
                    static_cast<int>(kvGap + valW), pairs[idx].second.c_str(),
                    lastCol ? "" : sep.c_str());
        }
        fputc('\n', out);
    }
}

// A labeled `<label> (ms)` header followed by the value-sorted key/value set laid
// out as a grid (printKvGrid). `labelIndent` is the header's leading-space count; the grid
// rows sit two further in.
static void printMsGrid(FILE* out, int labelIndent, const char* label,
                        std::vector<std::pair<std::string, uint64_t>> items,
                        int targetWidth, const char* note) {
    if (items.empty()) return;
    std::sort(items.begin(), items.end(),
              [](const std::pair<std::string, uint64_t>& a,
                 const std::pair<std::string, uint64_t>& b) { return a.second > b.second; });
    std::vector<std::pair<std::string, std::string>> cells;
    cells.reserve(items.size());
    for (const auto& [k, ns] : items) cells.emplace_back(k, fmtMs(ns));
    if (note && *note)
        fprintf(out, "%*s%s (ms)   %s\n", labelIndent, "", label, note);
    else
        fprintf(out, "%*s%s (ms)\n", labelIndent, "", label);
    const std::string rowIndent(labelIndent + 2, ' ');
    printKvGrid(out, cells, rowIndent.c_str(), targetWidth);
}

// printJobTimings' sections, defined after it.
void dumpJobRecordsJson(const std::vector<compile_timing::JobRecord>& recs);
void printFrontEndBreakdowns(uint64_t feParse, uint64_t feTc, uint64_t feIr, uint64_t feCt);
void printComptimeAndLoadSplits();
void printOrchestrationSteps(uint64_t mainOther);
void printCriticalPath(const std::vector<compile_timing::JobRecord>& recs, uint64_t wall);
void printIrgenDistribution();
void printPerModuleRollup(const std::vector<compile_timing::JobRecord>& recs);
void printBackendJobs(const std::vector<compile_timing::JobRecord>& recs);

void Runtime::printJobTimings() {
    auto recs = compile_timing::collectAndReset();
    if (recs.empty()) return;
    using compile_timing::JobKind;

    dumpJobRecordsJson(recs);

    // Per-kind aggregate EXCLUSIVE time (on-thread wall of each job) + job count.
    // Under parallelism the per-kind sum legitimately exceeds wall -- it is aggregate
    // work, and it must be thread-count-INVARIANT (the correctness gate).
    std::map<int, std::pair<uint64_t, uint64_t>> byKind;   // kind -> {sumExclusiveNs, count}
    uint64_t minStart = UINT64_MAX, maxEnd = 0, sumAll = 0;
    uint64_t feParse = 0, feTc = 0, feIr = 0, feCt = 0;
    // Split the phase sums by job kind so the report can show, per kind, the
    // exclusive time NOT inside any parse/typecheck/irgen phase -- i.e. the
    // un-phased remainder (module setup for FrontEnd; the precompileImports /
    // compileAll / link-thaw orchestration for Main). Without this, parse+tc+irgen
    // silently under-covers the FrontEnd+Main exclusive time and the report looks
    // like it accounts for the front-end when ~a third is unlabeled.
    uint64_t mainParse = 0, mainTc = 0, mainIr = 0;
    for (const auto& r : recs) {
        auto& e = byKind[static_cast<int>(r.kind)];
        e.first += r.exclusiveNs;   // SELF time -- the thread-count-invariant per-stage number
        e.second += 1;
        sumAll += r.exclusiveNs;
        if (r.startNs < minStart) minStart = r.startNs;
        if (r.endNs   > maxEnd)   maxEnd   = r.endNs;
        feParse += r.parseNs; feTc += r.typeCheckNs; feIr += r.irGenNs; feCt += r.comptimeNs;
        if (r.kind == JobKind::Main) { mainParse += r.parseNs; mainTc += r.typeCheckNs; mainIr += r.irGenNs; }
    }
    uint64_t wall = maxEnd > minStart ? maxEnd - minStart : 0;

    // Un-phased exclusive remainder, per kind: exclusive time inside the job scope but
    // outside any PhaseScope. feOther = FrontEnd module setup (beginModuleIR, import link,
    // interface publish prep); mainOther = the consumer-program orchestration (import-DAG
    // driver + backend compileAll driver + link/thaw) -- the serial tail on the main thread.
    auto kindExcl = [&](JobKind k) -> uint64_t {
        auto it = byKind.find(static_cast<int>(k));
        return it == byKind.end() ? 0u : it->second.first;
    };
    uint64_t feExcl = kindExcl(JobKind::FrontEnd), mainExcl = kindExcl(JobKind::Main);
    uint64_t fePhaseNonMain = (feParse - mainParse) + (feTc - mainTc) + (feIr - mainIr);
    uint64_t mainPhase = mainParse + mainTc + mainIr;
    uint64_t feOther   = feExcl   > fePhaseNonMain ? feExcl   - fePhaseNonMain : 0;
    uint64_t mainOther = mainExcl > mainPhase       ? mainExcl - mainPhase       : 0;

    // Honest "unaccounted" = wall time during which NO job ran on ANY thread
    // (driver scheduling / DAG build / pool drain / un-scoped work). Computed as
    // wall minus the UNION of job [start,end) intervals -- never wall - Σexclusive
    // (which goes negative under parallelism). Sort by start, merge overlaps.
    std::vector<std::pair<uint64_t, uint64_t>> iv;
    iv.reserve(recs.size());
    for (const auto& r : recs) if (r.endNs > r.startNs) iv.push_back({r.startNs, r.endNs});
    std::sort(iv.begin(), iv.end());
    uint64_t covered = 0, curS = 0, curE = 0;
    bool have = false;
    for (const auto& [s, e] : iv) {
        if (!have) { curS = s; curE = e; have = true; continue; }
        if (s > curE) { covered += curE - curS; curS = s; curE = e; }
        else if (e > curE) curE = e;
    }
    if (have) covered += curE - curS;
    uint64_t unaccounted = wall > covered ? wall - covered : 0;

    // Aggregate mode: >1 Main job means many compiles were folded into one capture (e.g.
    // conphorm's whole-suite run). Every line is a real suite figure; only the header notes
    // the compile count. `unaccounted` = wall NOT inside any job -- it should be near zero;
    // a large value means real work runs outside a job scope.
    uint64_t mainCount = 0;
    if (auto it = byKind.find(static_cast<int>(JobKind::Main)); it != byKind.end())
        mainCount = it->second.second;
    if (mainCount > 1)
        fprintf(stderr, "\n=== Job Timings (aggregate over %llu compiles; exclusive on-thread time, ms) ===\n",
                (unsigned long long)mainCount);
    else
        fprintf(stderr, "\n=== Job Timings (exclusive on-thread time, ms) ===\n");
    for (const auto& [k, v] : byKind)
        fprintf(stderr, "  %-10s %12s ms  (%llu jobs)\n",
                compile_timing::jobKindName(static_cast<JobKind>(k)),
                fmtMs(v.first).c_str(), (unsigned long long)v.second);
    printFrontEndBreakdowns(feParse, feTc, feIr, feCt);
    printComptimeAndLoadSplits();
    // Un-phased remainder so parse+tc+irgen+other == FrontEnd+Main exclusive (no hidden time).
    printMsGrid(stderr, 2, "un-phased",
                {{"FrontEnd-setup", feOther}, {"Main-orchestration", mainOther}}, 120,
                "(parse+tc+irgen+un-phased == FrontEnd+Main exclusive)");
    printOrchestrationSteps(mainOther);
    fprintf(stderr, "  unaccounted %12s ms  (wall with no job running: driver/scheduling/idle)\n",
            fmtMs(unaccounted).c_str());
    {
        const std::string sumMs = fmtMs(sumAll) + " ms";
        const std::string wallMs = fmtMs(wall) + " ms";
        const double eff = wall ? static_cast<double>(sumAll) / static_cast<double>(wall) : 0.0;
        fprintf(stderr, "  totals\n");
        fprintf(stderr, "    %-16s %12s\n", "Sum exclusive", sumMs.c_str());
        fprintf(stderr, "    %-16s %12s\n", "Wall", wallMs.c_str());
        fprintf(stderr, "    %-16s %11.2fx\n", "eff-parallelism", eff);
    }
    ModuleLoader::reportSpecStats();   // SPEC_PROBE: spec serialize-waste probe

    // Per-thread busy time (exclusive summed by worker) -> shows load balance.
    std::map<uint16_t, uint64_t> byThread;
    for (const auto& r : recs) byThread[r.threadIdx] += r.exclusiveNs;
    {
        std::vector<std::pair<std::string, uint64_t>> threadItems;
        for (const auto& [t, ns] : byThread)
            threadItems.emplace_back("t" + std::to_string((unsigned)t), ns);
        printMsGrid(stderr, 2, "per-thread busy", std::move(threadItems), 120, "");
    }

    if (!kTimingsDetail) return;
    printCriticalPath(recs, wall);
    printIrgenDistribution();
    printPerModuleRollup(recs);
    printBackendJobs(recs);
}

void printCriticalPath(const std::vector<compile_timing::JobRecord>& recs, uint64_t wall) {
    using compile_timing::JobKind;
    // --- Critical path: what bounds the wall ---
    // Longest-weighted path through the compile DAG, from the REAL edge structure so
    // parallel branches are not summed (a dependency chain never overlaps, so its
    // length is bounded by the wall -- unlike a flat timeline walk):
    //   Backend(m)   waits on FrontEnd(m);
    //   Serialize(m) waits on m's last-ending Backend;
    //   FrontEnd(m)  waits on its deps' publish -- approximated as the Serialize with
    //                the longest chain that ended at/before FrontEnd(m) started (no
    //                explicit import edges are recorded; this publish-point proxy stands
    //                in for them).
    // The Main wrapper is excluded (its span envelops the whole DAG); its self-time --
    // the consumer program's own FE, run largely after imports resolve -- is the tail.
    uint64_t mainSelf = 0;
    for (const auto& r : recs) if (r.kind == JobKind::Main) mainSelf += r.exclusiveNs;
    std::vector<size_t> order;
    order.reserve(recs.size());
    for (size_t i = 0; i < recs.size(); ++i) if (recs[i].kind != JobKind::Main) order.push_back(i);
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return recs[a].endNs < recs[b].endNs; });
    if (order.size() > 1) {
        auto modOf = [&](size_t i) {
            const char* m = recs[i].module.c_str(); return std::string((m && *m) ? m : "");
        };
        std::map<std::string, size_t> feOf, lastBeOf;
        for (size_t i : order) {
            if (recs[i].kind == JobKind::FrontEnd) feOf[modOf(i)] = i;
            else if (recs[i].kind == JobKind::Backend) {
                std::string mod = modOf(i);
                auto it = lastBeOf.find(mod);
                if (it == lastBeOf.end() || recs[i].endNs > recs[it->second].endNs) lastBeOf[mod] = i;
            }
        }
        std::vector<uint64_t> best(recs.size(), 0);
        std::vector<long long> from(recs.size(), -1);
        std::vector<std::pair<uint64_t, size_t>> serDone;   // (endNs, idx) of processed Serialize
        for (size_t j : order) {
            const auto& r = recs[j];
            long long pred = -1;
            if (r.kind == JobKind::Backend) {
                auto it = feOf.find(modOf(j));
                if (it != feOf.end()) pred = static_cast<long long>(it->second);
            } else if (r.kind == JobKind::Serialize) {
                auto b = lastBeOf.find(modOf(j));
                if (b != lastBeOf.end()) pred = static_cast<long long>(b->second);
                else { auto f = feOf.find(modOf(j)); if (f != feOf.end()) pred = static_cast<long long>(f->second); }
            } else if (r.kind == JobKind::FrontEnd) {
                uint64_t bestSer = 0;
                for (auto& s : serDone)
                    if (s.first <= r.startNs && best[s.second] > bestSer) { bestSer = best[s.second]; pred = static_cast<long long>(s.second); }
            }
            best[j] = ((pred >= 0) ? best[static_cast<size_t>(pred)] : 0) + r.durNs();
            from[j] = pred;
            if (r.kind == JobKind::Serialize) serDone.push_back({r.endNs, j});
        }
        long long term = -1; uint64_t termBest = 0;
        for (size_t j : order) if (best[j] > termBest) { termBest = best[j]; term = static_cast<long long>(j); }
        std::vector<size_t> chain;
        std::vector<char> seen(recs.size(), 0);
        for (long long c = term; c >= 0 && !seen[static_cast<size_t>(c)]; c = from[static_cast<size_t>(c)]) {
            seen[static_cast<size_t>(c)] = 1;
            chain.push_back(static_cast<size_t>(c));
        }
        std::reverse(chain.begin(), chain.end());
        uint64_t pathBusy = 0, pathGap = 0, prevEnd = 0;
        fprintf(stderr, "  --- critical path (%zu jobs; longest weighted DAG chain) ---\n", chain.size());
        bool firstJob = true; size_t shown = 0;
        for (size_t idx : chain) {
            const auto& r = recs[idx];
            uint64_t gap = (!firstJob && r.startNs > prevEnd) ? r.startNs - prevEnd : 0;
            pathBusy += r.durNs(); pathGap += gap;
            if (shown < 40) {
                const char* mod = r.module.c_str();
                const char* fn  = r.funcName.c_str();
                std::string label = compile_timing::jobKindName(r.kind);
                if (mod && *mod) { label += " "; label += mod; }
                if (fn && *fn)   { label += "::"; label += fn; }
                if (label.size() > 46) label = label.substr(0, 45) + "~";
                fprintf(stderr, "    %-46s %8s ms  t%-2u  (+%s gap)\n",
                        label.c_str(), fmtMs(r.durNs()).c_str(), (unsigned)r.threadIdx, fmtMs(gap).c_str());
                ++shown;
            }
            prevEnd = r.endNs; firstJob = false;
        }
        if (chain.size() > 40) fprintf(stderr, "    ... (%zu more, smaller)\n", chain.size() - 40);
        fprintf(stderr, "  critical DAG chain = %s ms (busy %s + gaps %s, gaps = waits on"
                        " deps not on this chain) ; Main(consumer FE) self %s ms overlaps it ;"
                        " wall %s ms\n",
                fmtMs(pathBusy + pathGap).c_str(), fmtMs(pathBusy).c_str(), fmtMs(pathGap).c_str(),
                fmtMs(mainSelf).c_str(), fmtMs(wall).c_str());
        // The front ends on the chain, and the inline price's share of them (BodyPhase::
        // InlineDecide, credited per job): what shortening the price could take off the wall.
        uint64_t feBusy = 0, feTc = 0, feInline = 0;
        size_t feJobs = 0;
        for (size_t idx : chain) {
            const auto& r = recs[idx];
            if (r.kind != JobKind::FrontEnd) continue;
            ++feJobs;
            feBusy += r.durNs();
            feTc += r.typeCheckNs;
            feInline += r.inlineDecideNs;
        }
        uint64_t mainInline = 0;
        for (const auto& r : recs) if (r.kind == JobKind::Main) mainInline += r.inlineDecideNs;
        fprintf(stderr, "  critical chain front ends: %zu jobs, %s ms (typecheck %s, inlineDecide %s) ;"
                        " Main inlineDecide %s ms\n",
                feJobs, fmtMs(feBusy).c_str(), fmtMs(feTc).c_str(), fmtMs(feInline).c_str(),
                fmtMs(mainInline).c_str());
    }
}

void printIrgenDistribution() {
    // --- Per-function IRGen distribution (parallel-irgen P0 feasibility gate) ---
    // Fan-out helps iff a module's irgen is SPREAD across functions. High max%%
    // (one giant function) => fan-out buys little; shrink that codegen instead.
    {
        auto irf = compile_timing::collectIrgenFuncs();
        if (!irf.empty()) {
            struct MAgg { uint64_t sum = 0, mx = 0; uint32_t n = 0; std::string mxFn; };
            std::map<std::string, MAgg> byMod;
            for (const auto& r : irf) {
                const char* m = r.module.c_str(); std::string mod = (m && *m) ? m : "?";
                MAgg& a = byMod[mod];
                a.sum += r.ns; a.n++;
                if (r.ns > a.mx) { a.mx = r.ns; const char* f = r.funcName.c_str(); a.mxFn = (f && *f) ? f : "?"; }
            }
            std::vector<std::pair<std::string, MAgg>> mods(byMod.begin(), byMod.end());
            std::sort(mods.begin(), mods.end(),
                      [](const std::pair<std::string, MAgg>& a, const std::pair<std::string, MAgg>& b) {
                          return a.second.sum > b.second.sum; });
            fprintf(stderr, "  --- per-function IRGen distribution (fan-out helps iff spread) ---\n");
            fprintf(stderr, "  %-14s %5s %10s %10s %6s  %s\n",
                    "module", "fns", "irgen", "maxFn", "max%", "biggest fn");
            for (const auto& [mod, a] : mods) {
                if (a.sum < 2000000) continue;   // skip < 2 ms modules (noise)
                double pct = a.sum ? 100.0 * static_cast<double>(a.mx) / static_cast<double>(a.sum) : 0.0;
                std::string fn = a.mxFn; if (fn.size() > 30) fn = fn.substr(0, 29) + "~";
                fprintf(stderr, "  %-14s %5u %10s %10s %5.0f%%  %s\n",
                        mod.c_str(), a.n, fmtMs(a.sum).c_str(), fmtMs(a.mx).c_str(), pct, fn.c_str());
            }
            std::sort(irf.begin(), irf.end(),
                      [](const compile_timing::IrgenFuncRec& a, const compile_timing::IrgenFuncRec& b) {
                          return a.ns > b.ns; });
            fprintf(stderr, "  --- largest single IRGen functions ---\n");
            for (size_t i = 0; i < irf.size() && i < 15; ++i) {
                const char* m = irf[i].module.c_str(); const char* f = irf[i].funcName.c_str();
                fprintf(stderr, "    %-14s %-34s %8s ms\n",
                        (m && *m) ? m : "?", (f && *f) ? f : "?", fmtMs(irf[i].ns).c_str());
            }
        }
    }
}

void printPerModuleRollup(const std::vector<compile_timing::JobRecord>& recs) {
    using compile_timing::JobKind;
    // --- Per-module rollup (exclusive us by stage) ---
    struct ModAgg { uint64_t fe = 0, be = 0, ser = 0, load = 0;
                    uint64_t parse = 0, tc = 0, ir = 0, ct = 0; };  // FE-phase split
    std::map<std::string, ModAgg> byMod;
    for (const auto& r : recs) {
        const char* m = r.module.c_str();
        if (!m || !*m) continue;                    // Main / no-module: skip the per-module table
        ModAgg& a = byMod[m];
        switch (r.kind) {
            case JobKind::FrontEnd:  a.fe   += r.exclusiveNs;
                                     a.parse += r.parseNs; a.tc += r.typeCheckNs;
                                     a.ir += r.irGenNs; a.ct += r.comptimeNs; break;
            case JobKind::Backend:   a.be   += r.exclusiveNs; break;
            case JobKind::Serialize: a.ser  += r.exclusiveNs; break;
            case JobKind::Load:      a.load += r.exclusiveNs; break;
            default: break;
        }
    }
    std::vector<std::pair<std::string, ModAgg>> mods(byMod.begin(), byMod.end());
    std::sort(mods.begin(), mods.end(), [](const auto& a, const auto& b) {
        uint64_t ta = a.second.fe + a.second.be + a.second.ser + a.second.load;
        uint64_t tb = b.second.fe + b.second.be + b.second.ser + b.second.load;
        return ta > tb;
    });
    fprintf(stderr, "  --- per-module exclusive (ms) ---\n");
    fprintf(stderr, "  %-16s %10s %10s %10s %10s %10s\n",
            "module", "frontend", "backend", "serial", "load", "total");
    for (const auto& [name, a] : mods) {
        uint64_t tot = a.fe + a.be + a.ser + a.load;
        fprintf(stderr, "  %-16s %10s %10s %10s %10s %10s\n", name.c_str(),
                fmtMs(a.fe).c_str(),  fmtMs(a.be).c_str(),
                fmtMs(a.ser).c_str(), fmtMs(a.load).c_str(), fmtMs(tot).c_str());
    }
    // Front-end phase split per module (parse/typecheck/irgen, of-which comptime) --
    // shows whether a heavy module's FE is parallelizable (per-function typecheck/irgen)
    // or sequential (comptime metaprogramming). Sorted by FE cost.
    std::sort(mods.begin(), mods.end(),
              [](const auto& a, const auto& b) { return a.second.fe > b.second.fe; });
    fprintf(stderr, "  --- front-end phase split by module (ms) ---\n");
    fprintf(stderr, "  %-16s %10s %10s %10s %12s\n",
            "module", "parse", "typecheck", "irgen", "of-comptime");
    for (const auto& [name, a] : mods) {
        if (a.fe < 2000000) continue;   // >=2ms FE only
        fprintf(stderr, "  %-16s %10s %10s %10s %12s\n", name.c_str(),
                fmtMs(a.parse).c_str(), fmtMs(a.tc).c_str(),
                fmtMs(a.ir).c_str(), fmtMs(a.ct).c_str());
    }
}

// A pass-time map, the most first: its times (at most maxTimes), then its counts. A count rides
// the map as n ms at its name's scale ("(1ms=" in its name, CFG_PASS_COUNT); printed among the
// times, the counts pushed real timers off a capped list and read as milliseconds.
static void printPassMap(const std::map<std::string, uint64_t>& m, const char* indent, size_t maxTimes) {
    std::vector<std::pair<std::string, uint64_t>> v(m.begin(), m.end());
    std::sort(v.begin(), v.end(),
              [](const std::pair<std::string, uint64_t>& a, const std::pair<std::string, uint64_t>& b) {
                  return a.second > b.second;
              });
    size_t shown = 0;
    for (const auto& [name, ns] : v) {
        if (name.find("(1ms=") != std::string::npos || shown == maxTimes) continue;
        fprintf(stderr, "%s%-36s %12s ms\n", indent, name.c_str(), fmtMs(ns).c_str());
        ++shown;
    }
    for (const auto& [name, ns] : v) {
        if (name.find("(1ms=") == std::string::npos) continue;
        fprintf(stderr, "%s%-44s %14llu (count)\n", indent, name.c_str(), (unsigned long long)(ns / 1000000));
    }
}

void printBackendJobs(const std::vector<compile_timing::JobRecord>& recs) {
    using compile_timing::JobKind;
    // --- Largest Backend jobs (per-function) ---
    std::vector<const compile_timing::JobRecord*> be;
    for (const auto& r : recs) if (r.kind == JobKind::Backend) be.push_back(&r);
    std::sort(be.begin(), be.end(),
              [](const auto* a, const auto* b) { return a->exclusiveNs > b->exclusiveNs; });
    fprintf(stderr, "  --- largest backend jobs (ms) ---\n");
    for (size_t i = 0; i < be.size() && i < 12; ++i)
        fprintf(stderr, "    %-14s %-28s %9s ms  (t%u)\n",
                be[i]->module.c_str(), be[i]->funcName.c_str(),
                fmtMs(be[i]->exclusiveNs).c_str(), (unsigned)be[i]->threadIdx);

    // Backend jobs' internal per-CFG-pass breakdown (CFG::build / LegacyRegAlloc /
    // SpillColor / ...), summed whole-compile -- each Backend job folded its
    // cfg_pass_timer map into compile_timing. Inclusive nesting is intentional (an
    // outer pass totals more than a sub-pass it contains).
    auto passTotals = compile_timing::collectPassTotals();
    if (!passTotals.empty()) {
        fprintf(stderr, "  --- backend CFG passes, whole compile (ms) ---\n");
        printPassMap(passTotals, "      ", SIZE_MAX);
    }
    printPassOutcomes();

    // The same breakdown, PER FUNCTION. The whole-compile table above cannot answer
    // "which function is this pass slow in?", which matters as soon as more than one
    // function compiles: a pass that is quadratic in one big function reads as a
    // moderate total spread over hundreds of small ones. `be` is already sorted by
    // exclusive time, so this walks the functions that can actually move the wall.
    for (size_t i = 0; i < be.size() && i < 4; ++i) {
        if (be[i]->passNs.empty()) continue;
        fprintf(stderr, "  --- CFG passes in %s (%s, ms) ---\n",
                be[i]->funcName.c_str(), fmtMs(be[i]->exclusiveNs).c_str());
        printPassMap(be[i]->passNs, "        ", 25);
    }
}

// PHORM_TIMINGS_DUMP=<path> (kTimingsDump): dump the raw job records as JSON for a Gantt/timeline
// view (one bar per job: thread row, [start,end] span, kind/module/func). Diagnostic only.
void dumpJobRecordsJson(const std::vector<compile_timing::JobRecord>& recs) {
    static const std::string timingsDump = kTimingsDump.asStr();
    if (const std::string& dumpPath = timingsDump; !dumpPath.empty()) {
        if (FILE* jf = std::fopen(dumpPath.c_str(), "w")) {
            std::fprintf(jf, "[\n");
            for (size_t i = 0; i < recs.size(); ++i) {
                const auto& r = recs[i];
                std::fprintf(jf,
                    "{\"t\":%u,\"k\":%d,\"m\":\"%s\",\"f\":\"%s\",\"s\":%llu,\"e\":%llu,\"x\":%llu",
                    (unsigned)r.threadIdx, (int)r.kind,
                    r.module.empty()   ? "" : r.module.c_str(),
                    r.funcName.empty() ? "" : r.funcName.c_str(),
                    (unsigned long long)r.startNs, (unsigned long long)r.endNs,
                    (unsigned long long)r.exclusiveNs);
                // "p": this function's own CFG pass breakdown, ns. Present only on
                // Backend records under the per-pass-timed path, so the object shape
                // is unchanged for every other record and existing readers (gantt)
                // are unaffected.
                // "i"/"b": the function's size entering its pipeline, "fi"/"fb" leaving
                // it (IR instructions, CFG blocks) -- what a pass's cost is fitted against.
                if (r.entryInstrs != 0)
                    std::fprintf(jf, ",\"i\":%u,\"b\":%u,\"fi\":%u,\"fb\":%u",
                                 r.entryInstrs, r.entryBlocks, r.exitInstrs, r.exitBlocks);
                if (!r.passNs.empty()) {
                    std::fprintf(jf, ",\"p\":{");
                    bool first = true;
                    for (const auto& kv : r.passNs) {
                        std::fprintf(jf, "%s\"%s\":%llu", first ? "" : ",",
                                     kv.first.c_str(), (unsigned long long)kv.second);
                        first = false;
                    }
                    std::fprintf(jf, "}");
                }
                std::fprintf(jf, "}%s\n", i + 1 < recs.size() ? "," : "");
            }
            std::fprintf(jf, "]\n");
            std::fclose(jf);
        }
    }
}

// The front-end phase sums, then where inside parse and typecheck (and typecheck's body,
// register and import) the time went.
void printFrontEndBreakdowns(uint64_t feParse, uint64_t feTc, uint64_t feIr, uint64_t feCt) {
    {
        std::string feNote = "(of which irgen comptime = " + fmtMs(feCt) + ")";
        printMsGrid(stderr, 2, "FE phases",
                    {{"parse", feParse}, {"typecheck", feTc}, {"irgen", feIr}}, 120, feNote.c_str());
    }
    // Parse sub-phase breakdown -- WHERE inside the parse phase the time goes. func (function/
    // operator/actor bodies) usually dominates; stmt (top-level structs/enums/using via
    // parseStatement); preamble (inline import resolution/DAG, excl. nested module compiles);
    // directive (top-level #if/#assert/#trait/#run eval); global (global var decls) + import
    // (from-blocks). other = parse minus all buckets (top-level dispatch residual + inter-decl lex).
    {
        auto ps = compile_timing::collectParseAgg();
        uint64_t bucketed = ps.funcNs + ps.globalNs + ps.importNs + ps.stmtNs
                          + ps.preambleNs + ps.directiveNs;
        if (bucketed)
            printMsGrid(stderr, 2, "parse breakdown",
                        {{"func", ps.funcNs}, {"stmt", ps.stmtNs}, {"preamble", ps.preambleNs},
                         {"directive", ps.directiveNs}, {"global", ps.globalNs}, {"import", ps.importNs},
                         {"other", feParse > bucketed ? feParse - bucketed : 0}}, 120, "");
    }
    // Typecheck sub-phase breakdown -- WHERE inside the typecheck phase the time goes. register
    // (decl registration) + expansion (graft/decorator #literal expansion, includes its comptime)
    // + ctordtor (generic ctor/dtor specialization) + body (checkStmt/checkExpr, incl overload
    // resolution) + borrow (the borrow-fact inference) + borrow_check (the escape check).
    // Outermost-wins attribution, so the six sum to the typecheck phase self-time.
    auto tc = compile_timing::collectTcAgg();
    if (tc.registerNs + tc.expansionNs + tc.ctorDtorNs + tc.bodyNs + tc.borrowNs + tc.borrowCheckNs)
        printMsGrid(stderr, 2, "typecheck breakdown",
                    {{"register", tc.registerNs}, {"expansion", tc.expansionNs},
                     {"ctordtor", tc.ctorDtorNs}, {"body", tc.bodyNs},
                     {"borrow", tc.borrowNs}, {"borrow_check", tc.borrowCheckNs}}, 120, "");
    // Second level inside body: overload = total call/operator resolution (findBestOverload +
    // tryResolveOperator, incl. the generic specializations they trigger); other = raw
    // checkExpr/checkStmt dispatch + member/var lookup + type inference.
    {
        auto bd = compile_timing::collectBodyAgg();
        auto bc = compile_timing::collectBodyCounts();
        if (bd.overloadNs || bd.inlineDecideNs || bd.selfCostNs) {
            const uint64_t named = bd.overloadNs + bd.inlineDecideNs + bd.selfCostNs;
            uint64_t other = tc.bodyNs > named ? tc.bodyNs - named : 0;
            char bnote[256];
            snprintf(bnote, sizeof(bnote),
                     "[visits: checkExpr=%llu checkStmt=%llu lookup=%llu; inline price: walks=%llu "
                     "in-place=%llu stmts=%llu (in place %llu, dry run %llu)]",
                     (unsigned long long)bc.checkExpr, (unsigned long long)bc.checkStmt,
                     (unsigned long long)bc.lookup, (unsigned long long)bc.inlineWalk,
                     (unsigned long long)bc.inlineInPlace, (unsigned long long)bc.inlineStmt,
                     (unsigned long long)bc.inlineStmtInPlace, (unsigned long long)bc.inlineStmtDry);
            printMsGrid(stderr, 4, "body breakdown",
                        {{"overload", bd.overloadNs}, {"inlineDecide", bd.inlineDecideNs},
                         {"selfCost", bd.selfCostNs}, {"other", other}}, 120, bnote);
        }
    }
    // Second level: WHERE inside register (mangle name / CallableRegistry insert / ctor-dtor
    // cache population). other = register minus these three (struct/enum decl kinds + sig build).
    auto rg = compile_timing::collectRegAgg();
    uint64_t rgSum = rg.mangleNs + rg.insertNs + rg.ctorDtorNs + rg.sigBuildNs
                   + rg.nonFuncNs + rg.structCheckNs + rg.importNs;
    if (!rgSum) return;
    uint64_t other = tc.registerNs > rgSum ? tc.registerNs - rgSum : 0;
    printMsGrid(stderr, 4, "register breakdown",
                {{"import", rg.importNs}, {"structcheck", rg.structCheckNs}, {"nonfunc", rg.nonFuncNs},
                 {"sigbuild", rg.sigBuildNs}, {"mangle", rg.mangleNs}, {"insert", rg.insertNs},
                 {"ctordtor", rg.ctorDtorNs}, {"other", other}}, 120, "");
    // Third level: WHAT inside import processing (checkImportDecl -> loadModule, over the whole
    // transitive closure). fetch = findModule + importDependency; register = registerImportedSymbols
    // (clone the dep's symbols into this registry); globalinit = re-check imported global inits +
    // drive generic specialization. impOther = import minus these three (transitive recursion glue).
    uint64_t impSum = rg.impConsumeNs + rg.impRegisterNs + rg.impGlobalInitNs;
    if (impSum) {
        uint64_t impOther = rg.importNs > impSum ? rg.importNs - impSum : 0;
        printMsGrid(stderr, 6, "import breakdown",
                    {{"consume", rg.impConsumeNs}, {"register", rg.impRegisterNs},
                     {"globalinit", rg.impGlobalInitNs}, {"other", impOther}}, 120, "");
    }
}

// Comptime (evaluateRunBlock) breakdown -- WHAT the macro-eval work actually is. wrapper+demand+
// pipeline+interpCtor+runInit+buildRP+call sum to the comptime wall. demand's sub-split (beRun/help/
// consume) is the threads=1-vs-N tell: beRun = the FE thread ran a dependency's backend pipeline
// itself (stealJobFor CLAIM+RAN); help = it ran OTHER pool jobs until the target came from a worker;
// consume = it deserialized already-published bytes. The rest of demand is genFunction of the
// comptime's OWN specs. Then the serialize, load and import splits, the store lock and the probes.
void printComptimeAndLoadSplits() {
    {
        auto rb = compile_timing::collectRunBlockAgg();
        uint64_t sum = rb.wrapperNs + rb.demandNs + rb.pipelineNs + rb.interpCtorNs
                     + rb.runInitNs + rb.buildRpNs + rb.callNs;
        if (sum) {
            printMsGrid(stderr, 2, "comptime breakdown",
                        {{"wrapper", rb.wrapperNs}, {"demand", rb.demandNs}, {"pipeline", rb.pipelineNs},
                         {"interpCtor", rb.interpCtorNs}, {"runInit", rb.runInitNs}, {"buildRP", rb.buildRpNs},
                         {"call", rb.callNs}}, 120, "");
            printMsGrid(stderr, 4, "demand split",
                        {{"beRun(BE pipeline on FE)", rb.beRunNs}, {"help(other pool work)", rb.helpNs},
                         {"consume(deserialize)", rb.consumeNs}}, 120, "");
            auto pc = compile_timing::collectComptimePipeCounts();
            fprintf(stderr, "    own-spec pipeline: %llu fns pipelined locally"
                            "  (%llu consumable=MISSED-consume/reducible, %llu unique=must-build)\n",
                    (unsigned long long)(pc.consumable + pc.unique),
                    (unsigned long long)pc.consumable, (unsigned long long)pc.unique);
        }
    }
    {
        auto ss = compile_timing::collectSerializeSplit();
        if (ss.tailNs || ss.writeNs)
            printMsGrid(stderr, 2, "Serialize split",
                        {{"synthesizeBackendTail(glue drain+pipeline)", ss.tailNs},
                         {"serializeModule(pmod write)", ss.writeNs}}, 120, "(summed across modules)");
    }
    {
        auto ls = compile_timing::collectLoadSplit();
        std::vector<std::pair<std::string, uint64_t>> items;
        uint64_t anyHeap = 0;
        for (size_t i = 0; i < static_cast<size_t>(compile_timing::LoadPhase::Count); ++i) {
            if (ls.ns[i])
                items.emplace_back(compile_timing::loadPhaseName(static_cast<compile_timing::LoadPhase>(i)),
                                   ls.ns[i]);
            anyHeap += ls.allocs[i] + ls.frees[i];
        }
        printMsGrid(stderr, 2, "Load split", std::move(items), 120, "(summed across modules)");
        // Only in a -DPHORM_HEAP_STATS build; otherwise the counters are all zero.
        if (anyHeap) {
            fprintf(stderr, "  Load split heap (-DPHORM_HEAP_STATS; cycles are TSC)\n"
                            "    %-22s %10s %10s %10s %12s %12s\n", "phase", "allocs", "frees",
                    "alloc MB", "heap Mcyc", "cyc/op");
            for (size_t i = 0; i < static_cast<size_t>(compile_timing::LoadPhase::Count); ++i) {
                uint64_t ops = ls.allocs[i] + ls.frees[i];
                if (!ops) continue;
                fprintf(stderr, "    %-22s %10llu %10llu %10.1f %12.1f %12.1f\n",
                        compile_timing::loadPhaseName(static_cast<compile_timing::LoadPhase>(i)),
                        (unsigned long long)ls.allocs[i], (unsigned long long)ls.frees[i],
                        ls.allocBytes[i] / 1e6, ls.heapCycles[i] / 1e6,
                        double(ls.heapCycles[i]) / double(ops));
            }
        }
    }
    // importDependency taken apart, inside fresh loads and elsewhere. Heap columns are zero
    // unless the binary was built with -DPHORM_HEAP_STATS.
    auto is = compile_timing::collectImportSplit();
    const char* ctxName[] = {"in fresh loads", "elsewhere"};
    for (size_t x = 0; x < static_cast<size_t>(compile_timing::LoadCtx::Count); ++x) {
        uint64_t any = 0;
        for (size_t p = 0; p < static_cast<size_t>(compile_timing::ImportPhase::Count); ++p)
            any += is.cell[x][p].count;
        if (!any) continue;
        fprintf(stderr, "  Import split, %s\n    %-20s %9s %8s %10s %10s %10s\n", ctxName[x],
                "phase", "ms", "calls", "copied MB", "allocs", "alloc MB");
        for (size_t p = 0; p < static_cast<size_t>(compile_timing::ImportPhase::Count); ++p) {
            const auto& c = is.cell[x][p];
            if (!c.count) continue;
            fprintf(stderr, "    %-20s %9.1f %8llu %10.1f %10llu %10.1f\n",
                    compile_timing::importPhaseName(static_cast<compile_timing::ImportPhase>(p)),
                    c.ns / 1e6, (unsigned long long)c.count, c.bytes / 1e6,
                    (unsigned long long)c.allocs, c.allocBytes / 1e6);
        }
    }
    // The module store's one lock: how long callers waited for it, and held it.
    auto lk = ModuleLoader::collectStoreLockStats();
    for (size_t x = 0; x < static_cast<size_t>(compile_timing::LoadCtx::Count); ++x) {
        if (!lk.acquisitions[x]) continue;
        fprintf(stderr, "  Store lock, %s: %llu acquisitions, waited %.1f ms, held %.1f ms\n",
                ctxName[x], (unsigned long long)lk.acquisitions[x], lk.waitNs[x] / 1e6,
                lk.holdNs[x] / 1e6);
    }
    // Every compile_timing::Probe that ran: calls, INCLUSIVE time, and heap (heap columns need a
    // -DPHORM_HEAP_STATS build), per context. Sorted by name so related probes sit together.
    auto probes = compile_timing::collectProbes();
    std::sort(probes.begin(), probes.end(),
              [](const compile_timing::ProbeRow& a, const compile_timing::ProbeRow& b) {
                  return std::strcmp(a.name, b.name) < 0; });
    bool header = false;
    for (const auto& p : probes) {
        for (size_t x = 0; x < static_cast<size_t>(compile_timing::LoadCtx::Count); ++x) {
            if (!p.calls[x]) continue;
            if (!header) {
                fprintf(stderr, "  Probes (inclusive time; heap needs -DPHORM_HEAP_STATS)\n"
                                "    %-38s %-9s %9s %9s %11s %10s %10s\n", "probe", "context",
                        "calls", "ms", "allocs", "alloc MB", "B/call");
                header = true;
            }
            fprintf(stderr, "    %-38s %-9s %9llu %9.1f %11llu %10.1f %10llu\n", p.name,
                    x == 0 ? "in-load" : "elsewhere", (unsigned long long)p.calls[x],
                    p.ns[x] / 1e6, (unsigned long long)p.allocs[x], p.allocBytes[x] / 1e6,
                    (unsigned long long)(p.allocBytes[x] / p.calls[x]));
        }
    }
}

// Break the Main-orchestration lump into named driver steps (OrchScope, nested-job
// subtracted -- self-time comparable to a phase). Any residual is un-instrumented setup.
void printOrchestrationSteps(uint64_t mainOther) {
    auto orch = compile_timing::collectOrchTotals();
    uint64_t idle = compile_timing::collectIdleSpinNs();
    if (orch.empty()) return;
    uint64_t named = 0;
    std::vector<std::pair<std::string, uint64_t>> orchItems;
    for (const auto& [name, ns] : orch) { orchItems.emplace_back(name, ns); named += ns; }
    uint64_t residual = mainOther > named ? mainOther - named : 0;
    orchItems.emplace_back("[residual]", residual);
    printMsGrid(stderr, 2, "Main-orchestration steps", std::move(orchItems), 120, "");
    // Split: of the drain, how much was idle-spin (waiting for the pool) vs real
    // cascade/dispatch work. idle-spin is total across all helpUntil sites (main-thread
    // dominated); the drain buckets minus idle is the reducible driver work.
    uint64_t drain = 0;
    if (auto it = orch.find("dag-drain-spin"); it != orch.end()) drain = it->second;
    uint64_t cascade = drain > idle ? drain - idle : 0;
    printMsGrid(stderr, 4, "drain split",
                {{"idle-spin(all helpUntil)", idle}, {"dag cascade/dispatch", cascade}}, 120,
                "(idle = slack waiting for the pool, NOT a wall lever)");
}

// Per-graft comptime-cost report (kGraftTimings). Sizes the four sub-phases of
// every #literal/#graft eval, plus their scaling against prefix size and total
// callable count -- the measurement that decides whether Direction 2's perf win
// is real (and which sub-phase dominates). See compile_timing::GraftRecord and
// TypeChecker::evaluateSyntaxOperand.
static void printGraftTimings() {
    static const bool graftTimings = kGraftTimings.asBool();
    if (!graftTimings) return;
    auto grafts = compile_timing::collectGrafts();
    if (grafts.empty()) { fprintf(stderr, "\n=== Graft Timings === (no grafts recorded)\n"); return; }

    auto us = [](uint64_t ns) { return static_cast<double>(ns) / 1000.0; };

    struct Agg {
        uint64_t n = 0, move = 0, comp = 0, eval = 0, clean = 0;
        uint64_t prefixSum = 0, prefixMax = 0, callSum = 0, callMax = 0, nulledSum = 0;
        // syntaxE breakdown
        uint64_t seWrap = 0, seDemand = 0, sePipe = 0, seCtor = 0, seInit = 0, seRp = 0, seCall = 0;
    };
    std::map<std::string, Agg> byMod;
    Agg tot;
    for (const auto& g : grafts) {
        const char* m = g.module.c_str();
        Agg& a = byMod[(m && *m) ? m : "<none>"];
        auto acc = [&](Agg& x) {
            x.n++; x.move += g.moveNs; x.comp += g.prefixCompileNs;
            x.eval += g.syntaxEvalNs; x.clean += g.cleanupNs;
            x.prefixSum += g.prefixStmts; if (g.prefixStmts > x.prefixMax) x.prefixMax = g.prefixStmts;
            x.callSum += g.totalCallables; if (g.totalCallables > x.callMax) x.callMax = g.totalCallables;
            x.nulledSum += g.nulled;
            x.seWrap += g.seWrapperNs; x.seDemand += g.seDemandNs; x.sePipe += g.sePipelineNs;
            x.seCtor += g.seInterpCtorNs; x.seInit += g.seRunInitNs; x.seRp += g.seBuildRpNs;
            x.seCall += g.seCallNs;
        };
        acc(a); acc(tot);
    }

    fprintf(stderr, "\n=== Graft Timings (per #literal/#graft eval; us) ===\n");
    fprintf(stderr, "  %-14s %5s %10s %10s %10s %10s %10s | %7s %7s %9s %8s\n",
            "module", "grafts", "move", "prefixC", "syntaxE", "cleanup", "TOTAL",
            "pfxAvg", "pfxMax", "callAvg", "nulled");
    auto row = [&](const char* name, const Agg& a) {
        uint64_t all = a.move + a.comp + a.eval + a.clean;
        fprintf(stderr, "  %-14s %5llu %10.1f %10.1f %10.1f %10.1f %10.1f | %7llu %7llu %9llu %8llu\n",
                name, (unsigned long long)a.n, us(a.move), us(a.comp), us(a.eval), us(a.clean), us(all),
                (unsigned long long)(a.n ? a.prefixSum / a.n : 0), (unsigned long long)a.prefixMax,
                (unsigned long long)(a.n ? a.callSum / a.n : 0), (unsigned long long)a.nulledSum);
    };
    for (const auto& [m, a] : byMod) row(m.c_str(), a);
    fprintf(stderr, "  %s\n", std::string(96, '-').c_str());
    row("TOTAL", tot);
    fprintf(stderr, "  (prefixC = throwaway-IR prefix compile ; syntaxE = evaluateRunBlock ;"
                    " cleanup = allCallables dangling scan)\n");

    // syntaxE (the ~98%) decomposed: which phase of evaluateRunBlock dominates.
    fprintf(stderr, "\n  --- syntaxE breakdown (evaluateRunBlock phases; us) ---\n");
    fprintf(stderr, "  %-14s %10s %10s %10s %10s %10s %10s %10s\n",
            "module", "wrapper", "demand", "pipeline", "interpCtor", "runInit", "buildRP", "call");
    auto seRow = [&](const char* name, const Agg& a) {
        fprintf(stderr, "  %-14s %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f\n",
                name, us(a.seWrap), us(a.seDemand), us(a.sePipe), us(a.seCtor),
                us(a.seInit), us(a.seRp), us(a.seCall));
    };
    for (const auto& [m, a] : byMod) seRow(m.c_str(), a);
    fprintf(stderr, "  %s\n", std::string(96, '-').c_str());
    seRow("TOTAL", tot);

    // Per-graft rows for the module with the most grafts -> scaling check
    // (does per-graft cost grow with graft index / prefix size?).
    std::string topMod; uint64_t topN = 0;
    for (const auto& [m, a] : byMod) if (a.n > topN) { topN = a.n; topMod = m; }
    if (!topMod.empty()) {
        fprintf(stderr, "\n  --- per-graft detail for '%s' (scaling axis) ---\n", topMod.c_str());
        fprintf(stderr, "  %4s %7s %9s %9s %9s %9s %9s %9s %9s\n",
                "idx", "pfxStmt", "prefixC", "pipeline", "interpCt", "runInit", "demand", "call", "syntaxE");
        int idx = 0;
        for (const auto& g : grafts) {
            const char* m = g.module.c_str();
            if (topMod != ((m && *m) ? m : "<none>")) continue;
            fprintf(stderr, "  %4d %7u %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f\n",
                    idx++, g.prefixStmts, us(g.prefixCompileNs), us(g.sePipelineNs),
                    us(g.seInterpCtorNs), us(g.seRunInitNs), us(g.seDemandNs),
                    us(g.seCallNs), us(g.syntaxEvalNs));
        }
    }
}

void Runtime::printTimings() {
    printGraftTimings();   // per-graft comptime-cost probe (kGraftTimings)
    printJobTimings();   // job-record report
    // Per-module SELF-EMIT (JIT compile) step breakdown, gated by
    // PHORM_EMIT_TIMINGS. The self-emit JIT runs at program-assembly time over
    // ALL functions at once (no per-module scope), so emit_pass_timer attributes
    // each function's per-step cost to its defining module (func.callable->
    // module; <script> for unqualified/synthetic). This decomposes the summary's
    // single "JIT Compile" line per module AND per emitter step -- the lever the
    // CFG breakdown can't reach (the CFG pipeline is only ~1.4% of total).
    if (kEmitTimings) {
        auto& acc = emit_pass_timer::accum();
        std::lock_guard<std::mutex> lk(acc.mtx);
        if (!acc.byModule.empty()) {
            std::vector<std::pair<ISymbol, uint64_t>> mods;
            uint64_t grand = 0;
            for (const auto& [mod, steps] : acc.byModule) {
                uint64_t tot = 0;
                for (const auto& [s, ns] : steps) tot += ns;
                mods.push_back({mod, tot});
                grand += tot;
            }
            std::sort(mods.begin(), mods.end(),
                      [](const std::pair<ISymbol, uint64_t>& a,
                         const std::pair<ISymbol, uint64_t>& b) {
                          return a.second > b.second;
                      });
            fprintf(stderr,
                "\n=== Per-module self-emit (JIT) breakdown (%zu modules, "
                "%llu ms total) ===\n",
                mods.size(), (unsigned long long)(grand / 1000000));
            for (const auto& [mod, tot] : mods) {
                const char* mname = mod.c_str();
                if (!mname || !*mname) mname = "<script>";
                uint64_t fc = acc.funcCount.count(mod) ? acc.funcCount[mod] : 0;
                fprintf(stderr, "\n  --- %s (%llu us, %llu funcs, %.1f us/func) ---\n",
                        mname, (unsigned long long)(tot / 1000),
                        (unsigned long long)fc,
                        fc ? (tot / 1000.0 / fc) : 0.0);
                std::vector<std::pair<std::string, uint64_t>> steps(
                    acc.byModule[mod].begin(), acc.byModule[mod].end());
                std::sort(steps.begin(), steps.end(),
                          [](const std::pair<std::string, uint64_t>& a,
                             const std::pair<std::string, uint64_t>& b) {
                              return a.second > b.second;
                          });
                for (const auto& [sname, ns] : steps) {
                    fprintf(stderr, "      %-24s %9llu us  (%.1f us/func)\n",
                            sname.c_str(), (unsigned long long)(ns / 1000),
                            fc ? (ns / 1000.0 / fc) : 0.0);
                }
            }
        }
    }
}

// ============================================================================
// IR Dumping
// ============================================================================

void dumpIR(const IR& ir) {
    std::cout << "\n=== IR Dump ===\n";
    for (const auto& func : ir.functions) {
        try {
            std::cout << "Function: " << func->name.c_str()
                      << " (stackSize=" << func->stackSize << ")\n";
        } catch (...) {
            std::cout << "Function: <corrupt name> (stackSize=" << func->stackSize << ")\n";
        }
        size_t bid = 0;
        for (const auto& block : func->blocks) {
            try {
                std::cout << "  b" << bid << " " << block->label.c_str() << ":\n";
            } catch (...) {
                std::cout << "  b" << bid << " <corrupt block label>:\n";
            }
            ++bid;
            for (size_t i = 0; i < block->instructions.size(); ++i) {
                const auto& instr = block->instructions[i];
                try {
                    // renderInstr (op_registry) is the canonical listing
                    // formatter: machine ops route through inphorm::formatInstr
                    // (real register operands, incl. CVT/SSE ops that
                    // instrToString has no case for), runtime ops through their
                    // registered renderers, pipeline markers to mnemonic+vregs.
                    std::cout << "    [" << i << "] " << renderInstr(instr) << "\n";
                } catch (...) {
                    std::cout << "    [" << i << "] <CORRUPT INSTRUCTION op="
                              << static_cast<int>(instr.op) << " targetBlock="
                              << (void*)instr.targetBlock() << ">\n";
                }
            }
        }
    }
    std::cout << "===============\n\n";
}

// ============================================================================
// Optimization Level
// ============================================================================

// Optimization pass gates (SKIP_* family) are declared in compiler_flags.{h,cpp}.
// Each is read ONCE here into config_.runX; pipeline.cpp / ssa_pipeline.cpp gate on
// config_.runX rather than re-reading (a second read invites two spellings of one
// flag, e.g. SKIP_CONSTPROP vs SKIP_CONST_PROP).

PipelineConfig phaseLadderConfig(int phase) {
    PipelineConfig config;
    if (phase >= 1) config.runConstProp             = true;
    if (phase >= 2) config.runCopyProp              = true;
    if (phase >= 3) config.runCSE                   = true;
    if (phase >= 4) config.runStrengthReduce        = true;
    if (phase >= 5) config.runDCE                   = true;
    if (phase >= 6) config.runLICM                  = true;
    if (phase >= 7) config.runTCO                   = true;
    if (phase >= 8) config.runPeepholeOptimization  = true;
    config.maxOptIterations = (phase == 0) ? 0 : 3;
    // Legacy linear-scan is -O0 only; force SSA once ANY optimization pass runs
    // (phase >= 1, i.e. maxOptIterations > 0). Mirrors the guard in
    // optLevelToConfig below.
    static const bool ssaRegalloc = kSsaRegalloc.asBool();
    config.useSsaRegalloc = ssaRegalloc || (config.maxOptIterations > 0);
    // The ladder is not a real -O level, so map it to the nearest one for consumers that
    // read the level. Derived from `phase` (this function's INPUT), never from the pass
    // flags set above -- see PipelineConfig::optLevel for why that inference is lossy.
    // `config.codegen` is deliberately left at its default: the ladder wants a fixed frame
    // mode so successive phases differ only by the pass under study.
    config.optLevel = (phase == 0) ? 0 : (phase >= 3 ? 2 : 1);
    return config;
}

PipelineConfig optLevelToConfig(OptLevel level) {
    // Mandatory passes (Reachability, Escape, DropElaboration, CCLowering,
    // RegAlloc, CopyElim) always run — not configurable.
    // PipelineConfig only controls optional optimization passes.
    PipelineConfig config;

    // O1: Fast single-pass optimizations (cheap analyses, high value).
    // Peephole lives here too — pattern matching on already-emitted IR
    // is cheap and the rewrites (load-fold, super-instructions, fused
    // jcc, redundant cmp) are pure codegen quality.
    bool o1 = (level >= OptLevel::O1);
    // PHORM_MIDLEVEL_SSA RELOCATES this block into SsaPipeline (strict-SSA IR)
    // rather than deleting it. Suppressing it here without the SsaPipeline half
    // is catastrophic (nested_rt +9271%).
    static const bool midSsa = kMidlevelSsa.asBool();
    config.runConstProp = o1 && !kSkipConstProp && !midSsa;
    config.runCopyProp = o1 && !kSkipCopyProp && !midSsa;
    config.runDCE = o1 && !kSkipDce && !midSsa;
    config.runStrengthReduce = o1 && !kSkipStrengthReduce && !midSsa;
    config.runTCO = o1 && !kSkipTco;
    config.runPeepholeOptimization = o1 && !kSkipPeephole;
    config.maxOptIterations = o1 ? 1 : 0;

    // O2: Expensive analyses + iterative optimization
    bool o2 = (level >= OptLevel::O2);
    config.runCSE = o2 && !kSkipCse && !midSsa;
    config.runLICM = o2 && !kSkipLicm && !midSsa;
    config.runLoadCSE = o2 && !kSkipLoadCse;
    config.runStoreToLoad = o2 && !kSkipStoreToLoad;
    config.runNarrowIv = o2 && !kSkipNarrowIv;
    config.runDSE = o2 && !kSkipDse;
    // SSA loop unrolling: O2-only, default-on, off-switch
    // PHORM_NO_UNROLL. The per-loop factor is decided by the pressure cost
    // model (loop_unroll); this flag only gates whether the pass runs.
    config.runLoopUnroll = o2 && !kNoUnroll;
    // The loop and SLP vectorizers: O2-only, optimizations like the above. Below O2 they
    // cost compile time on every loop and straight-line block for code nobody asked to
    // be fast.
    config.runVectorize = o2;
    // Loop idioms (strided store -> MEM_FILL, mask build -> vector compare): O2-only,
    // optimizations like the above; each idiom checks its own flag in the pass.
    config.runLoopIdiom = o2 && (kLoopIdiomFill.asBool() || kLoopIdiomMask.asBool());
    // SSA loop rotation: the policy IRGen's rotation has (`loop-rotate`), on by default at
    // O2; `ssa-loop-rotate` 0 / 1 forces it at any level.
    static const int ssaRotate = kSsaLoopRotate.asInt();
    config.runLoopRotate = ssaRotate < 0 ? o2 : ssaRotate != 0;
    // FP load-op fusion: O2-only, default-on, off-switch
    // PHORM_NO_FP_LOAD_FOLD. (PHORM_FP_LOAD_FOLD=0/1 in the gate still force
    // it off/on at any level for A/B testing.)
    config.runFpLoadFold = o2 && !kNoFpLoadFold;
    // Add-chain reassociation: O2-only, same
    // rationale as the passes above -- an optimization, not a canonicalization.
    config.runReassoc = o2;
    if (o2) config.maxOptIterations = 3;

    // Allocator selection: at -O1 and above always the SSA allocator, whose code is far better
    // (4-16x on register-pressure-bound kernels) and which the optimization passes' IR shapes
    // need. At -O0 the legacy linear-scan allocator by default, the fast-compile path (a cold
    // compile of the cpp_std string TU 38% faster, Marc 2026-12-13); ssa-regalloc=1 takes SSA
    // at -O0 too.
    config.useSsaRegalloc = ssaRegallocAtOptLevel(static_cast<int>(level));

    // Opt-aware CODEGEN policy (frame-pointer omission / tco), sampled from THIS
    // level -- not read live from the global registry -- so the backend passes
    // read a value a concurrent differing-level compile cannot flip.
    config.codegen = snapshotCodegenFlags(static_cast<int>(level));

    // Carry the level itself, so a consumer needing the LEVEL reads it instead of
    // reconstructing one from the pass flags (lossy -- see PipelineConfig::optLevel).
    config.optLevel = static_cast<int>(level);

    return config;
}

// ============================================================================
// Runtime Implementation
// ============================================================================

static const char* irInstrLookupForAllocs(void* instr);

Runtime::Runtime() {
    // types/callables are convenience references into `ctx` (default-constructed above: it owns the
    // registries + segments and seeds the builtin globals). Nothing to init here for them.
    // Register transphorm's Phorm-specific Ops with inphorm's runtime extension
    // table. Once-per-process via a
    // function-local static flag inside initOpRegistry, so the second and
    // subsequent Runtime constructions (conphorm's per-test Runtimes, module
    // compiles) cheaply return.
    // MUST happen before any IR generation runs because OpRegistry::ENTER_FRAME
    // etc. are read by the fuse pass and the interpreter dispatcher.
    initOpRegistry();

    // Bring up the process-wide crash chokepoint (fiber-SEH VEH + minidump
    // dumper + hang watchdog) here, at the ONE init point every application
    // reaches -- the Runtime is constructed by the CLI, by embeddings, and by
    // conphorm. crash_diag::install() is idempotent (a static guard), so every
    // Runtime after the first in one process is a no-op here. Tying it to
    // ActorRuntime::start()/stop() would leave non-actor faults (a
    // compile-pool worker, a plain CLI compile) with no stack and no dump. The
    // conphorm harness ALSO installs it in test_main before any test, covering
    // unit tests that never construct a Runtime.
    crash_diag::install();
    // The runtime's TCB slots, before anything is compiled or bound: a program's extern libraries
    // load as its externs are bound, and on Win64 they can take every TLS index the slots need.
    phorm_tls_reserve_slots();
    // An interpreted allocation's site is its instruction; this names it, for the leak report
    // and the absurd-size guard. Installed for the whole process, not only while a program
    // runs: a compile-time interpreter (#run, a #literal handler) allocates before any does.
    phorm_set_ir_instr_lookup(&irInstrLookupForAllocs);
    // A write to a peer that already closed must be an EPIPE the program sees, not
    // a SIGPIPE that kills it (a server whose client hung up; a child that exited
    // before reading its stdin).
    phorm_signal_process_init();
    phorm_heap_init();

    // Pre-warm getCompilerHash(). Its first call reads + FNV-hashes the entire
    // phorm.exe binary (~5 MB on Release) for module-staleness checking, a
    // one-time ~30 ms cost that's cached in a function-local static
    // afterwards. Without this warm-up the cost lands in the FIRST writer's
    // header-patch step, falsely inflating ModuleWriter::write timing in
    // PHORM_PROFILE_COMPILER reports.
    (void)getCompilerHash();

    // Clear loaded module cache so this Runtime loads modules into its own TypeRegistry.
    // Without this, a previous Runtime's cached loadedModules() would cause loadModule()
    // to skip re-loading, leaving this Runtime's TypeRegistry without std types.
    ModuleLoader::clearLoadedModules();

    ensureDefaultSearchPaths();

    callables.setHookRunner([this](const std::vector<HookRun>& runs) { runRegistryHooks(runs); });
}

// The module search path, on THIS thread, once: PHORM_MODULES_PATH (modules-path) when it is
// set, else the library of the installation phorm runs from, `<phorm's directory>/../lib` (the
// release layout: bin/phorm beside lib/). The variable REPLACES the default rather than adding
// to it: a module found in two places is an error, so an installed library searched beside a
// source tree's would make every module both carry ambiguous. They live in ModuleLoader's
// thread_local searchPaths_, so any thread that resolves a module needs them, not only one
// that constructs a Runtime: `resolve_module` runs on whichever actor worker the calling actor
// is on, and on a worker that never built a Runtime it found nothing.
void Runtime::ensureDefaultSearchPaths() {
    static thread_local bool searchPathsInitialized = false;
    if (searchPathsInitialized) return;
    searchPathsInitialized = true;

    static const std::string modulesPathFlag = kModulesPath.asStr();
    if (const std::string& modulesPath = modulesPathFlag; !modulesPath.empty()) {
        size_t start = 0;
        while (start < modulesPath.size()) {
            size_t sep = modulesPath.find(';', start);
            if (sep == std::string::npos) sep = modulesPath.size();
            const std::string dir = modulesPath.substr(start, sep - start);
            if (!dir.empty()) ModuleLoader::addSearchPath(std::filesystem::path(dir));
            start = sep + 1;
        }
        return;
    }
    const std::filesystem::path exeDir = executablePath().parent_path();
    if (!exeDir.empty()) ModuleLoader::addSearchPath((exeDir / ".." / "lib").lexically_normal());
}

// IR pointer used by the interpreter-mode allocation tracker symbol lookup.
// The interpreter sets allocation source hints to &instr (an IR Instruction*),
// and phorm_dump_allocs calls the registered lookup function to format those
// hints as Phorm function names. The lookup (irInstrLookupForAllocs, below)
// walks the IR's block instruction vectors to find which function owns the
// pointer. Declared up here because ~Runtime has to CLEAR it: an IR this
// Runtime owned is about to be destroyed.
static IR* g_allocLookupIr = nullptr;

Runtime::ModuleCompileState::~ModuleCompileState() = default;

BackendJobState::BackendJobState() = default;
BackendJobState::~BackendJobState() = default;

void Runtime::addModuleSearchPath(const std::filesystem::path& path) {
    ModuleLoader::addSearchPath(path);
}

Runtime::~Runtime() {
    // Clear loaded module cache — cached interfaces hold TypeInfo* into our TypeRegistry
    // which is about to be destroyed. The next Runtime will re-load modules fresh.
    // Don't clear search paths — those are set once and remain valid.
    ModuleLoader::clearLoadedModules();

    // The process globals below are cleared ONLY IF THIS Runtime owns what they point at.
    // Many Runtimes are alive in one process -- every imported module's in the store, and a
    // fresh one per compile() a running program makes -- and any of them can die while
    // ANOTHER Runtime's program runs. An unconditional clear here unpublished the running
    // program's state: the LSP's compile() destroyed its local Runtime and the program's next
    // spawn_thread found no dispatch table. The JIT dispatch table is not cleared here at
    // all: it belongs to a ProgramImage and unpublishes itself when that image dies, under
    // the same identity check (~JitFunctionTable).

    // The foreign-pointer binder holds the slots of the program being executed: this Runtime's
    // registry, or its image's slots once the image took over (then the context may be gone).
    if ((ctxStorage_ && phorm_foreign_bind_target() == &callables)
        || (image_ && phorm_foreign_bind_target() == &image_->callableSlots))
        phorm_set_foreign_bind_target(nullptr);

    // The leak report's IR call-site resolver searches an IR this Runtime owns
    // (retainedIR_), which is an IR over this Runtime's
    // registries. Leaving it set lets a later phorm_dump_allocs walk a destroyed IR, an
    // access violation inside irInstrLookupForAllocs rather than a missing name.
    if (ctxStorage_ && g_allocLookupIr && &g_allocLookupIr->callables == &callables)
        g_allocLookupIr = nullptr;

    // A panic left actors or threads running in this run, and they can reach all of this:
    // leaked, not freed, as phorm_stop_runtimes announced on stderr.
    if (keptMemory_) {
        (void)image_.release();
        (void)retainedIR_.release();
        (void)programGen_.release();
        (void)programAst_.release();
        (void)compileState_.release();
        (void)ctxStorage_.release();
    }
}

std::unique_ptr<Program> Runtime::parse(const Strng& source, const std::string& sourceName,
                                         ISymbol moduleName) {
    PROFILE("Runtime::parse");
    (void)sourceName;
    if (compileStateReleased_)
        throw std::runtime_error("Runtime::parse: this Runtime already ran a program and freed its compile"
                                 " state; compile with a new Runtime");
    Parser parser(source, ctx, diag);
    if (!sourcePath.empty()) {
        parser.setSourcePath(sourcePath);
    }
    if (moduleName != ISymbol{}) {
        parser.setModuleName(moduleName);
    }
    return parser.parse();
}

bool Runtime::typeCheck(Program& program) {
    PROFILE("Runtime::typeCheck");
    TypeChecker checker(*this, ctx, diag);
    checker.checkWithExpansion(program);
    return !diag.hasErrors();
}

// Overload for the Runtime::run path (regular script/no-persistent runs) : the
// caller owns an IRGen whose IR will be reused by generateIR. Binding it here
// as the lifecycle base means synthesized dtor/copy/move glue built during
// typecheck's comptime evals lands in the SAME IR that generateIR later hands
// to compileAll, so their JIT dispatch slots get setEntry'd. Without this the
// program hits a use-after-null on script-scope synthesized destructors
// (dangling-Function cleanup nulls the callable).
bool Runtime::typeCheck(Program& program, IRGen& lifecycleGen) {
    PROFILE("Runtime::typeCheck");
    TypeChecker checker(*this, ctx, diag);
    IR* programIR = lifecycleGen.beginModuleIR();
    programIR->buildUnit = ISYM("program");
    checker.setComptimeBaseIR(programIR);
    checker.setLifecycleGen(&lifecycleGen);
    checker.checkWithExpansion(program);
    return !diag.hasErrors();
}

bool Runtime::typeCheck(Program& program,
                         std::vector<ResolutionRecord>* outResolutions,
                         std::vector<UfcsRecord>* outUfcs) {
    PROFILE("Runtime::typeCheck");
    TypeChecker checker(*this, ctx, diag);
    checker.checkWithExpansion(program, outResolutions, outUfcs);
    return !diag.hasErrors();
}

std::unique_ptr<IR> Runtime::generateIR(Program& program, OptLevel level) {
    PROFILE("Runtime::generateIR");
    // Keep the IRGen alive past generateIR: runPipeline drives its demand-driven import
    // closure (kLazyIr) on the program IR after drop-elaboration (S2c). generate() moves
    // the IR out to the caller, but the IRGen's ir_ still points at that same heap object.
    programGen_ = std::make_unique<IRGen>(this, ctx);
    programGen_->setOptLevel(static_cast<int>(level));
    auto ir = programGen_->generate(program, false);
    programIR_ = ir.get();
    // The program's front end ends here and nothing waits on it: its specializations get their
    // bodies now (consumed or generated), so the IR it returns is the whole program's.
    programGen_->settleDeferredSpecs(*ir);
    return ir;
}

// Overload : reuse a caller-owned IRGen. Runtime::run passes the same gen
// it used as the lifecycle base during typecheck so any synthesized
// destructor / copy / move Function bodies stay in the same IR that
// generate() ships to the JIT compileAll. Without this, comptime evals
// during typecheck would build the glue into their throwaway evalIR ; the
// dangling-Function cleanup then nulls the callable, no re-synth happens
// against the script's IR, and the JIT dispatch slot stays 0 -> RIP=0 on
// drop. See type_checker.cpp:2379 pre-synth path.
std::unique_ptr<IR> Runtime::generateIR(Program& program, OptLevel level, IRGen& gen) {
    PROFILE("Runtime::generateIR");
    gen.setOptLevel(static_cast<int>(level));
    auto ir = gen.generate(program, false);
    // `gen` is the Runtime-owned programGen_ (Runtime::run sets it before
    // typecheck). Record its IR so runPipeline's lazy import closure runs on the
    // final program IR -- same as the owning 2-arg overload above. Without this
    // programIR_ stays null and the closure never fires, leaving imported
    // converting ctors (e.g. string@char*) unmaterialized -> "function body not
    // linked" at runtime.
    programIR_ = ir.get();
    // As the owning overload: the program's specializations get their bodies at its front end's end.
    gen.settleDeferredSpecs(*ir);
    return ir;
}

uint32_t Runtime::programFuncIdCount() const {
    if (!ctxStorage_) {
        if (!image_)
            throw std::logic_error("Runtime::programFuncIdCount: compile context released with no image");
        return static_cast<uint32_t>(image_->callableSlots.bound.size());
    }
    return ctxStorage_->callables.numFuncIds();
}

IR* Runtime::generateIR(const Strng& source, OptLevel level) {
    programAst_ = compileFrontEnd(source, level);
    if (!programAst_) return nullptr;
    retainedIR_ = generateIR(*programAst_, level, *programGen_);
    return retainedIR_.get();
}

bool Runtime::runFrontEnd(const std::filesystem::path& outputPath, OptLevel level) {
    // Front-end (parse/typecheck/IRGen) into compileState_ -- a member, not a local,
    // so the per-function backend jobs and their spec-store publishes can reach this
    // module's IR while dependents compile. The caller drives the decomposed backend over compileState()
    // (beginModuleBackend -> flood -> [publish] -> drain -> synth -> serialize); there is
    // no compileToModule[Staged] monolith -- the decomposed phases ARE the compile path.
    // A front end that does not produce state leaves whatever pmod is already at
    // outputPath describing a version of this module that NO LONGER EXISTS, so
    // delete it. Keeping it is worse than having none: this build reports the
    // error and stops, but the stale artifact survives, and the next run
    // freshness-checks it against a source that cannot produce it -- then either
    // uses code the source disowns or hands dependents an interface that no
    // longer matches.
    //
    // BOTH failure modes have to be covered, and they do not look alike. A
    // TYPE/IRGen failure returns nullptr (diagnostics printed, no throw), while a
    // PARSE failure THROWS straight through -- so a plain check on the result
    // misses exactly the errors most likely to leave a mismatched pmod behind.
    //
    // remove() on a missing file is not an error (a first compile has no pmod),
    // hence the error_code overload with its result ignored: failing to delete
    // must not mask the compile error the caller is there to report. Nothing to
    // evict from the in-memory pmod cache either -- that is primed only by a
    // SUCCESSFUL ModuleWriter::write, which by definition did not run here.
    try {
        compileState_ = compileModuleFrontEnd(outputPath, level, {});
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(outputPath, ec);
        throw;
    }
    if (compileState_ == nullptr) {
        std::error_code ec;
        std::filesystem::remove(outputPath, ec);
    }
    return compileState_ != nullptr;
}

std::unique_ptr<Runtime::ModuleCompileState> Runtime::compileModuleFrontEnd(
        const std::filesystem::path& outputPath, OptLevel level,
        const std::function<void(const Program&)>& prepareHost) {
    // Read source file. Hold the bytes as a plain std::string (not Strng)
    // and hand a std::string_view to the Parser. Why std::string here:
    //
    //   * std::string stores its length as a member, so .size() is O(1) and
    //     constructing a string_view from it is a 16-byte two-pointer copy.
    //   * Strng (transphorm's SSO-style string class) does NOT store the
    //     length for heap-mode strings — Strng::size() strlens the buffer
    //     on every call (Strng.cpp:80). Every reader that asks the source's
    //     length pays an O(N) walk over a 75 KB buffer; the implicit
    //     Strng->string_view conversion alone (operator string_view()
    //     calls size()) showed up as ~75 KB strlen per module.
    //   * The bytes don't need long-term ownership at this layer — Parser
    //     and Lexer borrow a view, DiagnosticEngine takes its own owned
    //     copy (Buffer.code) when setSourceCode runs. The std::string here
    //     stays alive for the whole front-end call so the borrowed view is safe.
    std::string srcStr;
    uint64_t srcHash = 0;
    {
        PROFILE("Compile::SourceRead");
        if (!readWholeFile(sourcePath, /*textMode=*/true, srcStr)) {
            std::cerr << "Error: Cannot open source: " << sourcePath.string() << "\n";
            return nullptr;
        }
        srcHash = hashSource(srcStr.data(), srcStr.size());
    }
    std::string_view source(srcStr);

    std::string moduleName = sourcePath.stem().string();
    ISymbol moduleNameSym = ISymbol::intern(moduleName);
    // The text compiled is the text this compile read first (its dependency graph's), or refused.
    ModuleLoader::noteSourceRead(moduleNameSym, sourcePath, srcHash);

    // Job-record timing: this module's
    // front-end is one FrontEnd job; parse/typecheck/irgen below are its phases.
    // Sets g_activeFe so the PhaseScopes attribute to this record.
    compile_timing::JobScope _jtFe(compile_timing::JobKind::FrontEnd, moduleNameSym, sym::NO_MODULE, 0);

    // The front-end's outputs (parsed AST, IRGen, TypeChecker exports, IR) live
    // in a heap ModuleCompileState so they outlive this method for the backend
    // Reference aliases below name them as mt./checker./gen./program/ir.
    auto st = std::make_unique<ModuleCompileState>();
    st->moduleNameSym = moduleNameSym;
    st->srcHash = srcHash;
    st->outputPath = outputPath;
    st->level = level;
    st->checker = std::make_unique<TypeChecker>(*this, ctx, diag);
    st->gen = std::make_unique<IRGen>(this, ctx);

    TypeChecker& checker = *st->checker;
    IRGen& gen = *st->gen;
    auto& program = st->program;
    auto& ir = st->ir;

    {
        compile_timing::PhaseScope _jtParse(compile_timing::Phase::Parse);
        PROFILE("Compile::Parse");
        // Build the Parser in its own scope so its member-init (Strng copy
        // of source + Lexer ctor that scans the source for sourceSize_)
        // shows up under Parser::makeParser instead of Compile::Parse self.
        // The body of Parser::Parser is profiled separately under
        // Parser::ctor; the member-init list runs before the body.
        auto parser = [&]{ PROFILE("Parser::makeParser");
            return std::make_unique<Parser>(source, ctx, diag);
        }();
        parser->setSourcePath(sourcePath);
        parser->setModuleName(moduleNameSym);
        program = parser->parse();
    }

    if (!program || diag.hasErrors()) {
        diag.printAll(true);
        return nullptr;
    }

    if (prepareHost) {
        prepareHost(*program);
        gen.keepPhormCallShape();
    }
    checker.setModuleName(moduleNameSym);
    // Create the module IRGen + its IR up front so the IR is the comptime base and
    // receives each enum's synthesized lifecycle as it finalizes during typecheck.
    // Throwaway comptime evalIRs then link to the persistent dtor (via callable->
    // function) instead of building their own — which the dangling-Function cleanup
    // would null, breaking the next eval. gen.generate() below reuses this same IR
    // for body-lowering, so the dtors are pipelined + serialized into the .pmod too.
    gen.setModuleName(moduleNameSym);
    gen.setOptLevel(static_cast<int>(level));
    IR* moduleIR = gen.beginModuleIR();
    moduleIR->buildUnit = ISymbol::intern(std::string(chargingBuild ? "charging:" : "module:") + moduleNameSym.c_str());
    checker.setComptimeBaseIR(moduleIR);
    // A cross-target artifact cannot own host-pipelined cleanup bodies.
    // Keep the target queue intact while the comptime sandbox builds
    // the lifecycle closure of its own calls and drops.
    if (!prepareHost) checker.setLifecycleGen(&gen);
    {
        compile_timing::PhaseScope _jtTc(compile_timing::Phase::TypeCheck);
        PROFILE("Compile::TypeCheck");
        checker.checkWithExpansion(*program);
    }

    diag.printAll(true);
    if (diag.hasErrors()) return nullptr;

    // Generate IR (module compilation — don't collect imported modules' init vars).
    // gen was created before typecheck (its IR is the comptime base); reuse it.
    {
        compile_timing::PhaseScope _jtIr(compile_timing::Phase::IRGen);
        PROFILE("Compile::IRGen");
        ir = gen.generate(*program, true);
    }
    if (!ir) {
        std::cerr << "Error: IR generation failed\n";
        return nullptr;
    }

    return st;
}

// The types whose synthesized lifecycle members go out with the module's interface: its
// exported structs, then its exported enums, each in name order. ONE list for the interface
// writer and for synthesizeExportedLifecycle, so the members a dependent can ask for and the
// members built before it may ask are the same set.
static std::vector<TypeInfo::ConstPointer> exportedLifecycleTypes(TypeRegistry& types,
                                                                   TypeChecker& checker,
                                                                   ISymbol moduleNameSym) {
    const auto& exports = checker.getExports();
    std::vector<TypeInfo::ConstPointer> result;
    for (ISymbol name : sortedByName(exports.structs)) result.push_back(types.get(name, moduleNameSym));
    for (ISymbol name : sortedByName(exports.enums))   result.push_back(types.get(name, moduleNameSym));
    return result;
}

std::vector<Function*> Runtime::synthesizeExportedLifecycle(ModuleCompileState& st) {
    PROFILE("Publish::exportedLifecycle");
    return st.gen->synthesizeExportedLifecycle(*st.ir, exportedLifecycleTypes(types, *st.checker, st.moduleNameSym));
}

// Whether a function of this name is part of the module's interface: exported by name,
// or a constructor / destructor, which go out with their (exported) type rather than
// by an `export` of their own. Marks a transported AST entry GFN_FLAG_EXPORTED.
bool exportedCallableName(TypeChecker& checker, ISymbol name) {
    const auto& exports = checker.getExports();
    return exports.callables.count(name) || exports.structs.count(name) ||
           exports.enums.count(name) || name == sym::KW_DESTRUCTOR;
}

// A SYNTHESIZED lifecycle member (default / copy / move ctor, glue destructor) is NOT
// exported from `ir.functions`: its body is built in the backend tail, after the front-end
// publish, so the two publishes would disagree. It is exported from its registration
// instead -- see exportSynthesizedLifecycle in exportStructsToWriter. Every loop that matches
// a type's lifecycle functions by name in `ir.functions` must therefore skip it.
bool synthesizedMember(const Function& f) {
    return f.callable && f.callable->synthesized;
}

// `ir`'s functions in the order an interface lists them: the module's own in source order, then
// the specializations it holds, by name and home. Those land in `ir.functions` in the order they
// were served, which follows the compile's threads and what the module cache held. Without the
// bodies read for their facts: the front end publishes the interface while the IR has them, and
// the module is written after it has let them go.
static std::vector<const Function*> functionsInExportOrder(const IR& ir) {
    std::vector<const Function*> order;
    order.reserve(ir.functions.size());
    for (const auto& func : ir.functions)
        if (!func->readForFacts) order.push_back(func.get());
    const auto served = std::stable_partition(order.begin(), order.end(),
                                              [](const Function* f) { return f->homeSource; });
    std::sort(served, order.end(), [](const Function* a, const Function* b) {
        if (a->name != b->name) return symbolNameLess(a->name, b->name);
        return symbolNameLess(a->module, b->module);
    });
    return order;
}

// Interface phase: the module's exported functions and operators, the private functions its
// generic bodies name, and its foreign-pointer binding sites.
void Runtime::exportFunctionsToWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker,
                                      ISymbol moduleNameSym) {
    const auto& exports = checker.getExports();
    PMOD_LOG("exportModule '" << moduleNameSym.c_str() << "': callables=" << exports.callables.size()
             << " structs=" << exports.structs.size() << " enums=" << exports.enums.size()
             << " globals=" << exports.globals.size());

    // Export functions and operators
    // Iterate local IR functions (skip imported ones from dependencies)
    auto exportFunction = [&](ISymbol name, const Function& func, uint16_t extraFlags) {
        ISymbol srcMod = (func.module != moduleNameSym) ? func.module : ISymbol();
        const uint16_t flags = exportCallableFlags(&func) | extraFlags;
        if (callables.getOperatorSyntax(name)) {
            Fixity fx = (func.callable ? func.callable->fixity : Fixity::INFIX);
            writer.addExportedOperator(name, func.mangledName(), func.returnType, func.params, fx,
                                       flags, srcMod, exportBorrowFacts(&func), exportStackSummary(&func));
        } else {
            writer.addExportedFunction(name, func.mangledName(), func.returnType,
                                       exportedParams(func), flags, srcMod,
                                       exportBorrowFacts(&func), exportStackSummary(&func));
        }
    };
    const std::vector<const Function*> exportable = functionsInExportOrder(ir);
    for (const auto& name : sortedByName(exports.callables)) {
        for (const Function* func : exportable) {
            if (func->imported) continue;
            if (synthesizedMember(*func)) continue;
            if (CallableRegistry::mangledBaseIs(func->mangledName(), name))
                exportFunction(name, *func, 0);
        }
    }
    // A private function a transported body of this module names (a generic's, an #inline
    // function's) is DECLARED (FN_PRIVATE): an importer re-specializing or expanding that body
    // checks it as this module and calls it. Only this module's own source functions -- a
    // specialization it built the importer builds itself.
    for (const auto& name : sortedByName(checker.transportedMentions())) {
        if (exports.callables.count(name)) continue;
        for (const auto& func : ir.functions) {
            if (func->imported || !func->homeSource || synthesizedMember(*func)) continue;
            if (!func->callable || func->callable->instantiation) continue;
            if (CallableRegistry::mangledBaseIs(func->mangledName(), name))
                exportFunction(name, *func, FN_PRIVATE);
        }
    }
    // And a private function on one of this module's private types, which an importer's
    // specialization over the type finds by argument-dependent lookup (operatesOnPrivateType).
    for (const auto& func : ir.functions) {
        if (func->imported || !func->homeSource || synthesizedMember(*func)) continue;
        if (!func->callable || exports.callables.count(func->callable->name)) continue;
        if (checker.transportedMentions().count(func->callable->name)) continue;
        if (checker.operatesOnPrivateType(func->callable))
            exportFunction(func->callable->name, *func, FN_PRIVATE);
    }

    // Export this module's foreign-pointer binding sites.
    //
    // Separate from the loop above because a site has NO IR function to find:
    // it is a reserved dispatch slot, created by IRGen at each `F(addr)` cast.
    // The consumer re-registers it (module_loader) so the site has a funcId in
    // the registry that will actually run it -- which is the whole point, since
    // the funcId minted here belongs to this compile and not to any consumer.
    for (CallableInfo* site : callables.getForeignBindSites(moduleNameSym)) {
        // signature is [returnType, param...]; the writer wants them split, and
        // parameter NAMES are meaningless for a slot nothing declares.
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> params;
        for (size_t i = 1; i < site->signature.size(); ++i) {
            params.push_back({ISymbol(), site->signature[i]});
        }
        writer.addExportedFunction(site->name, site->mangledName,
                                   site->signature.empty() ? nullptr : site->signature[0],
                                   params, FN_FOREIGN_SITE, ISymbol(), site->borrowFacts, StackSummary{});
    }
}

// Interface phase: the module's exported structs (with their constructors / destructors),
// enums, and the synthesized lifecycle members of both.
void Runtime::exportStructsToWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker,
                                    ISymbol moduleNameSym) {
    const auto& exports = checker.getExports();

    // Export structs (and their constructors/destructors).
    //
    // Constructors are `function T(args…) -> T` — IR-function shortName
    // equals `extractBaseTypeName(T)`, returnType equals the struct.
    // Destructors are `destructor T` — IR-function shortName equals
    // KW_DESTRUCTOR, first pointer param identifies the struct.
    const std::vector<const Function*> exportable = functionsInExportOrder(ir);
    for (const auto& structName : sortedByName(exports.structs)) {
        auto structType = types.get(structName, moduleNameSym);
        if (structType) {
            writer.addExportedStruct(structType);
            auto structPtrType = types.registerPointer(structType);
            ISymbol ctorBaseName = CallableRegistry::extractBaseTypeName(structType);

            if (types.hasConstructor(structType)) {
                for (const Function* func : exportable) {
                    if (synthesizedMember(*func)) continue;   // see synthesizedMember above
                    if (CallableRegistry::mangledBaseIs(func->mangledName(), ctorBaseName) &&
                        func->returnType == structType) {
                        ISymbol ctorSrcMod = (func->module != moduleNameSym) ? func->module : ISymbol();
                        writer.addExportedFunction(ctorBaseName, func->mangledName(), func->returnType, func->params,
                                                   exportCallableFlags(func), ctorSrcMod,
                                                   exportBorrowFacts(func), exportStackSummary(func));
                    }
                }
            }
            if (types.hasDestructor(structType)) {
                for (const Function* func : exportable) {
                    if (synthesizedMember(*func)) continue;   // exported from the registry below
                    if (CallableRegistry::mangledBaseIs(func->mangledName(), sym::KW_DESTRUCTOR) &&
                        !func->params.empty() && func->params[0].second == structPtrType) {
                        ISymbol dtorSrcMod = (func->module != moduleNameSym) ? func->module : ISymbol();
                        writer.addExportedFunction(sym::KW_DESTRUCTOR, func->mangledName(), func->returnType, func->params,
                                                   exportCallableFlags(func), dtorSrcMod,
                                                   exportBorrowFacts(func), exportStackSummary(func));
                    }
                }
            }
        }
    }

    // Export enums
    for (const auto& enumName : sortedByName(exports.enums)) {
        auto enumType = types.get(enumName, moduleNameSym);
        if (enumType) {
            writer.addExportedEnum(enumType);
        }
    }

    // An exported type's SYNTHESIZED lifecycle members are part of the type's interface: an
    // importer copies, moves and destroys the type through them. Taken from their REGISTRATIONS
    // (registerAllLifecycle, at IRGen start) -- never from `ir.functions`, where a synthesized
    // body appears only in the backend tail -- so the front-end publish and the final pmod list
    // the same members and hash alike. Walking bodies is what made the two differ and every
    // dependent recompile, and dropping the members to hide that left importers unable to see
    // them: a consumer then took `fs`'s copy constructor for a foreign instantiation.
    // Written the same way at both publishes: parameters unnamed (there is no declaration) and
    // no purity bits (the early purity pass runs over bodies, which a synthesized member does
    // not have yet -- 0 is "unknown", the conservative answer, and never contradicted later).
    auto exportSynthesizedLifecycle = [&](TypeInfo::ConstPointer t) {
        if (!t) return;
        const CallableInfo* members[] = { t->defaultCtor, t->copyCtor, t->moveCtor, t->destructor_ };
        for (const CallableInfo* ci : members) {
            if (!ci || !ci->synthesized || ci->module != moduleNameSym || ci->signature.empty()) continue;
            std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> params;
            for (size_t i = 1; i < ci->signature.size(); ++i) {
                // `[ret, void]` is the no-parameter sentinel, not a parameter.
                if (ci->signature.size() == 2 && ci->signature[1] == types.builtins().t_void) break;
                params.push_back({ISymbol(), ci->signature[i]});
            }
            // No borrow facts: a synthesized member's follow from its signature
            // (borrow_infer.cpp, factsOf), in every module alike.
            writer.addExportedFunction(ci->name, ci->mangledName, ci->signature[0], params,
                                       FN_SYNTHESIZED, ISymbol(), BorrowFacts(), ci->stackSummary);
        }
    };
    for (TypeInfo::ConstPointer t : exportedLifecycleTypes(types, checker, moduleNameSym))
        exportSynthesizedLifecycle(t);
}

// Interface phase: generic type templates, generic type aliases, and standalone generic functions.
void Runtime::exportGenericsToWriter(ModuleWriter& writer, TypeChecker& checker,
                                     ISymbol moduleNameSym) {
    const auto& exports = checker.getExports();

    // Export generic type templates: EVERY one the module declares, exported or not, as every
    // generic function is below -- an exported function's transported body (an inline, or a
    // generic specialized in the importer) may declare a private `S<T>`, and without its
    // template the importer cannot specialize it. The rest are flagged private.
    // Templates are exported whole, their ctor / dtor bodies included.
    for (const GenericTypeTemplate* tmpl : types.genericTemplatesOf(moduleNameSym)) {
        for (const auto& ctor : tmpl->ctorTemplates) types.ensureGenericBody(ctor.get());
        for (const auto& dtor : tmpl->dtorTemplates) types.ensureGenericBody(dtor.get());
        const bool exported = tmpl->kind == TypeInfo::Kind::ENUM ? exports.enums.count(tmpl->name) > 0
                                                                 : exports.structs.count(tmpl->name) > 0;
        writer.addGenericTemplate(*tmpl, exported ? GTT_FLAG_EXPORTED : 0);
    }

    // Export generic type aliases in a CANONICAL (name-sorted) order. The backing
    // genericAliasMap_ is an unordered_map, so raw iteration order is unspecified
    // and, under parallel module compile, varies run to run -- interning the alias
    // names into the interface string table in a nondeterministic order (the
    // determinism-gate divergence on std). Mirrors the sortedByName(...) order
    // used for every other export loop above.
    // Only this module's own aliases: an imported one is exported by its own module.
    for (const GenericTypeAlias* alias : types.genericTypeAliasesOf(moduleNameSym))
        writer.addGenericTypeAlias(*alias);

    // Export standalone generic functions (all overloads per name)
    // Include both exported and non-exported (internal) generics so that
    // exported functions can call internal generic helpers after import.
    auto allGenericNames = callables.allGenericNames();
    for (const auto& funcName : sortedByName(allGenericNames)) {
        // This module's own generics only, never an imported module's
        auto ownGenerics = callables.genericsOwnedBy(funcName, moduleNameSym);
        PMOD_LOG("export generics: name='" << funcName.c_str() << "' count=" << ownGenerics.size());
        for (auto* generic : ownGenerics) {
            PMOD_LOG("  overload mangled='" << generic->mangledName.c_str()
                     << "' kind=" << (int)generic->kind
                     << " hasAst=" << (generic->genericAst ? 1 : 0));
            if (generic->kind == CallableInfo::ImplKind::GENERIC && generic->genericAst) {
                types.ensureGenericBody(generic->genericAst);   // exported whole
                writer.addGenericFunction(funcName, *generic->genericAst, ISymbol(), GFN_FUNCTION,
                                          exportedCallableName(checker, funcName) ? GFN_FLAG_EXPORTED : 0);
            }
        }
    }
}

// Interface phase: the source AST of the module's concrete inlinable functions.
// `hasTrait<T>("NAME")` asks about the functions in view, so a body has to carry its own module's
// answer: asked again where an importer expands it, it would count that program's functions, and
// say something else than the same function called out of line.
static const ComptimeIntrinsicInfo* traitQuestion(const Node& n, const CallableRegistry& callables) {
    const ComptimeIntrinsicInfo* info = callables.comptimeIntrinsicFor(n);
    return info && n.call.callee->identifier.name == ISYM("hasTrait") ? info : nullptr;
}

static bool asksForTrait(const Node& n, const CallableRegistry& callables) {
    if (traitQuestion(n, callables)) return true;
    bool found = false;
    n.forEachChild([&](const Node& c) { found = found || asksForTrait(c, callables); });
    return found;
}

static void answerTraitQuestions(std::unique_ptr<Node>& n, CallableRegistry& callables) {
    if (!n) return;
    if (const ComptimeIntrinsicInfo* info = traitQuestion(*n, callables)) {
        const bool has =
            info->eval(n->call.callee->identifier.explicitTypeArgs, n->call.args, n->askedFrom()).i != 0;
        auto answer = Node::makeLiteral(has ? sym::KW_TRUE : sym::KW_FALSE, callables.types().builtins().t_bool);
        answer->locateUnlocated(n->getLocation());
        n = std::move(answer);
        return;
    }
    n->forEachChildSlot([&](std::unique_ptr<Node>& c) { answerTraitQuestions(c, callables); });
}

void Runtime::exportConcreteInlinesToWriter(ModuleWriter& writer, TypeChecker& checker,
                                            ISymbol moduleNameSym) {

    // Export concrete inlinable functions' source AST. A concrete inlinable is a zero-type-param template: the
    // consumer clones + re-type-checks + inlines it locally instead of binding a
    // baked body. Transported via the generic-function AST-blob path (role
    // GFN_FUNCTION, no type params); the reader's typeParamCount==0 discriminator
    // registers it CONCRETE, and the consumer entry is clone + stripTypeInfo +
    // check* (identical to a #inline generic).
    //
    // Transport EVERY concrete inlinable (auto or #inline keyword, exported or
    // private). A #inline-keyword function is never baked (IRGen skips it), so
    // the consumer inlines purely from this AST. An exported AUTO function is
    // still baked + exported as a callable — the consumer keeps that body for
    // address-take / non-inlined use (`available_externally`) and ATTACHES
    // this AST to it so direct calls inline. A private auto helper is additive.
    // A #inline generic spec is filtered below (transport != generic).
    //
    // A HOT-ONLY body travels too, flagged so the consumer keeps it out of line except at
    // its hot callsites. Without it the callsite price never ran across an import at all.
    // EXPORTED ones only: the consumer's cold callsites still call the owner's body, and a
    // private function is not registered in an importing program, so it has none to call.
    // `inlineBodyRemovable` is exactly "not exported".
    std::vector<CallableInfo*> concreteInlines;
    for (const auto& ci : callables.allCallables()) {
        if (!ci) continue;
        if (ci->kind != CallableInfo::ImplKind::FUNCTION) continue;
        if (ci->module != moduleNameSym) continue;
        if (!ci->isInline && !ci->inlineHotOnly) continue;
        // Every candidate prints its verdict: an inline body that never reaches a consumer
        // is otherwise indistinguishable from one the consumer's price declined.
        auto decline = [&](const char* why) {
            INLINE_DEBUG_PRINT("[transport] %s.%s -> skip (%s)\n", moduleNameSym.c_str(),
                               ci->mangledName.c_str(), why);
        };
        if (!ci->isInline) {
            if (ci->inlineBodyRemovable) { decline("hot-only, not exported"); continue; }
            if (!ci->inlineCalleesVisible) {
                decline("hot-only, calls a callee importers cannot see");
                continue;
            }
        }
        if (!ci->declAst || ci->declAst->kind != NodeKind::FUNCTION_DECL) {
            decline("no FUNCTION_DECL ast");
            continue;
        }
        if (!ci->declAst->functionDecl->typeParams.empty()) { decline("generic"); continue; }
        // Exclude specializations of a generic (e.g. fm_tag@int*): those are
        // kind FUNCTION + no typeParams after substitution, but the consumer
        // gets them by specializing the exported TEMPLATE, not a separate
        // concrete-AST entry. Detected by MEMBERSHIP in a same-module template's
        // specialization cache, not by sharing its name: `string` exports concrete
        // `append` overloads beside a generic `append<T>`, and a name test dropped
        // every one of them from transport.
        bool isGenericSpec = false;
        for (auto* g : callables.genericsOwnedBy(ci->name, moduleNameSym)) {
            for (const auto& [args, spec] : g->specializations) {
                if (spec == ci.get()) { isGenericSpec = true; break; }
            }
            if (isGenericSpec) break;
        }
        if (isGenericSpec) { decline("generic specialization"); continue; }
        INLINE_DEBUG_PRINT("[transport] %s.%s -> %s\n", moduleNameSym.c_str(),
                           ci->mangledName.c_str(), ci->isInline ? "inline" : "hot-only");
        concreteInlines.push_back(ci.get());
    }
    std::sort(concreteInlines.begin(), concreteInlines.end(),
              [](const CallableInfo* a, const CallableInfo* b) {
                  return symbolNameLess(a->mangledName, b->mangledName);
              });
    for (CallableInfo* ci : concreteInlines) {
        std::unique_ptr<Node> answered;
        if (asksForTrait(*ci->declAst, callables)) {
            answered = ci->declAst->clone();
            answerTraitQuestions(answered, callables);
        }
        writer.addGenericFunction(ci->name, answered ? *answered : *ci->declAst, ISymbol(), GFN_FUNCTION,
                                  (ci->inlineHotOnly ? GFN_FLAG_HOT_ONLY : 0) |
                                  (exportedCallableName(checker, ci->name) ? GFN_FLAG_EXPORTED : 0));
    }
}

// Interface phase: the module's #operator / #literal / #typesuffix / #trait registrations and
// the trait-to-type associations.
void Runtime::exportRegistrationsToWriter(ModuleWriter& writer) {
    // Export operator syntax registrations (#operator directives).
    // Identity (sourceModule, declSequenceIndex) is preserved as the entry
    // rides through importing modules' .pmods, so transitive re-imports
    // see "the same #operator decl reappearing" rather than a conflict.
    //
    // Every list below is written in a canonical order -- by declaring module, then declaration
    // index -- not the registry's, which is the order this PROCESS loaded the declaring modules: two
    // builds of webserver's .actor.pmod listed `comprehension`'s and `structs`' #literal sigils in
    // opposite orders, which reordered the interface strings and changed its interfaceHash.
    auto byOrigin = [](ISymbol am, uint32_t ai, ISymbol bm, uint32_t bi) -> int {
        if (am != bm) return symbolNameLess(am, bm) ? -1 : 1;
        return ai < bi ? -1 : ai > bi ? 1 : 0;
    };
    auto ops = callables.getDynamicOperators();
    std::sort(ops.begin(), ops.end(), [&](const auto& a, const auto& b) {
        if (int c = byOrigin(a.sourceModule, a.declSequenceIndex, b.sourceModule, b.declSequenceIndex)) return c < 0;
        if (a.lexeme != b.lexeme) return symbolNameLess(a.lexeme, b.lexeme);
        return static_cast<int>(a.fixity) < static_cast<int>(b.fixity);
    });
    for (const auto& dynOp : ops) {
        writer.addOperatorSyntax(dynOp.lexeme, dynOp.fixity, dynOp.precedence, dynOp.assoc,
                                 dynOp.sourceModule, dynOp.declSequenceIndex);
    }

    // Export sigil literal registrations (#literal directives). Same
    // identity-preservation pattern as operators above.
    auto sigils = callables.getRegisteredLiterals();
    std::sort(sigils.begin(), sigils.end(), [&](const auto& a, const auto& b) {
        if (int c = byOrigin(a.sourceModule, a.declSequenceIndex, b.sourceModule, b.declSequenceIndex)) return c < 0;
        if (a.open != b.open) return a.open < b.open;
        if (a.close != b.close) return a.close < b.close;
        return symbolNameLess(a.prefix, b.prefix);
    });
    for (const auto& sigil : sigils) {
        writer.addLiteralSigil(sigil.prefix, sigil.open, sigil.close, sigil.handlerName,
                               sigil.sourceModule, sigil.declSequenceIndex);
    }

    // Export #on_register hooks and the traits' requirements, those of the imports included, in
    // the same order.
    const auto inOrder = [&](const auto& directives) {
        std::vector<decltype(directives[0].get())> sorted;
        for (const auto& directive : directives) sorted.push_back(directive.get());
        std::sort(sorted.begin(), sorted.end(), [&](const auto* a, const auto* b) {
            return byOrigin(a->sourceModule, a->declSequenceIndex, b->sourceModule, b->declSequenceIndex) < 0;
        });
        return sorted;
    };
    for (const RegistryHook* hook : inOrder(callables.registryHooks())) writer.addRegistryHook(*hook);
    for (const TraitRequirements* declared : inOrder(callables.traitRequirements()))
        writer.addTraitRequirements(*declared);

    // Export #typesuffix registrations so importers
    // can parse the postfix type pattern at parse time.
    auto suffixes = callables.types().getRegisteredTypeSuffixes();
    std::sort(suffixes.begin(), suffixes.end(), [&](const auto& a, const auto& b) {
        if (a.module != b.module) return symbolNameLess(a.module, b.module);
        return symbolNameLess(a.binderName, b.binderName);
    });
    for (const auto& ts : suffixes) {
        if (ts.suffixTokens.empty()) continue;
        writer.addTypeSuffix(ts.binderName, ts.suffixTokens[0], ts.rhsType, ts.module);
    }

    // Export user-defined trait registrations (#trait directives)
    auto traits = types.getUserDefinedTraits();
    std::sort(traits.begin(), traits.end(), [](ISymbol a, ISymbol b) { return symbolNameLess(a, b); });
    for (const auto& traitName : traits) {
        writer.addTrait(traitName);
    }

    // Export trait-to-type associations for all types with user-defined traits. Both walks
    // below are over hashed maps, so the associations are collected and written in name order.
    struct TraitAssoc { ISymbol name, module, trait; bool isGeneric; };
    std::vector<TraitAssoc> traitAssocs;
    uint64_t bmask = types.builtinTraitMask();
    types.forEachType([&](ISymbol name, ISymbol module, TypeInfo::ConstPointer type) {
        if (!(type->flags & ~bmask)) return;
        // Skip a template's PARAMETERIZED type (`Box<$0>`, the templateTypeInfo
        // used for flag propagation). It picks up a `#addTrait<T>` mark like any
        // other specialization, but a consumer can never name it, so the entry
        // is a guaranteed no-op on every load of the module. The template
        // association carries the information; this would just be dead bytes
        // and a misleading line in the load trace.
        if (type->hasUnresolvedTypeParams()) return;
        // Not what it has by the functions registered: an importer derives that again, when it asks.
        for (const auto& traitName : types.getUserTraitNamesForFlags(type->flags & ~types.derivedTraitsOf(type))) {
            traitAssocs.push_back({name, module, traitName, false});
        }
    });

    // Export `#addTrait<T>` marks on generic TEMPLATES. Distinct from the sweep
    // above: a template is not a TypeInfo, so forEachType never sees it, and
    // exporting only the specializations that happen to exist in THIS module
    // would lose the mark for every specialization a consumer mints later --
    // which is the whole point of marking the template rather than each
    // specialization by hand.
    types.forEachGenericTemplateTrait(
        [&](ISymbol name, ISymbol tmplModule, uint64_t bits) {
            if (!(bits & ~bmask)) return;
            for (const auto& traitName : types.getUserTraitNamesForFlags(bits)) {
                traitAssocs.push_back({name, tmplModule, traitName, true});
            }
        });
    std::sort(traitAssocs.begin(), traitAssocs.end(), [](const TraitAssoc& a, const TraitAssoc& b) {
        if (a.isGeneric != b.isGeneric) return !a.isGeneric;
        if (a.name != b.name) return symbolNameLess(a.name, b.name);
        if (a.module != b.module) return symbolNameLess(a.module, b.module);
        return symbolNameLess(a.trait, b.trait);
    });
    for (const TraitAssoc& t : traitAssocs)
        writer.addTraitAssociation(t.name, t.module, t.trait, t.isGeneric);
}

// Interface phase: the module's exported actors.
void Runtime::exportActorsToWriter(ModuleWriter& writer, TypeChecker& checker,
                                   ISymbol moduleNameSym) {
    const auto& exports = checker.getExports();

    // Export actors
    for (const auto& actorName : sortedByName(exports.actors)) {
        // Look up the actor's own TypeInfo (kind == ACTOR) so the writer
        // can emit a TEK_ACTOR type entry alongside the function entry.
        // Without that, importers can't resolve actor<actorName> and
        // spawn() in the importer fails type-checking.
        auto actorType = types.get(actorName, moduleNameSym);   // this module's own actor
        if (actorType && actorType->kind != TypeInfo::Kind::ACTOR) {
            actorType = nullptr;
        }
        for (auto* info : callables.getOverloads(actorName)) {
            if (info->module != moduleNameSym) continue;   // another module's same-named callable
            std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> params;
            for (size_t i = 1; i < info->signature.size(); ++i) {
                if (info->signature[i] != types.builtins().t_void) {
                    params.push_back({ISymbol(), info->signature[i]});
                }
            }
            writer.addExportedActor(actorName, actorType, params, /*flags=*/0);
        }
    }
}

// Interface phase: the module's dependency records (imported modules and their hashes).
void Runtime::exportDependenciesToWriter(ModuleWriter& writer, const IR& ir, TypeChecker& checker) {
    // Record module dependencies (imported modules) with compilation-time offsets. By MODULE
    // name, once each: the import map is keyed by the name a module was imported AS, so an
    // alias (`import math as m`) is a key the store does not know, and a module imported
    // under an alias and its own name has two keys. In name order: the import map is hashed,
    // and addDependency interns each name into the interface partition.
    // Plus every module whose code ran at compile time, in the check's evals
    // (TypeChecker::comptimeRanModules), in this IR's build (IR::comptimeRanModules) or as an
    // #on_register handler (hookRanModules_), imported or reached only through an import's code:
    // their source hashes gate this image as well.
    FlatSet<ISymbol> depModules;
    for (const auto& [importedAs, modInfo] : checker.getImportedModules())
        depModules.insert(modInfo.originalName);
    FlatSet<ISymbol> ran = checker.comptimeRanModules();
    ran.insert(ir.comptimeRanModules.begin(), ir.comptimeRanModules.end());
    ran.insert(hookRanModules_.begin(), hookRanModules_.end());
    depModules.insert(ran.begin(), ran.end());
    for (ISymbol modKey : sortedByName(depModules)) {
        // Dependency-record hashes. A dep is published/consumed/recorded on DIFFERENT worker
        // threads, so the thread_local getInterfaceHash of the loading thread isn't
        // visible here -- read the dep's sourceHash + interfaceHash from its interface bytes in the
        // SHARED published store instead (readiness guarantees every dep is published before its
        // dependent records it).
        uint64_t depSrcHash = 0, depIfaceHash = 0, depFactsHash = 0;
        if (!ModuleLoader::getPublishedDepHashes(modKey, depSrcHash, depIfaceHash, depFactsHash)) {
            throw std::runtime_error("Cannot get published interface for dependency '" +
                std::string(modKey.c_str()) + "'");
        }
        writer.addDependency(modKey, depSrcHash, depIfaceHash, depFactsHash, ran.count(modKey) != 0);
    }
}

// Interface phase: the module's exported globals (including thread-locals).
void Runtime::exportGlobalsToWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker) {
    const auto& exports = checker.getExports();

    // Export globals. A threadlocal lives in a different segment, so it is
    // looked up separately -- but it is exported through the same entry, with
    // the flag telling the consumer which block resolves it.
    // The runtime initializer comes from the module's OWN copy (empty module), not a
    // dependency's same-named one. It is front-end product (IRGen clones the decl's
    // init), so the interface-only publish serializes the same blob as the pmod.
    // None for a global converted from a constant literal's bytes (GlobalVariable::initFromData).
    auto ownInitNode = [&](ISymbol globalName) -> const Node* {
        for (const auto& v : ir.globals.variables)
            if (v.name == globalName && v.module.empty())
                return v.initFromData ? nullptr : v.initNode.get();
        return nullptr;
    };
    for (const auto& globalName : sortedByName(exports.globals)) {
        if (const auto* globalVar = ir.globals.find(globalName)) {
            const auto named = ir.ctx.namedConstantIn(ir.ctx.compileUnit, globalName);
            writer.addExportedGlobal(globalName, globalVar->type,
                                     globalVar->isConst,
                                     globalVar->externInitName,
                                     /*isThreadlocal=*/false,
                                     ownInitNode(globalName),
                                     named ? &named->value : nullptr);
        } else if (const auto* tlsVar = ir.tlsGlobals.find(globalName)) {
            writer.addExportedGlobal(globalName, tlsVar->type,
                                     /*isConst=*/false,
                                     tlsVar->externInitName,
                                     /*isThreadlocal=*/true,
                                     /*initNode=*/nullptr,
                                     /*constValue=*/nullptr);
        }
    }
}

// Interface phase: extern function declarations and the macro-kernel quote templates.
void Runtime::exportExternsToWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker) {
    const auto& exports = checker.getExports();

    // Export extern function declarations
    for (const auto* externInfo : callables.getAllExternFuncs()) {
        std::vector<TypeInfo::ConstPointer> paramTypes;
        if (externInfo->type && types.isCallable(externInfo->type)) {
            for (size_t i = 1; i < externInfo->type->fields.types.size(); i++) {
                paramTypes.push_back(externInfo->type->fields.types[i]);
            }
        }
        // Every extern the compile saw is carried, the imports' among them, and one of those may
        // share its name with one of this module's.
        const auto& homes = externInfo->heldBy;
        uint8_t flags = 0;
        if (std::find(homes.begin(), homes.end(), ctx.compileUnit) != homes.end()) {
            flags = EXTERN_FLAG_DECLARED;
            if (exports.externs.count(externInfo->name)) flags |= EXTERN_FLAG_EXPORTED;
        }
        writer.addExternFunction(externInfo->name, externInfo->symbolName,
                                 ISymbol::intern(externInfo->libraryPath.c_str()),
                                 externInfo->type ? externInfo->type->fields.types[0] : nullptr,
                                 paramTypes, externInfo->isVariadic, flags);
    }

    // Macro-kernel quote templates (SECTION_TEMPLATES) -- serialize their bodies
    // here in the INTERFACE phase so referenced strings get stable interface-
    // partition IDs (else the blob's embedded IDs diverge between the interface-
    // only publish and the full pmod). Pipeline-invariant front-end product.
    for (const auto& body : ir.templateBodies) {
        writer.addTemplateBody(body.get());
    }
}

// Populate a ModuleWriter with the module's INTERFACE (exports, generic
// templates, dependencies, globals, externs) from the front-end outputs. Shared
// by the on-disk backend serialize (finishModuleBackend) and the interface-only
// publish (publishModuleInterface) so there is exactly ONE interface-emit path:
// the published bytes and the final pmod's interface sections are byte-identical
// by construction. Does NOT setIR -- the caller adds IR for a full pmod, or
// omits it to emit interface-only bytes.
void Runtime::populateModuleWriter(ModuleWriter& writer, IR& ir, TypeChecker& checker,
                                   ISymbol moduleNameSym, uint64_t srcHash) {
    writer.setModuleName(moduleNameSym);
    writer.setSourceHash(srcHash);
    writer.setBuiltinTraitMask(types.builtinTraitMask());
    // Let writeTemplateGlobals emit the module-own globals even on the interface-
    // only publish (which does NOT setIR). ir.globals is fully built during IRGen
    // and never mutated by the backend, so reading it here is race-free. Without
    // this the published interface omits SECTION_TEMPLATE_GLOBALS and a consumer
    // cannot resolve a module-private const referenced inside an imported generic.
    writer.setIRForTemplateGlobals(&ir);

    // Iterate exports in a CANONICAL (name-sorted) order, not the SymbolSet's
    // hash order. The hash order follows each ISymbol's global intern index,
    // which depends on the build context (how many strings were interned before
    // this module compiled) -- so hash-order iteration assigns the pmod's string/
    // type table IDs differently per build, making the serialized bytes (and any
    // hash over them) context-dependent. Sorting by name makes the string/type
    // table assignment -- and thus the whole pmod -- a reproducible function of
    // the source, independent of build context, which also makes pmods
    // reproducible. Every loop in the phases below
    // that interns from a hashed container goes through sortedByName / symbolNameLess for
    // that reason.
    exportFunctionsToWriter(writer, ir, checker, moduleNameSym);
    exportStructsToWriter(writer, ir, checker, moduleNameSym);
    exportGenericsToWriter(writer, checker, moduleNameSym);
    exportConcreteInlinesToWriter(writer, checker, moduleNameSym);
    exportRegistrationsToWriter(writer);
    exportActorsToWriter(writer, checker, moduleNameSym);
    exportDependenciesToWriter(writer, ir, checker);
    exportGlobalsToWriter(writer, ir, checker);
    exportExternsToWriter(writer, ir, checker);

    // Freeze the interface string/type partition HERE -- the exports + the
    // recursive addType closure are all interned. This must happen before the
    // caller's setIR (which interns INTERNAL IR symbols); see beginInternalPhase.
    // The interface-only publish (no setIR) freezes at the same point, so both
    // produce the same interface partition -> byte-identical interface (3c).
    writer.beginInternalPhase();
}

// Early-interface publish: serialize the module's INTERFACE to a byte
// buffer straight from the front-end outputs -- no IR, no backend. Uses the same
// populateModuleWriter + ModuleWriter path as the on-disk pmod, so the bytes are
// interface-only yet deserialize (via openFromBuffer, the identical reader path)
// to the same ModuleInterface as the eventual full pmod. Lets a dependent's
// front-end start as soon as this module's front-end finishes, before its backend
// runs. Reconciled by construction: interface bytes are a pure function of source.
// Everything about a module's own globals that its published bytes carry (layout, flags, types,
// initial bytes), so a change between the front-end publish and the pmod write is detectable.
static uint64_t ownGlobalsDigest(const IR& ir) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    };
    auto mixSegment = [&](const GlobalDataSegment& seg) {
        mix(&seg.totalSize, sizeof(seg.totalSize));
        for (const auto& gv : seg.variables) {
            if (!gv.module.empty()) continue;
            mix(gv.name.c_str(), std::strlen(gv.name.c_str()));
            mix(&gv.offset, sizeof(gv.offset));
            mix(&gv.size, sizeof(gv.size));
            mix(&gv.type, sizeof(gv.type));
            mix(&gv.isConst, sizeof(gv.isConst));
            mix(gv.externInitName.c_str(), std::strlen(gv.externInitName.c_str()));
        }
        mix(seg.initialData.data(), seg.initialData.size());
    };
    mixSegment(ir.globals);
    mixSegment(ir.tlsGlobals);
    return h;
}

std::vector<uint8_t> Runtime::publishModuleInterface(ModuleCompileState& st) {
    PROFILE("Publish::moduleInterface");
    st.publishedGlobalsDigest = ownGlobalsDigest(*st.ir);
    ModuleWriter writer;
    populateModuleWriter(writer, *st.ir, *st.checker, st.moduleNameSym, st.srcHash);
    // Deliberately NO setIR -> the RODATA/DATA/IR/INTERNAL_META sections stay
    // empty and the buffer is interface-only. (Macro-kernel quote templates ARE
    // interface, but populateModuleWriter already serialized them via
    // addTemplateBody, so they're present in the interface-only bytes too.)
    std::vector<uint8_t> bytes;
    if (!writer.writeToBuffer(bytes)) {
        throw std::runtime_error("publishModuleInterface: writeToBuffer failed: " +
                                 writer.getError());
    }
    return bytes;
}

// A module compile's imports, compiled and loaded by the parallel-first driver before the parser
// runs, as for a program (Runtime::run). The parser loads nothing itself, so without this the first
// name the preamble resolves -- `PLATFORM` in a `#from #if` -- finds no imported interface for the
// modules it can see. Read in text mode, as compileModuleFrontEnd reads it.
static std::string moduleSourceText(const std::filesystem::path& source) {
    std::string text;
    if (!readWholeFile(source, /*textMode=*/true, text))
        throw std::runtime_error("cannot open module source " + source.string());
    return text;
}

static void precompileModuleImports(Runtime& rt, const std::filesystem::path& source) {
    rt.precompileImports(moduleSourceText(source));
}

bool compileModuleFile(const std::filesystem::path& source, const std::filesystem::path& pmod,
                       OptLevel level, const std::filesystem::path& archive, bool preempt,
                       AotLibraryManifest* library) {
    if (preempt && archive.empty())
        throw std::runtime_error("compileModuleFile: --preempt adds charging versions to a static "
                                 "library; it needs --aot-static");
    ModuleLoader::clear();

    // This module's imports build store entries. Declared before `rt` so it closes after it.
    CompileSession session;
    Runtime rt;
    rt.sourcePath = std::filesystem::absolute(source);
    rt.addModuleSearchPath(rt.sourcePath.parent_path());
    rt.aotStaticOutput = archive;
    rt.aotPreempt = preempt;

    // Standalone module compile: front-end then the synchronous backend
    // (finishModuleBackend == runPipeline + serialize). setOptLevel so this
    // module's own imports recompile at the requested level. No publish/store --
    // a lone module has no concurrent dependents, so it never goes through the
    // cross-module scheduler's flood/publish/drain decomposition. Its IMPORTS do.
    ModuleLoader::setOptLevel(static_cast<int>(level));
    precompileModuleImports(rt, source);
    if (!rt.runFrontEnd(pmod, level) || !rt.finishModuleBackend(*rt.compileState())) return false;
    if (library) *library = rt.aotLibrary;
    return true;
}

// A pmod as this process saw it: its path, size and age (or that it is absent), so the
// actor-reach-debug lines of concurrent processes sharing one cache file can be lined up.
static std::string describePmodFile(const std::filesystem::path& pmod) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(pmod, ec);
    if (ec) return pmod.string() + " (absent: " + ec.message() + ")";
    const auto written = std::filesystem::last_write_time(pmod, ec);
    if (ec) return pmod.string() + " (" + std::to_string(size) + " bytes, no time: " + ec.message() + ")";
    const auto ageMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::filesystem::file_time_type::clock::now() - written).count();
    return pmod.string() + " (" + std::to_string(size) + " bytes, written " + std::to_string(ageMs) + " ms ago)";
}

// One module's charging build, between its two phases (Runtime::demandCharging). Owned by
// ChargingBuilt::jobs; the pool tasks running its phases hold it too.
struct ChargingJob {
    ISymbol module;
    std::filesystem::path source;
    std::filesystem::path pmod;           // its cache file
    OptLevel level = OptLevel::O0;
    std::chrono::steady_clock::time_point started;
    bool cached = false;                  // phase one found the cache fresh: phase two loads it
    std::string notLoaded;                // why the cache was not used, for the trace
    std::unique_ptr<Runtime> crt;         // the build's own compile, from its front end to its back end
    ChargingRecord record;
    // Phase two starts at 0: one for each callee build whose phase two has not finished, and one
    // for this build's own phase one. Under ChargingBuilt::mutex, as are the two below.
    int waitingOn = 1;
    std::vector<std::shared_ptr<ChargingJob>> dependents;   // builds waiting for this one
    bool done = false;
};

// actor-reach-debug: one line per build, with the cache file as it stands after: a load names the
// file it read, a build the one it wrote and why the cached one was not used.
static void chargingBuildTrace(const ChargingJob& job, const std::string& how, size_t versions) {
    if (!actorChargeTraceOn()) return;
    actorChargeTrace("[ACTOR-CHARGE] charging build of '%s' %s: %zu versions, %lld ms; %s", job.module.c_str(),
                     how.c_str(), versions,
                     (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - job.started).count(),
                     describePmodFile(job.pmod).c_str());
}

void Runtime::buildActorCharging(ISymbol module, ChargingBuilt& built) {
    demandCharging(module, built);
    awaitCharging(built);
}

// NEVER THROWS: an error is kept for awaitCharging, which rethrows it once every build has
// stopped. A throw here would unwind past builds still running against `built` and this Runtime.
void Runtime::demandCharging(ISymbol module, ChargingBuilt& built) {
    std::lock_guard<std::mutex> lk(built.mutex);
    if (!built.searchPathsTaken) {
        built.searchPaths = ModuleLoader::searchPaths();
        built.searchPathsTaken = true;
    }
    try {
        demandChargingLocked(module, built, nullptr);
    } catch (...) {
        if (!built.failure) built.failure = std::current_exception();
    }
}

void Runtime::awaitCharging(ChargingBuilt& built) {
    PROFILE("Backend::awaitActorBuilds");
    WorkStealingPool::instance().helpUntil(
        [&built] { return built.pending.load(std::memory_order_acquire) == 0; });
    std::exception_ptr failure;
    std::vector<ISymbol> libraries;
    {
        std::lock_guard<std::mutex> lk(built.mutex);
        failure = built.failure;
        libraries.swap(built.librariesToRegister);
    }
    if (failure) std::rethrow_exception(failure);
    for (ISymbol library : libraries) registerChargingLibrary(library);
}

// Callables for what only a static library's archive has, with the facts its compile recorded,
// exactly as importDependency registers the module's own. On the awaiting thread: this Runtime's
// registry has no lock.
void Runtime::registerChargingLibrary(ISymbol module) {
    const AotLibraryManifest& lib = *ctx.importedInterface(module)->staticLibrary;
    for (const AotLibraryManifest::Owned& o : lib.charging.owned) {
        const CallableInfo* plain = callables.resolveCallName(plainOfChargingName(ISymbol::intern(o.name)));
        if (!plain)
            throw std::runtime_error("actor charging: static library '" + std::string(module.c_str()) +
                                     "' has a charging version '" + o.name + "' of nothing it exports");
        CallableInfo* ci = chargingCallable(callables, plain);
        ci->inStaticLibrary = true;
        ci->libraryMaySuspend = o.maySuspend;
        ci->libraryMaySuspendInActor = o.maySuspendInActor;
    }
    ctx.chargingLibraries.insert(module);
}

// Drains `built` on any way out of a scope that demanded builds, a throw included: the builds hold
// `built` and the Runtime that demanded them, so neither may die while one runs.
ChargingDrain::~ChargingDrain() {
    if (built.pending.load(std::memory_order_acquire) == 0) return;
    WorkStealingPool::instance().helpUntil(
        [this] { return built.pending.load(std::memory_order_acquire) == 0; });
}

// A phase runs with the demanding thread's search paths, put back when it ends.
//
// THIS THREAD'S DEFAULTS FIRST. A thread gets its default paths (PHORM_MODULES_PATH: std) once,
// at its first Runtime (ensureDefaultSearchPaths, a thread_local flag). A pool thread whose first
// Runtime was a phase's charging build added them to the list swapped IN, then got its own list
// back without them and the flag set: every later module compile on that thread failed "Cannot
// find module 'std'" (conphorm, intermittently, by which thread ran a charging build first).
static std::vector<std::filesystem::path> installChargingSearchPaths(const ChargingBuilt& built) {
    Runtime::ensureDefaultSearchPaths();
    return ModuleLoader::swapSearchPaths(built.searchPaths);
}
struct ChargingSearchPaths {
    std::vector<std::filesystem::path> saved;
    explicit ChargingSearchPaths(const ChargingBuilt& built)
        : saved(installChargingSearchPaths(built)) {}
    ~ChargingSearchPaths() { ModuleLoader::swapSearchPaths(std::move(saved)); }
    ChargingSearchPaths(const ChargingSearchPaths&) = delete;
    ChargingSearchPaths& operator=(const ChargingSearchPaths&) = delete;
};

void Runtime::chargingJobDone(ChargingJob& job, ChargingBuilt& built) {
    job.done = true;
    for (const std::shared_ptr<ChargingJob>& dependent : job.dependents)
        if (--dependent->waitingOn == 0)
            WorkStealingPool::instance().spawn([this, dependent, &built] { chargingPhaseTwo(dependent, built); });
    job.dependents.clear();
    // Last: a waiter reading 0 finds every build finished, its dependents started before it.
    built.pending.fetch_sub(1, std::memory_order_acq_rel);
}

void Runtime::demandChargingLocked(ISymbol module, ChargingBuilt& built,
                                   const std::shared_ptr<ChargingJob>& dependent) {
    auto running = built.jobs.find(module);
    if (running != built.jobs.end()) {
        if (dependent && !running->second->done) {
            running->second->dependents.push_back(dependent);
            ++dependent->waitingOn;
        }
        return;
    }
    if (built.versions.count(module)) return;   // a static library's, recorded at its demand

    // A static library's charging versions are in its archive, or nowhere: built without
    // --preempt, its code cannot charge, and that is refused rather than left to hold a worker.
    // Read here, under the lock: it registers callables in this (the program's) registry.
    if (ctx.isStaticLibrary(module)) {
        const AotLibraryManifest& lib = *ctx.importedInterface(module)->staticLibrary;
        if (!lib.hasCharging)
            throw std::runtime_error(std::string("actor charging: actor code calls into static library '") +
                                     module.c_str() + "', which was built without its charging versions; "
                                     "rebuild it with phorm --aot-static --preempt");
        for (const std::string& callee : lib.charging.calledModules)
            demandChargingLocked(ISymbol::intern(callee), built, nullptr);
        FlatSet<ISymbol>& versions = built.versions[module];
        for (const std::string& name : lib.charging.versions) versions.insert(ISymbol::intern(name));
        actorChargeTrace("[ACTOR-CHARGE] charging build of '%s' from its static library: %zu versions",
                         module.c_str(), versions.size());
        if (lib.charging.callsIndirect) built.callsIndirect = true;
        // Its callables are registered by the awaiting thread (registerChargingLibrary): this may
        // be a pool thread, and this Runtime's registry has no lock.
        built.librariesToRegister.push_back(module);
        return;
    }

    // The module this compile built under that name, not a fresh lookup: its importers looked it up
    // from their own directories, which the program's directory need not be.
    const std::filesystem::path source = ModuleLoader::resolvedSource(module);
    if (source.empty())
        throw std::runtime_error(std::string("actor charging: actor code calls into module '") +
                                 module.c_str() + "', which this compile resolved to no source to "
                                 "build its charging versions from");
    // Its charging versions are built from the text the rest of this compile built it from.
    ModuleLoader::requireSourceAsRead(module, source);
    auto job = std::make_shared<ChargingJob>();
    job->module = module;
    job->source = source;
    job->started = std::chrono::steady_clock::now();
    // One opt level per process: the one this program's modules were compiled at.
    job->level = static_cast<OptLevel>(ModuleLoader::getOptLevel());
    // Cached beside the module's own pmod, and fresh by the same rule: this compiler, this source,
    // and the interfaces its imports had when it was built.
    job->pmod = chargingPmodPath(
        ModuleLoader::pmodPathFor(source, std::string(module.c_str()), static_cast<int>(job->level)));
    built.jobs[module] = job;
    built.pending.fetch_add(1, std::memory_order_acq_rel);
    if (dependent) {
        job->dependents.push_back(dependent);
        ++dependent->waitingOn;
    }
    // High priority: a build's front end is on the path every build that calls into it waits for.
    WorkStealingPool::instance().spawnHP([this, job, &built] { chargingPhaseOne(job, built); });
}

// Phase one: the cache's record, or the front end; either names the modules this build's versions
// call, whose builds are demanded with this one waiting for them. Runs on any pool thread, and
// waits for nothing.
void Runtime::chargingPhaseOne(const std::shared_ptr<ChargingJob>& job, ChargingBuilt& built) {
    ChargingSearchPaths paths(built);
    std::vector<ISymbol> callees;
    try {
        bool failed;
        {
            std::lock_guard<std::mutex> lk(built.mutex);
            failed = static_cast<bool>(built.failure);
        }
        if (!failed) {
            std::vector<ISymbol> imports;
            for (ISymbol dep : ModuleLoader::scanSourceImports(job->source))
                if (!ModuleLoader::findSource(dep, job->source).empty()) imports.push_back(dep);
            std::vector<uint8_t> recordBytes;
            const bool fresh = ModuleLoader::isPmodFresh(job->pmod, job->source, &job->notLoaded) &&
                               ModuleLoader::recordedDepsCurrent(job->pmod, imports, &job->notLoaded);
            job->cached = fresh && ModuleReader::readSection(job->pmod, SECTION_ACTOR_CHARGING, recordBytes);
            if (fresh && !job->cached) job->notLoaded = "no charging record section";
            if (job->cached) {
                std::string error;
                if (!readChargingRecord(recordBytes.data(), recordBytes.size(), job->record, error))
                    throw std::runtime_error("actor charging: " + job->pmod.string() + ": " + error);
                for (const std::string& callee : job->record.calledModules) callees.push_back(ISymbol::intern(callee));
            } else {
                job->crt = chargingFrontEnd(job->module, job->source, job->pmod, job->level, callees);
            }
        }
        std::lock_guard<std::mutex> lk(built.mutex);
        for (ISymbol callee : callees) {
            demandChargingLocked(callee, built, job);
            if (!job->cached) job->record.calledModules.push_back(callee.c_str());
        }
    } catch (...) {
        std::lock_guard<std::mutex> lk(built.mutex);
        if (!built.failure) built.failure = std::current_exception();
    }
    std::lock_guard<std::mutex> lk(built.mutex);
    if (--job->waitingOn == 0)
        WorkStealingPool::instance().spawn([this, job, &built] { chargingPhaseTwo(job, built); });
}

// Phase two, once every callee build has finished: the cache's image published, or the versions
// made, pipelined and written. After a failure anywhere it only finishes the job, so the count the
// demanding thread waits on still reaches zero.
void Runtime::chargingPhaseTwo(const std::shared_ptr<ChargingJob>& job, ChargingBuilt& built) {
    ChargingSearchPaths paths(built);
    try {
        bool failed;
        {
            std::lock_guard<std::mutex> lk(built.mutex);
            failed = static_cast<bool>(built.failure);
        }
        if (failed) {
            // Only finished below: a callee's build failed, so this one has nothing to build on.
        } else if (job->cached) {
            if (!ModuleLoader::publishChargingImage(job->module, job->pmod))
                throw std::runtime_error("actor charging: cannot load " + job->pmod.string());
            size_t count;
            {
                std::lock_guard<std::mutex> lk(built.mutex);
                FlatSet<ISymbol>& versions = built.versions[job->module];
                for (const std::string& name : job->record.versions) versions.insert(ISymbol::intern(name));
                if (job->record.callsIndirect) built.callsIndirect = true;
                count = versions.size();
            }
            chargingBuildTrace(*job, "loaded", count);
        } else {
            Runtime& crt = *job->crt;
            chargingBackEnd(crt, job->module, job->level, built, job->record);
            // Its readers only make sure each callee's build exists; sorted, so the file is reproducible.
            std::sort(job->record.calledModules.begin(), job->record.calledModules.end());
            IR& ir = *crt.compileState()->ir;
            for (const auto& f : ir.functions)
                if (f && !f->imported && isChargingName(f->name))
                    ModuleLoader::maybePublishSpec(job->module, ir, f.get(), SpecSite::ChargingBuild);
            crt.chargingRecord = &job->record;
            // The pmod is the next run's cache. A failed write (reported by serializeModule) leaves this
            // compile whole -- its charging versions are published above -- as a module's failed write
            // does (onModuleBackendComplete). The usual cause is another process publishing the same
            // pmod: on Windows a rename over a file someone holds open is refused.
            crt.serializeModule(*crt.compileState());
            chargingBuildTrace(*job, "built (cache not used: " + job->notLoaded + ")", job->record.versions.size());
        }
    } catch (...) {
        std::lock_guard<std::mutex> lk(built.mutex);
        if (!built.failure) built.failure = std::current_exception();
    }
    job->crt.reset();   // its compile's memory, not held until the program's link ends
    std::lock_guard<std::mutex> lk(built.mutex);
    chargingJobDone(*job, built);
}

std::unique_ptr<Runtime> Runtime::chargingFrontEnd(ISymbol module, const std::filesystem::path& source,
                                                   const std::filesystem::path& pmod, OptLevel level,
                                                   std::vector<ISymbol>& callees) {
    auto crt = std::make_unique<Runtime>();
    crt->sourcePath = std::filesystem::absolute(source);
    crt->chargingBuild = true;
    crt->addModuleSearchPath(crt->sourcePath.parent_path());
    // Its imports from the store, NOT compiled: the program's compile has published every one of
    // them (charging is demanded at the program link). A compile here would be a compile inside a
    // pool job, and charging builds run concurrently: two such compiles rebuilding one import each
    // birthed its Runtime, and the second birth destroyed the first's mid-front-end (a gate crash in
    // CallableRegistry::comptimeIntrinsics_). parallel_compile_two_tier.md: nested compiles stay serial.
    crt->importPublishedClosure(moduleSourceText(crt->sourcePath), crt->sourcePath);
    if (!crt->runFrontEnd(pmod, level))
        throw std::runtime_error(std::string("actor charging: module '") + module.c_str() +
                                 "' failed to compile for its charging build (see diagnostics above)");
    // Its imports' backend facts (purity, termination, inert-for-actors), as a module's backend
    // start takes them: every import's tail has run by the program link. Without them the callee
    // modules, the retargets and this build's pipeline read whatever facts happened to arrive
    // with a body. First, because which callee modules need a charging build depends on them.
    ModuleLoader::applyImportedFacts(crt->ctx, module);
    // The modules this one's charging versions call are its imports, so building them first
    // terminates; what each built decides which of these calls can be pointed at a charging version.
    callees = chargingCalleeModules(*crt->compileState()->ir, crt->callables, module);
    return crt;
}

void Runtime::chargingBackEnd(Runtime& crt, ISymbol module, OptLevel level, ChargingBuilt& built,
                              ChargingRecord& record) {
    IR& ir = *crt.compileState()->ir;
    // Every body the charging versions are made from must be here: the specializations the front
    // end recorded get theirs now, not at the facts (computeFunctionFacts) after the renaming.
    crt.compileState()->gen->settleDeferredSpecs(ir);
    // AGAINST A PRIVATE VIEW holding exactly the builds this one waited for (record.calledModules),
    // with no lock held. Two reasons. What a call is pointed at must not depend on scheduling: a
    // call into a module this build did not wait for (a body that appeared after the front end
    // named the callee modules, from settleDeferredSpecs or a generated version) finds no version
    // and stays plain, every time, rather than charging or not as another build happens to have
    // finished. And makeChargingVersions can help the pool (serving a specialization waits on its
    // keyed job), which would run another build's phase, which takes `built.mutex`.
    ChargingBuilt view;
    {
        std::lock_guard<std::mutex> lk(built.mutex);
        for (const std::string& callee : record.calledModules) {
            auto it = built.versions.find(ISymbol::intern(callee));
            if (it != built.versions.end()) view.versions[it->first] = it->second;
        }
    }
    const ChargingVersions charging =
        makeChargingVersions(ir, crt.callables, *crt.compileState()->gen, module, view);
    const bool callsIndirect = charging.callsIndirect || view.callsIndirect;
    {
        std::lock_guard<std::mutex> lk(built.mutex);
        built.versions[module] = view.versions[module];
        if (callsIndirect) built.callsIndirect = true;
    }
    crt.runPipeline(ir, level);
    for (ISymbol name : view.versions[module]) record.versions.push_back(name.c_str());
    std::sort(record.versions.begin(), record.versions.end());   // reproducible
    record.callsIndirect = callsIndirect;
}

std::unique_ptr<Runtime> Runtime::compileChargingVersions(ISymbol module, const std::filesystem::path& source,
                                                          const std::filesystem::path& pmod, OptLevel level,
                                                          ChargingBuilt& built, ChargingRecord& record) {
    ChargingDrain drain(built);   // `built` is the caller's local: no build may outlive it
    std::vector<ISymbol> callees;
    std::unique_ptr<Runtime> crt = chargingFrontEnd(module, source, pmod, level, callees);
    for (ISymbol callee : callees) {
        demandCharging(callee, built);
        record.calledModules.push_back(callee.c_str());
    }
    awaitCharging(built);
    chargingBackEnd(*crt, module, level, built, record);
    // So is the callee list: it came in the order this IR held its functions, which is the order
    // they were generated and served in. Its readers only make sure each one's build exists.
    std::sort(record.calledModules.begin(), record.calledModules.end());
    return crt;
}

bool Runtime::calledFromOutside(const IR& ir, const Function& f) {
    ModuleCompileState* st = compileState();
    if (!st || st->ir.get() != &ir || !st->checker || !f.callable) return false;
    return f.callable->module == st->moduleNameSym && st->checker->getExports().callables.count(f.callable->name) != 0;
}

void Runtime::splitModuleActorFunctions(IR& ir) {
    static const bool on = kActorModuleCharging.asBool();
    ModuleCompileState* st = compileState();
    if (!on || !st || st->ir.get() != &ir) return;
    bool hasActor = false;
    for (const auto& f : ir.functions) hasActor = hasActor || (f && f->isActor() && !f->isPipelined());
    actorChargeTrace("[ACTOR-SPLIT] module=%s ir=%p ownActor=%d", st->moduleNameSym.c_str(), (void*)&ir,
               (int)hasActor);
    if (!hasActor) return;
    const ISymbol module = st->moduleNameSym;
    auto calledFromOutside = [&](const Function& f) { return this->calledFromOutside(ir, f); };
    // Its actor code's calls into another module go to that module's charging version, as a
    // program's do -- a stub here (CallableInfo::chargingStub, read as an opaque external), which
    // the program link resolves (resolveChargingStub) -- unless the callee is inert (rule 1). A
    // specialization served here pipelined gets its charging version generated here, as the
    // program's link step does. Generated versions are actor code with calls of their own: to a
    // fixed point, re-deriving the facts after each round.
    for (;;) {
        splitSharedActorFunctions(ir, callables, *st->gen, calledFromOutside);
        bool generated = false;
        for (size_t i = 0; i < ir.functions.size(); ++i) {
            Function* f = ir.functions[i].get();
            if (!f || !f->actorReachable() || f->isPipelined()) continue;
            forEachChargingCallee(*f, ir.types, [&](const CallableInfo* t, Instruction* call) {
                const char* how = call ? "call" : "drop";
                if (isChargingName(t->mangledName) || callPlainFromActor(t)) return;
                if (t->instantiation) {
                    // A drop takes the version only where this compile can build it: a template
                    // destructor's declaration is the instantiating compile's alone.
                    if (!needsChargingSpecialization(t) || (!call && !st->gen->canBuildChargingVersion(t))) return;
                    CallableInfo* charging = st->gen->chargingVersion(ir, t);
                    actorChargeTrace("[ACTOR-RETARGET] module %s in fn=%s %s %s -> $actor (served spec, generated)",
                                     module.c_str(), f->name.c_str(), how, t->mangledName.c_str());
                    retargetCallee(*f, t, call, charging);
                    generated = generated || !linkedFunction(charging)->isPipelined();
                    return;
                }
                if (t->module == module) return;   // this module's own: the split's business
                // Another module's glue or synthesized ctor: no charging build versions one (it
                // renames none), so a stub would resolve plain; its version is synthesized here.
                if (TypeInfo::ConstPointer lifecycleType = nullptr;
                    IRGen::synthesizedLifecycleBuilder(t, lifecycleType)) {
                    CallableInfo* charging = st->gen->chargingVersion(ir, t);
                    actorChargeTrace("[ACTOR-RETARGET] module %s in fn=%s %s %s -> $actor (lifecycle, synthesized)",
                                     module.c_str(), f->name.c_str(), how, t->mangledName.c_str());
                    retargetCallee(*f, t, call, charging);
                    generated = generated || !linkedFunction(charging)->isPipelined();
                    return;
                }
                CallableInfo* stub = chargingCallable(callables, t);
                stub->chargingStub = true;
                actorChargeTrace("[ACTOR-RETARGET] module %s in fn=%s %s %s -> $actor (stub, resolved at the link)",
                                 module.c_str(), f->name.c_str(), how, t->mangledName.c_str());
                retargetCallee(*f, t, call, stub);
            });
        }
        if (!generated) break;
        rederiveActorFacts(ir, callables);
    }
    // The stubs' may-suspend reading reaches their callers' marking.
    rederiveActorFacts(ir, callables);
}

ChargingBuilt& Runtime::linkCharging() {
    if (!linkCharging_) linkCharging_ = std::make_unique<ChargingBuilt>();
    return *linkCharging_;
}

const Node* Runtime::specializationAstFor(CallableInfo* served) {
    TypeChecker checker(*this, ctx, diag);
    return checker.specializedAstFor(served);
}

bool Runtime::chargingBuildLacks(ISymbol module, ISymbol plainMangled) const {
    if (!linkCharging_) return false;
    auto it = linkCharging_->versions.find(module);
    return it != linkCharging_->versions.end() && it->second.count(plainMangled) == 0;
}

bool Runtime::demandChargingAtLink(ISymbol module) {
    if (!chargingLinkOpen_ || !actorChargingOn() || module.empty() || ctx.isStaticLibrary(module)) return false;
    ChargingBuilt& built = linkCharging();
    {
        // Demanded already: its absent versions are chargingBuildLacks'.
        std::lock_guard<std::mutex> lk(built.mutex);
        if (built.jobs.count(module) || built.versions.count(module)) return false;
    }
    actorChargeTrace("[ACTOR-DEMAND] stub of module=%s met by the program's closure: its charging build",
                     module.c_str());
    buildActorCharging(module, built);
    return true;
}

void Runtime::linkActorChargingVersions(IR& ir) {
    static const bool on = kActorModuleCharging.asBool();
    if (!on) return;
    PROFILE("Backend::linkActorVersions");
    // This compile's own actor code: imported bodies arrive pipelined and are not visited. By index:
    // a specialization's charging version is generated into ir.functions while this walks it.
    auto forEachActorFunction = [&](const auto& visit) {
        for (size_t i = 0; i < ir.functions.size(); ++i) {
            Function* f = ir.functions[i].get();
            if (f && f->actorReachable() && !f->isPipelined()) visit(*f);
        }
    };
    // Each call or drop actor code makes of another module's function or a served specialization.
    auto forEachActorCallee = [&](const auto& visit) {
        forEachActorFunction([&](Function& f) {
            forEachChargingCallee(f, ir.types, [&](const CallableInfo* callee, Instruction* call) {
                visit(f, callee, call);
            });
        });
    };
    // One for the whole link: the stub demand before lazyImportFinalProgram built some already.
    ChargingBuilt& built = linkCharging();
    ChargingDrain drain(built);   // a throw below leaves no build running against this Runtime
    std::vector<const CallableInfo*> linked;
    bool anyGenerated = false;
    // A static library's plain member holds its own actor code, which calls other modules'
    // charging versions wherever a call stands (no-inline keeps `string(char*)` one). Its archive
    // is linked whatever the program does, so those versions are demanded here, as a linked body's
    // stub demands its module's build (IRGen leaves these names to this link).
    std::vector<std::pair<ISymbol, ISymbol>> libraryChargingCalls;   // (library, charging call name)
    for (const auto& [mod, iface] : ctx.importedInterfaces) {
        if (!iface || !iface->staticLibrary) continue;
        for (const std::string& name : iface->staticLibrary->required) {
            const ISymbol callName = ISymbol::intern(name);
            if (!isChargingName(callName)) continue;
            const CallableInfo* plain = callables.resolveCallName(plainOfChargingName(callName));
            if (!plain)
                throw std::runtime_error("actor charging: static library '" + std::string(mod.c_str()) +
                                         "' calls '" + name + "', whose plain function names no callable here");
            demandCharging(plain->module, built);
            libraryChargingCalls.push_back({mod, callName});
        }
    }
    awaitCharging(built);
    std::sort(libraryChargingCalls.begin(), libraryChargingCalls.end(),
              [](const auto& a, const auto& b) {
                  return std::strcmp(a.first.c_str(), b.first.c_str()) < 0 ||
                         (a.first == b.first && std::strcmp(a.second.c_str(), b.second.c_str()) < 0);
              });
    // Charging versions generated into this program -- of its own functions that other code shares,
    // and of specializations served here already pipelined -- are actor code with calls of their
    // own: to a fixed point, re-deriving reachability after each round.
    for (;;) {
        bool generated = false;
        // This program's own functions that actor code and other code share: actor code calls a
        // charging version and the plain body stays uncharged for the rest.
        if (splitSharedActorFunctions(ir, callables, *programGen_,
                                      [&](const Function& f) { return calledFromOutside(ir, f); }))
            anyGenerated = true;

        forEachActorFunction([&](Function& f) {
            if (markActorDispatch(f)) built.callsIndirect = true;
        });
        // Every callee module's build demanded, then all awaited: they run in parallel.
        forEachActorCallee([&](Function&, const CallableInfo* callee, Instruction*) {
            demandCharging(callee->module, built);
        });
        awaitCharging(built);
        forEachActorCallee([&](Function& f, const CallableInfo* callee, Instruction* call) {
            const char* how = call ? "call" : "drop";
            if (actorChargeTraceOn()) {
                const Function* body = linkedFunction(callee);
                actorChargeTrace("[ACTOR-LINK] %s %s -> %s calleePipelined=%d calleeImported=%d "
                           "instantiation=%d wouldCharge=%d", how, callee->mangledName.c_str(),
                           hasChargingVersion(built, callee)       ? "$actor (charging build)"
                           : needsChargingSpecialization(callee) ? "$actor (served spec, generated)"
                                                                 : "plain",
                           body ? (int)body->isPipelined() : -1, body ? (int)body->imported : -1,
                           (int)callee->instantiation, body ? (int)reductionCostWouldCharge(*body) : -1);
            }
            if (callPlainFromActor(callee)) {
                // Rule 1: inert, so its charging version could not differ: it stays plain.
                actorChargeTrace("[ACTOR-LINK] %s %s stays plain why=inert-for-actors", how,
                                 callee->mangledName.c_str());
            } else if (hasChargingVersion(built, callee)) {
                CallableInfo* charging = chargingCallable(callables, callee);
                charging->chargingStub = true;   // another module's: what a link-resolved stub would be
                retargetCallee(f, callee, call, charging);
                linked.push_back(charging);
            } else if (needsChargingSpecialization(callee) && (call || programGen_->canBuildChargingVersion(callee))) {
                // (A drop takes the version only where this compile can build it: a template
                // destructor's declaration is the instantiating compile's alone.)
                CallableInfo* charging = programGen_->chargingVersion(ir, callee);
                retargetCallee(f, callee, call, charging);
                anyGenerated = true;
                generated = generated || !linkedFunction(charging)->isPipelined();
            }
        });
        if (!generated) break;
        rederiveActorFacts(ir, callables);
    }
    if (built.versions.empty() && !built.callsIndirect && !anyGenerated && libraryChargingCalls.empty()) return;
    // Serves the charging bodies and, through their calls, the rest of the charging closure.
    programGen_->lazyImportFinalProgram(ir);
    // An indirect call in actor code may reach any address-taken function, through a pointer that
    // holds the plain id: link each one's charging version for FLAG_ACTOR_DISPATCH to map to. The
    // bodies served take more addresses, so to a fixed point. Only while a LINKED body makes such a
    // call (linksActorDispatch), not because some build that ran holds one (built.callsIndirect: a
    // build is demanded for one version and may hold an indirect call in another this program never
    // links). An inert target (rule 1, as for a direct call) keeps no version: its version could not
    // differ, and a dispatch with none calls the plain function.
    while (linksActorDispatch(ir, callables)) {
        std::vector<const CallableInfo*> roots;
        const std::vector<const CallableInfo*> takenNow = addressTakenCallables(ir, callables);
        auto wanted = [](const CallableInfo* taken) {
            return !taken->actorCharging && chargingCandidate(taken) && !callPlainFromActor(taken);
        };
        // Their modules' builds demanded together, then awaited: they run in parallel.
        for (const CallableInfo* taken : takenNow)
            if (wanted(taken)) demandCharging(taken->module, built);
        awaitCharging(built);
        for (const CallableInfo* taken : takenNow) {
            if (!wanted(taken)) continue;
            if (!hasChargingVersion(built, taken)) continue;
            CallableInfo* plain = callables.get(taken->mangledName, taken->module);
            if (plain != taken)
                throw std::runtime_error(std::string("actor charging: address-taken '") +
                                         qualifiedCallName(taken).c_str() +
                                         "' is not this program's callable");
            plain->actorCharging = chargingCallable(callables, taken);
            roots.push_back(plain->actorCharging);
            linked.push_back(plain->actorCharging);
        }
        if (roots.empty()) break;
        programGen_->lazyImportRoots(ir, roots);
    }
    // A static library's charging member calls what it does not own -- other modules' functions
    // and charging versions -- and the image defines them, so they are roots here; so are the
    // charging versions its plain member's actor code calls (libraryChargingCalls).
    {
        std::vector<const CallableInfo*> roots;
        auto root = [&](ISymbol lib, ISymbol callName) {
            const CallableInfo* ci = nullptr;
            if (isChargingName(callName)) {
                if (const CallableInfo* plain = callables.resolveCallName(plainOfChargingName(callName)))
                    ci = chargingCallable(callables, plain);
            } else {
                ci = callables.resolveCallName(callName);
            }
            if (!ci)
                throw std::runtime_error("actor charging: static library '" + std::string(lib.c_str()) +
                                         "' calls '" + callName.c_str() + "', which names no callable here");
            roots.push_back(ci);
            linked.push_back(ci);
        };
        for (ISymbol lib : ctx.chargingLibraries)
            for (const std::string& name : ctx.importedInterface(lib)->staticLibrary->charging.required)
                root(lib, ISymbol::intern(name));
        for (const auto& [lib, callName] : libraryChargingCalls) root(lib, callName);
        if (!roots.empty()) programGen_->lazyImportRoots(ir, roots);
    }
    // Served, or the archive's (a static library's charging versions).
    for (const CallableInfo* ci : linked)
        if (!isLinked(ci))
            throw std::runtime_error(std::string("actor charging: '") + qualifiedCallName(ci).c_str() +
                                     "' was built but not served");
    // A charging version yields, so its callers' drop elaboration must see a suspend point; and
    // calls moved off plain bodies, so reachability is derived again rather than added to.
    rederiveActorFacts(ir, callables);
}

bool Runtime::finishModuleBackend(ModuleCompileState& st) {
    // Re-establish the front-end's outputs as local names. The pipeline half
    // needs only these; the serialize half's locals live in serializeModule.
    IR& ir = *st.ir;
    OptLevel level = st.level;

    // Its imports' final facts, as the parallel compiler gives them to a module it compiles: they
    // were all compiled or loaded before its front end ran.
    ModuleLoader::applyImportedFacts(ctx, st.moduleNameSym);

    // Pipeline everything at the requested opt level so the pmod is uniformly
    // post-pipeline. The output filename's opt-level prefix records which
    // level was used; the loader picks the matching pmod and skips its own
    // pipeline pass over imported functions. Per-function backend timing is
    // recorded inside the flood (pipelineOneFunctionTimed -> compile_timing).
    {
        PROFILE("Compile::CFGPipeline");
        runPipeline(ir, level);
    }
    if (!aotStaticOutput.empty()) {
        // --preempt: the charging versions too, compiled from the same source, the modules they
        // call built first, archived as the library's second member.
        ChargingBuilt built;
        ChargingRecord record;
        std::unique_ptr<Runtime> charging;
        if (aotPreempt)
            charging = compileChargingVersions(st.moduleNameSym, sourcePath,
                                               chargingPmodPath(st.outputPath), level, built, record);
        aotLibrary = writeAotLibrary(ir, charging ? charging->compileState()->ir.get() : nullptr,
                                     st.moduleNameSym, aotStaticOutput);
        if (charging) {
            aotLibrary.charging.versions = record.versions;
            aotLibrary.charging.calledModules = record.calledModules;
            aotLibrary.charging.callsIndirect = record.callsIndirect;
        }
    }

    return serializeModule(st);
}

// Serialize a pipelined module to its .pmod and fold its per-stage timings into
// the process-wide buckets (see phorm_runtime.h). The final backend continuation
// after runPipeline; split out so the cross-module scheduler can run it as a
// per-module continuation once the module's per-function jobs drain.
bool Runtime::serializeModule(ModuleCompileState& st) {
    PROFILE("Serialize::module");
    IR& ir = *st.ir;
    TypeChecker& checker = *st.checker;
    ISymbol moduleNameSym = st.moduleNameSym;
    uint64_t srcHash = st.srcHash;
    const std::filesystem::path& outputPath = st.outputPath;

    if (st.publishedGlobalsDigest && *st.publishedGlobalsDigest != ownGlobalsDigest(ir))
        throw std::runtime_error(std::string("serializeModule: module '") + moduleNameSym.c_str()
            + "' changed its own globals after publishing its interface; dependents already built"
              " their copy of its global block from the published bytes");

    // Serialize (ModuleWriter populate + write-to-disk). Everything from here
    // to writer.write() is the export-collection + binary-emit stage.
    PROFILE("Compile::Serialize");

    // Populate module writer (shared with the interface-only publish path so
    // there is ONE interface-emit path -- see populateModuleWriter).
    ModuleWriter writer;
    populateModuleWriter(writer, ir, checker, moduleNameSym, srcHash);

    // Laid out canonically before it is written -- and so before anything links it from here
    // on -- unless a static library's code was already linked against the layout as it is.
    if (aotStaticOutput.empty()) canonicalizeRodata(ir);
    writer.setIR(ir);
    if (!aotStaticOutput.empty()) writer.setStaticLibrary(&aotLibrary);
    // A plain module's stubs (CallableInfo::chargingStub) are demanded by the program link that
    // links a body naming one (Runtime::demandChargingAtLink), so its pmod records none; a charging
    // build's pmod records what it built.
    if (chargingRecord) writer.setChargingRecord(chargingRecord);

    if (!writer.write(outputPath.string())) {
        std::cerr << "Failed to write module: " << writer.getError() << "\n";
        return false;
    }
    st.writtenFacts = writer.writtenFacts();
    st.writtenDeps = writer.dependencyHashes();

    // A dependent that needs this module's INTERNALS is served per-function from the
    // canonical spec store (every function published at its backend completion), not from
    // a whole-module in-memory byte stash -- so nothing to retain here. Nor are the bodies:
    // the pmod holds them now and nothing reads a store body again, so drop the blocks and
    // keep each Function's name and the lifecycle pointers.
    for (auto& fn : ir.functions)
        if (fn) fn->releaseBody();

    return true;
}

// ----------------------------------------------------------------------------
// PHORM_COMPILE_TIMINGS Loop A probe.
//
// Records each function's [CFG build + regalloc pipeline] wall interval + the
// worker thread that ran it, so we can answer two questions the aggregate 9%
// speedup can't : do the big functions actually run CONCURRENTLY (overlapping
// intervals on distinct threads), and does each one INFLATE when co-scheduled
// (allocator / memory-bandwidth contention)? Compare the serial run's per-func
// durations against the parallel run's for the same function.
// ----------------------------------------------------------------------------

// Module-level backend pre-step (see phorm_runtime.h). Import-materialize the
// final program's closure (lazy IR), run the inter-procedural may-suspend
// analysis, and pipeline the initFunction. Ordered before the per-function jobs
// because may-suspend feeds each function's drop-elaboration.
void Runtime::beginModuleBackend(IR& ir, const PipelineConfig& config) {
    PROFILE("Backend::beginModule");   // import closure + may-suspend + escape/mem2reg/drop-elab
    // S2c phase 1 (CALL/FUNC_ADDR closure): materialize the imported functions the
    // program actually references before may-suspend analysis, so it sees their bodies.
    // Guarded to the exact IR the program IRGen owns; no-op unless kLazyIr.
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] Runtime::runPipeline ir=%p programIR=%p RUN=%d\n",
        (void*)&ir, (void*)programIR_, (int)(programGen_ && programIR_ == &ir));
    // Under v2, this is the SOLE linker of the program's imported bodies (v2 skips the legacy eager
    // whole-module import), so a runtime CALL to an imported fn (string@char*, reserve@Array<char>) is
    // resolved here rather than throwing "function body not linked". Runs before the per-function flood.
    // THE LINK WINDOW: a charging stub the closure meets in a body it links demands its module's
    // charging build here (demandChargingAtLink). It was every imported module's recorded stub demand,
    // up front, whether or not a stub-bearing body was ever linked -- 51 charging builds (624k of a
    // cacotopos program's 1.39M backend instructions) for a program with no actor code (2026-11-19).
    struct LinkWindow {
        bool& open;
        ~LinkWindow() { open = false; }
    } window{chargingLinkOpen_};
    chargingLinkOpen_ = programGen_ && programIR_ == &ir;
    if (programGen_ && programIR_ == &ir) {
        // First the specializations its front end recorded, so the closure below finds them
        // linked (consumed, or generated for the flood) rather than building each inline.
        programGen_->settleDeferredSpecs(ir);
        // A shared library's program has no main: what it runs is its module's exports.
        if (!aotSharedModule.empty()) {
            std::vector<const CallableInfo*> roots;
            for (const AotExport& ex : aotSharedExports(ir, aotSharedModule)) roots.push_back(ex.callable);
            programGen_->lazyImportRoots(ir, roots);
        }
        programGen_->lazyImportFinalProgram(ir);
        // The program's imports take the final facts of modules compiled in this process, as a
        // load of their images would give them (every module's tail has run by now).
        ModuleLoader::applyImportedFacts(ctx, sym::NO_MODULE);
    }

    computeFunctionFacts(ir);

    // Process the init function (global variable initialization) before the flood.
    pipelineInitFunction(ir, config);
}

Flag kReportUnreferenced{"report-unreferenced", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
    "before the backend, list each body no instruction of another body names (a call, tail jump, address-of or #asm call)"};

// PHORM_REPORT_UNREFERENCED: each body about to enter the backend that no instruction of
// another body in `ir` names. The measurement for what the backend spends on functions
// nothing calls. Not every such body is dead: an export, `main`, a module hook and a
// destructor a DROP reaches through its type are called without being named, so each line
// says what the registry knows of the body's linkage.
static void reportUnreferencedBodies(const IR& ir, const CallableRegistry& callables) {
    FlatSet<const CallableInfo*> named;
    std::vector<const CallableInfo*> out;
    for (const auto& fn : ir.functions) {
        if (!fn || fn->blocks.empty()) continue;
        for (const auto& bb : fn->blocks) {
            if (!bb) continue;
            for (const Instruction& in : bb->instructions) {
                out.clear();
                namedCallees(*fn, in, callables, out);
                for (const CallableInfo* c : out)
                    if (c != fn->callable) named.insert(c);
            }
        }
    }
    size_t bodies = 0, unnamed = 0, unnamedInstrs = 0, totalInstrs = 0;
    for (const auto& fn : ir.functions) {
        if (!fn || fn->blocks.empty()) continue;
        size_t instrs = 0;
        for (const auto& bb : fn->blocks) if (bb) instrs += bb->instructions.size();
        ++bodies;
        totalInstrs += instrs;
        if (fn->callable && named.count(fn->callable)) continue;
        ++unnamed;
        unnamedInstrs += instrs;
        std::fprintf(stderr, "[unreferenced] unit=%s %s instrs=%zu private=%d home-source=%d imported=%d\n",
                     ir.buildUnit.c_str(), fn->name.c_str(), instrs,
                     fn->callable && fn->callable->privateToModule ? 1 : 0, fn->homeSource ? 1 : 0,
                     fn->imported ? 1 : 0);
    }
    std::fprintf(stderr, "[unreferenced] unit=%s: %zu of %zu bodies named by no other body, %zu of %zu instructions\n",
                 ir.buildUnit.c_str(), unnamed, bodies, unnamedInstrs, totalInstrs);
}

void Runtime::computeFunctionFacts(IR& ir) {
    // Inter-procedural may-suspend analysis runs before any per-function
    // pass so drop-elaboration can detect indirect suspend points (e.g.
    // an actor body calling io.io_read which calls _io_read).
    // A charging build named its IR already (compileChargingVersions).
    if (ir.buildUnit.empty())
        ir.buildUnit = programGen_ && programIR_ == &ir ? ISYM("program")
                     : compileState() ? ISymbol::intern(std::string("module:") + compileState()->moduleNameSym.c_str())
                                      : ISYM("unknown");
    actorChargeTrace("[ACTOR-FACTS] unit=%s ir=%p", ir.buildUnit.c_str(), (void*)&ir);
    // Build once: the specializations the front end needed get their bodies now, consumed when
    // another build has made them -- before the facts, which then see the final bodies.
    IRGen* owner = programGen_ && programIR_ == &ir ? programGen_.get()
                 : compileState() && compileState()->ir.get() == &ir ? compileState()->gen.get() : nullptr;
    if (owner) owner->settleDeferredSpecs(ir);
    computeMaySuspendAttributes(ir, callables);
    if (programGen_ && programIR_ == &ir) linkActorChargingVersions(ir);
    else splitModuleActorFunctions(ir);

    // Purity inference, EARLY -- gcc's `local-pure-const1` slot.
    //
    // A consumer inside the per-function pipeline needs its callees' facts
    // BEFORE the flood, and the end-of-backend run is far too late for that.
    // gcc has the same shape and answers it by running purity TWICE: a
    // per-function `local-pure-const` at 056t, before IPA and the optimizers,
    // then `ipa-pure-const`, then `local-pure-const2` at 230t once inlining has
    // changed the bodies. This is the first of those.
    //
    // This IR is pre-drop-elaboration, so cleanup exists only as SCOPE markers,
    // which must not be read as unmodelled effects. Ownership is accounted for
    // directly instead -- allocation ops, owning parameters, owning returns --
    // so the markers carry no information and the early answer is both real and
    // conservative. See foldLocalEffect and localBodyPurity.
    //
    // Publishing is MONOTONIC, so this run can only be refined by the later one,
    // never contradicted: whatever a pipeline consumer acted on is at least as
    // conservative as the fact that finally reaches the .pmod.
    inferPurity(ir);

    static const bool unreferenced = kReportUnreferenced.asBool();
    if (unreferenced) reportUnreferencedBodies(ir, callables);
}

// Pipeline the module's init function (global-variable initialization). Kept OUT of the
// per-function flood: floodBackendJobs iterates ir.functions, but the init function is a
// separate IR member (ir.initFunction) and carries an entryBlock guard the regular Loop-A
// functions don't have. Runs after computeMaySuspendAttributes (it reads the may-suspend
// flags like any pipeline) and before the flood.
// One function's per-pass times: into the whole-compile per-pass total, and onto that
// function's own Backend record (what PHORM_TIMINGS_DETAIL drills into).
static void publishPassTimes(compile_timing::JobScope& job, std::map<std::string, uint64_t> local) {
    compile_timing::addPassTotals(local);
    job.setPassNs(std::move(local));
}

void Runtime::pipelineInitFunction(IR& ir, const PipelineConfig& config) {
    PROFILE("Backend::initFunction");
    if (ir.initFunction && ir.initFunction->entryBlock && !ir.initFunction->isPipelined()) {
        Function* init = ir.initFunction;
        // A Backend job like any flooded function's, so its time and passes are reported as
        // its own rather than lost inside the caller's (the scheduler's Schedule job).
        compile_timing::JobScope job(compile_timing::JobKind::Backend, init->module, init->name, init->funcId);
        static const bool compileTimings = kCompileTimings.asBool();
        PipelineResult result;
        if (compileTimings) {
            std::map<std::string, uint64_t> local;
            { cfg_pass_timer::Scoped s(&local); result = pipelineOneFunction(ir, init, config); }
            publishPassTimes(job, std::move(local));
        } else {
            result = pipelineOneFunction(ir, init, config);
        }
        for (const auto& err : result.errors) {
            std::cerr << "[CFG Error] " << err << "\n";
        }
        for (const auto& warn : result.warnings) {
            std::cerr << "[CFG Warning] " << warn << "\n";
        }
    }
}

// Pipeline one function: CFG build + the per-function pipeline (see
// phorm_runtime.h). The spawnable per-function backend job; returns its CFG
// diagnostics deferred so a parallel caller prints them in a deterministic
// order after the join, and sets func->pipelined.
// The config a function of `ir` is pipelined with: the caller's, plus `ir`'s rodata, so a
// pass can read the bytes of a literal the function references. Both backend paths (the
// plain one below and pipelineOneFunctionTimed) go through here.
static PipelineConfig configForIr(IR& ir, const PipelineConfig& config) {
    PipelineConfig c = config;
    c.rodata = &ir.rodata;
    c.context = &ir.ctx;
    return c;
}

PipelineResult Runtime::pipelineOneFunction(IR& ir, Function* func, const PipelineConfig& config) {
    if (!func || func->isPipelined()) return PipelineResult{};

    // Name this function as the one being lowered on this thread, so a fault in
    // any backend pass (CFG / regalloc / cc-lowering / emit) -- which has no
    // interpreter context and often runs on a WS-pool worker -- reports WHICH
    // Phorm function was being compiled (the C++ backtrace names the pass).
    // Nests: a served spec that pipelines mid-build of another restores the outer
    // name on exit.
    CompileFnScope _compileScope(func->name.c_str());

    // Claim-once. Under v2 the SAME Function can be handed to pipelineOneFunction by more than one thread:
    // a lazily-synthesized lifecycle fn (e.g. `DirEntry@DirEntry*` built on demand in emitFieldCopy) is
    // NOT keyed by the per-function flood, so no single job owns it and more than one path can reach it --
    // and each would run CFG::build + regalloc on the one Function concurrently (observed: two threads enter here for
    // the same func under PHORM_POOL_PERTURB). A global claim set makes exactly ONE thread pipeline it;
    // any other caller for the same func waits for the flag. Distinct functions never contend (the common
    // case -- keyed BE jobs each own a different func -- so the claim is uncontended for them).
    static std::mutex s_claimMu;
    static FlatSet<Function*> s_pipelining;
    // A body whose pipeline already threw is partly rewritten; running it again reports
    // what the half-done rewrite left (strict-ssa findings on a vector loop's empty phis)
    // instead of the failure itself. Decided under the claim lock and BEFORE claiming: a
    // claim taken and then thrown past is never released, and the set is keyed by address,
    // so a later Function allocated there waits on it forever.
    auto refuseFailed = [&]() {
        throw std::logic_error(std::string("pipeline of ") + func->name.c_str() +
                               " already failed; its IR is partly rewritten and is not pipelined again");
    };
    bool claimed, failed;
    {
        std::lock_guard<std::mutex> lk(s_claimMu);
        if (func->isPipelined()) return PipelineResult{};   // finished between the entry check and the lock
        failed = func->pipelineFailed.load(std::memory_order_acquire);
        claimed = !failed && s_pipelining.insert(func).second;   // true => we own it; false => another thread does
    }
    if (failed) refuseFailed();
    if (!claimed) {
        // Another thread is pipelining this exact function -- wait for it. The poll needs the ACQUIRE
        // load, not merely a prompt one: we return to a caller that reads the body, so the claimer's
        // block rewrites have to be ordered before our observation of the flag. x86-TSO was the stated
        // justification for polling it as a plain bool, and it answers the wrong question -- it covers
        // hardware store visibility, while the exposure is the compiler hoisting a non-atomic load out
        // of this loop and reordering the body stores past the flag. Do NOT help-pool here: the
        // claimer's work is self-contained (CFG + regalloc on `func`), so a plain yield-wait can't deadlock.
        while (!func->isPipelined() && !func->pipelineFailed.load(std::memory_order_acquire))
            std::this_thread::yield();
        if (!func->isPipelined()) refuseFailed();
        return PipelineResult{};
    }

    // Release the claim on EVERY exit -- normal OR exception. The tail-of-function
    // erase this replaces was skipped whenever CFG::build / runPipeline THREW
    // (e.g. a PHORM_VERIFY forbid-vs-colour hard check), leaking the claim: a
    // later re-pipeline of `func` (synthesizeBackendTail's loop) then spun forever
    // in the yield-wait above because `pipelined` is never set on the throw path.
    // RAII guarantees the claim is dropped on unwind, so the exception propagates
    // to the caller (compile() rethrows it on the main thread) instead of
    // deadlocking the drain.
    struct ClaimRelease {
        std::mutex& mu; FlatSet<Function*>& set; Function* f;
        ~ClaimRelease() {
            f->pipeliningThread.store(0, std::memory_order_release);
            std::lock_guard<std::mutex> lk(mu);
            set.erase(f);
        }
    } claimRelease{s_claimMu, s_pipelining, func};
    func->pipeliningThread.store(getCurrentThreadId(), std::memory_order_release);

    auto bodyHash = [](Function* f) -> uint64_t {
        uint64_t h = 1469598103934665603ULL;
        auto mixStr = [&](const std::string& s){ for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; } h ^= '|'; h *= 1099511628211ULL; };
        mixStr(std::to_string(f->stackSize));
        for (auto& bp : f->blocks) if (bp) {
            mixStr(bp->label.c_str());
            for (auto& in : bp->instructions) mixStr(renderInstr(in));  // full render: op + all operands + flags + funcName
        }
        return h;
    };
    uint64_t entryHash = kMacroDebug ? bodyHash(func) : 0;
    PipelineResult r;
    try {
        auto cfg = CFG::build(*func);
        if (cfg) r = ::runPipeline(callables, *cfg, configForIr(ir, config));
    } catch (...) {
        func->pipelineFailed.store(true, std::memory_order_release);
        throw;
    }
    func->markPipelined();
    // Stamp this body's CALL return points into program-lifetime storage NOW -- single-threaded
    // for this function (claim-once), post-regalloc, before it is published/served. After this no
    // execution (comptime eval, program run, concurrent consumer) ever writes returnPoint on it.
    buildFunctionReturnPoints(*func);
    if (kMacroDebug) {
        MACRO_LOG("PIPELINE fn='%s' entryHash=%016llx exitHash=%016llx stackSize=%lld",
                  func->name.c_str(), (unsigned long long)entryHash,
                  (unsigned long long)bodyHash(func), (long long)func->stackSize);
        // Full rendered exit body for the macro-support functions (the ones that crash),
        // so a good-vs-bad diff shows exactly which instruction diverged.
        const char* nm = func->name.c_str();
        if (strstr(nm, "_m_") || strstr(nm, "Syntax") || strstr(nm, "sigil")) {
            int idx = 0;
            for (auto& bp : func->blocks) if (bp) {
                MACRO_LOG("  BODY[%s] blk '%s'", nm, bp->label.c_str());
                for (auto& in : bp->instructions)
                    MACRO_LOG("  BODY[%s] %04d %s", nm, idx++, renderInstr(in).c_str());
            }
        }
    }
    // (claim released by ClaimRelease RAII guard on scope exit -- see above)
    return r;
}

void Runtime::runPipeline(IR& ir, OptLevel level) {
    runPipeline(ir, optLevelToConfig(level));
}

// Init one module's Loop-A fork-join state: resolve the timing flags and size the
// per-function slots. Idempotent per st -- floodBackendJobs and the serial path
// both call it; the scheduler will call it in the front-end task before flooding.
void Runtime::initBackendJobState(IR& ir, BackendJobState& st) {
    // ctLoopA selects the per-pass-timed backend path (pipelineOneFunctionTimed); the
    // Backend JobScope times every job regardless, so this only gates the extra
    // cfg_pass_timer per-pass breakdown fed into compile_timing.
    static const bool compileTimings = kCompileTimings.asBool();
    st.ctLoopA = compileTimings;
    st.results.assign(ir.functions.size(), PipelineResult{});
}

// Pipeline function i with the Loop-A timing/probe overlay (see phorm_runtime.h).
// The un-timed fast path delegates to pipelineOneFunction; the timed path splits
// CFG::build from the pass pipeline (allocation-heavy build isn't CFG_PASS_TIMEd)
// and merges the per-pass ns into st under st.passMu. Each function is independent
// (per-function CFG / AnalysisManager / BumpArena; read-only registries) so
// results[i]/probes[i]/perFuncPasses[i] are disjoint -- only passAgg is shared.
void Runtime::pipelineOneFunctionTimed(IR& ir, size_t i, const PipelineConfig& config,
                                       BackendJobState& st) {
    if (i >= ir.functions.size()) return;
    auto* func = ir.functions[i].get();
    if (!func || func->isPipelined()) return;   // a concurrent stealJobFor may have driven it
    PROFILE("Backend::pipelineOneFunc");   // per-function output backend (CFG build + SSA/regalloc)
    // Job-record timing: this function's CFG+regalloc is one Backend job -- wraps BOTH
    // the fast path (-> pipelineOneFunction) and the slow per-pass-timed path below, so
    // enabling PHORM_COMPILE_TIMINGS (which selects the slow path) does not bypass it.
    // The cfg_pass_timer per-pass detail runs underneath; self-time excludes nested jobs.
    compile_timing::JobScope _jtBe(compile_timing::JobKind::Backend, func->module, func->name, func->funcId);
    crash_diag::injectFaultIfAsked();
    if (!st.ctLoopA) {
        // Fast path: no per-pass detail wanted. The Backend JobScope already timed the job.
        st.results[i] = pipelineOneFunction(ir, func, config);
        return;
    }

    // Per-pass-timed path: split CFG::build (not CFG_PASS_TIMEd) from the pass pipeline
    // and route each CFG_PASS_TIME scope into `local`, then fold into compile_timing's
    // whole-compile per-pass total (one stack; the report reads it back).
    uint64_t b0 = cfg_pass_timer::now_ns();
    auto cfg = CFG::build(*func);
    uint64_t buildNs = cfg_pass_timer::now_ns() - b0;
    PipelineResult r;
    std::map<std::string, uint64_t> local;
    // The function's size as the passes see it: every block with IR. Not filtered on
    // `reachable` -- that is only computed once the pipeline runs, so at entry it reads
    // false for every block and the entry size came out 0.
    auto measure = [&](uint32_t& instrs, uint32_t& blocks) {
        instrs = 0; blocks = 0;
        for (const auto& b : cfg->blocks) {
            if (!b || !b->irBlock) continue;
            ++blocks;
            instrs += static_cast<uint32_t>(b->irBlock->instructions.size());
        }
    };
    uint32_t entryInstrs = 0, entryBlocks = 0, exitInstrs = 0, exitBlocks = 0;
    if (cfg) {
        measure(entryInstrs, entryBlocks);
        { cfg_pass_timer::Scoped s(&local); r = ::runPipeline(callables, *cfg, configForIr(ir, config)); }
        measure(exitInstrs, exitBlocks);
    }
    _jtBe.setFunctionSize(entryInstrs, entryBlocks, exitInstrs, exitBlocks);
    local["CFG::build"] += buildNs;   // allocation-heavy, belongs in the backend breakdown
    // ALSO kept on this function's own Backend record, so "which function is this
    // pass slow in?" is answerable.
    publishPassTimes(_jtBe, std::move(local));
    func->markPipelined();
    st.results[i] = std::move(r);
}

// Flood each un-pipelined function as a keyed per-function backend job (see
// phorm_runtime.h). Keyed by Function* so jobs from every module share the one
// pool and a dependent module's comptime can drive a specific one via
// stealJobFor. Does NOT drain -- returns once queued so the front-end stack is
// free (the scheduler drains in a continuation; runPipeline drains in place).
// Assign each function its strongly-connected component in this module's callgraph (Tarjan),
// once, on this thread, BEFORE any backend job is spawned. Two functions in the same
// component are mutually recursive; a backend job must never wait on a sibling in its own
// component, or the wait graph inherits the callgraph's cycles and the compile deadlocks.
// Computed here because it is the last single-threaded point that can see every body, so it
// never races a worker and never re-walks a body another thread is mutating.
CallComponents assignCallSccIds(IR& ir) {
    const size_t n = ir.functions.size();
    FlatMap<const Function*, size_t> idx;
    for (size_t i = 0; i < n; ++i)
        if (ir.functions[i]) idx[ir.functions[i].get()] = i;
    // One edge list per function, read once: the component walk and the per-component callee
    // sets below must see the same edges.
    std::vector<std::vector<Function*>> callees(n);
    // A DROP's destructor is an edge too: it becomes a call mid-pipeline, after this.
    for (size_t i = 0; i < n; ++i) {
        if (!ir.functions[i]) continue;
        callees[i] = directCallees(*ir.functions[i]);
        for (Function* d : dropImpliedCallees(*ir.functions[i], ir.types))
            if (std::find(callees[i].begin(), callees[i].end(), d) == callees[i].end())
                callees[i].push_back(d);
    }

    std::vector<uint32_t> index(n, UINT32_MAX), low(n, 0);
    std::vector<uint8_t> onStack(n, 0);
    std::vector<size_t> stack;
    uint32_t next = 0, scc = 0;

    std::function<void(size_t)> strongConnect = [&](size_t v) {
        index[v] = low[v] = next++;
        stack.push_back(v);
        onStack[v] = 1;
        for (const Function* c : callees[v]) {
            auto it = idx.find(c);
            if (it == idx.end()) continue;          // other module: not in this graph
            const size_t w = it->second;
            if (index[w] == UINT32_MAX) { strongConnect(w); low[v] = std::min(low[v], low[w]); }
            else if (onStack[w])        { low[v] = std::min(low[v], index[w]); }
        }
        if (low[v] == index[v]) {
            std::vector<size_t> members;
            for (;;) {
                const size_t w = stack.back();
                stack.pop_back();
                onStack[w] = 0;
                if (ir.functions[w]) ir.functions[w]->callSccId = scc;
                members.push_back(w);
                if (w == v) break;
            }
            // directCallees leaves a self-call out; the function's own drop elaboration still reads
            // its marking for it, as a caller inside its cycle.
            bool selfCall = false;
            if (const Function* fv = ir.functions[v].get())
                for (const auto& blk : fv->blocks)
                    if (blk)
                        for (const auto& in : blk->instructions)
                            selfCall = selfCall || ((in.op == OpRegistry::CALL || in.op == OpRegistry::TAIL_JMP) &&
                                                    in.callTarget() && linkedFunction(in.callTarget()) == fv);
            for (size_t w : members)
                if (ir.functions[w]) ir.functions[w]->callSccCyclic = members.size() > 1 || selfCall;
            ++scc;
        }
    };
    for (size_t i = 0; i < n; ++i)
        if (ir.functions[i] && index[i] == UINT32_MAX) strongConnect(i);

    // Per component, in function order: every callee outside it (the drive list, other modules
    // included) and the in-module components among them (the condensation's out-edges).
    // Membership is decided by `idx`, never by comparing ids: another module's function carries
    // an id from ITS numbering, which can collide with ours -- and may be mid-write.
    CallComponents out;
    out.count = scc;
    out.calleeSccs.assign(scc, {});
    std::vector<std::vector<Function*>> external(scc);
    for (size_t i = 0; i < n; ++i) {
        const Function* f = ir.functions[i].get();
        if (!f) continue;
        const uint32_t s = f->callSccId;
        for (Function* c : callees[i]) {
            const bool inModule = idx.find(c) != idx.end();
            if (inModule && c->callSccId == s) continue;   // own component
            auto& ext = external[s];
            if (std::find(ext.begin(), ext.end(), c) == ext.end()) ext.push_back(c);
            if (!inModule) continue;
            auto& cs = out.calleeSccs[s];
            if (std::find(cs.begin(), cs.end(), c->callSccId) == cs.end()) cs.push_back(c->callSccId);
        }
    }
    // A callee in this module brings its whole component: a component's purity facts are written
    // when its LAST job finishes (releaseFinishedCallers), so the drive waits for every member, not
    // only the one called.
    std::vector<std::vector<Function*>> members(scc);
    for (size_t i = 0; i < n; ++i)
        if (Function* f = ir.functions[i].get()) members[f->callSccId].push_back(f);
    for (auto& ext : external) {
        const size_t direct = ext.size();
        for (size_t k = 0; k < direct; ++k) {
            auto it = idx.find(ext[k]);
            if (it == idx.end()) continue;
            for (Function* m : members[ext[k]->callSccId])
                if (std::find(ext.begin(), ext.end(), m) == ext.end()) ext.push_back(m);
        }
    }
    for (size_t i = 0; i < n; ++i)
        if (Function* f = ir.functions[i].get()) f->sccExternalCallees = external[f->callSccId];
    return out;
}

// Queue a released component's registered jobs onto the calling thread's deque.
static void queueComponent(CallOrderRelease& co, uint32_t s) {
    auto& pool = WorkStealingPool::instance();
    for (WorkStealingPool::Job* j : co.sccJobs[s]) pool.queueKeyed(j);
}

// Retire function i's job from its component; the component's LAST job releases every
// caller component whose callees are now all finished. acq_rel throughout: the chain of
// RMWs is what carries this job's published mask to the thread that queues the caller.
struct BackendJobBody {
    std::function<void(size_t)> work;
    std::function<void(size_t)> finish;
    std::function<void(const std::vector<size_t>&)> componentDone;
};

// The component's last job: its bodies are final and so are its callees' (released before it), so
// its purity facts are the final bodies' (inferComponentPurity), and only then is it handed to the
// caller's hook (a publish) and are its callers released -- a caller never runs before its callees'
// facts are final, nor is a body published with facts a later run would change.
static void releaseFinishedCallers(CallOrderRelease& co, IR& ir, const BackendJobBody& body, size_t i) {
    const uint32_t s = co.sccOf[i];
    if (co.jobsLeft[s].fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    std::vector<Function*> fns;
    for (size_t m : co.sccMembers[s]) fns.push_back(ir.functions[m].get());
    inferComponentPurity(fns);
    body.componentDone(co.sccMembers[s]);
    for (uint32_t c : co.sccCallers[s])
        if (co.calleesLeft[c].fetch_sub(1, std::memory_order_acq_rel) == 1) queueComponent(co, c);
}

// A function's backend work as source bytes, the unit the module chains are measured in: std and
// ast at -O2 average nine source bytes an instruction, and the time follows the instruction count.
static uint64_t backendWork(const Function& f) {
    static constexpr uint64_t kSourceBytesPerInstruction = 9;
    uint64_t instructions = 0;
    for (const auto& b : f.blocks) instructions += b->instructions.size();
    return instructions * kSourceBytesPerInstruction;
}

// Per component, the longest chain of work from it through its callers and out of the module. A
// caller's number is above its callees', so descending order has every caller final first.
static std::vector<uint64_t> componentRanks(const IR& ir, const CallComponents& comps, uint64_t workAfter) {
    std::vector<uint64_t> own(comps.count, 0);
    for (const auto& f : ir.functions)
        if (f && !f->isPipelined()) own[f->callSccId] += backendWork(*f);
    std::vector<uint64_t> rank(comps.count, workAfter);
    for (uint32_t s = comps.count; s-- > 0;) {
        rank[s] += own[s];
        for (uint32_t callee : comps.calleeSccs[s]) rank[callee] = std::max(rank[callee], rank[s]);
    }
    return rank;
}

// This is the ordering LLVM's IPRA uses (with -enable-ipra it switches CodeGen to bottom-up
// on the call graph so a callee is generated before its callers). LLVM gets away with plain
// ordering because its CodeGen is sequential; here the backend is a work-stealing pool, so the
// order becomes a GUARANTEE by releasing each component only when its callees have finished --
// per dependency, so unrelated components never wait on each other the way a level barrier
// made them, and the flooding thread never waits at all.
void floodKeyedBackendJobs(IR& ir, BackendJobState& st, const std::function<void(size_t)>& work,
                           const std::function<void(size_t)>& finish,
                           const std::function<bool(size_t)>& topLevelOnly,
                           const std::function<void(const std::vector<size_t>&)>& componentDone,
                           uint64_t workAfter) {
    auto& pool = WorkStealingPool::instance();
    const size_t n = ir.functions.size();
    // Shared by every job and owned by them, not by `st`: `finish` may complete the module,
    // after which nothing reachable from `st` may be touched -- the body must outlive that.
    auto body = std::make_shared<const BackendJobBody>(BackendJobBody{work, finish, componentDone});

    // Unordered: a caller may run beside its callees, so no component's facts are final before
    // the tail; each function is handed to the hook alone, after its job (backendFloodOrdered).
    if (!backendFloodOrdered()) {
        for (size_t i = 0; i < n; ++i) {
            Function* func = ir.functions[i].get();
            if (!func || func->isPipelined()) continue;
            st.remaining.fetch_add(1, std::memory_order_relaxed);
            // Before the job is claimable: a thief may be rewriting the body from then on.
            const uint64_t rank = pool.ranksJobs() ? workAfter + backendWork(*func) : 0;
            WorkStealingPool::Job* j = pool.registerKeyed(func->jobKey.value, [body, i]() {
                body->work(i);
                body->componentDone({i});
                body->finish(i);
            });
            j->topLevelOnly = topLevelOnly(i);
            j->rank = rank;
            pool.queueKeyed(j);
        }
        return;
    }

    const CallComponents comps = assignCallSccIds(ir);
    CallOrderRelease& co = st.callOrder;
    co.sccOf.assign(n, UINT32_MAX);
    co.sccJobs.assign(comps.count, {});
    co.sccCallers.assign(comps.count, {});
    co.calleesLeft = std::make_unique<std::atomic<uint32_t>[]>(comps.count);
    co.jobsLeft = std::make_unique<std::atomic<uint32_t>[]>(comps.count);
    co.sccMembers.assign(comps.count, {});

    // Every count is complete BEFORE the first job is registered: a registered job is claimable
    // at once (a spec-store serve may steal and finish it mid-flood), and its release must not
    // see a partial count.
    for (size_t i = 0; i < n; ++i) {
        const Function* func = ir.functions[i].get();
        if (!func) continue;
        co.sccOf[i] = func->callSccId;
        co.sccMembers[func->callSccId].push_back(i);
        if (!func->isPipelined()) co.jobsLeft[func->callSccId].fetch_add(1, std::memory_order_relaxed);
    }
    for (uint32_t s = 0; s < comps.count; ++s) {
        for (uint32_t cs : comps.calleeSccs[s]) {
            // A component with nothing left to run (every member already pipelined) has
            // finished; nothing would ever release its callers, so it is not waited on.
            if (co.jobsLeft[cs].load(std::memory_order_relaxed) == 0) continue;
            co.sccCallers[cs].push_back(s);
            co.calleesLeft[s].fetch_add(1, std::memory_order_relaxed);
        }
    }
    // The flood's own hold on every component, dropped only after all jobs are registered, so
    // no release ever reads a component's job list while this thread is still filling it.
    for (uint32_t s = 0; s < comps.count; ++s) co.calleesLeft[s].fetch_add(1, std::memory_order_relaxed);

    // Before any job is claimable: a thief may be rewriting a body from then on.
    std::vector<uint64_t> ranks(comps.count, 0);
    if (pool.ranksJobs()) ranks = componentRanks(ir, comps, workAfter);

    for (size_t i = 0; i < n; ++i) {
        Function* func = ir.functions[i].get();
        if (!func || func->isPipelined()) continue;
        st.remaining.fetch_add(1, std::memory_order_relaxed);
        WorkStealingPool::Job* j =
            pool.registerKeyed(func->jobKey.value, [body, &co, &ir, i]() {
                body->work(i);
                releaseFinishedCallers(co, ir, *body, i);   // before finish: finish may end the module
                body->finish(i);
            });
        j->topLevelOnly = topLevelOnly(i);
        j->rank = ranks[func->callSccId];
        co.sccJobs[func->callSccId].push_back(j);
    }
    // Tarjan numbers components callees-first, so ascending order releases leaves first.
    for (uint32_t s = 0; s < comps.count; ++s)
        if (co.calleesLeft[s].fetch_sub(1, std::memory_order_acq_rel) == 1) queueComponent(co, s);
}

void Runtime::floodBackendJobs(IR& ir, const PipelineConfig& config, BackendJobState& st) {
    initBackendJobState(ir, st);
    floodKeyedBackendJobs(ir, st,
        [this, &ir, &config, &st](size_t i) {
            // Decrement `remaining` even if the per-function pipeline throws:
            // otherwise drainBackendJobs' helpUntil(remaining==0) spins forever
            // (the throw is caught by Job::run but that never unblocks the drain).
            // Record the first exception so the drain can rethrow it on the caller.
            try {
                pipelineOneFunctionTimed(ir, i, config, st);
            } catch (...) {
                if (!st.hasError.exchange(true, std::memory_order_acq_rel)) {
                    std::lock_guard<std::mutex> lk(st.errorMtx);
                    st.firstError = std::current_exception();
                }
            }
        },
        [&st](size_t) { st.remaining.fetch_sub(1, std::memory_order_acq_rel); },
        [](size_t) { return false; },
        // This path publishes at its tail (synthesizeBackendTail).
        [](const std::vector<size_t>&) {},
        0);   // one module compiled on its own: nothing waits for it
}

// Drain this module's flooded jobs then emit the deferred diagnostics/timing.
void Runtime::drainBackendJobs(IR& ir, const PipelineConfig& config, BackendJobState& st) {
    PROFILE("Backend::drain");   // self = pool find-work/steal overhead (per-func jobs are children)
    auto& pool = WorkStealingPool::instance();
    // Every backend job for this module has run once remaining==0. Keyed jobs need no
    // bulk free here: each self-reclaims (its map entry erased) at its unique deque
    // pop, and a job's done.store / any stealJobFor waiter is kept alive by the
    // toucher's shared_ptr -- so this drain owns only its own completion, never the
    // lifetime of another producer's keyed jobs.
    pool.helpUntil([&]() { return st.remaining.load(std::memory_order_acquire) == 0; });
    // A per-function backend job threw (RegRewrite / verifier / etc.): now that
    // every job has quiesced, surface it on the caller instead of continuing with
    // a half-compiled module. This is what makes a pool-worker compile failure a
    // clean error rather than a hang.
    if (st.hasError.load(std::memory_order_acquire)) {
        std::exception_ptr e;
        { std::lock_guard<std::mutex> lk(st.errorMtx); e = st.firstError; }
        if (e) std::rethrow_exception(e);
    }
    finishBackend(ir, config, st, "parallel");
}

// Emit the deferred per-function CFG diagnostics (func order, deterministic) then
// the ctLoopA probe + pass-timing report. Shared by drainBackendJobs and the
// serial path so the two produce byte-identical output at N=1.
void Runtime::finishBackend(IR& /*ir*/, const PipelineConfig& /*config*/, BackendJobState& st,
                            const char* /*tag*/) {
    for (size_t i = 0; i < st.results.size(); ++i) {
        for (const auto& err : st.results[i].errors)   std::cerr << "[CFG Error] "   << err  << "\n";
        for (const auto& warn : st.results[i].warnings) std::cerr << "[CFG Warning] " << warn << "\n";
    }
    // (Old [loopA] probe report removed -- the job-record model / printJobTimings is
    // the single source of per-stage + per-pass timing now.)
}

// runPipeline is the SYNCHRONOUS composer of the module backend: pre-step ->
// flood -> drain -> synth tail, over a stack-local BackendJobState. The
// cross-module scheduler composes the same primitives with publish interposed
// after the flood and the drain/synth/serialize deferred to a continuation.
//
// The per-function CFG-build+regalloc jobs fan out via floodBackendJobs (keyed so a
// dependent module's comptime can drive one via stealJobFor) and drain on the compile
// pool. With PHORM_PARALLEL_THREADS=1 the pool has no workers, so flood+drain run inline
// on this thread -- serial, byte-identical. ir.functions does NOT grow across the loop
// (frame-dtor synthesis is deferred to synthesizeBackendTail), so the slot count is stable.
void Runtime::runPipeline(IR& ir, const PipelineConfig& config) {
    PROFILE("Runtime::runPipeline");

    // Module-level pre-step (lazy-import closure + may-suspend + initFunction).
    beginModuleBackend(ir, config);

    BackendJobState st;
    floodBackendJobs(ir, config, st);
    drainBackendJobs(ir, config, st);

    // Per-module serial tail: synthesize lifecycle + frame-destructor siblings
    // and pipeline them. Runs after every function above is pipelined.
    synthesizeBackendTail(ir, config);

    // (Purity inference and the actor stack analysis run at the end of synthesizeBackendTail,
    // which is the chokepoint BOTH backend paths share -- see the notes there.)
}

// Per-module serial backend tail (see phorm_runtime.h). Runs after that
// module's per-function jobs drain -- it reads each function's post-drop-elab
// suspendPoints. Only creates new Functions (enum lifecycle + frame dtors); it
// then pipelines those siblings, themselves per-function jobs.
void Runtime::synthesizeBackendTail(IR& ir, const PipelineConfig& config) {
    PROFILE("Backend::synthTail");   // enum lifecycle + frame-dtor synthesis + their pipelining
    // S2c phase 2 (DROP-destructor closure): drop-elaboration (the loop above) has now
    // inserted the program's scope-exit DROPs, so materialize the destructor closure they
    // reference. Destructors don't suspend, so running this after may-suspend is safe;
    // materialized bodies are post-pipeline (pipelined=true) so the loops below skip them.
    if (programGen_ && programIR_ == &ir) programGen_->lazyImportFinalProgram(ir);
    else ir.releaseBodiesReadForFacts();   // a program runs them

    // After every body has been pipelined, drop-elab has populated
    // Function::suspendPoints on each coroutine / actor body.
    // Synthesize a __frame_dtor_<bodyName> sibling per body using a
    // fresh IRGen for its emit / allocGpr helpers, then re-loop to
    // pipeline the new functions. The synthesized helpers take THIS compile's
    // opt level, read straight off the config.
    //
    // Inferring a level from which passes are enabled (any opt -> O1; CSE/LICM -> O2)
    // is lossy, as PipelineConfig::runLoopUnroll warns: an -O2 build with SKIP_CSE
    // and SKIP_LICM set has neither flag and would be built with O1 knobs.
    {
        IRGen gen(this, ir.ctx);
        gen.role_ = "the backend tail's synthesis";
        gen.setOptLevel(config.optLevel);
        // The glue below can expand inline bodies that read module globals, so this generator
        // needs the name table the one that built `ir` had. A module compile's state names
        // the module; a script run has none.
        ModuleCompileState* cs = compileState();
        gen.seedForSynthesis(ir, cs && cs->ir.get() == &ir ? cs->moduleNameSym : ISymbol());
        // Synthesize enum lifecycle bodies (dtor + copy ctor ; drains
        // pendingLifecycle_ that finalizeEnum populated) before frame
        // destructors, which may reference them when dropping enum-typed live
        // slots. Both are pipelined by the loop below. The final program builds only the glue it
        // reaches, through the closure below (discardPendingLifecycle); a module's IR builds the
        // whole queue, since its dependents run its glue.
        if (programGen_ && programIR_ == &ir) gen.discardPendingLifecycle();
        else gen.synthesizeLifecycle(ir);
        gen.synthesizeFrameDestructors(ir);
        // Same placement and the same reason: __tls_dtor drops threadlocal
        // slots and may reference the enum lifecycle bodies synthesized just
        // above, and it must exist before the pipeline loop below so it gets
        // lowered with everything else.
        gen.synthesizeTlsInitializers(ir);
        gen.synthesizeTlsDestructor(ir);
        // `ir` is what gets serialized, so this is the last point at which a lifecycle member it
        // calls or drops but never built can be caught -- after every synthesis above, whose
        // bodies drop values too.
        gen.buildLifecycleClosure(ir, programGen_ && programIR_ == &ir ? IRGen::LifecycleHome::Program
                                                                        : IRGen::LifecycleHome::InTarget);
    }
    // The lifecycle/frame-destructor bodies just synthesized can CALL imported
    // functions that no earlier closure covered. The freeze thaw is the canonical
    // case: __phorm_thaw copy-constructs a frozen struct global via that struct's
    // synthesized copy ctor (e.g. Config@Config*), whose body deep-copies a string
    // field through the imported string@string*. That copy ctor did not exist when
    // beginModuleBackend's closure (pre-may-suspend) or the DROP-destructor closure
    // above ran, so its imported callees were never pulled into the program IR ->
    // "function body not linked" at thaw time. Re-run the closure now that the
    // synthesized bodies are present; the pipeline loop below then pipelines both the
    // synthesized bodies and any imports this pulls in (materialize appends them and
    // the loop re-reads ir.functions.size()).
    if (programGen_ && programIR_ == &ir) programGen_->lazyImportFinalProgram(ir);
    // Pipeline one glue-tail function: regalloc + report. Shared by the serial loop and the P3b parallel
    // batch. pipelineOneFunction is thread-safe (claim-once), so distinct functions run concurrently.
    auto pipeGlue = [this, &ir, &config](Function* f) {
        if (!f || f->isPipelined()) return;
        PipelineResult result = pipelineOneFunction(ir, f, config);
        for (const auto& err : result.errors)   std::cerr << "[CFG Error] " << err << "\n";
        for (const auto& warn : result.warnings) std::cerr << "[CFG Warning] " << warn << "\n";
    };
    // The deferred lifecycle/frame glue drains here, not serially on the Serialize-job thread
    // (a critical-path tail for the big terminal module). Fan the per-function regalloc onto the WS pool (spawn +
    // helpUntil, the flood idiom); pipelineOneFunction is thread-safe (claim-once), so distinct functions
    // run concurrently and idle workers absorb the tail. Degrades to serial at threads=1 (spawn pushes to
    // the calling thread's deque; helpUntil runs them there). Snapshot the batch first (Function* pointees
    // heap-stable) so a sibling append inside a job can't dangle iteration; a serial catch-up handles any
    // appended siblings. Exceptions captured first-wins + rethrown on this thread (the Serialize job's
    // try/catch then routes it to captureError, exactly as the serial loop's throw did). Measured ~10ms /
    // ~7% wall on std+ast @ threads=8, byte-identical N=1-vs-N=8.
    {
        std::vector<Function*> batch;
        for (size_t i = 0; i < ir.functions.size(); ++i)
            if (ir.functions[i] && !ir.functions[i]->isPipelined()) batch.push_back(ir.functions[i].get());
        auto& pool = WorkStealingPool::instance();
        std::atomic<size_t> rem{batch.size()};
        std::exception_ptr firstErr; std::mutex errMu;
        for (Function* f : batch)
            pool.spawn([&pipeGlue, f, &rem, &firstErr, &errMu]() {
                try { pipeGlue(f); }
                catch (...) { std::lock_guard<std::mutex> lk(errMu); if (!firstErr) firstErr = std::current_exception(); }
                rem.fetch_sub(1, std::memory_order_acq_rel);
            });
        pool.helpUntil([&rem]() { return rem.load(std::memory_order_acquire) == 0; });
        if (firstErr) std::rethrow_exception(firstErr);
        for (size_t i = 0; i < ir.functions.size(); ++i) pipeGlue(ir.functions[i].get());  // siblings
    }

    // Purity inference, on EVERY IR --
    // module and program alike, unlike the program-only actor stack analysis.
    //
    // HERE because this function is the chokepoint the two backend paths share.
    // `Runtime::runPipeline` is not: the parallel module backend calls
    // synthesizeBackendTail and serializeModule directly and never enters it, so
    // a call sited there would run for the program and for NO module, with zero
    // facts crossing the pmod boundary.
    //
    // Last within the tail, because the siblings synthesized above are functions
    // whose effects count. An unlinked cross-module callee only makes the answer
    // MORE conservative (it folds in as NEITHER), so unlike the actor bound this
    // is sound on a module compiled in isolation -- which it must be, since a
    // module's purity has to reach its .pmod before any consumer imports it.
    {
        PROFILE("Backend::inferPurity");
        inferPurity(ir);
    }
    // Canonical spec-store publish -- the SAME process the flood BE job runs, applied to the
    // lifecycle siblings this backend tail synthesized (enum dtor/copy glue, __dtor_<Struct>
    // drop glue, __frame_dtor_ frame teardown). A cross-module lifecycle spec (e.g.
    // __dtor_Array<u8>, homed in `array` but synthesized here by the module that instantiated
    // Array<u8>) must publish its FunctionPayload, or a consumer serving a body that drops an
    // Array<u8> finds no producer. The flood loop publishes the per-function BE jobs; this
    // covers the tail-synthesized siblings, which the flood never saw. Keyed + idempotent.
    // AFTER the purity pass above: a sibling's facts are final only then, and published before it
    // a frame destructor went out without its CONST / TERMINATES bits (a charging build, which
    // publishes its versions again, showed the two copies differ).
    {
        IRGen* g = (programIR_ == &ir) ? programGen_.get()
                 : (compileState_ ? compileState_->gen.get() : nullptr);
        ISymbol compilingModule = g ? g->moduleName() : ISymbol{};
        // Every split is done and the facts final: a plain body holding a preempt check is an
        // actor's, or actor code that cannot leave this compile (PHORM_VERIFY).
        verifyPlainBodiesUncharged(ir, [&](const Function& f) { return calledFromOutside(ir, f); });
        traceServedDisagreements(ir);
        for (const auto& fn : ir.functions)
            if (fn) ModuleLoader::maybePublishSpec(compilingModule, ir, fn.get(), SpecSite::BackendTail);
    }
    // Actor stack budget analysis. Last, because frame sizes are only final after regalloc and
    // the __frame_dtor_ siblings that count toward an actor's budget are synthesized above. Here
    // rather than in runPipeline because the parallel compiler runs a module's tail by itself.
    //
    // Each finding is reported by the compile whose code it is about (Marc, 2026-12-08): a
    // module's own compile reports its actors, and a program's build only what its own code takes
    // part in. A module compiled alone has not linked its imports' bodies, so a path into one is
    // counted at the deepest stack that module recorded for the callee (recordStackSummaries, at
    // its own compile, carried in its image), or, where it recorded none, not counted, and the
    // finding says so (ActorStackFinding::unlinkedCallee). A comptime sandbox's IR is neither,
    // and is not analysed.
    static const bool actorStackCheck = kActorStackCheck.asBool();
    if (actorStackCheck) {
        const bool program = programGen_ && programIR_ == &ir;
        if (program || (compileState_ && compileState_->ir.get() == &ir)) {
            PROFILE("Backend::actorStackCheck");
            if (!program) {
                if (!compileState_->gen)
                    throw std::logic_error("actor stack check: a module's compile with no IRGen to name it");
                recordStackSummaries(ir, compileState_->gen->moduleName());
            }
            // An error is a stack the compiler proved too small: the compile fails, as its message
            // says, rather than running the actor into it (it printed "error:" and then ran).
            if (reportActorStackFindings(
                    analyzeActorStacks(ir, program ? ActorStackScope::Program : ActorStackScope::Module)))
                throw std::runtime_error("an actor's stack is too small for the calls it makes (above)");
        }
    }
}

static const char* irInstrLookupForAllocs(void* instr) {
    if (!instr) return nullptr;
    auto* p = reinterpret_cast<Instruction*>(instr);
    auto inFunction = [p](const Function* fn) {
        if (!fn) return false;
        for (const auto& blk : fn->blocks) {
            if (!blk || blk->instructions.empty()) continue;
            const Instruction* first = &blk->instructions.front();
            if (p >= first && p < first + blk->instructions.size()) return true;
        }
        return false;
    };
    // The interpreter running on this thread first: a compile-time one (#run, a #literal
    // handler) executes IR that is not the program's, and its instruction is in the function
    // it is executing -- named with its callers, since the function alone (a constructor)
    // rarely says who handed it the bad value.
    if (ExecutionContext* ctx = crash_diag::t_currentCtx) {
        if (inFunction(ctx->currentFunction)) {
            static thread_local std::string chain;
            chain = crash_diag::phormCallChain(ctx);
            return chain.c_str();
        }
    }
    if (!g_allocLookupIr) return nullptr;
    for (auto& fn : g_allocLookupIr->functions)
        if (inFunction(fn.get())) return fn->name.c_str();
    return nullptr;
}

void Runtime::retainedIrCounts(size_t* functions, size_t* instructions) const {
    *functions = 0;
    *instructions = 0;
    auto add = [&](const IR* ir) {
        if (!ir) { return; }
        for (const auto& fn : ir->functions) {
            if (!fn) { continue; }
            ++*functions;
            for (const auto& bb : fn->blocks) {
                if (bb) { *instructions += bb->instructions.size(); }
            }
        }
    };
    if (compileState_) { add(compileState_->ir.get()); }
    add(retainedIR_.get());
}

// What the compiled program HOLDS at the moment it starts to run, against what
// the process has committed. A program that only sleeps sits at hundreds of MB
// and grows with every module imported, while its `.pmod`s are a few hundred KB;
// this separates "the IR is big" from "something else is" in one run.
void Runtime::memPhase(const char* what, const char* module) {
    static const bool on = kMemReport.asBool();
    if (!on) { return; }
    static const auto start = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    size_t rssKB = 0, peakRssKB = 0, privKB = 0;
    phorm_process_memory(&rssKB, &peakRssKB, &privKB);
    std::fprintf(stderr, "[mem-phase] %7.2fs %-12s %-20s private=%5zu MB peak=%5zu MB "
        "runtimes=%3zu ast=%8lld irfn=%6lld\n",
        sec, what, module ? module : "", privKB / 1024, phorm_process_peak_private_kb() / 1024,
        ModuleLoader::storeRuntimeCount(), (long long)Node::liveNodeCount(),
        (long long)LiveFunctionTally::live());
    // The post-compile report sees only what survived; the peak is at a phase mark.
    // Every stack, every frame: the point is to attribute ALL of the peak.
    static const std::string reportAt = kAllocSitesAt.asStr();
    static std::atomic<bool> reported{false};
    if (!reportAt.empty() && reportAt == what && !reported.exchange(true)) {
        phorm_alloc_sites_report(INT_MAX, INT_MAX);
    }
    // At "backend" every consumer registry is still alive and every front end has run.
    if (std::strcmp(what, "backend") == 0) useTallyReport();
}

static void reportRetainedMemory(const IR& ir) {
    static const bool on = kMemReport.asBool();
    if (!on) { return; }
    size_t blocks = 0, instrs = 0, instrCapBytes = 0, vecHeapBytes = 0;
    for (const auto& fn : ir.functions) {
        if (!fn) { continue; }
        blocks += fn->blocks.size();
        for (const auto& bb : fn->blocks) {
            if (!bb) { continue; }
            instrs += bb->instructions.size();
            instrCapBytes += bb->instructions.capacity() * sizeof(Instruction);
            for (const Instruction& in : bb->instructions) {
                vecHeapBytes += in.heapBytes();
            }
        }
    }
    size_t rssKB = 0, peakKB = 0, privKB = 0;
    phorm_process_memory(&rssKB, &peakKB, &privKB);
    std::fprintf(stderr,
        "[mem-report] private=%zu MB ws=%zu MB peak_ws=%zu MB phorm_heap=%lld MB\n"
        "[mem-report] IR: %zu functions, %zu blocks, %zu instructions "
        "(sizeof Instruction=%zu, Function=%zu, BasicBlock=%zu)\n"
        "[mem-report] IR bytes: instr arrays=%zu MB, per-instr vectors=%zu MB\n",
        privKB / 1024, rssKB / 1024, peakKB / 1024,
        (long long)(phorm_live_alloc_bytes() / (1024 * 1024)),
        ir.functions.size(), blocks, instrs,
        sizeof(Instruction), sizeof(Function), sizeof(BasicBlock),
        instrCapBytes / (1024 * 1024), vecHeapBytes / (1024 * 1024));
    ModuleLoader::StoreStats st = ModuleLoader::storeStats();
    std::fprintf(stderr,
        "[mem-report] module store: %zu modules, %zu live Runtimes, pmod bytes=%zu MB, "
        "interface bytes=%zu MB, %zu spec entries\n"
        "[mem-report] module store IR: %zu functions, %zu instructions (~%zu MB at sizeof)\n",
        st.modules, st.liveRuntimes, st.fullBytes / (1024 * 1024),
        st.interfaceBytes / (1024 * 1024), st.specEntries,
        st.irFunctions, st.irInstructions,
        st.irInstructions * sizeof(Instruction) / (1024 * 1024));
    std::fprintf(stderr, "[mem-report] spec bodies: %zu KB used, %zu KB capacity\n",
        st.specBodyBytes / 1024, st.specBodyCapacity / 1024);
    std::fprintf(stderr,
        "[mem-report] module store registries: %zu callables (sizeof %zu), %zu types, "
        "%zu owned generic ASTs (sizeof Node %zu)\n"
        "[mem-report] program registries: %zu callables, %zu types, %zu owned generic ASTs\n",
        st.callables, sizeof(CallableInfo), st.types, st.genericAsts, sizeof(Node),
        ir.callables.callableCount(), ir.types.typeCount(),
        ir.callables.ownedGenericAstCount());
    std::fprintf(stderr, "[mem-report] sizeof TypeInfo=%zu\n", sizeof(TypeInfo));
    // What the program's own registry holds: by kind, and the (name, module) pairs that
    // repeat -- many types sharing one name is replication, many distinct names is growth.
    {
        std::map<int, size_t> byKind;
        std::map<std::pair<std::string, std::string>, size_t> byName;
        for (const TypeInfo* t : ir.types.allTypes()) {
            if (!t) { continue; }
            ++byKind[static_cast<int>(t->kind)];
            ++byName[{t->name.c_str(), t->module.empty() ? "-" : t->module.c_str()}];
        }
        std::fprintf(stderr, "[mem-report] program types by kind:");
        for (const auto& kv : byKind) { std::fprintf(stderr, " %d:%zu", kv.first, kv.second); }
        std::fprintf(stderr, "\n[mem-report] program types: %zu distinct (name, module) pairs, "
            "next type id %u, id table %zu slots\n",
            byName.size(), ir.types.getNextTypeId(), ir.types.typeCount());
        std::vector<std::pair<size_t, std::pair<std::string, std::string>>> top;
        for (const auto& kv : byName) { top.push_back({kv.second, kv.first}); }
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t i = 0; i < top.size() && i < 20; ++i) {
            std::fprintf(stderr, "[mem-report]   x%zu  %s @%s\n", top[i].first,
                top[i].second.first.substr(0, 90).c_str(), top[i].second.second.c_str());
        }
    }
    // CROSS-RUNTIME REFERENCES: pointers the program's IR and registries hold into
    // memory they do not own. Each one is a reason the module store cannot be
    // freed once the program has compiled. Counted by field, and by the owning
    // module of the foreign object, so the census names who to fix.
    {
        FlatSet<const TypeInfo*> ownTypes(ir.types.allTypes().begin(), ir.types.allTypes().end());
        FlatSet<const CallableInfo*> ownCallables;
        for (const auto& c : ir.callables.allCallables()) { ownCallables.insert(c.get()); }
        FlatMap<const TypeInfo*, ISymbol> storeOwner;
        ModuleLoader::storeTypeOwners(storeOwner);
        FlatMap<const TypeInfo*, const TypeRegistry*> liveOwner;
        TypeRegistry::liveTypeOwners(liveOwner);
        std::map<std::string, size_t> foreign;
        std::map<std::string, size_t> storeOwnedSites;   // where a store-owned type is held
        const Function* curFn = nullptr;
        const Instruction* curIn = nullptr;
        std::vector<const TypeInfo*> unownedSamples;
        auto noteType = [&](const TypeInfo* t, const char* field) {
            if (!t || ownTypes.count(t)) { return; }
            // `void` has typeId 0 and is never entered in byId_, so it is the
            // program's own when its own registry resolves the name to it.
            if (ir.types.get(t->name, t->module) == t) { return; }
            auto so = storeOwner.find(t);
            std::string owner = so != storeOwner.end() ? (so->second.empty() ? "-" : so->second.c_str())
                              : liveOwner.count(t) ? "a live non-store registry"
                              : "NO LIVE REGISTRY (dangling)";
            foreign[std::string(field) + " type@" + (t->module.empty() ? "-" : t->module.c_str())
                    + " owned-by " + owner]++;
            if (so == storeOwner.end() && !liveOwner.count(t) && unownedSamples.size() < 8
                && std::find(unownedSamples.begin(), unownedSamples.end(), t) == unownedSamples.end()) {
                unownedSamples.push_back(t);
            }
            if (so != storeOwner.end() && curFn) {
                storeOwnedSites[std::string(curFn->name.c_str()) + (curFn->imported ? " [imported] " : " ")
                    + (curIn ? renderInstr(*curIn) : std::string("<signature>"))]++;
            }
        };
        auto noteCallable = [&](const CallableInfo* c, const char* field) {
            if (!c || ownCallables.count(c)) { return; }
            foreign[std::string(field) + " callable@" + (c->module.empty() ? "-" : c->module.c_str())]++;
        };
        for (const auto& fn : ir.functions) {
            if (!fn) { continue; }
            curFn = fn.get();
            curIn = nullptr;
            noteType(fn->returnType, "Function.returnType");
            for (const auto& p : fn->params) { noteType(p.second, "Function.params"); }
            noteCallable(fn->callable, "Function.callable");
            for (const auto& bb : fn->blocks) {
                if (!bb) { continue; }
                for (const Instruction& in : bb->instructions) {
                    curIn = &in;
                    noteType(in.callReturnType(), "Instr.callReturnType");
                    for (const TypeInfo* t : in.callArgTypes()) { noteType(t, "Instr.callArgTypes"); }
                    noteCallable(in.callTarget(), "Instr.callTarget");
                }
            }
        }
        curFn = nullptr;
        for (const TypeInfo* t : ir.types.allTypes()) {
            if (t) { noteCallable(t->destructor_, "TypeInfo.destructor_"); }
        }
        for (const TypeInfo* t : unownedSamples) {
            std::fprintf(stderr, "[mem-report]   unowned type '%s' typeId=%u ptr=%p\n",
                t->name.c_str(), (unsigned)t->typeId, (const void*)t);
        }
        for (const auto& kv : storeOwnedSites) {
            std::fprintf(stderr, "[mem-report]   store-owned type at: %s  x%zu\n", kv.first.c_str(), kv.second);
        }
        size_t total = 0;
        for (const auto& kv : foreign) { total += kv.second; }
        std::fprintf(stderr, "[mem-report] cross-Runtime references from the program: %zu\n", total);
        for (const auto& kv : foreign) {
            std::fprintf(stderr, "[mem-report]   %-60s %zu\n", kv.first.c_str(), kv.second);
        }
    }
    std::fprintf(stderr, "[mem-report] live IR Functions (process): %lld; the program's own IR holds %zu\n",
        (long long)LiveFunctionTally::live(), ir.functions.size());
    std::fprintf(stderr, "[mem-report] live AST nodes (process): %lld (~%lld MB at sizeof)\n",
        (long long)Node::liveNodeCount(),
        (long long)(Node::liveNodeCount() * (int64_t)sizeof(Node) / (1024 * 1024)));
    phorm_dump_private_regions(25);
    phorm_alloc_sites_report(40, 4);
    std::fflush(stderr);
}

std::unique_ptr<Program> Runtime::compileFrontEnd(const Strng& source, OptLevel level) {
    if (programCompiled_)
        throw std::logic_error("Runtime: a Runtime compiles one program; construct a fresh Runtime for the next");
    programCompiled_ = true;
    ModuleLoader::setOptLevel(static_cast<int>(level));
    ModuleLoader::startCompile();
    // parse() drives no module loading; compile the program's import DAG through the parallel-first
    // driver and import the closure here first, so the subsequent parse/typecheck/IRGen consume it
    // from the store.
    memPhase("start", nullptr);
    precompileImports(std::string(source.c_str()));
    memPhase("imports", nullptr);
    // A static library's code is in its archive, which only an image links: a run here would
    // compile its module from the pmod instead, which is not the archive's code.
    if (aotOutput.empty())
        for (const auto& [mod, iface] : ctx.importedInterfaces)
            if (iface && iface->staticLibrary)
                throw std::runtime_error(std::string("module '") + mod.c_str() + "' is a static "
                                         "library (" + iface->staticLibrary->archive + "); it links "
                                         "only into an --aot image. Run the program against the "
                                         "module's source instead");

    std::unique_ptr<Program> ast;
    try {
        compile_timing::PhaseScope _jtParse(compile_timing::Phase::Parse);
        ast = parse(source, "<input>", ISymbol{});
    } catch (const std::exception& e) {
        // A lexer/parse throw must not swallow diagnostics already collected before
        // it. Canonical case: a misplaced (mid-file) import is rejected with a
        // proper "must appear before all other declarations" diagnostic, then a
        // backtick `#literal` later in the file throws from the lexer because its
        // owning module never loaded -- letting that throw escape would hide the
        // real cause behind the symptom. If the parser already recorded errors
        // (it catches lexer throws per-statement and re-diagnoses them with a source
        // location before recovery re-throws), keep just those -- adding e.what()
        // would duplicate the located one. Only synthesize a diagnostic when the
        // throw is the sole error.
        if (!diag.hasErrors())
            diag.error(Strng(e.what()), SourceLocation(), "");
        return nullptr;
    }
    if (!ast || diag.hasErrors()) return nullptr;
    memPhase("parse", nullptr);

    // Create the program's IRGen up-front so it's the SAME instance that
    // (a) drives comptime-eval pre-synthesis of struct/enum lifecycle glue
    // during typecheck (see Runtime::typeCheck lifecycleGen overload), and
    // (b) generates the final IR. Sharing keeps synthesized dtor/copy/move
    // Function bodies live in the IR the JIT walks, so their dispatch slots get
    // set correctly: a throwaway typecheck IRGen absorbed the synthesized bodies
    // and then died, leaving a silent null dispatch slot -> RIP=0 the first time
    // the drop fired (bench/log_accuracy.phorm exit-teardown segfault). It is the
    // Runtime member because the lazy-IR import closure (runPipeline) reaches it
    // via programGen_ after generate().
    programGen_ = std::make_unique<IRGen>(this, ctx);
    programGen_->setOptLevel(static_cast<int>(level));
    bool tcOk = [&] {
        compile_timing::PhaseScope _jtTc(compile_timing::Phase::TypeCheck);
        return typeCheck(*ast, *programGen_);
    }();
    if (!tcOk) return nullptr;
    return ast;
}

// The callables the program reaches: from its own code (the script's functions, or a shared
// library's exports), its entry points and hooks, its threadlocal destructors, its
// function-pointer globals, every F(addr) site and what a linked static library names, through
// each instruction that names a callable
// (a CALL, a TAIL_JMP, a FUNC_ADDR; a DROP is a destructor CALL by now), an #asm block's named callees, an actor body's frame
// destructor and a function's charging version. A function the IR holds but nothing reaches --
// a specialization a cached module's types brought in -- is not live. An image fails on an id
// past the live ones, so a missed reference cannot pass silently.
static FlatSet<const CallableInfo*> programLiveCallables(IR& ir, ISymbol sharedModule) {
    CallableRegistry& callables = ir.callables;
    FlatSet<const CallableInfo*> live;
    FlatSet<const Function*> seen;
    std::vector<const Function*> work;
    FlatMap<const Function*, const Function*> dtorOfBody;
    // The functions this IR holds: a callable's `function` can be another IR's (an imported
    // module's, possibly gone), so only these are walked; such a callable is still live itself.
    FlatSet<const Function*> held;
    for (const auto& f : ir.functions)
        if (f) {
            held.insert(f.get());
            if (const Function* body = frameDtorBodyOf(*f, callables)) dtorOfBody[body] = f.get();
        }
    for (auto* list : {&ir.depInitFunctions, &ir.depThawFunctions, &ir.depFiniFunctions,
                       &ir.depEntryFunctions, &ir.depExitFunctions})
        for (Function* f : *list) held.insert(f);
    auto reachFn = [&](const Function* f) {
        if (f && held.count(f) && seen.insert(f).second) work.push_back(f);
    };
    auto reach = [&](const CallableInfo* ci) {
        for (; ci && live.insert(ci).second; ci = ci->actorCharging) reachFn(linkedFunction(ci));
    };
    for (const auto& f : ir.functions)
        if (f && f->callable && f->callable->module == sym::NO_MODULE) reachFn(f.get());
    if (!sharedModule.empty())
        for (const AotExport& ex : aotSharedExports(ir, sharedModule)) reach(ex.callable);
    for (Function* f : {ir.mainFunction, ir.initFunction, ir.finiFunction, ir.thawFunction, ir.entryFunction,
                        ir.exitFunction, ir.tlsDtorFunction})
        reachFn(f);
    for (auto* list : {&ir.depInitFunctions, &ir.depThawFunctions, &ir.depFiniFunctions,
                       &ir.depEntryFunctions, &ir.depExitFunctions})
        for (Function* f : *list) reachFn(f);
    for (const TlsDestructor& d : tlsDestructors(ir)) reach(callables.getByFuncId(d.funcId));
    for (const CallableInfo* ci : functionPointerGlobalTargets(ir, callables)) reach(ci);
    // Every F(addr) site: its slot is the image's whatever reaches it, so it is never left out.
    for (const CallableInfo* site : callables.allForeignBindSites()) reach(site);
    // What a linked static library's code reaches: the functions it calls by symbol, whose bodies
    // the image supplies, and what it names through the table. Its archive was compiled to reach
    // those, whether or not the program's own code does.
    for (const auto& [mod, iface] : ir.ctx.importedInterfaces) {
        if (!iface || !iface->staticLibrary) continue;
        const AotLibraryManifest& m = *iface->staticLibrary;
        const bool charging = ir.ctx.chargingLibraries.count(mod) != 0;
        auto reachName = [&](const std::string& name) { reach(callables.resolveCallName(ISymbol::intern(name))); };
        for (const std::string& name : m.required) reachName(name);
        if (charging)
            for (const std::string& name : m.charging.required) reachName(name);
        for (const std::string* name : aotLibraryTableNames(m, charging)) reachName(*name);
    }
    while (!work.empty()) {
        const Function* f = work.back();
        work.pop_back();
        reach(f->callable);
        if (auto d = dtorOfBody.find(f); d != dtorOfBody.end()) reachFn(d->second);
        for (const auto& blk : f->blocks)
            for (const auto& instr : blk->instructions)
                if (namesCallable(instr)) reach(callTargetOf(instr, callables));
        for (const auto& pl : f->asmBlockPayloads)
            for (const auto& [idx, name] : pl.callees) reach(callables.resolveCallName(name));
    }
    return live;
}

// The post-pipeline IR of every function, block by block: the `dump-code=ir` text.
// The program's dispatch ids in (module, mangled name) order rather than
// registration order -- the parallel compile registers a cross-module specialization when a
// thread first reaches it, so the ids, and any code that holds one as a value, varied from run
// to run. At the link barrier: the IR is complete, and nothing has built a dispatch table, laid
// out an image or run. Besides the registry, ids live in each Function's copy and in an #asm
// call's `imm` (rebound from its name).
//
// Numbered first, the callables the program REACHES (programLiveCallables), so the ids do not
// depend on what else the registry holds: a module loaded from its pmod brings its types, and
// with them their members and lifecycle glue, which a fresh compile of it registers only on
// demand -- 153 more ids in a warm compile of one program than in a cold one.
// Drop from the program what it does not reach and did not write: lifecycle glue (a body no
// declaration produced) and imported functions, that no live callable names. A compile builds
// glue for whatever its drains held -- every type the registry has, and a warm compile's
// registry holds what its module images brought, which a cold one registers in those modules'
// own compiles -- and a served body brings what it calls. Comptime evals drain into the program
// during type checking, while generic specializations can still be made, which is why the glue
// is built then and dropped here rather than built only on demand. The program's
// own declared functions stay, reached or not.
static void pruneUnreachedFunctions(IR& ir, const FlatSet<const CallableInfo*>& live) {
    FlatSet<const Function*> roots;
    for (Function* f : {ir.mainFunction, ir.initFunction, ir.finiFunction, ir.thawFunction, ir.entryFunction,
                        ir.exitFunction, ir.tlsDtorFunction})
        roots.insert(f);
    for (auto* list : {&ir.depInitFunctions, &ir.depThawFunctions, &ir.depFiniFunctions,
                       &ir.depEntryFunctions, &ir.depExitFunctions})
        for (Function* f : *list) roots.insert(f);
    auto unreached = [&](const std::unique_ptr<Function>& f) {
        if (!f || roots.count(f.get()) || !f->callable || live.count(f->callable)) return false;
        return f->callable->module != sym::NO_MODULE || f->declaredName.empty();
    };
    for (const auto& f : ir.functions)
        if (unreached(f) && linkedFunction(f->callable) == f.get()) f->callable->function = nullptr;
    ir.functions.erase(std::remove_if(ir.functions.begin(), ir.functions.end(), unreached), ir.functions.end());
}

static void canonicalizeProgramFuncIds(IR& ir, ISymbol sharedModule) {
    // A library's C-export function-pointer sites are the image's, registered here so they are
    // numbered with the program rather than past it.
    if (!sharedModule.empty())
        for (const AotExport& ex : aotSharedExports(ir, sharedModule)) aotExportFnPtrSites(ir.callables, ex);
    const FlatSet<const CallableInfo*> live = programLiveCallables(ir, sharedModule);
    pruneUnreachedFunctions(ir, live);
    const std::vector<uint32_t> remap = ir.callables.canonicalizeFuncIds(live);
    FlatSet<const Function*> done;
    auto fix = [&](Function* f) {
        if (!f || !done.insert(f).second) return;
        if (f->funcId != UINT32_MAX && f->funcId < remap.size()) f->funcId = remap[f->funcId];
        for (auto& pl : f->asmBlockPayloads)
            for (const auto& [idx, name] : pl.callees) {
                const CallableInfo* ci = ir.callables.resolveCallName(name);
                if (!ci || idx >= pl.instructions.size())
                    throw std::runtime_error(std::string("link: #asm in '") +
                                             f->name.c_str() + "' names '" + name.c_str() +
                                             "', which does not resolve");
                pl.instructions[idx].imm = static_cast<int64_t>(ci->funcId);
            }
    };
    for (auto& f : ir.functions) fix(f.get());
    for (auto* list : {&ir.depInitFunctions, &ir.depThawFunctions, &ir.depFiniFunctions,
                       &ir.depEntryFunctions, &ir.depExitFunctions})
        for (Function* f : *list) fix(f);
    if (kDumpFuncIds.asBool()) {
        FlatSet<uint32_t> withBody;
        for (const auto& f : ir.functions)
            if (f && f->funcId != UINT32_MAX) withBody.insert(f->funcId);
        for (uint32_t id = 0; id < ir.callables.numFuncIds(); ++id) {
            const CallableInfo* ci = ir.callables.getByFuncId(id);
            fprintf(stderr, "[func-id] %u %s %s %s\n", id, ci ? ci->module.c_str() : "?",
                    ci ? ci->mangledName.c_str() : "?", withBody.count(id) ? "body" : "-");
        }
    }
}

static std::string renderIrDump(const IR& ir, bool includeImported) {
    std::ostringstream out;
    for (const auto& func : ir.functions) {
        if (!func || (func->imported && !includeImported)) continue;
        out << "; ===== " << func->name.c_str()
            << " (stackSize=" << func->stackSize << ") =====\n";
        for (const auto& block : func->blocks) {
            if (!block) continue;
            out << "  " << block->label.c_str() << ":\n";
            for (size_t i = 0; i < block->instructions.size(); ++i)
                out << "    [" << i << "] " << renderInstr(block->instructions[i]) << "\n";
        }
        out << "\n";
    }
    return out.str();
}

void startMemReportAfter() {
    // A second report while the program runs: the first can only say what compilation
    // left behind, not what the program itself allocates. Detached, reads process-wide
    // state only, never the IR (which this frame may have released by then).
    static const int reportAfterSec = kMemReportAfter.asInt();
    if (reportAfterSec > 0) {
        std::thread([]() {
            std::this_thread::sleep_for(std::chrono::seconds(reportAfterSec));
            size_t rssKB = 0, peakKB = 0, privKB = 0;
            phorm_process_memory(&rssKB, &peakKB, &privKB);
            std::fprintf(stderr, "[mem-report-after %ds] private=%zu MB ws=%zu MB peak_ws=%zu MB "
                "phorm_heap=%lld MB in %lld allocs\n", reportAfterSec,
                privKB / 1024, rssKB / 1024, peakKB / 1024,
                (long long)(phorm_live_alloc_bytes() / (1024 * 1024)),
                (long long)phorm_live_alloc_count());
            ModuleLoader::StoreStats st = ModuleLoader::storeStats();
            std::fprintf(stderr, "[mem-report-after %ds] open compile sessions=%d; module store: %zu modules, "
                "%zu live Runtimes, %zu spec entries, %zu KB spec bodies; live IR Functions (process) %lld; "
                "live AST nodes %lld\n", reportAfterSec,
                ModuleLoader::openSessionCount(), st.modules, st.liveRuntimes, st.specEntries,
                st.specBodyBytes / 1024, (long long)LiveFunctionTally::live(),
                (long long)Node::liveNodeCount());
            phorm_dump_private_regions(25);
            phorm_alloc_sites_report(40, 4);
            std::fflush(stderr);
        }).detach();
    }
}

std::unique_ptr<IR> Runtime::compileProgramIR(const Strng& source, OptLevel level,
                                              std::unique_ptr<Program>& ast,
                                              std::optional<int64_t>& result) {
    ast = compileFrontEnd(source, level);
    // Warnings too when the compile failed: a warning often explains the error beside it.
    diag.printAll(true);
    if (!ast) return nullptr;
    IRGen& gen = *programGen_;
    memPhase("typecheck", nullptr);

    // P4.8 — dump post-expansion AST when --expand-macros was set.
    // typeCheck has run the decorator expander, so any @<expr> wrappers
    // are gone from the program statements; the AST as printed here is
    // what gets handed to IRGen.
    if (g_expand_macros) {
        std::cout << "// --- post-expansion source ---\n";
        for (auto& stmt : ast->statements) {
            if (stmt) stmt->prettyPrint(0, std::cout);
        }
        std::cout << "// --- end ---\n";
        result = 0;
        return nullptr;
    }

    // Reuse the same `gen` used by typeCheck : any synthesized dtor / copy /
    // move glue built into gen's heldIR during typecheck comes along for the
    // ride, so compileAll below setEntry's their JIT dispatch slots.
    auto ir = [&] {
        compile_timing::PhaseScope _jtIr(compile_timing::Phase::IRGen);
        return generateIR(*ast, level, gen);
    }();

    if (!ir) {
        return nullptr;
    }
    memPhase("irgen", nullptr);
    if (afterIrGen) afterIrGen(*ir);
    return ir;
}

bool Runtime::compileBackendAndDump(IR& ir, OptLevel level, bool dumpPlaced) {
    const std::string& dumpKind = codeDumpRequest.kind;
    {
        compile_timing::OrchScope _o("main-backend-drive");
        if (codeDumpRequest.phase >= 0)
            runPipeline(ir, phaseLadderConfig(codeDumpRequest.phase));
        else
            runPipeline(ir, level);
    }
    memPhase("backend", nullptr);
    // The link barrier: the program's IR is complete; the dumps, the AOT writers, the JIT and
    // the interpreter all follow.
    canonicalizeProgramFuncIds(ir, aotSharedModule);

    if (g_dump_ir) {
        dumpIR(ir);
    }

    if (dumpKind == "ir") {
        codeDump_ = renderIrDump(ir, codeDumpRequest.includeImported);
        return true;
    }
    if (!aotOutput.empty()) {
        if (aotSharedModule.empty())
            writeAotImage(ir, aotOutput, aotSubsystem);
        else
            writeAotSharedLibrary(ir, aotSharedModule, aotOutput);
        return true;
    }
    if (g_norun && !dumpPlaced) {
        return true;
    }
    return false;
}

void Runtime::releaseCompileState(std::unique_ptr<Program>& ast, IR& ir) {
    // Nothing the program executes reads the compile's own state, so it dies here rather than
    // with the Runtime. The IRGen first: it may point into the AST.
    programGen_.reset();
    programIR_ = nullptr;
    ir.constRowBuilders.clear();
    ctx.releaseCompileOnlyState();
    ast.reset();
    compileStateReleased_ = true;
    memPhase("compile-state-released", nullptr);
    reportRetainedMemory(ir);
    startMemReportAfter();
}

bool Runtime::runInterpreted(std::unique_ptr<IR>& ir, bool dumpPlaced, uint64_t stragglersBefore,
                             std::optional<int64_t>& result) {
    const std::string& dumpKind = codeDumpRequest.kind;
    bool imageRun = false;
    // On the heap for the same reason: the Interpreter holds the JIT's code, which a straggler
    // may still be executing, so it is released rather than destroyed when the run kept memory.
    auto interpOwner = std::make_unique<Interpreter>(*ir, *image_);
    struct ReleaseIfKept {
        std::unique_ptr<Interpreter>& owned;
        uint64_t before;
        ~ReleaseIfKept() {
            if (phorm_teardown_kept_memory_runs() != before) (void)owned.release();
        }
    } releaseInterpIfKept{interpOwner, stragglersBefore};
    Interpreter& interp = *interpOwner;
    // Foreign-pointer binds go into the registry of the program that is ABOUT
    // TO RUN, never the one that compiled a site. `F(addr)` reaches its slot
    // with FUNC_ADDR by NAME precisely because an imported module's callables
    // are re-registered here under fresh funcIds -- so the id that arrives at
    // __bind_foreign is this Runtime's, and binding it into the module's
    // compile-time registry would write to a table that does not own it.
    NativeEntryBuilderScope _nativeEntries(interp);
    phorm_set_foreign_bind_target(&ir->callables);
    if (!programArgs.empty()) {
        interp.setProgramArgs(programArgs);
    }

    if (!jit_disabled()) {
        if (dumpPlaced) interp.jitCompiler().captureCodeDump();
        // Loop B: per-function native emit -- each emitForPlacement is one Emit job.
        interp.jitCompileAll(g_dump_trace);
        if (dumpPlaced) {
            codeDump_ = interp.jitCompiler().renderCodeDump(
                interp.getProgram(), dumpKind == "asm", codeDumpRequest.includeImported);
            result = 0;
            return true;
        }
        // Under JIT the IR is not kept: every body
        // the JIT emitted is freed now, before the program runs.
        memPhase("jit", nullptr);
        size_t kept = 0;
        size_t released = interp.releaseNativeCompiledBodies(&kept);
        memPhase("ir-released", nullptr);
        static const bool memReport = kMemReport.asBool();
        if (memReport) {
            std::fprintf(stderr, "[mem-report] JIT: released the IR of %zu functions; %zu without native code%s\n",
                released, kept, kept ? " (so none released)" : "");
            for (const auto& fn : interp.getProgram().functions)
                if (fn && !fn->nativeCode)
                    std::fprintf(stderr, "[mem-report]   no native code: %s (callable=%p funcId=%u)\n",
                        fn->name.c_str(), (void*)fn->callable, fn->funcId);
        }
        // Every entry point native: the image is the whole program.
        // Leave this scope -- the Interpreter goes -- and run the image alone, below.
        if (interp.imageComplete()) {
            phorm_set_foreign_bind_target(&image_->callableSlots);
            imageRun = true;
        }
    } else {
        // UNCONDITIONAL -- see the sibling call site for why this is not a JIT
        // concept and not a probe.
        interp.jitBuildTrampolineTable();
        // Interpreter-only path : fuse primitive super-instruction
        // patterns into ENTER_FRAME / LEAVE_FRAME / CMP_RI_J{cc} /
        // TEST_RR_J{cc}. The CFG pipeline produces only primitive IR
        // so pmod cache content stays JIT-invariant ; the dispatcher's
        // single-step super-instruction handlers provide the
        // interpreter-loop speed. JIT skips this -- the byte emitter consumes
        // primitives directly.
        if (!kNoFuse) {
            fuseSuperInstructions(interp.getProgram());
        }
    }

    if (!imageRun) {
        // Hand the IR to the Runtime BEFORE running, not after: g_allocLookupIr
        // points into it and the leak report runs after we return -- or after a
        // throw out of run(). Moved only on the normal return, a program that threw
        // (a coroutine's double-free diagnostic does) destroyed the IR during
        // unwinding with the pointer still set, and the next phorm_dump_allocs
        // walked freed blocks: a SIGSEGV under glibc, a silent stale read on
        // Windows. Moving the unique_ptr does not move the IR OBJECT, so the
        // reference `interp` holds stays valid and every recorded Instruction*
        // keeps its address; ~Runtime clears the pointer with it.
        retainedIR_ = std::move(ir);
        g_allocLookupIr = &interp.getProgram();

        {
            compile_timing::JobScope _jtExec(compile_timing::JobKind::Execute,
                                             sym::NO_MODULE, sym::NO_MODULE, 0);
            interp.run(g_dump_trace);
        }
        result = interp.getReturnValue();
        return true;
    }
    return false;
}

std::optional<int64_t> Runtime::run(const Strng& source, OptLevel level) {
    phorm_run_phase("compile starting");
    const std::string& dumpKind = codeDumpRequest.kind;
    const bool dumpPlaced = (dumpKind == "asm" || dumpKind == "bytes");
    if (!dumpKind.empty() && dumpKind != "ir" && !dumpPlaced)
        throw std::runtime_error("dump-code: unknown kind '" + dumpKind + "' (ir, asm or bytes)");
    if (codeDumpRequest.phase >= 0 && dumpKind.empty())
        throw std::runtime_error("dump-phase: applies only to a code dump (set dump-code)");
    if (!aotOutput.empty() && !dumpKind.empty())
        throw std::runtime_error("aot: --aot writes an exe and dump-code prints code; run them separately");
    // Placed code exists only under the JIT, and the pipeline is JIT-invariant (the
    // interpreter's super-instruction fusion runs after it), so a placed-code dump compiles
    // exactly as a JIT run of the script does.
    std::optional<FlagOverride> dumpUnderJit;
    if (dumpPlaced) dumpUnderJit.emplace("jit", "1");

    // Job-record timing: enable if any timing flag is set. Sticky: never turn OFF capture a
    // caller (e.g. conphorm's test_main) explicitly enabled -- only ever turn it ON from a
    // flag. The CLI starts disabled so flags decide. No reset() here: records only accumulate
    // after g_enabled turns on (empty before), so a single CLI compile reports just itself and
    // a whole-suite capture (conphorm) accumulates every compile -- resetting would wipe the
    // aggregate mid-suite whenever a test uses this Runtime::run path.
    // kTimingsDump is in this list because it is a CONSUMER of these records: with
    // collection off it reports an empty array, so the dump path alone produced no
    // Gantt data. The print side had the same omission (phorm/main.cpp).
    static const bool anyTimings = kCompileTimings.asBool() || kTimingsDetail.asBool()
                                || kEmitTimings.asBool() || !kTimingsDump.asStr().empty();
    compile_timing::setEnabled(compile_timing::enabled() || anyTimings);

    // Job-record timing: the consumer program's own compile is the Main job. Its
    // parse/typecheck/irgen are phases below; the module DAG jobs kicked off by
    // precompileImports nest under it and are excluded from Main's self-time.
    compile_timing::JobScope _jtMain(compile_timing::JobKind::Main, sym::NO_MODULE, sym::NO_MODULE, 0);

    // import-DAG-drive is broken down inside ParallelCompiler::compile (dag-build / dag-setup /
    // dag-drain-spin) via OrchScope; the importDependency loop is its own Import job.
    //
    // The compile holds a CompileSession, closed before the program runs: once the program is
    // compiled nothing it executes reads the module store, and closing the last session frees every
    // imported module's compile state. Optional
    // so it can end mid-function; every early return below also releases it.
    std::optional<CompileSession> session;
    session.emplace();
    std::unique_ptr<Program> ast;
    std::optional<int64_t> result;
    std::unique_ptr<IR> ir = compileProgramIR(source, level, ast, result);
    if (!ir) return result;

    if (compileBackendAndDump(*ir, level, dumpPlaced)) return 0;

    session.reset();
    memPhase("session-closed", nullptr);
    releaseCompileState(ast, *ir);
    image_ = std::make_unique<ProgramImage>();
    // A panic whose teardown left actors or threads running (phorm_stop_runtimes) is counted;
    // their bodies can still reach this run's code, globals and IR, so if the count moves
    // while this run is live, ~Runtime keeps what the Runtime owns instead of freeing it.
    struct KeepIfStragglers {
        bool& keep;
        uint64_t before;
        ~KeepIfStragglers() {
            if (phorm_teardown_kept_memory_runs() != before) keep = true;
        }
    } keepIfStragglers{keptMemory_, phorm_teardown_kept_memory_runs()};
    if (runInterpreted(ir, dumpPlaced, keepIfStragglers.before, result)) return result;
    // the Interpreter is gone: nothing below reads it

    // The image is the whole program, so everything the compile built dies before main: the IR
    // and the compile context (both registries, every segment it held). What the run reads --
    // code, dispatch table, data, entries, symbols, foreign-bind slots -- is the image's.
    // `image-quarantine` keeps the context instead, with every registry read throwing its own
    // name: the detector for a reader this list missed, which would otherwise read freed memory.
    static const bool quarantineOnly = kImageQuarantine.asBool();
    if (quarantineOnly) {
        ctx.types.quarantine();
        ctx.callables.quarantine(&image_->callableSlots);
    } else {
        ir.reset();
        ctxStorage_.reset();
    }
    memPhase("compile-released", nullptr);
    compile_timing::JobScope _jtExec(compile_timing::JobKind::Execute,
                                     sym::NO_MODULE, sym::NO_MODULE, 0);
    return runProgramImage(*image_, programArgs);
}

TypeCheckResult Runtime::tryTypeCheck(const Strng& source) {
    reset();
    ModuleLoader::startCompile();
    // parse() loads no modules: compile the program's import DAG into the store first, as run() does
    // (needs an open CompileSession).
    precompileImports(std::string(source.c_str()));
    Parser parser(source, ctx, diag);
    auto program = parser.parse();

    if (diag.hasErrors()) {
        return {false, diag.formatErrors(false)};  // No color for easier parsing
    }

    TypeChecker checker(*this, ctx, diag);
    checker.checkWithExpansion(*program);

    if (diag.hasErrors()) {
        return {false, diag.formatErrors(false)};  // No color for easier parsing
    }

    return {true, ""};
}

void Runtime::reset() {
    diag = DiagnosticEngine();
}
