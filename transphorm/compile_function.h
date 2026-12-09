#pragma once

// Name of the Phorm function whose BACKEND is currently being compiled on THIS
// thread (a work-stealing compile-pool worker, or the main thread's serial tail).
// Set via CompileFnScope by OptimizationPipeline::run (every pipeline entry) and
// around pipelineOneFunction (which adds the emit tail). Read by diagnostics that
// fire during compilation and have no interpreter context: the crash dumper, and
// throws on a broken compiler invariant (a stale liveness query). Points into
// Function::name's buffer, which outlives the scope.
inline thread_local const char* t_currentCompileFn = nullptr;

// RAII: publish `name` as this thread's function-being-compiled for the dynamic
// scope, restoring the previous one on exit (spec builds nest: a served spec
// pipelines mid-build of another).
struct CompileFnScope {
    const char* prev;
    explicit CompileFnScope(const char* name) : prev(t_currentCompileFn) {
        t_currentCompileFn = name;
    }
    ~CompileFnScope() { t_currentCompileFn = prev; }
    CompileFnScope(const CompileFnScope&) = delete;
    CompileFnScope& operator=(const CompileFnScope&) = delete;
};
