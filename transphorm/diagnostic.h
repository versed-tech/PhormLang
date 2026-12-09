#pragma once

//#include <string>
#include <transphorm/ISymbol.h>
#include <transphorm/source_location.h>
#include <transphorm/Strng.h>

#include <string>
#include <vector>
#include <memory>
#include <iostream>
#include <stdexcept>

/**
 * Diagnostic Severity Levels
 *
 * ERROR:   Compilation cannot continue (type errors, syntax errors)
 * WARNING: Potential issues but compilation can continue (unused vars)
 * NOTE:    Additional information related to an error/warning
 */
enum class DiagnosticSeverity {
    ERROR,
    WARNING,
    NOTE
};

/**
 * Individual Diagnostic Message
 *
 * Represents a single error, warning, or note with:
 * - Severity level
 * - Location in source code
 * - Primary message
 * - Optional suggestion for fix
 */
struct Diagnostic {
    DiagnosticSeverity severity;
    SourceLocation location;
    Strng message;
    Strng suggestion;  // Optional fix suggestion

    Diagnostic(DiagnosticSeverity sev, SourceLocation loc, Strng msg, Strng sug)
        : severity(sev), location(loc), message(std::move(msg)), suggestion(std::move(sug)) {}

    // Get severity as string for display
    Strng severityString() const {
        switch (severity) {
            case DiagnosticSeverity::ERROR:   return "error";
            case DiagnosticSeverity::WARNING: return "warning";
            case DiagnosticSeverity::NOTE:    return "note";
            default: return "unknown";
        }
    }

    // Get ANSI color code for severity
    Strng colorCode() const {
        switch (severity) {
            case DiagnosticSeverity::ERROR:   return "\033[1;31m"; // Bold red
            case DiagnosticSeverity::WARNING: return "\033[1;33m"; // Bold yellow
            case DiagnosticSeverity::NOTE:    return "\033[1;36m"; // Bold cyan
            default: return "";
        }
    }

    static Strng resetColor() {
        return "\033[0m";
    }
};

/**
 * Diagnostic Engine
 *
 * Collects and reports errors, warnings, and notes during compilation.
 *
 * Features:
 * - Multiple error reporting (doesn't stop at first error)
 * - Source code snippet display with highlighting
 * - Color-coded output (error/warning/note)
 * - Fix suggestions
 * - Statistics (error/warning counts)
 *
 * Example output:
 *
 *   error: Type mismatch in assignment
 *     --> main.phorm:42:9
 *      |
 *   42 |     x = "hello";
 *      |         ^^^^^^^ expected 'int', found 'string'
 *      |
 *      = help: try converting to int with parseInt()
 */
class DiagnosticEngine {
public:
    DiagnosticEngine() = default;
    ~DiagnosticEngine() = default;

    // Register a source buffer and return a fresh sourceId for it. Every
    // Parser/Lexer that consumes a buffer must call this (typically via the
    // auto-registering Parser constructor) so diagnostics fired against
    // nodes from that buffer can resolve back to the right text. Buffers
    // accumulate for the lifetime of the engine; they are not unregistered.
    //
    // `name` is an optional human-readable label (e.g. "main", "#insert at
    // foo.phorm:42") shown in error headers. Empty name keeps the bare
    // "--> line N:M" format.
    int registerSource(const Strng& code, const Strng& name) {
        return registerSource(code, name, SourceLocation());
    }

    // Three-arg form lets the caller record where the buffer was created
    // (e.g. the `#insert` directive's location). LSP consumers walk this
    // chain to remap diagnostics in synthetic buffers back to the user's
    // file.
    int registerSource(const Strng& code, const Strng& name, SourceLocation origin) {
        Buffer buf;
        buf.code = code;
        buf.lines = splitIntoLines(code);
        buf.name = name;
        buf.origin = origin;
        int id = static_cast<int>(buffers_.size());
        buffers_.push_back(std::move(buf));
        return id;
    }

    // Convenience for callers that have only a buffer and no label.
    int setSourceCode(const Strng& code) {
        return registerSource(code, Strng(""));
    }

    // Label a buffer registered before its file was known (the Parser registers
    // in its constructor; the path arrives with setSourcePath).
    void nameSource(int sourceId, const Strng& name) {
        if (sourceId < 0 || sourceId >= static_cast<int>(buffers_.size()))
            throw std::logic_error("DiagnosticEngine::nameSource: no buffer " + std::to_string(sourceId));
        buffers_[sourceId].name = name;
    }

    // Emit error (stops compilation if any errors exist)
    void error(const Strng& msg, SourceLocation loc, const Strng& suggestion) {
        diagnostics.emplace_back(DiagnosticSeverity::ERROR, loc, msg, suggestion);
        errorCount++;
    }

    // Emit warning (compilation continues)
    void warning(const Strng& msg, SourceLocation loc, const Strng& suggestion) {
        diagnostics.emplace_back(DiagnosticSeverity::WARNING, loc, msg, suggestion);
        warningCount++;
    }

    // Emit note (additional context for previous error/warning)
    void note(const Strng& msg, SourceLocation loc, const Strng& suggestion) {
        diagnostics.emplace_back(DiagnosticSeverity::NOTE, loc, msg, suggestion);
    }


    // Legacy API compatibility (for gradual migration)
    void emit(const Strng& msg) {
        // Default to error with no location
        error(msg.c_str(), SourceLocation(), "");
    }

    // Legacy API - emit error for a node (uses node's location)
    void emit(const struct Node& node);  // Forward declaration, implemented below

    // Check if any errors were reported
    bool hasErrors() const {
        return errorCount > 0;
    }

    // Number of ERRORS emitted so far (excludes warnings/notes). Use this —
    // not count() (which is diagnostics.size(), all severities) — to detect
    // whether a sub-parse / sub-check FAILED: a benign warning or note must
    // not be mistaken for failure (e.g. #literal-spliced source that emits a
    // note still type-checks fine).
    size_t numErrors() const {
        return errorCount;
    }

    // Whether an error / a warning containing `message` was reported
    bool hasError(const Strng& message) const {
        return hasMessage(DiagnosticSeverity::ERROR, message);
    }
    bool hasWarning(const Strng& message) const {
        return hasMessage(DiagnosticSeverity::WARNING, message);
    }

    // Check if any warnings were reported
    bool hasWarnings() const {
        return warningCount > 0;
    }

    // Get total diagnostic count
    size_t count() const {
        return diagnostics.size();
    }

    // Speculative-parse support: mark the current diagnostic state, attempt a
    // parse, and rewind (discarding any diagnostics emitted in between) if it
    // doesn't pan out. Used by the parser's buffer-first bracket dispatch — a
    // failed buffer-literal trial must leave no errors behind before the body
    // is re-routed to the `[` handler.
    //
    // ALSO by the explicit-generic-argument trial (`name < ...`), which has the same shape
    // and is the reason to reach for this rather than to avoid speculating: restoring the
    // lexer undoes the token position but does not unsay a diagnostic, and one from an
    // interpretation the compiler ABANDONED names a construct the user never wrote.
    // (`while (at < len(wire))`, where `at` is a local AND array's exported generic, would
    // report "Unknown type 'len'" that way.) Any new speculative parse belongs here too.
    struct Mark { size_t diags; size_t errs; size_t warns; };
    Mark mark() const { return { diagnostics.size(), errorCount, warningCount }; }
    void rewind(Mark m) {
        // erase (not resize) — Diagnostic has no default ctor, so resize's
        // value-construction path won't instantiate.
        if (m.diags <= diagnostics.size())
            diagnostics.erase(diagnostics.begin() + m.diags, diagnostics.end());
        errorCount = m.errs;
        warningCount = m.warns;
    }

    // Iterate all diagnostics (for LSP / tooling consumers)
    const std::vector<Diagnostic>& all() const {
        return diagnostics;
    }

    // The i-th diagnostic, to move it: a sub-parse of spliced text reports positions within
    // that text, which its caller then places where the text was written.
    Diagnostic& at(size_t i);

    // Print to stderr. Thin wrappers over the format* renderers below.
    void printAll(bool useColor) const;
    void printErrors(bool useColor) const;

    // Render the same output to a string, for callers that need the diagnostic
    // TEXT rather than a side effect -- e.g. Runtime::tryTypeCheck filling
    // TypeCheckResult::errorMessage, or an LSP surfacing errors to an editor.
    // Swapping std::cerr's streambuf around a print* call instead would make the
    // returned text depend on process-global stream state (and silently race any
    // other thread writing to cerr during a parallel compile).
    [[nodiscard]] std::string formatAll(bool useColor) const;
    [[nodiscard]] std::string formatErrors(bool useColor) const;

    // Clear all diagnostics. Does NOT clear registered source buffers — old
    // nodes may still hold sourceIds pointing into them and we want their
    // snippets to keep resolving.
    void clear() {
        diagnostics.clear();
        errorCount = 0;
        warningCount = 0;
    }

    // Get the human-readable label for a buffer, or empty if unknown / no name.
    Strng sourceName(int sourceId) const {
        if (sourceId < 0 || sourceId >= static_cast<int>(buffers_.size())) {
            return Strng("");
        }
        return buffers_[sourceId].name;
    }

    // Get the location where a buffer was created (e.g. the `#insert`
    // directive site). Returns a default-constructed (sourceId=0,
    // startLine=0) for the primary user file or unknown ids; LSP
    // consumers test `.startLine != 0` to detect a real origin.
    SourceLocation sourceOrigin(int sourceId) const {
        if (sourceId < 0 || sourceId >= static_cast<int>(buffers_.size())) {
            return SourceLocation();
        }
        return buffers_[sourceId].origin;
    }

    // The lines of the buffer a location names (a module's source included), or null when it
    // has none: what a macro's spliced text is searched for to find where it was written.
    const std::vector<Strng>* sourceLines(int sourceId) const;

    // Public so the snippet printer (in diagnostic.cpp) can read it via
    // helpers — DiagnosticEngine itself owns the storage.
    struct Buffer {
        Strng code;
        std::vector<Strng> lines;
        Strng name;
        // Where this buffer was created. For the user's main file this
        // stays default-constructed (sourceId == 0, startLine == 0). For
        // synthetic buffers (e.g. `#insert` expansions) this points at
        // the directive site in the parent buffer so the LSP can remap
        // diagnostics back to where the user wrote the directive.
        SourceLocation origin;
    };

    // Resolves a module to its .phorm path ("" when it has none), for a location
    // whose sourceId names a module. Installed by the module loader; the printer
    // calls it only when it has such a location to print.
    using ModuleSourceResolver = std::string (*)(ISymbol module);
    static void setModuleSourceResolver(ModuleSourceResolver resolver);

private:
    std::vector<Diagnostic> diagnostics;
    std::vector<Buffer> buffers_;
    size_t errorCount = 0;
    size_t warningCount = 0;

    bool hasMessage(DiagnosticSeverity severity, const Strng& message) const {
        for (const auto& d : diagnostics) {
            if (d.severity == severity && d.message.find(message.c_str(), 0) != Strng::npos)
                return true;
        }
        return false;
    }

    // Helper methods (implemented in diagnostic.cpp)
    std::vector<Strng> splitIntoLines(const Strng& code) const;
    // The buffer a sourceId names: one registered here, or a module's source
    // (read once per process). Null for an id that names neither.
    const Buffer* resolveBuffer(int sourceId) const;
    // Renderers. Every byte of diagnostic output is written through these, to
    // the caller's stream -- std::cerr for print*, an ostringstream for format*
    // -- so the two surfaces cannot drift apart in format.
    void renderFiltered(std::ostream& os, bool useColor, bool errors, bool warnings) const;
    void renderDiagnostic(std::ostream& os, const Diagnostic& diag, bool useColor) const;
    void renderSourceSnippet(std::ostream& os, const Diagnostic& diag, const Buffer* buffer,
                             bool useColor) const;
    void renderSingleLineSnippet(std::ostream& os, const Diagnostic& diag,
                                 const std::vector<Strng>& lines, bool useColor) const;
    void renderMultiLineSnippet(std::ostream& os, const Diagnostic& diag,
                                const std::vector<Strng>& lines, bool useColor) const;
};
