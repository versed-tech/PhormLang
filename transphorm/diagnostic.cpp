#include <transphorm/diagnostic.h>

#include <transphorm/ast.h>
#include <transphorm/read_file.h>

#include <sstream>
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

// Implementation of emit(const Node&)
// Prints the node's AST representation as an error message
void DiagnosticEngine::emit(const Node& node) {
    std::ostringstream ss;
    node.print(0, ss);
    error(ss.str().c_str(), node.getLocation(), "");
}

Diagnostic& DiagnosticEngine::at(size_t i) {
    if (i >= diagnostics.size())
        throw std::out_of_range("DiagnosticEngine::at: index past the last diagnostic");
    return diagnostics[i];
}

const std::vector<Strng>& DiagnosticEngine::linesOf(const Buffer& buffer) {
    static std::mutex mtx;   // a module's buffer is shared by every thread that reports in it
    std::lock_guard<std::mutex> lk(mtx);
    if (buffer.lines.empty()) buffer.lines = splitIntoLines(buffer.code);
    return buffer.lines;
}

// Split source code into lines for display
std::vector<Strng> DiagnosticEngine::splitIntoLines(const Strng& code) {
    // Slice the source into line-shaped substrings in one pass: cache the size
    // once (code.size() is a strlen for heap-mode Strngs, O(N^2) in a loop
    // condition), walk the bytes via raw pointer, find each '\n' with
    // std::memchr, and construct each Strng in one shot from a (ptr, len)
    // range rather than appending a char at a time.
    std::vector<Strng> lines;
    const char* data = code.c_str();
    const size_t n = code.size();
    if (n == 0) return lines;
    lines.reserve(n / 40 + 1);  // rough — avg ~40 chars/line on Phorm sources

    size_t i = 0;
    while (i < n) {
        const char* base = data + i;
        const char* nl = static_cast<const char*>(
            std::memchr(base, '\n', n - i));
        size_t lineLen = nl ? static_cast<size_t>(nl - base) : (n - i);
        // Strip a trailing '\r' (CRLF). Don't allocate for it.
        if (lineLen > 0 && base[lineLen - 1] == '\r') --lineLen;
        lines.emplace_back(base, lineLen);
        if (!nl) break;
        i = static_cast<size_t>(nl - data) + 1;  // skip past '\n'
    }
    return lines;
}

// The one renderer: emit the selected severities plus the trailing summary.
// `errors` / `warnings` select which diagnostics are emitted; the summary lines
// follow the same selection, so printAll keeps its combined "N errors / M
// warnings generated." tail while printErrors reports only the error count.
void DiagnosticEngine::renderFiltered(std::ostream& os, bool useColor,
                                      bool errors, bool warnings) const {
    // A note elaborates the diagnostic before it, so it is shown exactly when that one is.
    bool primarySelected = errors && warnings;
    for (const auto& diag : diagnostics) {
        const bool isError = diag.severity == DiagnosticSeverity::ERROR;
        const bool isWarning = diag.severity == DiagnosticSeverity::WARNING;
        bool selected = primarySelected;
        if (diag.severity != DiagnosticSeverity::NOTE) {
            // printAll emitted EVERY diagnostic, including severities that are
            // neither error nor warning; keep that when both are selected.
            selected = (errors && warnings) || (errors && isError) || (warnings && isWarning);
            primarySelected = selected;
        }
        if (selected) {
            renderDiagnostic(os, diag, useColor);
        }
    }

    const bool reportErrors   = errors   && hasErrors();
    const bool reportWarnings = warnings && hasWarnings();
    if (reportErrors || reportWarnings) {
        os << "\n";
        if (reportErrors) {
            os << errorCount << " error" << (errorCount > 1 ? "s" : "") << " generated.\n";
        }
        if (reportWarnings) {
            os << warningCount << " warning" << (warningCount > 1 ? "s" : "") << " generated.\n";
        }
    }
}

void DiagnosticEngine::printAll(bool useColor) const {
    renderFiltered(std::cerr, useColor, true, true);
}

void DiagnosticEngine::printErrors(bool useColor) const {
    renderFiltered(std::cerr, useColor, true, false);
}

std::string DiagnosticEngine::formatAll(bool useColor) const {
    std::ostringstream os;
    renderFiltered(os, useColor, true, true);
    return os.str();
}

std::string DiagnosticEngine::formatErrors(bool useColor) const {
    std::ostringstream os;
    renderFiltered(os, useColor, true, false);
    return os.str();
}

static DiagnosticEngine::ModuleSourceResolver g_moduleSourceResolver = nullptr;
// Module sources, by module symbol index: process-wide because a module id is, and
// never erased, so a returned Buffer* stays valid.
static std::mutex g_moduleSourcesMtx;
static std::unordered_map<uint32_t, std::unique_ptr<DiagnosticEngine::Buffer>> g_moduleSources;

void DiagnosticEngine::setModuleSourceResolver(ModuleSourceResolver resolver) {
    g_moduleSourceResolver = resolver;
}

const DiagnosticEngine::Buffer* DiagnosticEngine::resolveBuffer(int sourceId) const {
    if (SourceLocation::isModuleSourceId(sourceId)) {
        if (!g_moduleSourceResolver) {
            throw std::logic_error("DiagnosticEngine: a location names a module source but "
                                   "no module source resolver is installed");
        }
        const ISymbol module = SourceLocation::moduleOfSourceId(sourceId);
        std::lock_guard<std::mutex> lk(g_moduleSourcesMtx);
        auto& slot = g_moduleSources[module.index()];
        if (!slot) {
            slot = std::make_unique<Buffer>();
            const std::string path = g_moduleSourceResolver(module);
            if (path.empty()) {
                // A module shipped without its source: the name still says where.
                slot->name = Strng("module '") + module.c_str() + "'";
            } else {
                slot->name = Strng(path.c_str());
                std::string code;
                readWholeFile(path.c_str(), /*textMode=*/false, code);   // unreadable: no lines
                slot->code = Strng(code.data(), code.size());
            }
        }
        return slot.get();
    }
    if (sourceId < 0 || sourceId >= static_cast<int>(buffers_.size())) return nullptr;
    return &buffers_[sourceId];
}

const std::vector<Strng>* DiagnosticEngine::sourceLines(int sourceId) const {
    const Buffer* b = resolveBuffer(sourceId);
    return b ? &linesOf(*b) : nullptr;
}

// Render a single diagnostic with source code snippet
void DiagnosticEngine::renderDiagnostic(std::ostream& os, const Diagnostic& diag,
                                        bool useColor) const {
    const Strng color = useColor ? diag.colorCode() : Strng("");
    const Strng reset = useColor ? Diagnostic::resetColor() : Strng("");

    // Print: "error: message"
    os << color << diag.severityString() << reset << ": " << diag.message << "\n";

    if (diag.location.isValid()) {
        renderSourceSnippet(os, diag, resolveBuffer(diag.location.sourceId), useColor);
    }

    // Print suggestion if provided
    if (!diag.suggestion.empty()) {
        os << color << " = help: " << reset << diag.suggestion << "\n";
    }

    os << "\n";
}

// Render the location line, then the snippet when there is text to quote. The
// location is printed even without it: an unregistered buffer (synthesized source,
// another Runtime's), a module without its source, or a line past the end of the
// text must not lose the position too.
void DiagnosticEngine::renderSourceSnippet(std::ostream& os, const Diagnostic& diag,
                                           const Buffer* buffer, bool useColor) const {
    const SourceLocation& loc = diag.location;
    const Strng color = useColor ? diag.colorCode() : Strng("");
    const Strng reset = useColor ? Diagnostic::resetColor() : Strng("");

    // Include the buffer's name when one is set (a file's or a module's path) so a
    // location outside the main source says which file.
    os << "  " << color << "-->" << reset << " ";
    if (buffer && !buffer->name.empty()) {
        os << buffer->name << ":";
    } else {
        os << "line ";
    }
    os << loc.startLine << ":" << loc.startColumn << "\n";

    if (!buffer) return;
    const std::vector<Strng>& lines = linesOf(*buffer);
    if (loc.startLine > static_cast<int>(lines.size())) return;

    os << "   |\n";
    if (loc.isSingleLine()) {
        renderSingleLineSnippet(os, diag, lines, useColor);
    } else {
        renderMultiLineSnippet(os, diag, lines, useColor);
    }
    os << "   |\n";
}

// Render single-line error with caret (^) highlighting
void DiagnosticEngine::renderSingleLineSnippet(std::ostream& os, const Diagnostic& diag,
                                               const std::vector<Strng>& lines,
                                               bool useColor) const {
    const SourceLocation& loc = diag.location;
    const Strng& line = lines[loc.startLine - 1];

    const Strng color = useColor ? diag.colorCode() : Strng("");
    const Strng reset = useColor ? Diagnostic::resetColor() : Strng("");

    // Print line number and content
    os << " " << loc.startLine << " | " << line << "\n";

    // Print caret highlighting
    os << "   | ";

    // Add spaces before caret to align with error location
    int spaces = loc.startColumn - 1;
    for (int i = 0; i < spaces; ++i) {
        os << " ";
    }

    // Print carets (^^^^^^^) under the error span
    int caretCount = std::max(1, loc.endColumn - loc.startColumn);
    os << color;
    for (int i = 0; i < caretCount; ++i) {
        os << "^";
    }
    os << reset << "\n";
}

// Render multi-line error (rare, but possible)
void DiagnosticEngine::renderMultiLineSnippet(std::ostream& os, const Diagnostic& diag,
                                              const std::vector<Strng>& lineVec,
                                              bool useColor) const {
    const SourceLocation& loc = diag.location;
    const auto* lines = &lineVec;
    const Strng color = useColor ? diag.colorCode() : Strng("");
    const Strng reset = useColor ? Diagnostic::resetColor() : Strng("");

    // Every (*lines)[i] access below is fully bounds-checked against [0, lineCount). A synthesized
    // diagnostic can carry a garbage/unset SourceLocation (endLine==0, negative, or past the buffer);
    // an unguarded index then reads OOB -> a garbage Strng -> strlen(bad ptr) -> access violation.
    // The printer must never crash on a bad location, whatever produced it.
    const int lineCount = static_cast<int>(lines->size());

    // First line with start indicator.
    if (loc.startLine >= 1 && loc.startLine <= lineCount) {
        os << " " << loc.startLine << " | " << (*lines)[loc.startLine - 1] << "\n";
        os << "   | " << color << "^" << reset << " start of error\n";
    }

    // Middle lines (if any).
    for (int i = loc.startLine; i < loc.endLine - 1 && i >= 0 && i < lineCount; ++i) {
        os << " " << (i + 1) << " | " << (*lines)[i] << "\n";
    }

    // Last line with end indicator.
    if (loc.endLine >= 1 && loc.endLine <= lineCount) {
        os << " " << loc.endLine << " | " << (*lines)[loc.endLine - 1] << "\n";
        os << "   | " << color << "^" << reset << " end of error\n";
    }
}
