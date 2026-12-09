#pragma once

#include <transphorm/ISymbol.h>

#include <cstdint>

/**
 * Source Location Tracking
 *
 * Represents a span in source code with start and end positions.
 * Used for highlighting errors/warnings in the source code.
 */
struct SourceLocation {
    int startLine = 0;
    int startColumn = 0;
    int endLine = 0;
    int endColumn = 0;
    // Identifies which buffer registered with DiagnosticEngine this location
    // refers to. The snippet printer uses this to pull the right text when
    // multiple buffers coexist (e.g. main file + synthetic `#insert` buffers).
    // 0 is the default for empty / synthesized locations not tied to a buffer.
    // -1 is "no source". Below -1 it names a MODULE's source file rather than an
    // engine buffer (moduleSourceId): a node decoded from a .pmod carries it, so a
    // diagnostic raised in a module body -- a generic specialized in the importer --
    // points at that module instead of claiming the importer's buffer 0.
    int sourceId = 0;

    static int moduleSourceId(ISymbol module) {
        return -2 - static_cast<int>(module.index());
    }
    static bool isModuleSourceId(int id) { return id <= -2; }
    static ISymbol moduleOfSourceId(int id) {
        return ISymbol::fromIndex(static_cast<uint32_t>(-2 - id));
    }

    SourceLocation() = default;

    // Single position (point)
    SourceLocation(int line, int column, int sourceId)
        : startLine(line), startColumn(column)
        , endLine(line), endColumn(column)
        , sourceId(sourceId) {}

    // Span (start to end)
    SourceLocation(int sLine, int sCol, int eLine, int eCol, int sourceId)
        : startLine(sLine), startColumn(sCol)
        , endLine(eLine), endColumn(eCol)
        , sourceId(sourceId) {}

    // Check if this is a single-line span
    bool isSingleLine() const {
        return startLine == endLine;
    }

    // Check if location is valid
    bool isValid() const {
        return startLine > 0 && startColumn > 0;
    }

    // Combine two locations (span from start of first to end of second).
    // Inherits sourceId from `start` -- caller must ensure both locations
    // come from the same buffer; mixing buffers in one location is nonsense.
    static SourceLocation combine(const SourceLocation& start, const SourceLocation& end) {
        return SourceLocation(
            start.startLine, start.startColumn,
            end.endLine, end.endColumn,
            start.sourceId
        );
    }
};
