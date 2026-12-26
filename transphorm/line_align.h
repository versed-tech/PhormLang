#pragma once

// Which variables start on a cache line. A 32- or 64-byte access that crosses a line costs two,
// and at 64 bytes every access to an array 16 bytes off a line crosses one: a loop over a robots
// solver's lane arrays ran 233 ns on a line and 370 to 455 ns off it (Zen 5). The heap already
// does this: every size class above 256 bytes is a multiple of 64.

#include <cstddef>

struct TypeInfo;

constexpr size_t kCacheLineBytes = 64;

// `n` rounded up to a cache line.
constexpr size_t roundUpToLine(size_t n) { return (n + kCacheLineBytes - 1) & ~(kCacheLineBytes - 1); }

// Whether a variable of type `t` is placed on a cache line: one that is, or has a field that
// is, a fixed buffer worth a vector loop -- 64 bytes of elements of 4 bytes and up, or 256 bytes
// of smaller ones (text assembled a byte at a time stays where it falls).
bool startsOnCacheLine(const TypeInfo* t);
