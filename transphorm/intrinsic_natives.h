#pragma once

// ============================================================================
// Intrinsic natives -- the C function behind each intrinsic with one.
// ============================================================================
//
// One table for both consumers: the JIT's dispatch table takes `addr`, and an AOT object
// links `symbol` (every function here is extern "C", so its symbol is its identifier).

#include <transphorm/ISymbol.h>

#include <vector>

struct IntrinsicNative {
    const char* name;     // the intrinsic as Phorm calls it, short or mangled
    void*       addr;
    const char* symbol;
    bool        inCompiler;   // defined in transphorm, not the runtime an AOT image links
};

// The native behind an intrinsic callable: by its mangled name, else by its short name.
// nullptr when this build has none.
const IntrinsicNative* findIntrinsicNative(ISymbol mangledName, ISymbol shortName);

// The native at `addr`, for a callable registered with its address rather than its name (a
// handle type's lifecycle, ImplKind::NATIVE): what gives an AOT object its symbol. nullptr
// when no table holds it.
const IntrinsicNative* findIntrinsicNativeByAddress(const void* addr);

// Every entry of both tables: what the AOT boundary test links against the runtime alone.
std::vector<const IntrinsicNative*> allIntrinsicNatives();
