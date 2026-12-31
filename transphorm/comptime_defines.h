#pragma once

// ============================================================================
// Comptime define registry
// ============================================================================
// The typed view of the raw `define=` specs the base FlagRegistry collected
// (--define / config `define=` lines / later source #define). PROCESS-GLOBAL
// (a compile-invocation property, `-D`-shaped, not per-Runtime), so a define's
// value type is stored as its STABLE `BuiltinTypeId` (module_format.h) --
// consistent across Runtimes -- NOT a per-Runtime `TypeInfo*`. A consumer maps
// the id to its own Runtime's builtin when `#if` reads it. Read-only after
// rebuildFromFlags(), so safe to share across
// the parallel-compile workers.

#include <cstdint>
#include <string>
#include <unordered_map>

struct ComptimeDefine {
    bool        hasValue = false;   // false = presence-only (`define=NAME`)
    uint32_t    typeId = 0;         // BuiltinTypeId when hasValue: TYPE_BOOL / TYPE_INT
                                    // / TYPE_F32 / TYPE_F64 / TYPE_CHARPTR
    bool        b = false;          // Bool value
    int64_t     i = 0;              // Int value (hex parsed)
    double      d = 0.0;            // Float/Double value (F32 = 'f'-spelled)
    std::string s;                  // CharPtr bytes -- OWNED (never points at argv)
};

class ComptimeDefineRegistry {
public:
    // Built from the flags at its first use, so a program that links the compiler and has a
    // main of its own (an AOT image calling `compile`) has PLATFORM and the target's defines.
    static ComptimeDefineRegistry& instance();

    // Apply one `NAME` or `NAME=value` spec; last wins per name. Value type is
    // inferred from the literal: true/false -> TYPE_BOOL; int / 0xhex -> TYPE_INT;
    // 3.14 -> TYPE_F64, 2.5f -> TYPE_F32; "text" or a bare token -> TYPE_CHARPTR
    // (surrounding quotes stripped); no value -> presence-only.
    void defineOne(const std::string& spec);

    // Clear, define the host's PLATFORM and the target's defines, then replay
    // FlagRegistry::instance().rawDefines() (config < CLI order; last wins per name, so a
    // --define overrides any of them). Call after the flags have changed; idempotent.
    void rebuildFromFlags();

    bool                  contains(const std::string& name) const;
    const ComptimeDefine* get(const std::string& name) const;   // nullptr if absent

    // Resolve NAME to a boolean/integer #if condition value (bare-name = value
    // access, C-preprocessor style): presence-only or bool -> 0/1, int -> its
    // value, float -> truthy, char* -> 1 (truthy; a `== "..."` string compare is
    // the evaluator's job). Returns false if NAME is not defined -- the caller
    // then treats an undefined reference as "condition not met" (strict).
    bool resolveCondValue(const std::string& name, int64_t& out) const;
    size_t                size() const { return defines_.size(); }
    void                  clear() { defines_.clear(); }

private:
    // The target's defines, from targetIsa(): X86_LEVEL (3 or 4),
    // VECTOR_WIDTH (256 or 512), X86_HAS_<EXT> for each AVX-512 extra the target may use.
    void defineTarget();
    std::unordered_map<std::string, ComptimeDefine> defines_;
};
