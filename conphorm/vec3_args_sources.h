#pragma once

// Phorm programs shared by the codegen tests of by-value struct arguments (test_structs.cpp)
// and of what CSE holds across a call (test_cfg_cse.cpp). They are the minimal form of
// bench/kernels/vec3_args.phorm.

// fwd hands three 24-byte structs, by value, to each of two calls: on SysV each is a
// MEMORY-class argument copied into the call's outgoing area. Exits 0.
inline constexpr const char* kVec3ArgsSrcForward = R"(
    struct V3 { double x; double y; double z; }
    #noinline function det3(const V3 a, const V3 b, const V3 c) -> double {
        return a.x * (b.y * c.z - b.z * c.y) - a.y * (b.x * c.z - b.z * c.x) +
               a.z * (b.x * c.y - b.y * c.x);
    }
    #noinline function fwd(const V3 a, const V3 b, const V3 c) -> double {
        return det3(a, b, c) - det3(c, b, a);
    }
    function main() -> int {
        V3 a; a.x = 1.0; a.y = 0.0; a.z = 0.0;
        V3 b; b.x = 0.0; b.y = 1.0; b.z = 0.0;
        V3 c; c.x = 0.0; c.y = 0.0; c.z = 1.0;
        return int(fwd(a, b, c)) - 2;
    }
)";
