// Runtime-Op registration tests.
//
// inphorm exposes a `registerInstr(InstrDesc)` extension point that lets a
// consumer add its own Ops outside the static `Op` enum. These tests pin the
// contract:
//
//   - IDs come from `[RUNTIME_OPS_BEGIN, MAX_OPS)` and increment sequentially
//   - `desc()` dispatches builtin range vs runtime range
//   - `self_emit_kind` other than INVARIANT_VIOLATION is rejected
//   - The extension table caps at `MAX_OPS - MAX_BUILTIN_OPS`
//   - `numRuntimeInstrs()` and `resetRuntimeInstrs()` behave as documented
//
// Each test resets the runtime table at entry so cases are independent of
// run order. Production code never unregisters; resetRuntimeInstrs is a
// test-only API.

#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>

#include <transphorm/op_registry.h>

#include <conphorm/catch.hpp>

#include <stdexcept>

namespace {

// Build a valid runtime descriptor. The `op` field is overwritten by
// registerInstr with the assigned ID; we leave it at a sentinel value (NUM_OPS)
// so a leaked-pre-assignment use would be obvious.
InstrDesc makeRuntimeDesc(const char* mnemonic) {
    InstrDesc d{};
    d.op = Op::NUM_OPS;
    d.mnemonic = mnemonic;
    d.self_emit_kind = SelfEmitKind::INVARIANT_VIOLATION;
    return d;
}

// RAII guard : every test in this file wipes the runtime table to get an
// independent slate. OpRegistry's cached IDs become stale once
// that happens -- any later test (or auto-compile of a std module)
// that touches OpRegistry::PHI etc. crashes with "Op out of range".
// Restoring on test exit re-runs `initOpRegistry` so the next test sees
// the production-state table.
struct OpRegistryGuard {
    OpRegistryGuard() { resetRuntimeInstrs(); }
    ~OpRegistryGuard() {
        resetRuntimeInstrs();
        initOpRegistry();
    }
};

} // namespace

TEST_CASE("inphorm::registerInstr -- first registration lands at RUNTIME_OPS_BEGIN",
          "[inphorm][register]") {
    OpRegistryGuard guard;
    REQUIRE(numRuntimeInstrs() == 0);

    const Op assigned = registerInstr(makeRuntimeDesc("RT_FIRST"));

    REQUIRE(assigned == RUNTIME_OPS_BEGIN);
    REQUIRE(static_cast<size_t>(assigned) >= MAX_BUILTIN_OPS);
    REQUIRE(static_cast<size_t>(assigned) <  MAX_OPS);
    REQUIRE(numRuntimeInstrs() == 1);
}

TEST_CASE("inphorm::registerInstr -- subsequent registrations increment sequentially",
          "[inphorm][register]") {
    OpRegistryGuard guard;

    const Op a = registerInstr(makeRuntimeDesc("RT_A"));
    const Op b = registerInstr(makeRuntimeDesc("RT_B"));
    const Op c = registerInstr(makeRuntimeDesc("RT_C"));

    REQUIRE(static_cast<size_t>(a) == static_cast<size_t>(RUNTIME_OPS_BEGIN) + 0);
    REQUIRE(static_cast<size_t>(b) == static_cast<size_t>(RUNTIME_OPS_BEGIN) + 1);
    REQUIRE(static_cast<size_t>(c) == static_cast<size_t>(RUNTIME_OPS_BEGIN) + 2);
    REQUIRE(numRuntimeInstrs() == 3);
}

TEST_CASE("inphorm::desc -- returns registered metadata for a runtime Op",
          "[inphorm][register]") {
    OpRegistryGuard guard;

    InstrDesc input = makeRuntimeDesc("RT_LOOKUP");
    input.has_side_effects   = true;
    input.is_full_clobber_call = true;

    const Op assigned = registerInstr(input);
    const InstrDesc& looked_up = desc(assigned);

    REQUIRE(looked_up.op == assigned);          // registerInstr stamps the ID
    REQUIRE(std::string(looked_up.mnemonic) == "RT_LOOKUP");
    REQUIRE(looked_up.has_side_effects == true);
    REQUIRE(looked_up.is_full_clobber_call == true);
    REQUIRE(looked_up.self_emit_kind == SelfEmitKind::INVARIANT_VIOLATION);
}

TEST_CASE("inphorm::desc -- still returns static metadata for builtin Ops after registration",
          "[inphorm][register]") {
    // Regression guard: the desc() dispatcher must keep the builtin range
    // intact even after the extension table has entries. Pick a builtin Op
    // whose mnemonic is stable across the codebase (MOV_RR) and confirm
    // its descriptor doesn't suddenly read from the runtime table.
    OpRegistryGuard guard;
    registerInstr(makeRuntimeDesc("RT_NOISE"));

    const InstrDesc& mov = desc(Op::MOV_RR);
    REQUIRE(mov.op == Op::MOV_RR);
    REQUIRE(std::string(mov.mnemonic) == "MOV_RR");
}

TEST_CASE("inphorm::registerInstr -- accepts INVARIANT_VIOLATION and SKIP",
          "[inphorm][register]") {
    OpRegistryGuard guard;

    // INVARIANT_VIOLATION (consumer routes the Op before encoding) and SKIP
    // (no machine-code shape) are the two kinds the byte emitter can handle
    // for runtime-registered Ops. SKIP is what lets transphorm's
    // IR-pipeline markers (NOP / PHI / SPILL / SCOPE_*) live outside
    // inphorm's static Op enum.
    InstrDesc skip = makeRuntimeDesc("RT_SKIP_OK");
    skip.self_emit_kind = SelfEmitKind::SKIP;
    REQUIRE_NOTHROW(registerInstr(skip));

    InstrDesc inv = makeRuntimeDesc("RT_INV_OK");
    inv.self_emit_kind = SelfEmitKind::INVARIANT_VIOLATION;
    REQUIRE_NOTHROW(registerInstr(inv));

    InstrDesc bad = makeRuntimeDesc("RT_BAD_KIND");
    bad.self_emit_kind = SelfEmitKind::DISPATCH;     // <- not allowed
    REQUIRE_THROWS_AS(registerInstr(bad), std::runtime_error);

    // The two valid kinds each consumed a slot ; the rejected DISPATCH call
    // must not have.
    REQUIRE(numRuntimeInstrs() == 2);
}

TEST_CASE("inphorm::registerInstr -- caps at MAX_OPS - MAX_BUILTIN_OPS",
          "[inphorm][register]") {
    OpRegistryGuard guard;

    const size_t cap = MAX_OPS - MAX_BUILTIN_OPS;
    for (size_t i = 0; i < cap; ++i) {
        registerInstr(makeRuntimeDesc("RT_FILL"));
    }
    REQUIRE(numRuntimeInstrs() == cap);

    // One more must throw.
    REQUIRE_THROWS_AS(registerInstr(makeRuntimeDesc("RT_OVERFLOW")),
                      std::runtime_error);

    // Failed registration leaves the table at the cap, not above.
    REQUIRE(numRuntimeInstrs() == cap);
}

TEST_CASE("inphorm::desc -- throws on out-of-range Op",
          "[inphorm][register]") {
    OpRegistryGuard guard;

    // Op value past the last registered runtime slot. With no registrations,
    // the runtime range is empty -- RUNTIME_OPS_BEGIN itself is out of range.
    REQUIRE_THROWS_AS(desc(static_cast<Op>(static_cast<size_t>(RUNTIME_OPS_BEGIN))),
                      std::runtime_error);

    registerInstr(makeRuntimeDesc("RT_SOLO"));
    // RUNTIME_OPS_BEGIN is now valid; +1 still isn't.
    REQUIRE_NOTHROW(desc(RUNTIME_OPS_BEGIN));
    REQUIRE_THROWS_AS(desc(static_cast<Op>(static_cast<size_t>(RUNTIME_OPS_BEGIN) + 1)),
                      std::runtime_error);
}

TEST_CASE("inphorm::resetRuntimeInstrs -- empties the table and recycles IDs",
          "[inphorm][register]") {
    OpRegistryGuard guard;

    const Op a = registerInstr(makeRuntimeDesc("RT_RESET_A"));
    registerInstr(makeRuntimeDesc("RT_RESET_B"));
    REQUIRE(numRuntimeInstrs() == 2);

    resetRuntimeInstrs();
    REQUIRE(numRuntimeInstrs() == 0);

    // After a reset the next registration lands back at RUNTIME_OPS_BEGIN --
    // the same Op value `a` held before. This is fine because resetRuntimeInstrs
    // is test-only ; production code never recycles IDs.
    const Op a_again = registerInstr(makeRuntimeDesc("RT_AFTER_RESET"));
    REQUIRE(a_again == a);
}

TEST_CASE("inphorm: constants are mutually consistent",
          "[inphorm][register]") {
    // These should always hold. A future change that breaks them (e.g. a
    // surprise NUM_OPS overflow into the runtime range) trips here loud
    // and early.
    REQUIRE(MAX_BUILTIN_OPS == static_cast<size_t>(Op::NUM_OPS));
    REQUIRE(MAX_BUILTIN_OPS == kInstrTableSize);
    REQUIRE(static_cast<size_t>(RUNTIME_OPS_BEGIN) == MAX_BUILTIN_OPS);
    REQUIRE(MAX_OPS > MAX_BUILTIN_OPS);  // at least one runtime slot
}
