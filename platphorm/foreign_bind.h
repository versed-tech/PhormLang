#pragma once
// What a running program binds `F(addr)` foreign function pointers into: each cast site owns a
// reserved funcId, and a further
// DISTINCT address through one site mints another. The algorithm (foreignBind) exists once;
// this is the store it runs over -- the CallableRegistry while a run still reads it, the image's
// own slots once the image is complete, or an AOT executable's.
// Reached from emitted code on any thread, hence the lock. Runtime, not compiler: an image
// calls all of this with no compiler linked.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

struct ForeignBindSlots {
    virtual ~ForeignBindSlots() = default;
    virtual bool isNativeSite(uint32_t funcId) = 0;
    virtual void* boundAddress(uint32_t funcId) = 0;
    // Stores the address the engines call through (null keeps the slot trapping).
    virtual void bindAddress(uint32_t funcId, void* addr) = 0;
    // A new funcId for a distinct address through `siteFuncId`; `ordinal` numbers the site's mints.
    // UINT32_MAX when no slot can be made.
    virtual uint32_t mintSlot(uint32_t siteFuncId, size_t ordinal) = 0;

    std::mutex bindMutex;
    // Per site: address -> the funcId holding it, so a site in a loop mints once per distinct
    // address. Keyed by site first because two sites may give one address different signatures.
    std::unordered_map<uint32_t, std::unordered_map<void*, uint32_t>> binds;
};

// Bind `addr` through `siteFuncId`; returns the funcId the cast evaluates to. Never throws: it is
// reached from emitted code, where a C++ throw would have to unwind through native frames. A slot
// that cannot be minted is fatal (a diagnostic, then abort): answering with the site's slot would
// call the site's FIRST address through every later pointer.
uint32_t foreignBind(ForeignBindSlots& slots, uint32_t siteFuncId, void* addr);

// The slots of an image: which funcIds are native sites and what each holds. Minting appends and
// grows the dispatch table, which an AOT image can do only into the spare slots it reserved.
struct ImageCallableSlots : ForeignBindSlots {
    std::vector<uint8_t> nativeSite;
    std::vector<void*> bound;

    bool isNativeSite(uint32_t funcId) override;
    void* boundAddress(uint32_t funcId) override;
    void bindAddress(uint32_t funcId, void* addr) override;
    uint32_t mintSlot(uint32_t siteFuncId, size_t ordinal) override;
};

// The store phorm_bind_foreign_ptr binds into: the RUNNING program's, never a compiling one's (a
// site's funcId is reminted when a module is imported, so the id arriving at bind time belongs to
// the executing program alone). A process global because the binder is reached from emitted
// code, which carries no context. Null when nothing runs.
void phorm_set_foreign_bind_target(ForeignBindSlots* slots);
ForeignBindSlots* phorm_foreign_bind_target();

// How `c_callback` obtains a native-entry table when the run has none (an interpreter run builds
// one only on demand). Set around one run and cleared after it; null in an image, whose table
// is complete from the start.
void phorm_set_native_entry_builder(std::function<void()> builder);

// The runtime half of the `F(addr)` cast: binds and returns the funcId the cast evaluates to.
extern "C" int64_t phorm_bind_foreign_ptr(int64_t funcId, void* addr);
// `c_callback(f)`: the C-callable address of the Phorm function `f`, or null.
extern "C" void* phorm_c_callback(int64_t funcId);
