#pragma once

#include <transphorm/capture_analyzer.h>
#include <transphorm/type_info.h>

#include <vector>

struct CallableInfo;

// Represents the layout of a closure's environment (captured variables)
struct EnvironmentLayout {
    std::vector<ISymbol> names;                                    // Captured variable names
    std::vector<TypeInfo::ConstPointer> types;                   // Types of captured variables
    std::vector<size_t> offsets;                                 // Byte offset of each variable in environment
    // Per-slot copy constructor / destructor pointers, pulled from
    // the capture's TypeInfo. nullptr when the type lacks one. These
    // drive the clone-on-capture path at creation time and the
    // generated env copy/drop helpers at phorm_copy_closure /
    // phorm_destroy_closure time. Storing them alongside the offsets
    // means the helpers can be emitted directly from the layout with
    // no second pass over TypeRegistry.
    std::vector<const CallableInfo*> copyCtors;
    std::vector<const CallableInfo*> destructors;
    size_t totalSize = 0;                                        // Total size of environment in bytes
    size_t alignment = 8;                                        // Alignment requirement (default 8 for pointers)

    bool empty() const { return names.empty(); }
    size_t size() const { return names.size(); }
    // True when at least one captured slot has a copy ctor or a
    // destructor — i.e. the env buffer holds owning values that need
    // deep cloning in phorm_copy_closure or teardown in
    // phorm_destroy_closure. When false, the closure can keep using
    // the flat memcpy / free path and the create call passes null
    // for the per-literal env drop/copy helper addresses.
    bool hasOwningCaptures() const {
        for (const auto* c : copyCtors) if (c) return true;
        for (const auto* d : destructors) if (d) return true;
        return false;
    }

    // Get offset by index
    size_t getOffset(size_t index) const {
        return offsets[index];
    }

    // Get offset by name (-1 if not found)
    int getOffsetByName(const Strng& name) const {
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == ISYM(name.c_str())) {
                return static_cast<int>(offsets[i]);
            }
        }
        return -1;
    }

    // Get type by name (nullptr if not found)
    TypeInfo::ConstPointer getTypeByName(const Strng& name) const {
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == ISYM(name.c_str())) {
                return types[i];
            }
        }
        return nullptr;
    }
};

// Builds environment layout from capture information
// Computes byte offsets for each captured variable, similar to struct layout
class EnvironmentBuilder {
public:
    // Build environment layout from capture info
    // Computes offsets with proper alignment for each captured variable
    static EnvironmentLayout build(const CaptureInfo& captures);

private:
    // Align offset to the given alignment
    static size_t alignTo(size_t offset, size_t alignment) {
        return (offset + alignment - 1) & ~(alignment - 1);
    }

    // Get the storage size for a type (its size; 8 bytes for a type with none)
    static size_t getStorageSize(TypeInfo::ConstPointer type);

    // Get alignment requirement for a type
    static size_t getAlignment(TypeInfo::ConstPointer type);
};
