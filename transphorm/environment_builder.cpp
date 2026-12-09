#include <transphorm/environment_builder.h>

#include <transphorm/type_info.h>

EnvironmentLayout EnvironmentBuilder::build(const CaptureInfo& captures) {
    EnvironmentLayout layout;

    if (captures.empty()) {
        return layout;  // Empty environment
    }

    size_t currentOffset = 0;
    size_t maxAlignment = 1;

    for (size_t i = 0; i < captures.size(); ++i) {
        auto type = captures.types[i];
        size_t storageSize = getStorageSize(type);
        size_t align = getAlignment(type);

        // Track maximum alignment for overall struct alignment
        if (align > maxAlignment) {
            maxAlignment = align;
        }

        // Align current offset
        currentOffset = alignTo(currentOffset, align);

        // Record this capture
        layout.names.push_back(captures.names[i]);
        layout.types.push_back(type);
        layout.offsets.push_back(currentOffset);

        // Pull the type's copy ctor / destructor (either may be null)
        // so the generated env clone and drop helpers can call them
        // directly without a second TypeRegistry pass. The unwrap()
        // skips through aliases so we pick up the real underlying
        // type's dispatch functions.
        auto* t = type ? type->unwrap() : nullptr;
        layout.copyCtors.push_back(t ? t->copyCtor : nullptr);
        layout.destructors.push_back(t ? t->destructor_ : nullptr);

        // Advance offset
        currentOffset += storageSize;
    }

    // Align total size to max alignment (for arrays of environments)
    layout.totalSize = alignTo(currentOffset, maxAlignment);
    layout.alignment = maxAlignment;

    return layout;
}

size_t EnvironmentBuilder::getStorageSize(TypeInfo::ConstPointer type) {
    auto* t = type->unwrap();
    return t->size > 0 ? t->size : sizeof(int64_t);
}

size_t EnvironmentBuilder::getAlignment(TypeInfo::ConstPointer type) {
    auto* t = type->unwrap();
    return t->alignment > 0 ? t->alignment : alignof(int64_t);
}
