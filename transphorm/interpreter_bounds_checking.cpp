#include <transphorm/interpreter.h>

// ============================================================================
// Debug-only: Bounds Checking Implementation
// ============================================================================

#ifdef _DEBUG
void Interpreter::markEndPointer(int64_t ptr) {
    endPointers.insert(ptr);
}

void Interpreter::unmarkEndPointer(int64_t ptr) {
    endPointers.erase(ptr);
}

void Interpreter::checkNotEndPointer(int64_t ptr, const char* operation) {
    if (endPointers.count(ptr)) {
        throw std::runtime_error(
            std::string("Attempting to ") + operation +
            " through end() pointer at address 0x" +
            std::to_string(ptr) +
            "! This pointer marks one-past-the-end of an array and should not be dereferenced."
        );
    }
}

void Interpreter::registerArrayBounds(int64_t arrayAddr, int64_t dataPtr, size_t size, size_t capacity, size_t elemSize) {
    ArrayBounds bounds;
    bounds.arrayAddr = arrayAddr;
    bounds.dataPtr = dataPtr;
    bounds.size = size;
    bounds.capacity = capacity;
    bounds.elemSize = elemSize;
    arrayBoundsTable[arrayAddr] = bounds;
}

void Interpreter::updateArrayBounds(int64_t arrayAddr, int64_t newDataPtr, size_t newSize, size_t newCapacity) {
    auto it = arrayBoundsTable.find(arrayAddr);
    if (it != arrayBoundsTable.end()) {
        it->second.dataPtr = newDataPtr;
        it->second.size = newSize;
        it->second.capacity = newCapacity;
    }
}

void Interpreter::checkArrayIndex(int64_t arrayAddr, int64_t index, const char* operation) {
    auto it = arrayBoundsTable.find(arrayAddr);
    if (it != arrayBoundsTable.end()) {
        const ArrayBounds& bounds = it->second;
        if (index < 0 || static_cast<size_t>(index) >= bounds.size) {
            throw std::runtime_error(
                std::string("Array index out of bounds in ") + operation +
                ": index=" + std::to_string(index) +
                " but array size=" + std::to_string(bounds.size) +
                " (capacity=" + std::to_string(bounds.capacity) + ")" +
                (static_cast<size_t>(index) < bounds.capacity ?
                    " - accessing reserved but uninitialized space!" : "")
            );
        }
    }
}

void Interpreter::checkPointerInBounds(int64_t ptr, size_t accessSize, const char* operation) {
    // Skip end pointer check for stack frame addresses and registered array headers.
    // With STACK_INLINE arrays, end pointers can equal addresses of adjacent stack
    // allocations (STACK_ALLOC headers, other STACK_INLINE arrays). These are valid
    // accesses to the stack frame, not iterator dereferences.
    bool skipEndPtrCheck = arrayBoundsTable.count(ptr) > 0;

    if (!skipEndPtrCheck && mainCtx_.currentFunction != nullptr) {
        // In the stack model, locals are at negative offsets from RBP
        int64_t rbp = mainCtx_.cpu.gpr[x64::RBP];
        int64_t stackSize = static_cast<int64_t>(mainCtx_.currentFunction->stackSize);
        int64_t stackStart = rbp - stackSize;
        int64_t stackEnd = rbp;
        if (ptr >= stackStart && ptr < stackEnd) {
            skipEndPtrCheck = true;  // Address is within stack frame
        }
    }

    if (!skipEndPtrCheck) {
        // Check if this pointer is an end() pointer (only for non-stack accesses)
        checkNotEndPointer(ptr, operation);
    }

    // Check if this pointer is within any known array bounds
    for (const auto& [arrayAddr, bounds] : arrayBoundsTable) {
        int64_t arrayStart = bounds.dataPtr;
        int64_t arrayEnd = bounds.dataPtr + (bounds.size * bounds.elemSize);

        if (ptr >= arrayStart && ptr < arrayEnd) {
            // Pointer is within this array - check if access is within valid element bounds
            int64_t offset = ptr - arrayStart;

            // Find which element this access is in
            int64_t elemIndex = offset / bounds.elemSize;
            int64_t offsetWithinElem = offset % bounds.elemSize;

            // Check if access stays within the element (allows struct field access)
            if (offsetWithinElem + accessSize > bounds.elemSize) {
                throw std::runtime_error(
                    std::string("Pointer access crosses element boundary in ") + operation +
                    ": accessing " + std::to_string(accessSize) + " bytes at offset " +
                    std::to_string(offsetWithinElem) + " within element of size " +
                    std::to_string(bounds.elemSize)
                );
            }

            // Check if access would go past end of array
            if (ptr + accessSize > static_cast<size_t>(arrayEnd)) {
                throw std::runtime_error(
                    std::string("Pointer access out of bounds in ") + operation +
                    ": accessing " + std::to_string(accessSize) + " bytes at offset " +
                    std::to_string(offset) + " would exceed array size " + std::to_string(bounds.size)
                );
            }

            return;  // Access is valid
        }
    }

    // Pointer not in any tracked array - that's ok, might be heap/stack allocation
}
#endif

