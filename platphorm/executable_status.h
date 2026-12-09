#pragma once

#include <cstdint>

// Unified status enum for all executable constructs (coroutines, generators, actors)
// This provides a consistent API across different concurrent/cooperative types.
enum class ExecutableStatus : uint8_t {
    Created   = 0,  // Just created, not yet started
    Running   = 1,  // Currently executing
    Suspended = 2,  // Paused (coroutine yielded, actor waiting on receive)
    Dead      = 3   // Finished or errored
};

// Helper functions for status checks
inline bool isCreated(ExecutableStatus s) { return s == ExecutableStatus::Created; }
inline bool isRunning(ExecutableStatus s) { return s == ExecutableStatus::Running; }
inline bool isSuspended(ExecutableStatus s) { return s == ExecutableStatus::Suspended; }
inline bool isDead(ExecutableStatus s) { return s == ExecutableStatus::Dead; }

// Convert to string for debugging
inline const char* toString(ExecutableStatus s) {
    switch (s) {
        case ExecutableStatus::Created:   return "Created";
        case ExecutableStatus::Running:   return "Running";
        case ExecutableStatus::Suspended: return "Suspended";
        case ExecutableStatus::Dead:      return "Dead";
        default:                          return "Unknown";
    }
}
