#pragma once

// The danger margin a fiber stack keeps above its guard page, below which the preemption check
// reports an overflow (phormFiberStackLimit, context_switch.h). Its own unit so that an image
// setting it at startup (phorm_image_start) links no fiber or runtime code.

#include <cstdint>

// The margin, in bytes: room for the cold path, the preserving thunk's frame and the C slow path
// under it.
uintptr_t phormStackDangerBytes();
// Raise the margin to what code compiled at x86-64 `level` (3 or 4) needs: the v4 preserving
// thunk's frame is larger. Never lowers it: a process can hold code of two levels (a JIT run's
// target, an image's, a library's), and the largest frame among them sets it. Called before any
// fiber stack, by the target's resolution (targetIsa) and an image's start.
void phormRaiseStackDangerLevel(int level);
