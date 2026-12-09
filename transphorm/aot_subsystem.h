#pragma once

#include <cstdint>

// Which process an executable image is (`--subsystem`). On
// Windows it is the PE subsystem: a Console image gets a console from the loader when its parent
// has none, a Windows (windowed) image never does. Linux has no such field, and both link the
// same ELF: nothing in the runtime behaves differently without a terminal, so there is nothing
// for an image to tell it.
enum class AotSubsystem : uint8_t { Console, Windows };
