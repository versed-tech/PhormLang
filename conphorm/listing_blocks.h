#pragma once

#include <string>
#include <vector>

// One block of a function's `dump-code=asm` listing: its label without the colon
// (`rangefor.body.b3`) and its text from the label line, included, up to the next label.
// The lines before the first label (the function's banner) are a block with an empty label.
struct ListingBlock {
    std::string label;
    std::string text;
};

// A listing's blocks in listing order (functionAsm gives one function's listing).
[[nodiscard]] std::vector<ListingBlock> listingBlocks(const std::string& listing);

// Whether a block's label names a loop block: a `.body` or `.header` label.
[[nodiscard]] bool isLoopLabel(const std::string& label);
