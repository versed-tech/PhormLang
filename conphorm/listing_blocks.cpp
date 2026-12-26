#include <conphorm/listing_blocks.h>

std::vector<ListingBlock> listingBlocks(const std::string& listing) {
    std::vector<ListingBlock> blocks(1);
    for (size_t at = 0; at < listing.size();) {
        const size_t eol = listing.find('\n', at);
        const size_t end = eol == std::string::npos ? listing.size() : eol;
        const std::string line = listing.substr(at, end - at);
        at = end + 1;
        if (!line.empty() && line[0] != ' ' && line.back() == ':')
            blocks.push_back({line.substr(0, line.size() - 1), std::string()});
        blocks.back().text += line;
        blocks.back().text += '\n';
    }
    return blocks;
}

bool isLoopLabel(const std::string& label) {
    return label.find(".body") != std::string::npos || label.find(".header") != std::string::npos;
}
