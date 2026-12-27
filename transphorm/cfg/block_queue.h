#pragma once

#include <cstddef>
#include <vector>

struct CFGBlock;

// The worklist of a dataflow over a CFG's blocks: first in, first out, a block waiting at most
// once. That bound is what lets one buffer of numBlocks entries hold it, used as a ring; a
// std::queue allocates a node for every two pointers.
struct BlockQueue {
    std::vector<CFGBlock*> ring;
    std::vector<char> waiting;   // by block id
    size_t head = 0;             // the next to pop
    size_t count = 0;

    explicit BlockQueue(size_t numBlocks);
    bool empty() const { return count == 0; }
    void push(CFGBlock* block);   // nothing when the block already waits
    CFGBlock* pop();
};
