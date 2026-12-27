#include <transphorm/cfg/block_queue.h>

#include <transphorm/cfg/cfg.h>

#include <stdexcept>

BlockQueue::BlockQueue(size_t numBlocks) : ring(numBlocks, nullptr), waiting(numBlocks, 0) {}

void BlockQueue::push(CFGBlock* block) {
    char& waits = waiting.at(block->id);
    if (waits) return;
    waits = 1;
    size_t tail = head + count;
    if (tail >= ring.size()) tail -= ring.size();
    ring[tail] = block;
    ++count;
}

CFGBlock* BlockQueue::pop() {
    if (count == 0) throw std::logic_error("BlockQueue::pop: the queue is empty");
    CFGBlock* block = ring[head];
    if (++head == ring.size()) head = 0;
    --count;
    waiting[block->id] = 0;
    return block;
}
