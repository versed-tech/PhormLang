#include <transphorm/cfg/transforms/erase_nops.h>

#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <algorithm>

void eraseNops(std::vector<Instruction>& instrs) {
    auto newEnd = std::remove_if(instrs.begin(), instrs.end(),
        [](const Instruction& i) { return i.op == OpRegistry::NOP; });
    instrs.erase(newEnd, instrs.end());
}
