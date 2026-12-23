#pragma once
// A constructor compiled for constant rows (IRGen::constRowsImage): a wrapper that builds one
// value at an address from arguments laid out in memory, and the interpreter that runs it. The
// wrapper is what the calling convention is spelled in, so a caller passes two pointers whatever
// the constructor's parameters and result are.

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

struct Function;
struct ProgramImage;
class Interpreter;

struct ConstRowBuilder {
    // Why this constructor's rows are built at run time instead; empty when they are data. Then
    // the wrapper below is not to be run.
    std::string refused;
    Function* wrapper = nullptr;       // void (T* result, u8* arguments); owned by the IR
    std::vector<size_t> argOffsets;    // each parameter's place in the argument block
    size_t argBytes = 0;
    // The image outlives the interpreter that fills it, so it is declared first.
    std::unique_ptr<ProgramImage> image;
    std::unique_ptr<Interpreter> interp;

    ConstRowBuilder();
    ~ConstRowBuilder();
};
