#include <transphorm/cfg/bit_matrix.h>

#include <stdexcept>
#include <string>

void BitMatrix::reset(size_t rows, size_t bits) {
    numRows = rows;
    rowBits = bits;
    rowWords = (bits + BitVector::bitsPerWord() - 1) / BitVector::bitsPerWord();
    words.assign(rows * rowWords, 0);
}

void BitMatrix::set(size_t r, size_t bit) {
    if (r >= numRows || bit >= rowBits)
        throw std::logic_error("BitMatrix::set: bit " + std::to_string(bit) + " of row " + std::to_string(r) +
                               " in a matrix of " + std::to_string(numRows) + " rows of " +
                               std::to_string(rowBits) + " bits");
    row(r)[bit / BitVector::bitsPerWord()] |= uint64_t{1} << (bit % BitVector::bitsPerWord());
}

void BitMatrix::setRange(size_t r, size_t begin, size_t end) {
    if (r >= numRows || end > rowBits)
        throw std::logic_error("BitMatrix::setRange: bits to " + std::to_string(end) + " of row " +
                               std::to_string(r) + " in a matrix of " + std::to_string(numRows) + " rows of " +
                               std::to_string(rowBits) + " bits");
    setBitRange(row(r), begin, end);
}
