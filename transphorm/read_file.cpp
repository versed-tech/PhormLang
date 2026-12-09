#include <transphorm/read_file.h>

#include <fstream>
#include <ios>

bool readWholeFile(const std::filesystem::path& path, bool textMode, std::string& out) {
    out.clear();
    // `<< rdbuf()` and istreambuf_iterator go through the CRT a character at a time; one read
    // of the file's size is a single copy. In text mode the size is an upper bound (a "\r\n"
    // reads as one character), so the string is cut to what was read.
    std::ifstream in(path, textMode ? std::ios::in : std::ios::in | std::ios::binary);
    if (!in) return false;
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size < 0) return false;
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size));
    in.read(out.data(), static_cast<std::streamsize>(size));
    if (in.bad()) { out.clear(); return false; }
    out.resize(static_cast<size_t>(in.gcount()));
    return true;
}
