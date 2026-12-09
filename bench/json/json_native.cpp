// bench/json/json_native.cpp -- the C and C++ references for json_bench.phorm: yyjson 0.10.0 and
// simdjson 3.10.1 (C:/dev/refs), each file parsed to a tree and written back minified, timed as
// json_bench times Phorm's json (the fastest of ROUNDS rounds, a round's mean over its reps).
// A .jsonl file is one message a line, timed per message.
//
// Built as the libraries ship (json_bench.phorm builds it when it is missing):
//   clang++ -O2 -march=native -std=c++20 bench/json/json_native.cpp
//       C:/dev/refs/yyjson/src/yyjson.c C:/dev/refs/simdjson/singleheader/simdjson.cpp
//       -o bench/json/json_native.exe
//
// Output, one line per file and library: `<lib> <file> parse_us write_us`.
// simdjson's parser object is reused across parses (its buffers stay allocated, as its docs say
// to use it), and its input is a padded_string made once, outside the timing.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <windows.h>
#include "C:/dev/refs/yyjson/src/yyjson.h"
#include "C:/dev/refs/simdjson/singleheader/simdjson.h"

static const int ROUNDS = 20;

static double now_us() {
    LARGE_INTEGER f;
    LARGE_INTEGER t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return double(t.QuadPart) * 1e6 / double(f.QuadPart);
}

static bool read_file(const char* path, std::string& out) {
    FILE* fp = fopen(path, "rb");
    if (!fp) { return false; }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    out.resize(size_t(n));
    bool ok = fread(out.data(), 1, size_t(n), fp) == size_t(n);
    fclose(fp);
    return ok;
}

// The messages of a document: its lines for a .jsonl file, else the whole text.
static std::vector<std::string> messages(const std::string& text, bool lines) {
    std::vector<std::string> out;
    if (!lines) {
        out.push_back(text);
        return out;
    }
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) { nl = text.size(); }
        if (nl > at) { out.push_back(text.substr(at, nl - at)); }
        at = nl + 1;
    }
    return out;
}

// Reps a round so a round is about 2 ms of work, at least one.
static int reps_for(size_t bytes) {
    size_t r = 2000000 / (bytes > 0 ? bytes : 1) / 100;
    if (r < 1) { r = 1; }
    if (r > 200) { r = 200; }
    return int(r);
}

static size_t g_sink = 0;

static void yyjson_file(const char* name, const std::vector<std::string>& msgs, size_t bytes) {
    const int reps = reps_for(bytes);
    double best_parse = 1e18;
    double best_write = 1e18;
    std::vector<yyjson_doc*> docs(msgs.size());
    for (int r = 0; r < ROUNDS; ++r) {
        double tp = 0;
        double tw = 0;
        for (int k = 0; k < reps; ++k) {
            double t = now_us();
            for (size_t m = 0; m < msgs.size(); ++m) {
                docs[m] = yyjson_read(msgs[m].data(), msgs[m].size(), 0);
                if (!docs[m]) {
                    fprintf(stderr, "yyjson: %s message %zu does not parse\n", name, m);
                    exit(1);
                }
            }
            tp += now_us() - t;
            t = now_us();
            for (size_t m = 0; m < msgs.size(); ++m) {
                size_t n = 0;
                char* s = yyjson_write(docs[m], 0, &n);
                g_sink += n;
                free(s);
            }
            tw += now_us() - t;
            for (size_t m = 0; m < msgs.size(); ++m) { yyjson_doc_free(docs[m]); }
        }
        if (tp / reps < best_parse) { best_parse = tp / reps; }
        if (tw / reps < best_write) { best_write = tw / reps; }
    }
    printf("yyjson %s %.2f %.2f\n", name, best_parse, best_write);
}

static void simdjson_file(const char* name, const std::vector<std::string>& msgs, size_t bytes) {
    const int reps = reps_for(bytes);
    std::vector<simdjson::padded_string> padded;
    for (const std::string& m : msgs) { padded.emplace_back(m); }
    simdjson::dom::parser parser;
    double best_parse = 1e18;
    double best_write = 1e18;
    for (int r = 0; r < ROUNDS; ++r) {
        double tp = 0;
        double tw = 0;
        for (int k = 0; k < reps; ++k) {
            for (size_t m = 0; m < padded.size(); ++m) {
                double t = now_us();
                simdjson::dom::element doc;
                simdjson::error_code err = parser.parse(padded[m]).get(doc);
                tp += now_us() - t;
                if (err) {
                    fprintf(stderr, "simdjson: %s message %zu: %s\n", name, m, simdjson::error_message(err));
                    exit(1);
                }
                t = now_us();
                std::string s = simdjson::minify(doc);
                tw += now_us() - t;
                g_sink += s.size();
            }
        }
        if (tp / reps < best_parse) { best_parse = tp / reps; }
        if (tw / reps < best_write) { best_write = tw / reps; }
    }
    printf("simdjson %s %.2f %.2f\n", name, best_parse, best_write);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: json_native FILE...\n");
        return 2;
    }
    for (int i = 1; i < argc; ++i) {
        std::string text;
        if (!read_file(argv[i], text)) {
            fprintf(stderr, "cannot read %s\n", argv[i]);
            return 1;
        }
        const char* name = strrchr(argv[i], '/');
        name = name ? name + 1 : argv[i];
        const size_t nlen = strlen(name);
        const bool lines = nlen > 6 && strcmp(name + nlen - 6, ".jsonl") == 0;
        const std::vector<std::string> msgs = messages(text, lines);
        yyjson_file(name, msgs, text.size());
        simdjson_file(name, msgs, text.size());
    }
    return g_sink == 0 ? 1 : 0;
}
