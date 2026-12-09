// ============================================================================
// Encoder matrix goldens -- conphorm loader
// ============================================================================
//
// Loads `inphorm/encoder_matrix.goldens` (produced by
// `prephorm --write-matrix-goldens`) and checks each case through
// emit_instr. No FASM.DLL required at test time.
//
// The build regenerates them: prephorm's RegenEncTable target writes them in the same run as
// enc_table.gen.cpp, whenever the table or the generator changes, so a new encoder row gets
// its cases. By hand (from repo root, Release prephorm built):
//   x64\Release\prephorm.exe --write-matrix-goldens inphorm\encoder_matrix.goldens

#include <inphorm/encode_dispatch.h>
#include <inphorm/instr_table.h>
#include <inphorm/mach_buffer.h>
#include <inphorm/vreg.h>        // physMask: a case's write mask
#include <inphorm/x64_regs.h>

#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>
#include <transphorm/op_registry.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>      // repoRoot

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct MatrixCase {
    std::string          id;
    std::string          op_name;
    uint8_t              size = 8;
    int                  rd = -1;
    int                  rs1 = -1;
    int                  rs2 = -1;
    int                  rs3 = -1;
    uint8_t              scale = 0;
    int64_t              imm = 0;
    int32_t              disp = 0;
    uint32_t             flags = 0;
    std::vector<uint8_t> bytes;
    int                  mask = -1;   // EMITK<n>: the write mask's k register
};

std::vector<uint8_t> bytes_of(const MachBuffer& mb) {
    return std::vector<uint8_t>(mb.data(), mb.data() + mb.size());
}

const char* kGoldenCandidates[] = {
    "inphorm/encoder_matrix.goldens",
    "inphorm\\encoder_matrix.goldens",
    "../inphorm/encoder_matrix.goldens",
    "../../inphorm/encoder_matrix.goldens",
};

bool open_goldens(std::ifstream& in, std::string& used_path) {
    // Primary: locate the goldens under repoRoot (derived from a source file's
    // build-time path) so the test works regardless of working directory or
    // platform. The CWD-relative candidates below only resolve from the Windows
    // repo-root run; the Linux CMake build runs from a separate build dir where
    // they do not.
    {
        const std::string p = repoRoot() + "inphorm/encoder_matrix.goldens";
        in.open(p);
        if (in) {
            used_path = p;
            return true;
        }
        in.clear();
    }
    for (const char* p : kGoldenCandidates) {
        in.open(p);
        if (in) {
            used_path = p;
            return true;
        }
        in.clear();
    }
    return false;
}

Op find_op(const std::string& mnemonic) {
    for (size_t i = 0; i < kInstrTableSize; ++i) {
        if (kInstrTable[i].mnemonic && mnemonic == kInstrTable[i].mnemonic) {
            return kInstrTable[i].op;
        }
    }
    return Op::UNINIT;
}

bool parse_goldens(std::istream& in, std::vector<MatrixCase>& out,
                   std::string& error) {
    std::string line;
    if (!std::getline(in, line)) {
        error = "empty goldens file";
        return false;
    }
    int version = 0;
    if (line.rfind("PHORM_ENCODER_MATRIX ", 0) == 0) {
        version = std::atoi(line.c_str() + std::strlen("PHORM_ENCODER_MATRIX "));
    }
    if (version < 2 || version > 3) {
        error = "bad magic (expected PHORM_ENCODER_MATRIX 2|3): " + line;
        return false;
    }
    size_t n = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        ls >> std::dec;
        MatrixCase c;
        std::string mode;
        size_t nbytes = 0;
        unsigned size_u = 0;
        unsigned scale_u = 0;
        bool ok = false;
        if (version == 3) {
            ok = bool(ls >> c.id >> c.op_name >> size_u >> c.rd >> c.rs1
                         >> c.rs2 >> c.rs3 >> scale_u >> c.imm >> c.disp
                         >> c.flags >> mode >> nbytes);
            c.scale = static_cast<uint8_t>(scale_u);
        } else {
            ok = bool(ls >> c.id >> c.op_name >> size_u >> c.rd >> c.rs1
                         >> c.rs2 >> scale_u >> c.imm >> c.disp >> c.flags
                         >> mode >> nbytes);
            c.rs3 = -1;
            c.scale = static_cast<uint8_t>(scale_u);
        }
        if (!ok) {
            error = "parse error on line: " + line;
            return false;
        }
        if (mode.rfind("EMITK", 0) == 0 && mode.size() == 6 && mode[5] >= '1' && mode[5] <= '7') {
            c.mask = mode[5] - '0';
        } else if (mode != "EMIT") {
            error = "unsupported mode `" + mode + "` on " + c.id;
            return false;
        }
        if (size_u > 255) {
            error = "bad size on " + c.id;
            return false;
        }
        c.size = static_cast<uint8_t>(size_u);
        c.bytes.resize(nbytes);
        for (size_t i = 0; i < nbytes; ++i) {
            unsigned v = 0;
            if (!(ls >> std::hex >> v) || v > 0xFF) {
                error = "short/invalid byte list on " + c.id;
                return false;
            }
            c.bytes[i] = static_cast<uint8_t>(v);
        }
        out.push_back(std::move(c));
        ++n;
    }
    if (n == 0) {
        error = "no cases in goldens file";
        return false;
    }
    return true;
}

bool want_predict_lockstep(SelfEmitKind k) {
    // MOV_COALESCE's size predictor disagrees with emit on some size=1
    // `mov` forms (counts a REX the encoder omits); byte equality above
    // is the oracle. LEA_COALESCE matches DISPATCH when not elided.
    return k == SelfEmitKind::DISPATCH
        || k == SelfEmitKind::LEA_COALESCE;
}

} // namespace

TEST_CASE("encoder matrix goldens: emit_instr matches FASM oracle file",
          "[encoder_matrix]") {
    std::ifstream in;
    std::string path;
    REQUIRE(open_goldens(in, path));
    INFO("goldens path: " << path);

    std::vector<MatrixCase> cases;
    std::string err;
    REQUIRE(parse_goldens(in, cases, err));
    INFO("cases: " << cases.size());

    size_t checked = 0;
    for (const MatrixCase& c : cases) {
        INFO(c.id);
        Op op = find_op(c.op_name);
        REQUIRE(op != Op::UNINIT);

        EncoderInstruction i;
        i.op = op;
        i.scale = c.scale;
        i.size = c.size;
        i.imm = c.imm;
        i.disp = c.disp;
        i.flags = c.flags;
        const opshape::OperandShape shape = opshape::operandShape(op);
        i.rd = (c.rd < 0) ? NO_REG : (opshape::rdIsXmm(i) ? physVec(c.rd) : physGpr(c.rd));
        i.rs1 = (c.rs1 < 0) ? NO_REG : (opshape::rs1IsXmm(i) ? physVec(c.rs1) : physGpr(c.rs1));
        i.rs2 = (c.rs2 < 0) ? NO_REG
              : (shape.rs2.cls == opshape::Cls::Xmm ? physVec(c.rs2) : physGpr(c.rs2));
        i.rs3 = (c.rs3 < 0) ? NO_REG
              : (shape.rs3.cls == opshape::Cls::Xmm ? physVec(c.rs3) : physGpr(c.rs3));
        i.mask = (c.mask < 0) ? NO_REG : physMask(c.mask);

        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        auto got = bytes_of(mb);
        REQUIRE(got == c.bytes);
        // Predict/emit lockstep for table-driven emit. SETCC_ZEXT's
        // instr_emit_size counts setcc+movzx while emit_instr emits
        // only the setcc half.
        if (want_predict_lockstep(desc(op).self_emit_kind)) {
            REQUIRE(instr_emit_size(i) == mb.size());
        }
        ++checked;
    }
    REQUIRE(checked == cases.size());
    // Full-kind floor (GPR + SSE/AVX sample banks; ~1776 cases).
    REQUIRE(checked >= 1700);
}
