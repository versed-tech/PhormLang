"""
Generate x86-64 instruction encodings using FASMX64.DLL.

Assembles each instruction with all 16 register combinations, derives the
encoding formula, and outputs a C++ header with inline emit functions.

Usage: python gen_x86_encodings.py [path_to_fasmx64.dll]
"""

import ctypes
import struct
import sys
import os

# ============================================================================
# FASM DLL interface
# ============================================================================

class FASM_STATE(ctypes.Structure):
    class _U1(ctypes.Union):
        _fields_ = [("output_length", ctypes.c_uint32),
                     ("error_code", ctypes.c_uint32)]
    class _U2(ctypes.Union):
        _fields_ = [("output_data", ctypes.c_uint32),
                     ("error_line", ctypes.c_uint32)]
    _fields_ = [("condition", ctypes.c_uint32),
                ("u1", _U1),
                ("u2", _U2)]

FASM_OK = 0

GPR64 = ["rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi",
         "r8","r9","r10","r11","r12","r13","r14","r15"]
GPR32 = ["eax","ecx","edx","ebx","esp","ebp","esi","edi",
         "r8d","r9d","r10d","r11d","r12d","r13d","r14d","r15d"]
GPR8  = ["al","cl","dl","bl","spl","bpl","sil","dil",
         "r8b","r9b","r10b","r11b","r12b","r13b","r14b","r15b"]
GPR16 = ["ax","cx","dx","bx","sp","bp","si","di",
         "r8w","r9w","r10w","r11w","r12w","r13w","r14w","r15w"]
XMM   = [f"xmm{i}" for i in range(16)]
YMM   = [f"ymm{i}" for i in range(16)]


def load_fasm(dll_path=None):
    if dll_path is None:
        dll_path = "FASMX64.DLL"
    try:
        fasm = ctypes.WinDLL(dll_path)
    except OSError:
        for path in [
            os.path.join(os.path.dirname(__file__), "..", "x64", "Release", "FASMX64.DLL"),
        ]:
            try:
                fasm = ctypes.WinDLL(os.path.abspath(path))
                break
            except OSError:
                continue
        else:
            print("ERROR: Could not find FASMX64.DLL", file=sys.stderr)
            sys.exit(1)
    assemble = fasm.fasm_Assemble
    assemble.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int,
                         ctypes.c_int, ctypes.c_void_p]
    assemble.restype = ctypes.c_int
    return assemble


_vabuf = None
def asm(assemble_fn, source):
    """Assemble source, return bytes or None."""
    global _vabuf
    buf_size = 64 * 1024
    if _vabuf is None:
        _vabuf = ctypes.windll.kernel32.VirtualAlloc(
            0x20000000, buf_size, 0x3000, 0x04)
        if not _vabuf:
            _vabuf = ctypes.windll.kernel32.VirtualAlloc(0, buf_size, 0x3000, 0x04)
        if not _vabuf:
            return None

    src = f"use64\n{source}\n".encode("ascii")
    result = assemble_fn(src, _vabuf, buf_size, 100, None)
    if result != FASM_OK:
        return None
    state = FASM_STATE.from_address(_vabuf)
    length = state.u1.output_length
    data_addr = state.u2.output_data
    code = (ctypes.c_ubyte * length).from_address(data_addr)
    return bytes(code)


def fmt(bs):
    return " ".join(f"0x{b:02X}" for b in bs)


# ============================================================================
# Brute-force approach: assemble all 16 (or 16x16) register combos,
# then generate a C++ function verified against every one.
# ============================================================================

class InstrDef:
    """Defines an instruction pattern and how to generate/verify its encoding."""
    def __init__(self, label, asm_fn, emit_fn_code, params, verify_regs):
        self.label = label
        self.asm_fn = asm_fn          # (reg_indices...) -> asm string
        self.emit_fn_code = emit_fn_code  # C++ function body template
        self.params = params          # C++ param list string
        self.verify_regs = verify_regs  # list of (reg_indices...) tuples to verify


def asm_all(assemble_fn, asm_fn, reg_combos):
    """Assemble all register combinations, return {combo: bytes}."""
    results = {}
    for combo in reg_combos:
        instr = asm_fn(*combo) if isinstance(combo, tuple) else asm_fn(combo)
        code = asm(assemble_fn, instr)
        if code is not None:
            results[combo] = code
    return results


def verify_emit(emit_code, params, asm_results):
    """Verify that our emit formula produces the same bytes as FASM.

    Does this by evaluating the Python equivalent of the C++ emit logic.
    Returns (ok_count, fail_count, failures_list).
    """
    ok = 0
    fails = []
    for combo, expected in asm_results.items():
        # Build a Python-evaluable version of the emit
        try:
            actual = eval_emit(emit_code, combo)
        except Exception as e:
            fails.append((combo, expected, f"eval error: {e}"))
            continue

        if actual == expected:
            ok += 1
        else:
            fails.append((combo, expected, actual))

    return ok, len(fails), fails


def eval_emit(emit_code, combo):
    """Evaluate emit code with register combo, return bytes."""
    # Simple Python evaluator for our emit patterns
    buf = bytearray(16)
    i = 0

    if len(combo) == 1:
        rd = combo[0]
        rs = 0
        base = 0
    elif len(combo) == 2:
        rd, rs = combo
        base = 0
    elif len(combo) == 3:
        rd, rs, base = combo  # or rd, base, disp — depends on instruction
    else:
        return None

    for line in emit_code:
        op, *args = line
        if op == "byte":
            buf[i] = args[0](rd, rs, base) & 0xFF
            i += 1
        elif op == "imm32":
            val = args[0]
            buf[i:i+4] = val.to_bytes(4, 'little', signed=True) if val >= 0 else \
                          (val & 0xFFFFFFFF).to_bytes(4, 'little')
            i += 4
        elif op == "imm64":
            val = args[0]
            buf[i:i+8] = val.to_bytes(8, 'little', signed=True) if val >= 0 else \
                          (val & 0xFFFFFFFFFFFFFFFF).to_bytes(8, 'little')
            i += 8
        elif op == "imm8":
            buf[i] = args[0] & 0xFF
            i += 1
        elif op == "sib_if_rsp":
            # If (base & 7) == 4, emit ModR/M with SIB byte
            base_val = args[0](rd, rs, base)
            if (base_val & 7) == 4:
                buf[i] = 0x84 | ((args[1](rd, rs, base) & 7) << 3)
                i += 1
                buf[i] = 0x24
                i += 1
            else:
                buf[i] = args[2](rd, rs, base) & 0xFF
                i += 1

    return bytes(buf[:i])


# ============================================================================
# Instruction definitions with known encoding formulas
# ============================================================================

def build_instructions():
    """Build all instruction definitions with their encoding formulas."""
    instrs = []

    # Helper: all combos of 2 GPR regs (skip none, we want full coverage)
    all_rr = [(rd, rs) for rd in range(16) for rs in range(16)]
    all_r = [(rd,) for rd in range(16)]
    # For memory ops: skip base=4(RSP) and base=12(R12) in basic mode — handle with SIB
    mem_combos = [(rd, base) for rd in [0,1,3,8,15] for base in [0,1,3,6,8,13,15]]
    mem_combos_sib = [(rd, base) for rd in [0,1,8] for base in [0,1,4,5,8,12,13]]

    # ---------------------------------------------------------------
    # GPR reg,reg: REX.W [opcode] ModR/M
    # Standard form: REX = 0x48 | (R<<2) | B, ModR/M = 0xC0 | (reg<<3) | rm
    # For most ALU ops: rs -> reg field, rd -> rm field
    # For IMUL: rd -> reg field, rs -> rm field (reversed)
    # ---------------------------------------------------------------

    # ALU reg,reg (rs in reg, rd in rm)
    for mn, opc in [("add",0x01),("sub",0x29),("and",0x21),("or",0x09),
                     ("xor",0x31),("cmp",0x39),("test",0x85),("mov",0x89)]:
        label = f"{mn.upper()}_RR"
        instrs.append({
            "label": label,
            "asm_fn": lambda rd, rs, _mn=mn: f"{_mn} {GPR64[rd]}, {GPR64[rs]}",
            "combos": all_rr,
            "gen": lambda rd, rs, _opc=opc: gen_rr_standard(rd, rs, _opc),
            "comment": f"{mn} rd, rs (64-bit)",
        })

    # IMUL reg,reg (rd in reg, rs in rm)
    instrs.append({
        "label": "IMUL_RR",
        "asm_fn": lambda rd, rs: f"imul {GPR64[rd]}, {GPR64[rs]}",
        "combos": all_rr,
        "gen": lambda rd, rs: gen_rr_0f(rd, rs, 0xAF),
        "comment": "imul rd, rs (64-bit)",
    })

    # Shift by CL
    for mn, digit in [("shl",4),("shr",5),("sar",7)]:
        instrs.append({
            "label": f"{mn.upper()}_RCL",
            "asm_fn": lambda rd, _mn=mn: f"{_mn} {GPR64[rd]}, cl",
            "combos": all_r,
            "gen": lambda rd, _d=digit: gen_unary_modrm(rd, 0xD3, _d),
            "comment": f"{mn} rd, cl (64-bit)",
        })

    # Unary ops
    for mn, opc, digit in [("neg",0xF7,3),("not",0xF7,2),("inc",0xFF,0),("dec",0xFF,1)]:
        instrs.append({
            "label": f"{mn.upper()}_R",
            "asm_fn": lambda rd, _mn=mn: f"{_mn} {GPR64[rd]}",
            "combos": all_r,
            "gen": lambda rd, _o=opc, _d=digit: gen_unary_modrm(rd, _o, _d),
            "comment": f"{mn} rd (64-bit)",
        })

    # PUSH/POP (register encoded in opcode, no ModR/M)
    for mn, base_opc in [("push",0x50),("pop",0x58)]:
        instrs.append({
            "label": f"{mn.upper()}_R",
            "asm_fn": lambda rd, _mn=mn: f"{_mn} {GPR64[rd]}",
            "combos": all_r,
            "gen": lambda rd, _b=base_opc: gen_push_pop(rd, _b),
            "comment": f"{mn} rd (64-bit, no REX.W needed)",
        })

    # ---------------------------------------------------------------
    # GPR reg,imm
    # ---------------------------------------------------------------

    # ALU reg, imm8 (sign-extended)
    for mn, digit in [("add",0),("sub",5),("and",4),("or",1),("xor",6),("cmp",7)]:
        instrs.append({
            "label": f"{mn.upper()}_RI8",
            "asm_fn": lambda rd, _mn=mn: f"{_mn} {GPR64[rd]}, 7",
            "combos": all_r,
            "gen": lambda rd, _d=digit: gen_ri8(rd, 0x83, _d, 7),
            "comment": f"{mn} rd, imm8 (sign-extended to 64-bit)",
        })

    # ALU reg, imm32 (sign-extended)
    for mn, digit in [("add",0),("sub",5)]:
        instrs.append({
            "label": f"{mn.upper()}_RI32",
            "asm_fn": lambda rd, _mn=mn: f"{_mn} {GPR64[rd]}, 0x12345678",
            "combos": all_r,
            "gen": lambda rd, _d=digit: gen_ri32(rd, 0x81, _d, 0x12345678),
            "comment": f"{mn} rd, imm32 (sign-extended to 64-bit)",
        })

    # TEST reg, imm32 (different opcode: F7 /0)
    instrs.append({
        "label": "TEST_RI32",
        "asm_fn": lambda rd: f"test {GPR64[rd]}, 0x12345678",
        "combos": all_r,
        "gen": lambda rd: gen_ri32(rd, 0xF7, 0, 0x12345678),
        "comment": "test rd, imm32 (64-bit)",
    })

    # CMP reg, imm32
    instrs.append({
        "label": "CMP_RI32",
        "asm_fn": lambda rd: f"cmp {GPR64[rd]}, 0x12345678",
        "combos": all_r,
        "gen": lambda rd: gen_ri32(rd, 0x81, 7, 0x12345678),
        "comment": "cmp rd, imm32 (sign-extended to 64-bit)",
    })

    # IMUL reg, reg, imm32 (3-operand form, but we use imul rd, rd, imm)
    instrs.append({
        "label": "IMUL_RRI32",
        "asm_fn": lambda rd: f"imul {GPR64[rd]}, {GPR64[rd]}, 0x12345678",
        "combos": all_r,
        "gen": lambda rd: gen_imul_ri32(rd, 0x12345678),
        "comment": "imul rd, rd, imm32 (64-bit)",
    })

    # Shift reg, imm8
    for mn, digit in [("shl",4),("shr",5),("sar",7)]:
        instrs.append({
            "label": f"{mn.upper()}_RI",
            "asm_fn": lambda rd, _mn=mn: f"{_mn} {GPR64[rd]}, 3",
            "combos": all_r,
            "gen": lambda rd, _d=digit: gen_ri8(rd, 0xC1, _d, 3),
            "comment": f"{mn} rd, imm8 (64-bit)",
        })

    # MOV reg, imm64
    instrs.append({
        "label": "MOV_RI64",
        "asm_fn": lambda rd: f"mov {GPR64[rd]}, 0x123456789ABCDEF0",
        "combos": all_r,
        "gen": lambda rd: gen_mov_ri64(rd, 0x123456789ABCDEF0),
        "comment": "mov rd, imm64",
    })

    # ---------------------------------------------------------------
    # Memory operations: [base + disp32]
    # ---------------------------------------------------------------

    # Load qword
    instrs.append({
        "label": "LOAD_Q",
        "asm_fn": lambda rd, base: f"mov {GPR64[rd]}, qword [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda rd, base: gen_mem_load(rd, base, 0x100, [0x8B]),
        "comment": "mov rd, qword [base+disp32]",
    })

    # Load dword sign-extend (movsxd)
    instrs.append({
        "label": "LOAD_D_SX",
        "asm_fn": lambda rd, base: f"movsxd {GPR64[rd]}, dword [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda rd, base: gen_mem_load(rd, base, 0x100, [0x63]),
        "comment": "movsxd rd, dword [base+disp32]",
    })

    # Load dword zero-extend (32-bit mov, no REX.W)
    instrs.append({
        "label": "LOAD_D_ZX",
        "asm_fn": lambda rd, base: f"mov {GPR32[rd]}, dword [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda rd, base: gen_mem_load_no_rexw(rd, base, 0x100, [0x8B]),
        "comment": "mov rd32, dword [base+disp32] (zero-extend)",
    })

    # Load word sign-extend
    instrs.append({
        "label": "LOAD_W_SX",
        "asm_fn": lambda rd, base: f"movsx {GPR64[rd]}, word [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda rd, base: gen_mem_load(rd, base, 0x100, [0x0F, 0xBF]),
        "comment": "movsx rd, word [base+disp32]",
    })

    # Load byte sign-extend
    instrs.append({
        "label": "LOAD_B_SX",
        "asm_fn": lambda rd, base: f"movsx {GPR64[rd]}, byte [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda rd, base: gen_mem_load(rd, base, 0x100, [0x0F, 0xBE]),
        "comment": "movsx rd, byte [base+disp32]",
    })

    # Store qword
    instrs.append({
        "label": "STORE_Q",
        "asm_fn": lambda rs, base: f"mov qword [{GPR64[base]}+0x100], {GPR64[rs]}",
        "combos": mem_combos_sib,
        "gen": lambda rs, base: gen_mem_store(rs, base, 0x100, [0x89], True),
        "comment": "mov qword [base+disp32], rs",
    })

    # Store dword
    instrs.append({
        "label": "STORE_D",
        "asm_fn": lambda rs, base: f"mov dword [{GPR64[base]}+0x100], {GPR32[rs]}",
        "combos": mem_combos_sib,
        "gen": lambda rs, base: gen_mem_store(rs, base, 0x100, [0x89], False),
        "comment": "mov dword [base+disp32], rs32",
    })

    # Store word
    instrs.append({
        "label": "STORE_W",
        "asm_fn": lambda rs, base: f"mov word [{GPR64[base]}+0x100], {GPR16[rs]}",
        "combos": mem_combos_sib,
        "gen": lambda rs, base: gen_mem_store_w(rs, base, 0x100),
        "comment": "mov word [base+disp32], rs16",
    })

    # Store byte
    instrs.append({
        "label": "STORE_B",
        "asm_fn": lambda rs, base: f"mov byte [{GPR64[base]}+0x100], {GPR8[rs]}",
        "combos": mem_combos_sib,
        "gen": lambda rs, base: gen_mem_store_b(rs, base, 0x100),
        "comment": "mov byte [base+disp32], rs8",
    })

    # LEA
    instrs.append({
        "label": "LEA",
        "asm_fn": lambda rd, base: f"lea {GPR64[rd]}, [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda rd, base: gen_mem_load(rd, base, 0x100, [0x8D]),
        "comment": "lea rd, [base+disp32]",
    })

    # ---------------------------------------------------------------
    # SETcc
    # ---------------------------------------------------------------
    setcc_opcodes = {
        "e":0x94, "ne":0x95, "l":0x9C, "le":0x9E, "g":0x9F, "ge":0x9D,
        "b":0x92, "be":0x96, "a":0x97, "ae":0x93,
    }
    for cc, opc2 in setcc_opcodes.items():
        instrs.append({
            "label": f"SET{cc.upper()}",
            "asm_fn": lambda rd, _cc=cc: f"set{_cc} {GPR8[rd]}",
            "combos": all_r,
            "gen": lambda rd, _o=opc2: gen_setcc(rd, _o),
            "comment": f"set{cc} rd8",
        })

    # ---------------------------------------------------------------
    # SSE reg,reg
    # ---------------------------------------------------------------
    # SSE reg,reg with F2/F3 prefix: prefix + [REX] + 0F + opcode2 + ModR/M
    sse_rr_ops = [
        ("movsd",   0xF2, 0x10, "MOVSD_RR"),
        ("movss",   0xF3, 0x10, "MOVSS_RR"),
        ("addsd",   0xF2, 0x58, "ADDSD_RR"),
        ("addss",   0xF3, 0x58, "ADDSS_RR"),
        ("subsd",   0xF2, 0x5C, "SUBSD_RR"),
        ("subss",   0xF3, 0x5C, "SUBSS_RR"),
        ("mulsd",   0xF2, 0x59, "MULSD_RR"),
        ("mulss",   0xF3, 0x59, "MULSS_RR"),
        ("divsd",   0xF2, 0x5E, "DIVSD_RR"),
        ("divss",   0xF3, 0x5E, "DIVSS_RR"),
        ("sqrtsd",  0xF2, 0x51, "SQRTSD_RR"),
        ("cvtsd2ss",0xF2, 0x5A, "CVTSD2SS_RR"),
        ("cvtss2sd",0xF3, 0x5A, "CVTSS2SD_RR"),
    ]
    for mn, pfx, opc2, label in sse_rr_ops:
        instrs.append({
            "label": label,
            "asm_fn": lambda rd, rs, _mn=mn: f"{_mn} {XMM[rd]}, {XMM[rs]}",
            "combos": all_rr,
            "gen": lambda rd, rs, _p=pfx, _o=opc2: gen_sse_rr(rd, rs, _p, _o),
            "comment": f"{mn} xd, xs",
            "cpp_override": _cpp_sse_rr(label, pfx, opc2),
        })

    # UCOMISD: 66 + [REX] + 0F + 2E + ModR/M
    instrs.append({
        "label": "UCOMISD_RR",
        "asm_fn": lambda rd, rs: f"ucomisd {XMM[rd]}, {XMM[rs]}",
        "combos": all_rr,
        "gen": lambda rd, rs: gen_sse_rr_66(rd, rs, 0x2E),
        "comment": "ucomisd xd, xs",
        "cpp_override": _cpp_sse_rr("UCOMISD_RR", 0x66, 0x2E),
    })
    # UCOMISS: [REX] + 0F + 2E + ModR/M (no prefix)
    instrs.append({
        "label": "UCOMISS_RR",
        "asm_fn": lambda rd, rs: f"ucomiss {XMM[rd]}, {XMM[rs]}",
        "combos": all_rr,
        "gen": lambda rd, rs: gen_sse_rr_np(rd, rs, 0x2E),
        "comment": "ucomiss xd, xs",
        "cpp_override": _cpp_sse_rr_np("UCOMISS_RR", 0x2E),
    })

    # CVTSI2SD/CVTSI2SS (xmm, gpr64): prefix + REX.W + 0F + opcode2 + ModR/M
    for mn, pfx, opc2, label in [("cvtsi2sd",0xF2,0x2A,"CVTSI2SD_RR"),
                                   ("cvtsi2ss",0xF3,0x2A,"CVTSI2SS_RR")]:
        instrs.append({
            "label": label,
            "asm_fn": lambda xd, rs, _mn=mn: f"{_mn} {XMM[xd]}, {GPR64[rs]}",
            "combos": all_rr,
            "gen": lambda xd, rs, _p=pfx, _o=opc2: gen_sse_xr(xd, rs, _p, _o),
            "comment": f"{mn} xd, rs64",
            "cpp_override": _cpp_sse_xr(label, pfx, opc2),
        })

    # CVTTSD2SI/CVTTSS2SI (gpr64, xmm): prefix + REX.W + 0F + opcode2 + ModR/M
    for mn, pfx, opc2, label in [("cvttsd2si",0xF2,0x2D,"CVTTSD2SI_RR"),
                                   ("cvttss2si",0xF3,0x2D,"CVTTSS2SI_RR")]:
        instrs.append({
            "label": label,
            "asm_fn": lambda rd, xs, _mn=mn: f"{_mn} {GPR64[rd]}, {XMM[xs]}",
            "combos": all_rr,
            "gen": lambda rd, xs, _p=pfx, _o=opc2: gen_sse_rx(rd, xs, _p, _o),
            "comment": f"{mn} rd64, xs",
            "cpp_override": _cpp_sse_xr(label, pfx, opc2),  # same structure
        })

    # MOVQ xmm, gpr64: 66 + REX.W + 0F + 6E + ModR/M
    instrs.append({
        "label": "MOVQ_XR",
        "asm_fn": lambda xd, rs: f"movq {XMM[xd]}, {GPR64[rs]}",
        "combos": all_rr,
        "gen": lambda xd, rs: gen_movq_xr(xd, rs),
        "comment": "movq xd, rs64",
        "cpp_override": f"""inline int emit_MOVQ_XR(uint8_t* buf, uint8_t xd, uint8_t rs) {{
    int i = 0;
    buf[i++] = 0x66;
    buf[i++] = 0x48 | ((xd >> 3) << 2) | (rs >> 3);
    buf[i++] = 0x0F; buf[i++] = 0x6E;
    buf[i++] = 0xC0 | ((xd & 7) << 3) | (rs & 7);
    return i;
}}""",
    })

    # MOVQ gpr64, xmm: 66 + REX.W + 0F + 7E + ModR/M
    instrs.append({
        "label": "MOVQ_RX",
        "asm_fn": lambda rd, xs: f"movq {GPR64[rd]}, {XMM[xs]}",
        "combos": all_rr,
        "gen": lambda rd, xs: gen_movq_rx(rd, xs),
        "comment": "movq rd64, xs",
        "cpp_override": f"""inline int emit_MOVQ_RX(uint8_t* buf, uint8_t rd, uint8_t xs) {{
    int i = 0;
    buf[i++] = 0x66;
    buf[i++] = 0x48 | ((xs >> 3) << 2) | (rd >> 3);
    buf[i++] = 0x0F; buf[i++] = 0x7E;
    buf[i++] = 0xC0 | ((xs & 7) << 3) | (rd & 7);
    return i;
}}""",
    })

    # SSE memory ops
    instrs.append({
        "label": "MOVSD_RM",
        "asm_fn": lambda xd, base: f"movsd {XMM[xd]}, qword [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda xd, base: gen_sse_mem_load(xd, base, 0x100, 0xF2, 0x10),
        "comment": "movsd xd, qword [base+disp32]",
    })
    instrs.append({
        "label": "MOVSD_MR",
        "asm_fn": lambda xs, base: f"movsd qword [{GPR64[base]}+0x100], {XMM[xs]}",
        "combos": mem_combos_sib,
        "gen": lambda xs, base: gen_sse_mem_store(xs, base, 0x100, 0xF2, 0x11),
        "comment": "movsd qword [base+disp32], xs",
    })
    instrs.append({
        "label": "MOVSS_RM",
        "asm_fn": lambda xd, base: f"movss {XMM[xd]}, dword [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda xd, base: gen_sse_mem_load(xd, base, 0x100, 0xF3, 0x10),
        "comment": "movss xd, dword [base+disp32]",
    })
    instrs.append({
        "label": "MOVSS_MR",
        "asm_fn": lambda xs, base: f"movss dword [{GPR64[base]}+0x100], {XMM[xs]}",
        "combos": mem_combos_sib,
        "gen": lambda xs, base: gen_sse_mem_store(xs, base, 0x100, 0xF3, 0x11),
        "comment": "movss dword [base+disp32], xs",
    })

    # ---------------------------------------------------------------
    # SSE Packed Operations (128-bit vectors, 2-operand)
    # ---------------------------------------------------------------

    # Packed double (66 prefix): MOVAPD, ADDPD, SUBPD, MULPD, DIVPD
    for mn, opc2, label in [
        ("movapd", 0x28, "MOVAPD_RR"),
        ("addpd",  0x58, "ADDPD_RR"),
        ("subpd",  0x5C, "SUBPD_RR"),
        ("mulpd",  0x59, "MULPD_RR"),
        ("divpd",  0x5E, "DIVPD_RR"),
    ]:
        instrs.append({
            "label": label,
            "asm_fn": lambda rd, rs, _mn=mn: f"{_mn} {XMM[rd]}, {XMM[rs]}",
            "combos": all_rr,
            "gen": lambda rd, rs, _o=opc2: gen_sse_packed_66_rr(rd, rs, _o),
            "comment": f"{mn} xd, xs (128-bit packed double)",
            "cpp_override": _cpp_sse_rr("MOVAPD_RR" if mn == "movapd" else label, 0x66, opc2),
        })

    # MOVAPD memory ops
    instrs.append({
        "label": "MOVAPD_RM",
        "asm_fn": lambda xd, base: f"movapd {XMM[xd]}, [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda xd, base: gen_sse_packed_66_mem_load(xd, base, 0x100, 0x28),
        "comment": "movapd xd, [base+disp32] (128-bit packed double load)",
    })
    instrs.append({
        "label": "MOVAPD_MR",
        "asm_fn": lambda xs, base: f"movapd [{GPR64[base]}+0x100], {XMM[xs]}",
        "combos": mem_combos_sib,
        "gen": lambda xs, base: gen_sse_packed_66_mem_store(xs, base, 0x100, 0x29),
        "comment": "movapd [base+disp32], xs (128-bit packed double store)",
    })

    # Packed single (no prefix): MOVAPS, ADDPS, SUBPS, MULPS, DIVPS
    for mn, opc2, label in [
        ("movaps", 0x28, "MOVAPS_RR"),
        ("addps",  0x58, "ADDPS_RR"),
        ("subps",  0x5C, "SUBPS_RR"),
        ("mulps",  0x59, "MULPS_RR"),
        ("divps",  0x5E, "DIVPS_RR"),
    ]:
        instrs.append({
            "label": label,
            "asm_fn": lambda rd, rs, _mn=mn: f"{_mn} {XMM[rd]}, {XMM[rs]}",
            "combos": all_rr,
            "gen": lambda rd, rs, _o=opc2: gen_sse_packed_np_rr(rd, rs, _o),
            "comment": f"{mn} xd, xs (128-bit packed single)",
            "cpp_override": _cpp_sse_rr_np(label, opc2),
        })

    # MOVAPS memory ops
    instrs.append({
        "label": "MOVAPS_RM",
        "asm_fn": lambda xd, base: f"movaps {XMM[xd]}, [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda xd, base: gen_sse_packed_np_mem_load(xd, base, 0x100, 0x28),
        "comment": "movaps xd, [base+disp32] (128-bit packed single load)",
    })
    instrs.append({
        "label": "MOVAPS_MR",
        "asm_fn": lambda xs, base: f"movaps [{GPR64[base]}+0x100], {XMM[xs]}",
        "combos": mem_combos_sib,
        "gen": lambda xs, base: gen_sse_packed_np_mem_store(xs, base, 0x100, 0x29),
        "comment": "movaps [base+disp32], xs (128-bit packed single store)",
    })

    # ---------------------------------------------------------------
    # AVX 256-bit Operations (YMM registers, VEX prefix)
    # ---------------------------------------------------------------

    # AVX packed double (VEX.256.66.0F): 2-operand moves
    instrs.append({
        "label": "VMOVAPD_RR",
        "asm_fn": lambda rd, rs: f"vmovapd {YMM[rd]}, {YMM[rs]}",
        "combos": all_rr,
        "gen": lambda rd, rs: gen_avx_rr_2op(rd, rs, 0x28, 1, 1),  # L=1(256), pp=01(66)
        "comment": "vmovapd yd, ys (256-bit packed double)",
        "cpp_override": _cpp_avx_rr_2op("VMOVAPD_RR", 0x28, 1, 1),
    })
    instrs.append({
        "label": "VMOVAPD_RM",
        "asm_fn": lambda xd, base: f"vmovapd {YMM[xd]}, [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda xd, base: gen_avx_mem_load(xd, base, 0x100, 0x28, 1, 1),
        "comment": "vmovapd yd, [base+disp32] (256-bit packed double load)",
        "cpp_override": _cpp_avx_mem_load("VMOVAPD_RM", 0x28, 1, 1),
    })
    instrs.append({
        "label": "VMOVAPD_MR",
        "asm_fn": lambda xs, base: f"vmovapd [{GPR64[base]}+0x100], {YMM[xs]}",
        "combos": mem_combos_sib,
        "gen": lambda xs, base: gen_avx_mem_store(xs, base, 0x100, 0x29, 1, 1),
        "comment": "vmovapd [base+disp32], ys (256-bit packed double store)",
        "cpp_override": _cpp_avx_mem_store("VMOVAPD_MR", 0x29, 1, 1),
    })

    # AVX packed double 3-operand: VADDPD, VSUBPD, VMULPD, VDIVPD
    avx_3op_combos = [(rd, rs1, rs2) for rd in [0,1,3,8,15]
                       for rs1 in [0,1,8] for rs2 in [0,1,3,8,15]]
    for mn, opc2, label in [
        ("vaddpd", 0x58, "VADDPD_RR"),
        ("vsubpd", 0x5C, "VSUBPD_RR"),
        ("vmulpd", 0x59, "VMULPD_RR"),
        ("vdivpd", 0x5E, "VDIVPD_RR"),
    ]:
        instrs.append({
            "label": label,
            "asm_fn": lambda rd, rs1, rs2, _mn=mn: f"{_mn} {YMM[rd]}, {YMM[rs1]}, {YMM[rs2]}",
            "combos": avx_3op_combos,
            "gen": lambda rd, rs1, rs2, _o=opc2: gen_avx_rr_3op(rd, rs1, rs2, _o, 1, 1),
            "comment": f"{mn} yd, ys1, ys2 (256-bit packed double)",
            "cpp_override": _cpp_avx_rr_3op(label, opc2, 1, 1),
        })

    # AVX packed single (VEX.256.0F, pp=00): 2-operand moves
    instrs.append({
        "label": "VMOVAPS_RR",
        "asm_fn": lambda rd, rs: f"vmovaps {YMM[rd]}, {YMM[rs]}",
        "combos": all_rr,
        "gen": lambda rd, rs: gen_avx_rr_2op(rd, rs, 0x28, 1, 0),  # L=1(256), pp=00(none)
        "comment": "vmovaps yd, ys (256-bit packed single)",
        "cpp_override": _cpp_avx_rr_2op("VMOVAPS_RR", 0x28, 1, 0),
    })
    instrs.append({
        "label": "VMOVAPS_RM",
        "asm_fn": lambda xd, base: f"vmovaps {YMM[xd]}, [{GPR64[base]}+0x100]",
        "combos": mem_combos_sib,
        "gen": lambda xd, base: gen_avx_mem_load(xd, base, 0x100, 0x28, 1, 0),
        "comment": "vmovaps yd, [base+disp32] (256-bit packed single load)",
        "cpp_override": _cpp_avx_mem_load("VMOVAPS_RM", 0x28, 1, 0),
    })
    instrs.append({
        "label": "VMOVAPS_MR",
        "asm_fn": lambda xs, base: f"vmovaps [{GPR64[base]}+0x100], {YMM[xs]}",
        "combos": mem_combos_sib,
        "gen": lambda xs, base: gen_avx_mem_store(xs, base, 0x100, 0x29, 1, 0),
        "comment": "vmovaps [base+disp32], ys (256-bit packed single store)",
        "cpp_override": _cpp_avx_mem_store("VMOVAPS_MR", 0x29, 1, 0),
    })

    # AVX packed single 3-operand: VADDPS, VSUBPS, VMULPS, VDIVPS
    for mn, opc2, label in [
        ("vaddps", 0x58, "VADDPS_RR"),
        ("vsubps", 0x5C, "VSUBPS_RR"),
        ("vmulps", 0x59, "VMULPS_RR"),
        ("vdivps", 0x5E, "VDIVPS_RR"),
    ]:
        instrs.append({
            "label": label,
            "asm_fn": lambda rd, rs1, rs2, _mn=mn: f"{_mn} {YMM[rd]}, {YMM[rs1]}, {YMM[rs2]}",
            "combos": avx_3op_combos,
            "gen": lambda rd, rs1, rs2, _o=opc2: gen_avx_rr_3op(rd, rs1, rs2, _o, 1, 0),
            "comment": f"{mn} yd, ys1, ys2 (256-bit packed single)",
            "cpp_override": _cpp_avx_rr_3op(label, opc2, 1, 0),
        })

    # ---------------------------------------------------------------
    # Branches (near encoding, 32-bit displacement)
    # ---------------------------------------------------------------
    jcc_near = {
        "JE":  0x84, "JNE": 0x85, "JL":  0x8C, "JLE": 0x8E,
        "JG":  0x8F, "JGE": 0x8D, "JB":  0x82, "JBE": 0x86,
        "JA":  0x87, "JAE": 0x83, "JS":  0x88, "JNS": 0x89,
    }
    for label, opc2 in jcc_near.items():
        instrs.append({
            "label": label,
            "kind": "branch_jcc",
            "opcode": [0x0F, opc2],
            "comment": f"{label.lower()} near (rel32)",
        })

    instrs.append({
        "label": "JMP",
        "kind": "branch_jmp",
        "opcode": [0xE9],
        "comment": "jmp near (rel32)",
    })

    # CALL reg (indirect)
    instrs.append({
        "label": "CALL_R",
        "asm_fn": lambda rd: f"call {GPR64[rd]}",
        "combos": all_r,
        "gen": lambda rd: gen_call_r(rd),
        "comment": "call rd (indirect)",
    })

    # RET
    instrs.append({
        "label": "RET",
        "kind": "fixed",
        "bytes": [0xC3],
        "comment": "ret",
    })

    return instrs


# ============================================================================
# Encoding generators (Python functions that produce byte sequences)
# ============================================================================

def gen_rr_standard(rd, rs, opcode):
    """REX.W + opcode + ModR/M(11, rs, rd)  — rs in reg field, rd in rm."""
    rex = 0x48 | ((rs >> 3) << 2) | (rd >> 3)
    modrm = 0xC0 | ((rs & 7) << 3) | (rd & 7)
    return bytes([rex, opcode, modrm])

def gen_rr_0f(rd, rs, opcode2):
    """REX.W + 0F + opcode2 + ModR/M(11, rd, rs)  — rd in reg field, rs in rm."""
    rex = 0x48 | ((rd >> 3) << 2) | (rs >> 3)
    modrm = 0xC0 | ((rd & 7) << 3) | (rs & 7)
    return bytes([rex, 0x0F, opcode2, modrm])

def gen_unary_modrm(rd, opcode, digit):
    """REX.W + opcode + ModR/M(11, /digit, rd)."""
    rex = 0x48 | (rd >> 3)
    modrm = 0xC0 | (digit << 3) | (rd & 7)
    return bytes([rex, opcode, modrm])

def gen_push_pop(rd, base_opcode):
    """PUSH/POP: optional REX + (base_opcode | reg&7). No REX.W needed."""
    if rd >= 8:
        return bytes([0x41, base_opcode | (rd & 7)])
    else:
        return bytes([base_opcode | rd])

def gen_ri8(rd, opcode, digit, imm):
    """REX.W + opcode + ModR/M(11, /digit, rd) + imm8."""
    rex = 0x48 | (rd >> 3)
    modrm = 0xC0 | (digit << 3) | (rd & 7)
    return bytes([rex, opcode, modrm, imm & 0xFF])

def gen_ri32(rd, opcode, digit, imm):
    """REX.W + opcode + ModR/M(11, /digit, rd) + imm32."""
    rex = 0x48 | (rd >> 3)
    modrm = 0xC0 | (digit << 3) | (rd & 7)
    return bytes([rex, opcode, modrm]) + (imm & 0xFFFFFFFF).to_bytes(4, 'little')

def gen_imul_ri32(rd, imm):
    """REX.W + 69 + ModR/M(11, rd, rd) + imm32."""
    rex = 0x48 | ((rd >> 3) << 2) | (rd >> 3)
    modrm = 0xC0 | ((rd & 7) << 3) | (rd & 7)
    return bytes([rex, 0x69, modrm]) + (imm & 0xFFFFFFFF).to_bytes(4, 'little')

def gen_mov_ri64(rd, imm):
    """REX.W + (B8 | rd&7) + imm64."""
    rex = 0x48 | (rd >> 3)
    return bytes([rex, 0xB8 | (rd & 7)]) + (imm & 0xFFFFFFFFFFFFFFFF).to_bytes(8, 'little')

def gen_setcc(rd, opcode2):
    """SETcc: [REX] + 0F + opcode2 + ModR/M(11, 0, rd)."""
    # REX prefix only needed for rd >= 4 (to access SPL/BPL/SIL/DIL) or rd >= 8
    if rd >= 8:
        rex = 0x41 | (rd >> 3)  # REX.B
        modrm = 0xC0 | (rd & 7)
        return bytes([rex, 0x0F, opcode2, modrm])
    elif rd >= 4:
        # Need REX prefix (even 0x40) to access SPL/BPL/SIL/DIL instead of AH/CH/DH/BH
        return bytes([0x40, 0x0F, opcode2, 0xC0 | rd])
    else:
        return bytes([0x0F, opcode2, 0xC0 | rd])

def gen_call_r(rd):
    """CALL reg: [REX] + FF + ModR/M(11, /2, rd)."""
    modrm = 0xC0 | (2 << 3) | (rd & 7)
    if rd >= 8:
        return bytes([0x41, 0xFF, modrm])
    else:
        return bytes([0xFF, modrm])


# --- Memory ops ---

def _mem_modrm_bytes(reg, base, disp):
    """Generate ModR/M + optional SIB + disp32 for [base+disp32] addressing.
    reg is the register field (3 bits), base is the base register index.
    Returns bytes.
    """
    result = bytearray()
    b = base & 7
    r = reg & 7

    if b == 4:
        # RSP/R12 need SIB byte
        result.append(0x84 | (r << 3))  # mod=10, rm=100 (SIB follows)
        result.append(0x24)             # SIB: scale=1, index=none(100), base=RSP(100)
    elif b == 5 and disp == 0:
        # RBP/R13 with disp=0 needs mod=01 disp8=0 (mod=00 rm=101 is RIP-relative)
        result.append(0x45 | (r << 3))  # mod=01
        result.append(0x00)             # disp8 = 0
        return bytes(result)            # Skip disp32
    else:
        result.append(0x80 | (r << 3) | b)  # mod=10, rm=base

    result.extend(disp.to_bytes(4, 'little', signed=True))
    return bytes(result)


def gen_mem_load(rd, base, disp, opcodes):
    """REX.W + opcodes + ModR/M+SIB+disp32 for load (rd in reg field)."""
    rex = 0x48 | ((rd >> 3) << 2) | (base >> 3)
    result = bytes([rex] + opcodes) + _mem_modrm_bytes(rd, base, disp)
    return result

def gen_mem_load_no_rexw(rd, base, disp, opcodes):
    """Like gen_mem_load but without REX.W (32-bit operation)."""
    need_rex = (rd >= 8) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((rd >> 3) << 2) | (base >> 3)
        result = bytes([rex] + opcodes) + _mem_modrm_bytes(rd, base, disp)
    else:
        result = bytes(opcodes) + _mem_modrm_bytes(rd, base, disp)
    return result

def gen_mem_store(rs, base, disp, opcodes, rexw):
    """REX.W + opcodes + ModR/M+SIB+disp32 for store (rs in reg field)."""
    if rexw:
        rex = 0x48 | ((rs >> 3) << 2) | (base >> 3)
        result = bytes([rex] + opcodes) + _mem_modrm_bytes(rs, base, disp)
    else:
        need_rex = (rs >= 8) or (base >= 8)
        if need_rex:
            rex = 0x40 | ((rs >> 3) << 2) | (base >> 3)
            result = bytes([rex] + opcodes) + _mem_modrm_bytes(rs, base, disp)
        else:
            result = bytes(opcodes) + _mem_modrm_bytes(rs, base, disp)
    return result

def gen_mem_store_w(rs, base, disp):
    """66 prefix + [REX] + 89 + ModR/M for word store."""
    need_rex = (rs >= 8) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((rs >> 3) << 2) | (base >> 3)
        result = bytes([0x66, rex, 0x89]) + _mem_modrm_bytes(rs, base, disp)
    else:
        result = bytes([0x66, 0x89]) + _mem_modrm_bytes(rs, base, disp)
    return result

def gen_mem_store_b(rs, base, disp):
    """[REX] + 88 + ModR/M for byte store. REX needed for rs >= 4 (SPL etc)."""
    need_rex = (rs >= 4) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((rs >> 3) << 2) | (base >> 3)
        result = bytes([rex, 0x88]) + _mem_modrm_bytes(rs, base, disp)
    else:
        result = bytes([0x88]) + _mem_modrm_bytes(rs, base, disp)
    return result


# --- SSE ops ---

def _cpp_sse_rr(label, pfx, opc2):
    """Generate C++ for SSE reg,reg: prefix + [REX] + 0F + opcode2 + ModR/M."""
    return f"""inline int emit_{label}(uint8_t* buf, uint8_t rd, uint8_t rs) {{
    int i = 0;
    buf[i++] = 0x{pfx:02X};
    if (rd >= 8 || rs >= 8)
        buf[i++] = 0x40 | ((rd >> 3) << 2) | (rs >> 3);
    buf[i++] = 0x0F; buf[i++] = 0x{opc2:02X};
    buf[i++] = 0xC0 | ((rd & 7) << 3) | (rs & 7);
    return i;
}}"""

def _cpp_sse_rr_np(label, opc2):
    """Generate C++ for SSE reg,reg with no prefix: [REX] + 0F + opcode2 + ModR/M."""
    return f"""inline int emit_{label}(uint8_t* buf, uint8_t rd, uint8_t rs) {{
    int i = 0;
    if (rd >= 8 || rs >= 8)
        buf[i++] = 0x40 | ((rd >> 3) << 2) | (rs >> 3);
    buf[i++] = 0x0F; buf[i++] = 0x{opc2:02X};
    buf[i++] = 0xC0 | ((rd & 7) << 3) | (rs & 7);
    return i;
}}"""

def _cpp_sse_rr_66(label, opc2):
    """Generate C++ for SSE packed double reg,reg: 66 + [REX] + 0F + opcode2 + ModR/M."""
    return _cpp_sse_rr(label, 0x66, opc2)

def _cpp_avx_rr_2op(label, opc2, L, pp):
    """Generate C++ for AVX 2-operand reg,reg (VMOV): VEX + opcode + ModR/M.
    2-byte VEX has R bit. 3-byte VEX only needed when rs (rm field) >= 8."""
    vex2_base = (0xF << 3) | (L << 2) | pp  # vvvv=1111
    return f"""inline int emit_{label}(uint8_t* buf, uint8_t rd, uint8_t rs) {{
    int i = 0;
    uint8_t modrm = 0xC0 | ((rd & 7) << 3) | (rs & 7);
    if (rs >= 8) {{
        // 3-byte VEX needed for B extension
        uint8_t R = (rd < 8) ? 0x80 : 0;
        buf[i++] = 0xC4;
        buf[i++] = R | 0x40 | 0x01;  // R~, X=1, B=0 (rs>=8), mmmmm=00001
        buf[i++] = 0x{vex2_base:02X};
        buf[i++] = 0x{opc2:02X};
        buf[i++] = modrm;
    }} else {{
        // 2-byte VEX (R bit encoded in byte 2)
        uint8_t R = (rd < 8) ? 0x80 : 0;
        buf[i++] = 0xC5;
        buf[i++] = R | 0x{vex2_base:02X};
        buf[i++] = 0x{opc2:02X};
        buf[i++] = modrm;
    }}
    return i;
}}"""

def _cpp_avx_rr_3op(label, opc2, L, pp):
    """Generate C++ for AVX 3-operand reg,reg,reg: VEX + opcode + ModR/M.
    3-byte VEX only needed when rs2 (rm field) >= 8."""
    Lpp = (L << 2) | pp
    return f"""inline int emit_{label}(uint8_t* buf, uint8_t rd, uint8_t rs1, uint8_t rs2) {{
    int i = 0;
    uint8_t modrm = 0xC0 | ((rd & 7) << 3) | (rs2 & 7);
    uint8_t vvvv = (~rs1) & 0xF;
    if (rs2 >= 8) {{
        // 3-byte VEX needed for B extension
        uint8_t R = (rd < 8) ? 0x80 : 0;
        buf[i++] = 0xC4;
        buf[i++] = R | 0x40 | 0x01;  // B=0 (rs2>=8)
        buf[i++] = (vvvv << 3) | 0x{Lpp:02X};
        buf[i++] = 0x{opc2:02X};
        buf[i++] = modrm;
    }} else {{
        // 2-byte VEX
        uint8_t R = (rd < 8) ? 0x80 : 0;
        buf[i++] = 0xC5;
        buf[i++] = R | (vvvv << 3) | 0x{Lpp:02X};
        buf[i++] = 0x{opc2:02X};
        buf[i++] = modrm;
    }}
    return i;
}}"""

def _cpp_avx_mem_load(label, opc2, L, pp):
    """Generate C++ for AVX mem load: VEX + opcode + ModR/M+SIB+disp32.
    3-byte VEX only needed when base (rm/B) >= 8."""
    vex2_base = (0xF << 3) | (L << 2) | pp
    return f"""inline int emit_{label}(uint8_t* buf, uint8_t reg, uint8_t base, int32_t disp) {{
    int i = 0;
    if (base >= 8) {{
        uint8_t R = (reg < 8) ? 0x80 : 0;
        buf[i++] = 0xC4;
        buf[i++] = R | 0x40 | 0x01;  // B=0 (base>=8)
        buf[i++] = 0x{vex2_base:02X};
        buf[i++] = 0x{opc2:02X};
    }} else {{
        uint8_t R = (reg < 8) ? 0x80 : 0;
        buf[i++] = 0xC5;
        buf[i++] = R | 0x{vex2_base:02X};
        buf[i++] = 0x{opc2:02X};
    }}
    uint8_t b = base & 7;
    if (b == 4) {{
        buf[i++] = 0x84 | ((reg & 7) << 3);
        buf[i++] = 0x24;
    }} else {{
        buf[i++] = 0x80 | ((reg & 7) << 3) | b;
    }}
    memcpy(buf + i, &disp, 4); i += 4;
    return i;
}}"""

def _cpp_avx_mem_store(label, opc2, L, pp):
    """Generate C++ for AVX mem store: VEX + opcode + ModR/M+SIB+disp32."""
    return _cpp_avx_mem_load(label, opc2, L, pp)  # Same structure, reg=xs

def _cpp_sse_xr(label, pfx, opc2):
    """Generate C++ for SSE xmm,gpr64 or gpr64,xmm: prefix + REX.W + 0F + opcode2 + ModR/M."""
    return f"""inline int emit_{label}(uint8_t* buf, uint8_t rd, uint8_t rs) {{
    int i = 0;
    buf[i++] = 0x{pfx:02X};
    buf[i++] = 0x48 | ((rd >> 3) << 2) | (rs >> 3);
    buf[i++] = 0x0F; buf[i++] = 0x{opc2:02X};
    buf[i++] = 0xC0 | ((rd & 7) << 3) | (rs & 7);
    return i;
}}"""


def gen_sse_rr(rd, rs, prefix, opcode2):
    """SSE reg,reg: prefix + [REX] + 0F + opcode2 + ModR/M(11, rd, rs)."""
    need_rex = (rd >= 8) or (rs >= 8)
    modrm = 0xC0 | ((rd & 7) << 3) | (rs & 7)
    if need_rex:
        rex = 0x40 | ((rd >> 3) << 2) | (rs >> 3)
        return bytes([prefix, rex, 0x0F, opcode2, modrm])
    else:
        return bytes([prefix, 0x0F, opcode2, modrm])

def gen_sse_rr_66(rd, rs, opcode2):
    """66 prefix SSE reg,reg: 66 + [REX] + 0F + opcode2 + ModR/M."""
    need_rex = (rd >= 8) or (rs >= 8)
    modrm = 0xC0 | ((rd & 7) << 3) | (rs & 7)
    if need_rex:
        rex = 0x40 | ((rd >> 3) << 2) | (rs >> 3)
        return bytes([0x66, rex, 0x0F, opcode2, modrm])
    else:
        return bytes([0x66, 0x0F, opcode2, modrm])

def gen_sse_rr_np(rd, rs, opcode2):
    """No-prefix SSE reg,reg: [REX] + 0F + opcode2 + ModR/M."""
    need_rex = (rd >= 8) or (rs >= 8)
    modrm = 0xC0 | ((rd & 7) << 3) | (rs & 7)
    if need_rex:
        rex = 0x40 | ((rd >> 3) << 2) | (rs >> 3)
        return bytes([rex, 0x0F, opcode2, modrm])
    else:
        return bytes([0x0F, opcode2, modrm])

def gen_sse_xr(xd, rs, prefix, opcode2):
    """SSE xmm,gpr64: prefix + REX.W + 0F + opcode2 + ModR/M(11, xd, rs)."""
    rex = 0x48 | ((xd >> 3) << 2) | (rs >> 3)
    modrm = 0xC0 | ((xd & 7) << 3) | (rs & 7)
    return bytes([prefix, rex, 0x0F, opcode2, modrm])

def gen_sse_rx(rd, xs, prefix, opcode2):
    """SSE gpr64,xmm: prefix + REX.W + 0F + opcode2 + ModR/M(11, rd, xs)."""
    rex = 0x48 | ((rd >> 3) << 2) | (xs >> 3)
    modrm = 0xC0 | ((rd & 7) << 3) | (xs & 7)
    return bytes([prefix, rex, 0x0F, opcode2, modrm])

def gen_movq_xr(xd, rs):
    """MOVQ xmm, gpr64: 66 + REX.W + 0F + 6E + ModR/M(11, xd, rs)."""
    rex = 0x48 | ((xd >> 3) << 2) | (rs >> 3)
    modrm = 0xC0 | ((xd & 7) << 3) | (rs & 7)
    return bytes([0x66, rex, 0x0F, 0x6E, modrm])

def gen_movq_rx(rd, xs):
    """MOVQ gpr64, xmm: 66 + REX.W + 0F + 7E + ModR/M(11, xs, rd)."""
    rex = 0x48 | ((xs >> 3) << 2) | (rd >> 3)
    modrm = 0xC0 | ((xs & 7) << 3) | (rd & 7)
    return bytes([0x66, rex, 0x0F, 0x7E, modrm])

def gen_sse_mem_load(xd, base, disp, prefix, opcode2):
    """SSE mem load: prefix + [REX] + 0F + opcode2 + ModR/M+SIB+disp32."""
    need_rex = (xd >= 8) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((xd >> 3) << 2) | (base >> 3)
        return bytes([prefix, rex, 0x0F, opcode2]) + _mem_modrm_bytes(xd, base, disp)
    else:
        return bytes([prefix, 0x0F, opcode2]) + _mem_modrm_bytes(xd, base, disp)

def gen_sse_mem_store(xs, base, disp, prefix, opcode2):
    """SSE mem store: prefix + [REX] + 0F + opcode2 + ModR/M+SIB+disp32."""
    need_rex = (xs >= 8) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((xs >> 3) << 2) | (base >> 3)
        return bytes([prefix, rex, 0x0F, opcode2]) + _mem_modrm_bytes(xs, base, disp)
    else:
        return bytes([prefix, 0x0F, opcode2]) + _mem_modrm_bytes(xs, base, disp)


# --- SSE packed (66 prefix or no-prefix) ---

def gen_sse_packed_66_rr(rd, rs, opcode2):
    """SSE packed double reg,reg: 66 + [REX] + 0F + opcode2 + ModR/M."""
    return gen_sse_rr_66(rd, rs, opcode2)

def gen_sse_packed_np_rr(rd, rs, opcode2):
    """SSE packed single reg,reg: [REX] + 0F + opcode2 + ModR/M."""
    return gen_sse_rr_np(rd, rs, opcode2)

def gen_sse_packed_66_mem_load(xd, base, disp, opcode2):
    """SSE packed double mem load: 66 + [REX] + 0F + opcode2 + ModR/M+SIB+disp32."""
    need_rex = (xd >= 8) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((xd >> 3) << 2) | (base >> 3)
        return bytes([0x66, rex, 0x0F, opcode2]) + _mem_modrm_bytes(xd, base, disp)
    else:
        return bytes([0x66, 0x0F, opcode2]) + _mem_modrm_bytes(xd, base, disp)

def gen_sse_packed_66_mem_store(xs, base, disp, opcode2):
    """SSE packed double mem store: 66 + [REX] + 0F + opcode2 + ModR/M+SIB+disp32."""
    need_rex = (xs >= 8) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((xs >> 3) << 2) | (base >> 3)
        return bytes([0x66, rex, 0x0F, opcode2]) + _mem_modrm_bytes(xs, base, disp)
    else:
        return bytes([0x66, 0x0F, opcode2]) + _mem_modrm_bytes(xs, base, disp)

def gen_sse_packed_np_mem_load(xd, base, disp, opcode2):
    """SSE packed single mem load: [REX] + 0F + opcode2 + ModR/M+SIB+disp32."""
    need_rex = (xd >= 8) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((xd >> 3) << 2) | (base >> 3)
        return bytes([rex, 0x0F, opcode2]) + _mem_modrm_bytes(xd, base, disp)
    else:
        return bytes([0x0F, opcode2]) + _mem_modrm_bytes(xd, base, disp)

def gen_sse_packed_np_mem_store(xs, base, disp, opcode2):
    """SSE packed single mem store: [REX] + 0F + opcode2 + ModR/M+SIB+disp32."""
    need_rex = (xs >= 8) or (base >= 8)
    if need_rex:
        rex = 0x40 | ((xs >> 3) << 2) | (base >> 3)
        return bytes([rex, 0x0F, opcode2]) + _mem_modrm_bytes(xs, base, disp)
    else:
        return bytes([0x0F, opcode2]) + _mem_modrm_bytes(xs, base, disp)


# --- AVX (VEX-encoded) ---

def _vex2(rd, rs, vvvv, L, pp):
    """Generate 2-byte VEX prefix: C5 [R~vvvvLpp].
    R = inverted bit 3 of rd (reg field), vvvv = inverted source reg.
    L=1 for 256-bit, pp: 00=none, 01=66, 10=F3, 11=F2."""
    R = 1 if rd < 8 else 0
    v = (~vvvv) & 0xF
    byte2 = (R << 7) | (v << 3) | (L << 2) | pp
    return bytes([0xC5, byte2])

def _vex3(rd, rs, vvvv, L, pp, B_reg):
    """Generate 3-byte VEX prefix: C4 [RXBmmmmm] [WvvvvLpp].
    Used when B extension bit is needed (base/rm reg >= 8).
    mmmmm = 1 (implied 0F)."""
    R = 1 if rd < 8 else 0
    X = 1  # no index register used
    B = 1 if B_reg < 8 else 0
    v = (~vvvv) & 0xF
    byte2 = (R << 7) | (X << 6) | (B << 5) | 0x01  # mmmmm=00001 (0F)
    byte3 = (0 << 7) | (v << 3) | (L << 2) | pp     # W=0
    return bytes([0xC4, byte2, byte3])

def gen_avx_rr_2op(rd, rs, opcode2, L, pp):
    """AVX 2-operand reg,reg (VMOVAPD/VMOVAPS): VEX + opcode2 + ModR/M.
    vvvv = 0 (unused src field).
    2-byte VEX has R bit but not B. Need 3-byte only when rm (rs) >= 8."""
    modrm = 0xC0 | ((rd & 7) << 3) | (rs & 7)
    if rs >= 8:  # B extension needed -> 3-byte VEX
        vex = _vex3(rd, rs, 0, L, pp, rs)
    else:
        vex = _vex2(rd, rs, 0, L, pp)
    return vex + bytes([opcode2, modrm])

def gen_avx_rr_3op(rd, rs1, rs2, opcode2, L, pp):
    """AVX 3-operand reg,reg,reg (VADDPD etc.): VEX + opcode2 + ModR/M.
    rd = dest (reg field), rs1 = first src (vvvv), rs2 = second src (rm field).
    Need 3-byte VEX only when rs2 (rm field) >= 8."""
    modrm = 0xC0 | ((rd & 7) << 3) | (rs2 & 7)
    if rs2 >= 8:  # B extension needed -> 3-byte VEX
        vex = _vex3(rd, rs2, rs1, L, pp, rs2)
    else:
        vex = _vex2(rd, rs2, rs1, L, pp)
    return vex + bytes([opcode2, modrm])

def gen_avx_mem_load(xd, base, disp, opcode2, L, pp):
    """AVX mem load: VEX + opcode2 + ModR/M+SIB+disp32. vvvv=0.
    Need 3-byte VEX when base (rm/B) >= 8."""
    if base >= 8:  # B extension needed -> 3-byte VEX
        vex = _vex3(xd, base, 0, L, pp, base)
    else:
        vex = _vex2(xd, base, 0, L, pp)
    return vex + bytes([opcode2]) + _mem_modrm_bytes(xd, base, disp)

def gen_avx_mem_store(xs, base, disp, opcode2, L, pp):
    """AVX mem store: VEX + opcode2 + ModR/M+SIB+disp32. vvvv=0.
    Need 3-byte VEX when base (rm/B) >= 8."""
    if base >= 8:  # B extension needed -> 3-byte VEX
        vex = _vex3(xs, base, 0, L, pp, base)
    else:
        vex = _vex2(xs, base, 0, L, pp)
    return vex + bytes([opcode2]) + _mem_modrm_bytes(xs, base, disp)


# ============================================================================
# C++ code generation
# ============================================================================

def gen_cpp_function(info, asm_results):
    """Generate a C++ emit function from an instruction definition."""
    label = info["label"]
    comment = info.get("comment", label)

    # Show first 3 FASM encodings as examples
    examples = []
    items = list(asm_results.items())[:3]
    for combo, code in items:
        if len(combo) == 2:
            rd, rs = combo
            if "XMM" in label or "MOVSD" in label or "MOVSS" in label or \
               "ADDSD" in label or "SUBSD" in label or "MULSD" in label or \
               "DIVSD" in label or "SQRTSD" in label or "UCOMIS" in label or \
               "CVTSD2SS" in label or "CVTSS2SD" in label:
                examples.append(f"//   {XMM[rd]}, {XMM[rs]} -> {fmt(code)}")
            elif "LOAD" in label or "STORE" in label or "LEA" in label or \
                 "MR" in label or "RM" in label:
                examples.append(f"//   rd={rd}, base={rs} -> {fmt(code)}")
            else:
                examples.append(f"//   {GPR64[rd]}, {GPR64[rs]} -> {fmt(code)}")
        elif len(combo) == 1:
            rd = combo[0]
            examples.append(f"//   {GPR64[rd]} -> {fmt(code)}")

    lines = [f"// {comment}"]
    lines.extend(examples)

    gen_fn = info["gen"]
    combos = info["combos"]

    # Determine param types from combo length
    sample = combos[0] if combos else (0,)
    if len(sample) == 2:
        params = "uint8_t rd, uint8_t rs"
    else:
        params = "uint8_t rd"

    # Generate using known encoding patterns
    # We'll generate the function body by examining the gen function's output pattern
    # Instead of trying to reverse-engineer, just call gen and emit a table? No, that's too big.
    # Let's generate procedural code.

    lines.append(f"inline int emit_{label}(uint8_t* buf, {params}) {{")
    lines.append(f"    int i = 0;")

    # Get reference encoding for rd=0,rs=0 and rd=8,rs=0 to determine pattern
    if len(sample) == 2:
        ref_lo = gen_fn(0, 0)
        ref_hi_rd = gen_fn(8, 0)
        ref_hi_rs = gen_fn(0, 8)
    else:
        ref_lo = gen_fn(0)
        ref_hi_rd = gen_fn(8)
        ref_hi_rs = None

    lo_len = len(ref_lo)
    hi_len = len(ref_hi_rd)
    variable_len = lo_len != hi_len

    if variable_len:
        # Variable length (e.g., PUSH/POP, SETcc, CALL_R)
        # Generate if/else for high/low registers
        if len(sample) == 1:
            lines.append(f"    if (rd >= 8) {{")
            for b in ref_hi_rd:
                lines.append(f"        buf[i++] = 0x{b:02X};")
            # Need to parameterize — the hi encoding has rd&7 somewhere
            lines = lines[:-len(ref_hi_rd)]  # remove literal bytes
            # Better: generate parameterized code for both paths
            _gen_variable_len_unary(lines, info, gen_fn)
        else:
            _gen_variable_len_binary(lines, info, gen_fn)
    else:
        # Fixed length — generate byte-by-byte with register expressions
        _gen_fixed_len(lines, info, gen_fn, lo_len, sample)

    lines.append(f"    return i;")
    lines.append(f"}}")
    return "\n".join(lines)


def _gen_variable_len_unary(lines, info, gen_fn):
    """Handle variable-length unary instructions (PUSH, POP, SETcc, CALL_R)."""
    # Remove the incomplete if block we started
    while lines[-1].strip().startswith("if") or lines[-1].strip().startswith("buf"):
        lines.pop()

    # Collect all 16 encodings and find the pattern
    encodings = {rd: gen_fn(rd) for rd in range(16)}

    # Find the boundary
    lo_len = len(encodings[0])
    hi_len = len(encodings[8])

    if lo_len == hi_len:
        # All same length after all
        _gen_fixed_len_from_encodings(lines, encodings, lo_len, 1)
        return

    # Split into lo (0-7) and hi (8-15) paths
    lines.append(f"    if (rd >= 8) {{")
    # Analyze hi encodings (should all be same length)
    hi_ref = encodings[8]
    # Find which bytes vary with rd in hi path
    for pos in range(hi_len):
        vals = set(encodings[rd][pos] for rd in range(8, 16))
        if len(vals) == 1:
            lines.append(f"        buf[i++] = 0x{hi_ref[pos]:02X};")
        else:
            # This byte encodes rd&7
            base_val = hi_ref[pos] - (8 & 7)  # rd=8, so rd&7=0
            lines.append(f"        buf[i++] = 0x{base_val:02X} | (rd & 7);")
    lines.append(f"    }} else {{")
    lo_ref = encodings[0]
    for pos in range(lo_len):
        vals = set(encodings[rd][pos] for rd in range(8))
        if len(vals) == 1:
            lines.append(f"        buf[i++] = 0x{lo_ref[pos]:02X};")
        else:
            base_val = lo_ref[pos]  # rd=0
            lines.append(f"        buf[i++] = 0x{base_val:02X} | (rd & 7);")
    lines.append(f"    }}")


def _gen_variable_len_binary(lines, info, gen_fn):
    """Handle variable-length binary instructions."""
    while lines[-1].strip().startswith("if") or lines[-1].strip().startswith("buf"):
        lines.pop()

    # For binary ops with variable length, generate conditional REX
    ref_00 = gen_fn(0, 0)
    ref_80 = gen_fn(8, 0)
    ref_08 = gen_fn(0, 8)
    ref_88 = gen_fn(8, 8)

    lo_len = len(ref_00)
    hi_len = len(ref_88)

    # The difference is usually a REX byte being present/absent
    # Find common suffix
    if hi_len == lo_len + 1:
        # The extra byte is REX prefix
        rex_byte = ref_80[0] if ref_80[0] != ref_00[0] else ref_08[0]
        lines.append(f"    if (rd >= 8 || rs >= 8)")
        lines.append(f"        buf[i++] = 0x40 | ((rd >> 3) << 2) | (rs >> 3);")
        # Rest is same as lo path
        for pos in range(lo_len):
            vals = set()
            for rd in [0, 1, 3, 6]:
                for rs in [0, 1, 3, 6]:
                    enc = gen_fn(rd, rs)
                    vals.add(enc[pos])
            if len(vals) == 1:
                lines.append(f"    buf[i++] = 0x{ref_00[pos]:02X};")
            else:
                base_val = ref_00[pos]
                # Determine if rd or rs varies
                rd_varies = gen_fn(1, 0)[pos] != gen_fn(0, 0)[pos]
                rs_varies = gen_fn(0, 1)[pos] != gen_fn(0, 0)[pos]
                if rd_varies and rs_varies:
                    lines.append(f"    buf[i++] = 0x{base_val:02X} | ((rd & 7) << 3) | (rs & 7);  // check order")
                elif rd_varies:
                    diff = gen_fn(1, 0)[pos] - gen_fn(0, 0)[pos]
                    if diff == 1:
                        lines.append(f"    buf[i++] = 0x{base_val:02X} | (rd & 7);")
                    else:
                        lines.append(f"    buf[i++] = 0x{base_val:02X} | ((rd & 7) << 3);")
                elif rs_varies:
                    diff = gen_fn(0, 1)[pos] - gen_fn(0, 0)[pos]
                    if diff == 1:
                        lines.append(f"    buf[i++] = 0x{base_val:02X} | (rs & 7);")
                    else:
                        lines.append(f"    buf[i++] = 0x{base_val:02X} | ((rs & 7) << 3);")
    else:
        lines.append(f"    // TODO: complex variable-length encoding for {info['label']}")


def _gen_fixed_len(lines, info, gen_fn, length, sample):
    """Generate fixed-length encoding with parameterized bytes."""
    if len(sample) == 2:
        ref = gen_fn(0, 0)
        # For each byte position, determine what expression to use
        for pos in range(length):
            # Test how byte changes with rd and rs
            val_00 = gen_fn(0, 0)[pos]
            val_10 = gen_fn(1, 0)[pos]
            val_01 = gen_fn(0, 1)[pos]
            val_80 = gen_fn(8, 0)[pos]
            val_08 = gen_fn(0, 8)[pos]

            rd_lo_varies = val_10 != val_00
            rs_lo_varies = val_01 != val_00

            if not rd_lo_varies and not rs_lo_varies:
                # Check if it varies with hi registers
                if val_80 != val_00 or val_08 != val_00:
                    # REX byte
                    rd_hi = (val_80 - val_00)
                    rs_hi = (val_08 - val_00)
                    parts = [f"0x{val_00:02X}"]
                    if rd_hi == 1:
                        parts.append("(rd >> 3)")
                    elif rd_hi == 4:
                        parts.append("((rd >> 3) << 2)")
                    if rs_hi == 1:
                        parts.append("(rs >> 3)")
                    elif rs_hi == 4:
                        parts.append("((rs >> 3) << 2)")
                    lines.append(f"    buf[i++] = {' | '.join(parts)};")
                else:
                    lines.append(f"    buf[i++] = 0x{val_00:02X};")
            else:
                rd_diff = val_10 - val_00
                rs_diff = val_01 - val_00
                parts = [f"0x{val_00:02X}"]
                if rd_diff == 1:
                    parts.append("(rd & 7)")
                elif rd_diff == 8:
                    parts.append("((rd & 7) << 3)")
                if rs_diff == 1:
                    parts.append("(rs & 7)")
                elif rs_diff == 8:
                    parts.append("((rs & 7) << 3)")
                lines.append(f"    buf[i++] = {' | '.join(parts)};")
    else:
        # Unary
        for pos in range(length):
            val_0 = gen_fn(0)[pos]
            val_1 = gen_fn(1)[pos]
            val_8 = gen_fn(8)[pos]

            lo_varies = val_1 != val_0
            hi_varies = val_8 != val_0

            if not lo_varies and not hi_varies:
                lines.append(f"    buf[i++] = 0x{val_0:02X};")
            elif lo_varies:
                diff = val_1 - val_0
                if diff == 1:
                    lines.append(f"    buf[i++] = 0x{val_0:02X} | (rd & 7);")
                elif diff == 8:
                    lines.append(f"    buf[i++] = 0x{val_0:02X} | ((rd & 7) << 3);")
            elif hi_varies:
                diff = val_8 - val_0
                parts = [f"0x{val_0:02X}"]
                if diff == 1:
                    parts.append("(rd >> 3)")
                elif diff == 4:
                    parts.append("((rd >> 3) << 2)")
                lines.append(f"    buf[i++] = {' | '.join(parts)};")


def gen_cpp_branch(info):
    """Generate C++ for branch instructions."""
    label = info["label"]
    opcode = info["opcode"]
    comment = info.get("comment", label)

    lines = [f"// {comment}"]
    lines.append(f"inline int emit_{label}(uint8_t* buf, int32_t rel32) {{")
    lines.append(f"    int i = 0;")
    for b in opcode:
        lines.append(f"    buf[i++] = 0x{b:02X};")
    lines.append(f"    memcpy(buf + i, &rel32, 4); i += 4;")
    lines.append(f"    return i;")
    lines.append(f"}}")
    return "\n".join(lines)


def gen_cpp_fixed(info):
    """Generate C++ for fixed-encoding instructions."""
    label = info["label"]
    bs = info["bytes"]
    comment = info.get("comment", label)

    lines = [f"// {comment}"]
    lines.append(f"inline int emit_{label}(uint8_t* buf) {{")
    for idx, b in enumerate(bs):
        lines.append(f"    buf[{idx}] = 0x{b:02X};")
    lines.append(f"    return {len(bs)};")
    lines.append(f"}}")
    return "\n".join(lines)


def gen_cpp_mem_function(info, asm_results):
    """Generate C++ emit function for memory ops with SIB handling."""
    label = info["label"]
    comment = info.get("comment", label)
    gen_fn = info["gen"]

    examples = list(asm_results.items())[:3]
    lines = [f"// {comment}"]
    for combo, code in examples:
        lines.append(f"//   rd={combo[0]}, base={combo[1]} -> {fmt(code)}")

    lines.append(f"inline int emit_{label}(uint8_t* buf, uint8_t reg, uint8_t base, int32_t disp) {{")
    lines.append(f"    int i = 0;")

    # Get encodings with base=0 (normal) and base=4 (RSP/SIB)
    ref_00 = gen_fn(0, 0)
    ref_10 = gen_fn(1, 0)
    ref_80 = gen_fn(8, 0)
    ref_08 = gen_fn(0, 8)

    # Find prefix bytes, REX, opcode bytes before ModR/M
    # Encoding structure: [prefix...] [REX] [opcode...] [ModR/M] [SIB?] [disp32]
    # The disp32 is always the last 4 bytes
    pre_modrm_len = len(ref_00) - 4 - 1  # minus disp32 minus ModR/M byte

    # Emit prefix + REX + opcode
    for pos in range(pre_modrm_len):
        val_00 = ref_00[pos]
        val_10 = ref_10[pos]
        val_80 = ref_80[pos]
        val_08 = ref_08[pos]

        rd_lo = val_10 - val_00
        rd_hi = val_80 - val_00
        base_hi = val_08 - val_00

        if rd_lo == 0 and rd_hi == 0 and base_hi == 0:
            lines.append(f"    buf[i++] = 0x{val_00:02X};")
        else:
            parts = [f"0x{val_00:02X}"]
            if rd_hi == 4:
                parts.append("((reg >> 3) << 2)")
            elif rd_hi == 1:
                parts.append("(reg >> 3)")
            if base_hi == 1:
                parts.append("(base >> 3)")
            elif base_hi == 4:
                parts.append("((base >> 3) << 2)")
            lines.append(f"    buf[i++] = {' | '.join(parts)};")

    # ModR/M + SIB + disp32 handling
    modrm_pos = pre_modrm_len
    modrm_00 = ref_00[modrm_pos]
    modrm_10 = ref_10[modrm_pos]

    reg_diff = modrm_10 - modrm_00
    if reg_diff == 8:
        reg_shift = 3
    elif reg_diff == 1:
        reg_shift = 0
    else:
        reg_shift = 3

    modrm_base = modrm_00 & 0xC0  # mod bits

    lines.append(f"    // ModR/M + optional SIB + disp32")
    lines.append(f"    uint8_t b = base & 7;")
    lines.append(f"    if (b == 4) {{")
    lines.append(f"        // RSP/R12: need SIB byte")
    lines.append(f"        buf[i++] = 0x{modrm_base | 4:02X} | ((reg & 7) << {reg_shift});")
    lines.append(f"        buf[i++] = 0x24;  // SIB: index=none, base=RSP/R12")
    lines.append(f"    }} else {{")
    lines.append(f"        buf[i++] = 0x{modrm_base:02X} | ((reg & 7) << {reg_shift}) | b;")
    lines.append(f"    }}")
    lines.append(f"    memcpy(buf + i, &disp, 4); i += 4;")
    lines.append(f"    return i;")
    lines.append(f"}}")
    return "\n".join(lines)


# ============================================================================
# Reg-imm C++ generation (needs special handling for immediates)
# ============================================================================

def gen_cpp_ri_function(info, asm_results, imm_val, imm_len):
    """Generate C++ emit function for reg-immediate instructions."""
    label = info["label"]
    comment = info.get("comment", label)
    gen_fn = info["gen"]

    if imm_len == 8:
        imm_type = "uint64_t"
    elif imm_len == 4:
        imm_type = "int32_t"
    else:
        imm_type = "int8_t"

    examples = list(asm_results.items())[:3]
    lines = [f"// {comment}"]
    for combo, code in examples:
        lines.append(f"//   {GPR64[combo[0]]} -> {fmt(code)}")

    lines.append(f"inline int emit_{label}(uint8_t* buf, uint8_t rd, {imm_type} imm) {{")
    lines.append(f"    int i = 0;")

    ref_0 = gen_fn(0)
    ref_1 = gen_fn(1)
    ref_8 = gen_fn(8)

    pre_imm_len = len(ref_0) - imm_len

    # Check if variable length
    if len(ref_0) != len(ref_8):
        _gen_variable_len_unary(lines, info, lambda rd: gen_fn(rd)[:-imm_len])
        lines.append(f"    memcpy(buf + i, &imm, {imm_len}); i += {imm_len};")
    else:
        for pos in range(pre_imm_len):
            val_0 = ref_0[pos]
            val_1 = ref_1[pos]
            val_8 = ref_8[pos]

            lo_diff = val_1 - val_0
            hi_diff = val_8 - val_0

            if lo_diff == 0 and hi_diff == 0:
                lines.append(f"    buf[i++] = 0x{val_0:02X};")
            elif lo_diff == 0:
                parts = [f"0x{val_0:02X}"]
                if hi_diff == 1:
                    parts.append("(rd >> 3)")
                elif hi_diff == 4:
                    parts.append("((rd >> 3) << 2)")
                elif hi_diff == 5:
                    parts.append("((rd >> 3) << 2)")
                    parts.append("(rd >> 3)")
                lines.append(f"    buf[i++] = {' | '.join(parts)};")
            else:
                parts = [f"0x{val_0:02X}"]
                if lo_diff == 1:
                    parts.append("(rd & 7)")
                elif lo_diff == 8:
                    parts.append("((rd & 7) << 3)")
                elif lo_diff == 9:
                    parts.append("((rd & 7) << 3)")
                    parts.append("(rd & 7)")
                lines.append(f"    buf[i++] = {' | '.join(parts)};")

        lines.append(f"    memcpy(buf + i, &imm, {imm_len}); i += {imm_len};")

    lines.append(f"    return i;")
    lines.append(f"}}")
    return "\n".join(lines)


# ============================================================================
# Main
# ============================================================================

def main():
    dll_path = sys.argv[1] if len(sys.argv) > 1 else None
    af = load_fasm(dll_path)
    print("// FASMX64.DLL loaded", file=sys.stderr)

    instrs = build_instructions()

    # Verify all encodings against FASM
    total_ok = 0
    total_fail = 0
    failed_labels = []

    print("#pragma once")
    print("// Auto-generated x86-64 instruction encodings")
    print("// Generated by gen_x86_encodings.py using FASMX64.DLL")
    print("// Verified against FASM for all register combinations.")
    print("//")
    print("// Each emit_* function writes instruction bytes into buf and returns")
    print("// the number of bytes written. Caller must ensure buf has enough space")
    print("// (max 15 bytes per x86-64 instruction).")
    print("")
    print("#include <cstdint>")
    print("#include <cstring>")
    print("")
    print("namespace x86enc {")
    print("")

    for info in instrs:
        kind = info.get("kind", "")

        if kind == "branch_jcc" or kind == "branch_jmp":
            print(gen_cpp_branch(info))
            print("")
            continue

        if kind == "fixed":
            print(gen_cpp_fixed(info))
            print("")
            continue

        # Assemble all combos with FASM
        asm_fn = info["asm_fn"]
        gen_fn = info["gen"]
        combos = info["combos"]

        asm_results = {}
        for combo in combos:
            instr_text = asm_fn(*combo) if isinstance(combo, tuple) else asm_fn(combo)
            code = asm(af, instr_text)
            if code is not None:
                asm_results[combo] = code

        # Verify our generator matches FASM
        ok = 0
        fails = []
        for combo, expected in asm_results.items():
            actual = gen_fn(*combo) if isinstance(combo, tuple) else gen_fn(combo)
            if actual == expected:
                ok += 1
            else:
                fails.append((combo, expected, actual))

        total_ok += ok
        total_fail += len(fails)

        if fails:
            failed_labels.append(info["label"])
            print(f"// WARNING: {info['label']} has {len(fails)} mismatches!")
            for combo, expected, actual in fails[:5]:
                instr_text = asm_fn(*combo) if isinstance(combo, tuple) else asm_fn(combo)
                print(f"//   {instr_text}")
                print(f"//     FASM: {fmt(expected)}")
                print(f"//     Ours: {fmt(actual)}")
            print("")

        # Determine the right code generator based on instruction type
        label = info["label"]
        if "cpp_override" in info:
            # Use explicit C++ code for instructions where auto-generation is tricky
            examples = list(asm_results.items())[:3]
            print(f"// {info.get('comment', label)}")
            for combo, code in examples:
                print(f"//   {fmt(code)}")
            print(info["cpp_override"])
        elif "LOAD" in label or "STORE" in label or "LEA" in label or \
           ("MOV" in label and "_RM" in label) or ("MOV" in label and "_MR" in label):
            print(gen_cpp_mem_function(info, asm_results))
        elif "RI8" in label or "RI32" in label or "RI64" in label or "RRI32" in label or \
             "TEST_RI" in label or "CMP_RI" in label or \
             ("SHL_RI" in label or "SHR_RI" in label or "SAR_RI" in label):
            # Determine imm length from label
            if "RI64" in label:
                imm_len = 8
            elif "RI32" in label or "RRI32" in label or "TEST_RI" in label or "CMP_RI" in label:
                imm_len = 4
            else:
                imm_len = 1
            print(gen_cpp_ri_function(info, asm_results, None, imm_len))
        elif any(k in label for k in ["MOVSD_RM","MOVSD_MR","MOVSS_RM","MOVSS_MR"]):
            print(gen_cpp_mem_function(info, asm_results))
        else:
            print(gen_cpp_function(info, asm_results))
        print("")

    print("} // namespace x86enc")

    # Summary
    print(f"// Verified: {total_ok} ok, {total_fail} failures", file=sys.stderr)
    if failed_labels:
        print(f"// Failed: {', '.join(failed_labels)}", file=sys.stderr)
    else:
        print("// All encodings match FASM!", file=sys.stderr)


if __name__ == "__main__":
    main()
