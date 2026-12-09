; ============================================================================
; Computed-Jump Dispatch for x64 MSVC
; ============================================================================
; Demonstrates direct-threaded dispatch using: jmp QWORD PTR [table + op*8]
; This is equivalent to GCC's computed goto (&&label) on Windows.
;
; Uses memory-based register file for efficient indexed access.

.code

; ============================================================================
; runAsmDispatch(program: *BytecodeInstr, length: size_t) -> int64
; ============================================================================
; BytecodeInstr is 8 bytes: [op:1][d:1][a:1][b:1][imm:4]
;
; Register allocation:
;   R8  = instruction pointer (ip)
;   R9  = end pointer
;   R10 = dispatch table base
;   R11 = scratch
;   RBX = register file base pointer
;   RAX, RCX, RDX = scratch for operations

runAsmDispatch PROC FRAME
    push rbp
    .pushreg rbp
    mov rbp, rsp
    .setframe rbp, 0
    push rbx
    .pushreg rbx
    push rsi
    .pushreg rsi
    push rdi
    .pushreg rdi
    push r12
    .pushreg r12
    sub rsp, 168                    ; 128 bytes for regs[16] + 40 shadow space
    .allocstack 168
    .endprolog

    ; Zero the register file (16 * 8 = 128 bytes)
    lea rbx, [rsp + 40]             ; RBX = base of register file
    xor rax, rax
    mov QWORD PTR [rbx +  0], rax
    mov QWORD PTR [rbx +  8], rax
    mov QWORD PTR [rbx + 16], rax
    mov QWORD PTR [rbx + 24], rax
    mov QWORD PTR [rbx + 32], rax
    mov QWORD PTR [rbx + 40], rax
    mov QWORD PTR [rbx + 48], rax
    mov QWORD PTR [rbx + 56], rax
    mov QWORD PTR [rbx + 64], rax
    mov QWORD PTR [rbx + 72], rax
    mov QWORD PTR [rbx + 80], rax
    mov QWORD PTR [rbx + 88], rax
    mov QWORD PTR [rbx + 96], rax
    mov QWORD PTR [rbx +104], rax
    mov QWORD PTR [rbx +112], rax
    mov QWORD PTR [rbx +120], rax

    ; Setup pointers
    mov r8, rcx                     ; R8 = instruction pointer
    shl rdx, 3                      ; length * 8
    lea r9, [rcx + rdx]             ; R9 = end
    lea r10, [table]                ; R10 = dispatch table

    ; Initial dispatch
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]        ; Load opcode
    jmp QWORD PTR [r10 + rax*8]     ; Computed jump

; ============================================================================
; Handlers - each ends with dispatch to next instruction
; ============================================================================

op_nop:
    add r8, 8
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_load:
    ; reg[d] = imm
    movzx rcx, BYTE PTR [r8+1]      ; d (0-15)
    movsxd rax, DWORD PTR [r8+4]    ; imm (sign-extended)
    mov QWORD PTR [rbx + rcx*8], rax
    add r8, 8
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_add:
    ; reg[d] = reg[a] + reg[b]
    movzx rcx, BYTE PTR [r8+1]      ; d
    movzx rsi, BYTE PTR [r8+2]      ; a
    movzx rdi, BYTE PTR [r8+3]      ; b
    mov rax, QWORD PTR [rbx + rsi*8] ; rax = reg[a]
    add rax, QWORD PTR [rbx + rdi*8] ; rax += reg[b]
    mov QWORD PTR [rbx + rcx*8], rax ; reg[d] = rax
    add r8, 8
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_sub:
    ; reg[d] = reg[a] - reg[b]
    movzx rcx, BYTE PTR [r8+1]      ; d
    movzx rsi, BYTE PTR [r8+2]      ; a
    movzx rdi, BYTE PTR [r8+3]      ; b
    mov rax, QWORD PTR [rbx + rsi*8] ; rax = reg[a]
    sub rax, QWORD PTR [rbx + rdi*8] ; rax -= reg[b]
    mov QWORD PTR [rbx + rcx*8], rax ; reg[d] = rax
    add r8, 8
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_mul:
    ; reg[d] = reg[a] * reg[b]
    movzx rcx, BYTE PTR [r8+1]      ; d
    movzx rsi, BYTE PTR [r8+2]      ; a
    movzx rdi, BYTE PTR [r8+3]      ; b
    mov rax, QWORD PTR [rbx + rsi*8] ; rax = reg[a]
    imul rax, QWORD PTR [rbx + rdi*8] ; rax *= reg[b]
    mov QWORD PTR [rbx + rcx*8], rax ; reg[d] = rax
    add r8, 8
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_inc:
    ; reg[d]++
    movzx rcx, BYTE PTR [r8+1]      ; d
    inc QWORD PTR [rbx + rcx*8]
    add r8, 8
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_dec:
    ; reg[d]--
    movzx rcx, BYTE PTR [r8+1]      ; d
    dec QWORD PTR [rbx + rcx*8]
    add r8, 8
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_jmp:
    ; ip += offset (offset is in instruction units, multiply by 8)
    movsxd rax, DWORD PTR [r8+4]    ; offset
    shl rax, 3                      ; offset * 8 bytes
    add r8, rax
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_jz:
    ; if reg[d] == 0 then ip += offset
    movzx rcx, BYTE PTR [r8+1]      ; d
    cmp QWORD PTR [rbx + rcx*8], 0
    jne op_jz_skip
    ; Take the jump
    movsxd rax, DWORD PTR [r8+4]    ; offset
    shl rax, 3
    add r8, rax
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]
op_jz_skip:
    ; Don't jump, advance normally
    add r8, 8
    cmp r8, r9
    jae done
    movzx rax, BYTE PTR [r8]
    jmp QWORD PTR [r10 + rax*8]

op_halt:
    jmp done

done:
    mov rax, QWORD PTR [rbx]        ; Return reg[0]
    add rsp, 168
    pop r12
    pop rdi
    pop rsi
    pop rbx
    pop rbp
    ret

    ALIGN 8
table:
    QWORD op_nop, op_load, op_add, op_sub, op_mul
    QWORD op_inc, op_dec, op_jmp, op_jz, op_halt

runAsmDispatch ENDP

END
