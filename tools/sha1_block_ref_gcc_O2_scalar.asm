sha1_block(unsigned int*, unsigned char const*):
        push    r15
        mov     r10, rdi
        push    r14
        push    r13
        push    r12
        push    rbp
        push    rbx
        sub     rsp, 208
        lea     rdx, [rsp-120]
        lea     r8, [rsp-56]
        mov     rcx, rdx
.L2:
        movzx   eax, BYTE PTR [rsi]
        movzx   edi, BYTE PTR [rsi+1]
        add     rcx, 4
        add     rsi, 4
        sal     edi, 16
        sal     eax, 24
        or      eax, edi
        movzx   edi, BYTE PTR [rsi-1]
        or      eax, edi
        movzx   edi, BYTE PTR [rsi-2]
        sal     edi, 8
        or      eax, edi
        mov     DWORD PTR [rcx-4], eax
        cmp     r8, rcx
        jne     .L2
        lea     rcx, [rsp+136]
.L3:
        mov     eax, DWORD PTR [rdx+52]
        xor     eax, DWORD PTR [rdx+32]
        add     rdx, 4
        xor     eax, DWORD PTR [rdx+4]
        xor     eax, DWORD PTR [rdx-4]
        rol     eax
        mov     DWORD PTR [rdx+60], eax
        cmp     rcx, rdx
        jne     .L3
        mov     r13d, DWORD PTR [r10]
        mov     r12d, DWORD PTR [r10+4]
        xor     ecx, ecx
        mov     ebp, DWORD PTR [r10+8]
        mov     ebx, DWORD PTR [r10+12]
        mov     r11d, DWORD PTR [r10+16]
        mov     edx, r12d
        mov     r8d, r13d
        mov     esi, ebx
        mov     edi, ebp
        mov     r9d, r11d
        jmp     .L9
.L17:
        mov     r15d, edx
        mov     r14d, 1859775393
        xor     r15d, edi
        xor     r15d, esi
.L5:
        mov     eax, r8d
        ror     edx, 2
        rol     eax, 5
        add     eax, DWORD PTR [rsp-120+rcx*4]
        add     rcx, 1
        add     eax, r15d
        add     eax, r14d
        add     eax, r9d
.L10:
        mov     r9d, esi
        mov     esi, edi
        mov     edi, edx
        mov     edx, r8d
        mov     r8d, eax
.L9:
        cmp     rcx, 19
        jbe     .L16
        cmp     rcx, 39
        jbe     .L17
        cmp     rcx, 59
        ja      .L7
        mov     r15d, edi
        mov     eax, edi
        mov     r14d, -1894007588
        xor     r15d, esi
        and     eax, esi
        and     r15d, edx
        xor     r15d, eax
        jmp     .L5
.L16:
        mov     r15d, edx
        mov     eax, edx
        mov     r14d, 1518500249
        not     r15d
        and     eax, edi
        and     r15d, esi
        xor     r15d, eax
        jmp     .L5
.L7:
        mov     eax, edx
        mov     r14d, r8d
        ror     edx, 2
        xor     eax, edi
        rol     r14d, 5
        add     r14d, DWORD PTR [rsp-120+rcx*4]
        add     rcx, 1
        xor     eax, esi
        lea     eax, [r14-899497514+rax]
        add     eax, r9d
        cmp     rcx, 80
        jne     .L10
        add     r13d, eax
        add     r12d, r8d
        add     ebp, edx
        add     ebx, edi
        add     r11d, esi
        mov     DWORD PTR [r10], r13d
        mov     DWORD PTR [r10+4], r12d
        mov     DWORD PTR [r10+8], ebp
        mov     DWORD PTR [r10+12], ebx
        mov     DWORD PTR [r10+16], r11d
        add     rsp, 208
        pop     rbx
        pop     rbp
        pop     r12
        pop     r13
        pop     r14
        pop     r15
        ret
