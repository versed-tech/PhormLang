sha1_block(unsigned int*, unsigned char const*):
        push    rbp
        mov     r8, rdi
        push    rbx
        sub     rsp, 208
        movdqu  xmm3, XMMWORD PTR [rsi]
        movdqa  xmm1, XMMWORD PTR .LC0[rip]
        movdqu  xmm5, XMMWORD PTR [rsi+16]
        movdqu  xmm2, XMMWORD PTR [rsi+32]
        lea     rax, [rsp-68]
        movdqa  xmm4, xmm1
        movdqa  xmm6, xmm1
        movdqu  xmm0, XMMWORD PTR [rsi+48]
        lea     rsi, [rsp+188]
        pand    xmm6, xmm5
        psrlw   xmm5, 8
        pand    xmm4, xmm3
        psrlw   xmm3, 8
        packuswb        xmm4, xmm6
        movdqa  xmm6, xmm1
        packuswb        xmm3, xmm5
        movdqa  xmm5, xmm1
        pand    xmm6, xmm0
        pand    xmm5, xmm2
        psrlw   xmm0, 8
        psrlw   xmm2, 8
        packuswb        xmm5, xmm6
        movdqa  xmm6, xmm1
        packuswb        xmm2, xmm0
        movdqa  xmm0, xmm1
        pand    xmm6, xmm5
        pand    xmm0, xmm4
        psrlw   xmm5, 8
        packuswb        xmm0, xmm6
        psrlw   xmm4, 8
        movdqa  xmm6, xmm1
        pand    xmm6, xmm3
        pand    xmm1, xmm2
        packuswb        xmm4, xmm5
        packuswb        xmm6, xmm1
        psrlw   xmm2, 8
        pxor    xmm1, xmm1
        psrlw   xmm3, 8
        movdqa  xmm8, xmm6
        movdqa  xmm9, xmm4
        packuswb        xmm3, xmm2
        movdqa  xmm2, xmm0
        punpcklbw       xmm8, xmm1
        punpcklbw       xmm2, xmm1
        movdqa  xmm7, xmm3
        pxor    xmm5, xmm5
        punpckhbw       xmm0, xmm1
        punpckhbw       xmm6, xmm1
        punpcklbw       xmm7, xmm1
        punpckhbw       xmm3, xmm1
        punpcklbw       xmm9, xmm1
        punpckhbw       xmm4, xmm1
        movdqa  xmm10, xmm8
        movdqa  xmm1, xmm2
        punpckhwd       xmm8, xmm5
        punpcklwd       xmm1, xmm5
        punpcklwd       xmm10, xmm5
        punpckhwd       xmm2, xmm5
        psllw   xmm9, 8
        pslld   xmm10, 16
        pslld   xmm1, 24
        pslld   xmm8, 16
        movdqa  xmm11, xmm9
        por     xmm1, xmm10
        punpckhwd       xmm9, xmm5
        movdqa  xmm10, xmm7
        pslld   xmm2, 24
        punpckhwd       xmm7, xmm5
        punpcklwd       xmm11, xmm5
        por     xmm7, xmm9
        por     xmm2, xmm8
        movdqa  xmm8, xmm6
        por     xmm2, xmm7
        movdqa  xmm7, xmm0
        punpcklwd       xmm8, xmm5
        punpcklwd       xmm7, xmm5
        psllw   xmm4, 8
        punpckhwd       xmm0, xmm5
        movaps  XMMWORD PTR [rsp-104], xmm2
        pslld   xmm8, 16
        pslld   xmm7, 24
        movdqa  xmm9, xmm4
        por     xmm7, xmm8
        punpckhwd       xmm6, xmm5
        movdqa  xmm8, xmm3
        punpcklwd       xmm10, xmm5
        punpcklwd       xmm9, xmm5
        punpcklwd       xmm8, xmm5
        pslld   xmm0, 24
        pslld   xmm6, 16
        punpckhwd       xmm4, xmm5
        punpckhwd       xmm3, xmm5
        por     xmm10, xmm11
        por     xmm8, xmm9
        por     xmm0, xmm6
        por     xmm3, xmm4
        por     xmm1, xmm10
        por     xmm7, xmm8
        por     xmm0, xmm3
        movaps  XMMWORD PTR [rsp-120], xmm1
        movq    rdx, xmm2
        movaps  XMMWORD PTR [rsp-88], xmm7
        psrldq  xmm1, 8
        psrldq  xmm2, 8
        movaps  XMMWORD PTR [rsp-72], xmm0
.L2:
        movq    xmm0, QWORD PTR [rax]
        movq    xmm3, QWORD PTR [rax-52]
        movq    rcx, xmm2
        add     rax, 8
        movq    xmm2, QWORD PTR [rax-28]
        pxor    xmm1, xmm3
        pxor    xmm0, xmm2
        pxor    xmm0, xmm1
        movdqa  xmm1, xmm0
        pslld   xmm0, 1
        psrld   xmm1, 31
        por     xmm0, xmm1
        movq    xmm1, rdx
        mov     rdx, rcx
        movq    QWORD PTR [rax+4], xmm0
        cmp     rsi, rax
        jne     .L2
        mov     r9d, DWORD PTR [r8+16]
        movdqu  xmm1, XMMWORD PTR [r8]
        xor     ecx, ecx
        mov     r10d, DWORD PTR [r8]
        mov     edx, DWORD PTR [r8+4]
        mov     edi, DWORD PTR [r8+8]
        mov     esi, DWORD PTR [r8+12]
        mov     r11d, r9d
        jmp     .L8
.L15:
        mov     ebx, esi
        mov     ebp, 1859775393
        xor     ebx, edi
        xor     ebx, edx
.L4:
        mov     eax, r10d
        ror     edx, 2
        rol     eax, 5
        add     eax, DWORD PTR [rsp-120+rcx*4]
        add     rcx, 1
        add     eax, ebp
        add     eax, ebx
        add     eax, r11d
.L9:
        mov     r11d, esi
        mov     esi, edi
        mov     edi, edx
        mov     edx, r10d
        mov     r10d, eax
.L8:
        cmp     rcx, 19
        jbe     .L14
        cmp     rcx, 39
        jbe     .L15
        cmp     rcx, 59
        ja      .L6
        mov     ebx, esi
        mov     eax, esi
        mov     ebp, -1894007588
        xor     ebx, edi
        and     eax, edi
        and     ebx, edx
        xor     ebx, eax
        jmp     .L4
.L14:
        mov     ebx, edx
        mov     eax, edi
        mov     ebp, 1518500249
        not     ebx
        and     eax, edx
        and     ebx, esi
        xor     ebx, eax
        jmp     .L4
.L6:
        mov     eax, esi
        mov     ebx, r10d
        xor     eax, edi
        rol     ebx, 5
        add     ebx, DWORD PTR [rsp-120+rcx*4]
        add     rcx, 1
        xor     eax, edx
        ror     edx, 2
        lea     eax, [rbx-899497514+rax]
        add     eax, r11d
        cmp     rcx, 80
        jne     .L9
        movd    xmm2, edx
        movd    xmm4, edi
        movd    xmm0, eax
        add     r9d, esi
        movd    xmm7, r10d
        punpckldq       xmm2, xmm4
        mov     DWORD PTR [r8+16], r9d
        punpckldq       xmm0, xmm7
        punpcklqdq      xmm0, xmm2
        paddd   xmm0, xmm1
        movups  XMMWORD PTR [r8], xmm0
        add     rsp, 208
        pop     rbx
        pop     rbp
        ret
.LC0:
        .value  255
        .value  255
        .value  255
        .value  255
        .value  255
        .value  255
        .value  255
        .value  255
