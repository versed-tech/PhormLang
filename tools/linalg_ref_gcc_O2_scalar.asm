# Compilation provided by Compiler Explorer at https://godbolt.org/
kern4(int):
        test    edi, edi
        jle     .L4
        pxor    xmm2, xmm2
        movsd   xmm7, QWORD PTR .LC2[rip]
        xor     eax, eax
        movsd   xmm8, QWORD PTR .LC1[rip]
        movsd   xmm6, QWORD PTR .LC3[rip]
        movapd  xmm3, xmm2
        movapd  xmm4, xmm2
        movapd  xmm0, xmm2
        movsd   xmm5, QWORD PTR .LC4[rip]
.L3:
        mulsd   xmm0, xmm8
        pxor    xmm1, xmm1
        mulsd   xmm4, xmm7
        cvtsi2sd        xmm1, eax
        add     eax, 1
        mulsd   xmm3, xmm6
        mulsd   xmm2, xmm5
        addsd   xmm0, xmm1
        addsd   xmm4, xmm1
        addsd   xmm3, xmm1
        addsd   xmm2, xmm1
        cmp     edi, eax
        jne     .L3
        addsd   xmm0, xmm4
        addsd   xmm0, xmm3
        addsd   xmm0, xmm2
        ret
.L4:
        pxor    xmm0, xmm0
        ret
kern8(int):
        test    edi, edi
        jle     .L10
        movsd   xmm15, QWORD PTR .LC1[rip]
        pxor    xmm3, xmm3
        xor     eax, eax
        movsd   xmm14, QWORD PTR .LC2[rip]
        movsd   xmm13, QWORD PTR .LC3[rip]
        movapd  xmm4, xmm3
        movsd   xmm12, QWORD PTR .LC4[rip]
        movapd  xmm5, xmm3
        movapd  xmm0, xmm3
        movapd  xmm6, xmm3
        movapd  xmm7, xmm3
        movsd   xmm11, QWORD PTR .LC5[rip]
        movsd   xmm10, QWORD PTR .LC6[rip]
        movapd  xmm8, xmm3
        movapd  xmm2, xmm3
        movsd   xmm9, QWORD PTR .LC7[rip]
.L9:
        mulsd   xmm2, xmm15
        pxor    xmm1, xmm1
        mulsd   xmm8, xmm14
        cvtsi2sd        xmm1, eax
        add     eax, 1
        mulsd   xmm7, xmm13
        mulsd   xmm6, xmm12
        mulsd   xmm0, xmm11
        mulsd   xmm5, xmm10
        addsd   xmm2, xmm1
        mulsd   xmm4, xmm9
        addsd   xmm8, xmm1
        mulsd   xmm3, QWORD PTR .LC8[rip]
        addsd   xmm7, xmm1
        addsd   xmm6, xmm1
        addsd   xmm0, xmm1
        addsd   xmm5, xmm1
        addsd   xmm4, xmm1
        addsd   xmm3, xmm1
        cmp     edi, eax
        jne     .L9
        addsd   xmm2, xmm8
        addsd   xmm2, xmm7
        addsd   xmm2, xmm6
        addsd   xmm0, xmm2
        addsd   xmm0, xmm5
        addsd   xmm0, xmm4
        addsd   xmm0, xmm3
        ret
.L10:
        pxor    xmm0, xmm0
        ret
kern12(int):
        test    edi, edi
        jle     .L15
        movsd   xmm15, QWORD PTR .LC10[rip]
        pxor    xmm3, xmm3
        xor     eax, eax
        movsd   xmm14, QWORD PTR .LC11[rip]
        movapd  xmm4, xmm3
        movapd  xmm5, xmm3
        movapd  xmm0, xmm3
        movsd   xmm13, QWORD PTR .LC12[rip]
        movapd  xmm6, xmm3
        movapd  xmm7, xmm3
        movapd  xmm8, xmm3
        movapd  xmm9, xmm3
        movapd  xmm10, xmm3
        movapd  xmm11, xmm3
        movapd  xmm12, xmm3
        movapd  xmm2, xmm3
.L14:
        mulsd   xmm2, QWORD PTR .LC1[rip]
        pxor    xmm1, xmm1
        mulsd   xmm12, QWORD PTR .LC2[rip]
        cvtsi2sd        xmm1, eax
        add     eax, 1
        mulsd   xmm11, QWORD PTR .LC3[rip]
        mulsd   xmm10, QWORD PTR .LC4[rip]
        mulsd   xmm9, QWORD PTR .LC5[rip]
        mulsd   xmm8, QWORD PTR .LC6[rip]
        addsd   xmm2, xmm1
        mulsd   xmm7, QWORD PTR .LC7[rip]
        addsd   xmm12, xmm1
        mulsd   xmm6, QWORD PTR .LC8[rip]
        addsd   xmm11, xmm1
        mulsd   xmm0, QWORD PTR .LC9[rip]
        addsd   xmm10, xmm1
        mulsd   xmm5, xmm15
        addsd   xmm9, xmm1
        mulsd   xmm4, xmm14
        addsd   xmm8, xmm1
        mulsd   xmm3, xmm13
        addsd   xmm7, xmm1
        addsd   xmm6, xmm1
        addsd   xmm0, xmm1
        addsd   xmm5, xmm1
        addsd   xmm4, xmm1
        addsd   xmm3, xmm1
        cmp     edi, eax
        jne     .L14
        addsd   xmm2, xmm12
        movapd  xmm1, xmm2
        addsd   xmm1, xmm11
        addsd   xmm1, xmm10
        addsd   xmm1, xmm9
        addsd   xmm1, xmm8
        addsd   xmm1, xmm7
        addsd   xmm1, xmm6
        addsd   xmm0, xmm1
        addsd   xmm0, xmm5
        addsd   xmm0, xmm4
        addsd   xmm0, xmm3
        ret
.L15:
        pxor    xmm0, xmm0
        ret
kern16(int):
        mov     ecx, edi
        test    edi, edi
        jle     .L20
        pxor    xmm15, xmm15
        xor     eax, eax
        movapd  xmm3, xmm15
        movapd  xmm4, xmm15
        movapd  xmm5, xmm15
        movsd   QWORD PTR [rsp-16], xmm15
        movapd  xmm6, xmm15
        movapd  xmm7, xmm15
        movapd  xmm8, xmm15
        movsd   QWORD PTR [rsp-8], xmm15
        movapd  xmm9, xmm15
        movapd  xmm10, xmm15
        movapd  xmm11, xmm15
        movapd  xmm12, xmm15
        movapd  xmm13, xmm15
        movapd  xmm14, xmm15
        movapd  xmm2, xmm15
.L19:
        movsd   xmm0, QWORD PTR [rsp-8]
        pxor    xmm1, xmm1
        mulsd   xmm0, QWORD PTR .LC13[rip]
        cvtsi2sd        xmm1, eax
        add     eax, 1
        mulsd   xmm2, QWORD PTR .LC1[rip]
        mulsd   xmm14, QWORD PTR .LC2[rip]
        mulsd   xmm13, QWORD PTR .LC3[rip]
        mulsd   xmm12, QWORD PTR .LC4[rip]
        addsd   xmm0, xmm1
        mulsd   xmm11, QWORD PTR .LC5[rip]
        mulsd   xmm10, QWORD PTR .LC6[rip]
        addsd   xmm2, xmm1
        mulsd   xmm9, QWORD PTR .LC7[rip]
        addsd   xmm14, xmm1
        movsd   QWORD PTR [rsp-8], xmm0
        movsd   xmm0, QWORD PTR .LC15[rip]
        mulsd   xmm0, QWORD PTR [rsp-16]
        addsd   xmm13, xmm1
        mulsd   xmm8, QWORD PTR .LC8[rip]
        addsd   xmm12, xmm1
        mulsd   xmm7, QWORD PTR .LC9[rip]
        addsd   xmm11, xmm1
        mulsd   xmm6, QWORD PTR .LC10[rip]
        addsd   xmm10, xmm1
        mulsd   xmm5, QWORD PTR .LC11[rip]
        addsd   xmm9, xmm1
        mulsd   xmm4, QWORD PTR .LC12[rip]
        addsd   xmm0, xmm1
        mulsd   xmm3, QWORD PTR .LC14[rip]
        addsd   xmm8, xmm1
        mulsd   xmm15, QWORD PTR .LC16[rip]
        addsd   xmm7, xmm1
        addsd   xmm6, xmm1
        movsd   QWORD PTR [rsp-16], xmm0
        addsd   xmm5, xmm1
        addsd   xmm4, xmm1
        addsd   xmm3, xmm1
        addsd   xmm15, xmm1
        cmp     ecx, eax
        jne     .L19
        addsd   xmm2, xmm14
        movsd   xmm0, QWORD PTR [rsp-8]
        movapd  xmm1, xmm2
        addsd   xmm1, xmm13
        addsd   xmm1, xmm12
        addsd   xmm1, xmm11
        addsd   xmm1, xmm10
        addsd   xmm1, xmm9
        addsd   xmm1, xmm8
        addsd   xmm1, xmm7
        addsd   xmm1, xmm6
        addsd   xmm1, xmm5
        addsd   xmm1, xmm4
        addsd   xmm0, xmm1
        addsd   xmm0, xmm3
        addsd   xmm0, QWORD PTR [rsp-16]
        addsd   xmm0, xmm15
        ret
.L20:
        pxor    xmm0, xmm0
        ret
kern24(int):
        mov     ecx, edi
        test    edi, edi
        jle     .L25
        pxor    xmm15, xmm15
        xor     eax, eax
        movsd   QWORD PTR [rsp-16], xmm15
        movapd  xmm2, xmm15
        movapd  xmm3, xmm15
        movapd  xmm4, xmm15
        movsd   QWORD PTR [rsp-24], xmm15
        movapd  xmm5, xmm15
        movapd  xmm6, xmm15
        movapd  xmm7, xmm15
        movsd   QWORD PTR [rsp-32], xmm15
        movapd  xmm8, xmm15
        movapd  xmm9, xmm15
        movapd  xmm10, xmm15
        movsd   QWORD PTR [rsp-40], xmm15
        movapd  xmm11, xmm15
        movapd  xmm12, xmm15
        movapd  xmm13, xmm15
        movsd   QWORD PTR [rsp-48], xmm15
        movapd  xmm14, xmm15
        movsd   QWORD PTR [rsp-56], xmm15
        movsd   QWORD PTR [rsp-64], xmm15
        movsd   QWORD PTR [rsp-72], xmm15
        movsd   QWORD PTR [rsp-80], xmm15
        movsd   QWORD PTR [rsp-8], xmm15
.L24:
        movsd   xmm1, QWORD PTR [rsp-8]
        pxor    xmm0, xmm0
        mulsd   xmm1, QWORD PTR .LC1[rip]
        cvtsi2sd        xmm0, eax
        add     eax, 1
        mulsd   xmm14, QWORD PTR .LC2[rip]
        mulsd   xmm13, QWORD PTR .LC3[rip]
        mulsd   xmm12, QWORD PTR .LC4[rip]
        mulsd   xmm11, QWORD PTR .LC5[rip]
        addsd   xmm1, xmm0
        mulsd   xmm10, QWORD PTR .LC6[rip]
        mulsd   xmm9, QWORD PTR .LC7[rip]
        addsd   xmm14, xmm0
        mulsd   xmm8, QWORD PTR .LC8[rip]
        addsd   xmm13, xmm0
        movsd   QWORD PTR [rsp-8], xmm1
        movsd   xmm1, QWORD PTR .LC15[rip]
        mulsd   xmm1, QWORD PTR [rsp-80]
        addsd   xmm12, xmm0
        mulsd   xmm7, QWORD PTR .LC9[rip]
        addsd   xmm11, xmm0
        mulsd   xmm6, QWORD PTR .LC10[rip]
        addsd   xmm10, xmm0
        mulsd   xmm5, QWORD PTR .LC11[rip]
        addsd   xmm9, xmm0
        mulsd   xmm4, QWORD PTR .LC12[rip]
        addsd   xmm8, xmm0
        addsd   xmm1, xmm0
        mulsd   xmm3, QWORD PTR .LC13[rip]
        mulsd   xmm2, QWORD PTR .LC14[rip]
        addsd   xmm7, xmm0
        addsd   xmm6, xmm0
        movsd   QWORD PTR [rsp-80], xmm1
        movsd   xmm1, QWORD PTR .LC16[rip]
        mulsd   xmm1, QWORD PTR [rsp-72]
        addsd   xmm5, xmm0
        addsd   xmm4, xmm0
        addsd   xmm3, xmm0
        addsd   xmm2, xmm0
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-72], xmm1
        movsd   xmm1, QWORD PTR .LC17[rip]
        mulsd   xmm1, QWORD PTR [rsp-64]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-64], xmm1
        movsd   xmm1, QWORD PTR .LC18[rip]
        mulsd   xmm1, QWORD PTR [rsp-56]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-56], xmm1
        movsd   xmm1, QWORD PTR .LC19[rip]
        mulsd   xmm1, QWORD PTR [rsp-48]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-48], xmm1
        movsd   xmm1, QWORD PTR .LC20[rip]
        mulsd   xmm1, QWORD PTR [rsp-40]
        mulsd   xmm15, QWORD PTR .LC24[rip]
        addsd   xmm1, xmm0
        addsd   xmm15, xmm0
        movsd   QWORD PTR [rsp-40], xmm1
        movsd   xmm1, QWORD PTR .LC21[rip]
        mulsd   xmm1, QWORD PTR [rsp-32]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-32], xmm1
        movsd   xmm1, QWORD PTR .LC22[rip]
        mulsd   xmm1, QWORD PTR [rsp-24]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-24], xmm1
        movsd   xmm1, QWORD PTR .LC23[rip]
        mulsd   xmm1, QWORD PTR [rsp-16]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-16], xmm1
        cmp     ecx, eax
        jne     .L24
        movsd   xmm1, QWORD PTR [rsp-8]
        addsd   xmm1, xmm14
        addsd   xmm1, xmm13
        addsd   xmm1, xmm12
        addsd   xmm1, xmm11
        addsd   xmm1, xmm10
        addsd   xmm1, xmm9
        addsd   xmm1, xmm8
        addsd   xmm1, xmm7
        movapd  xmm0, xmm1
        addsd   xmm0, xmm6
        addsd   xmm0, xmm5
        addsd   xmm0, xmm4
        addsd   xmm0, xmm3
        addsd   xmm0, xmm2
        addsd   xmm0, QWORD PTR [rsp-80]
        addsd   xmm0, QWORD PTR [rsp-72]
        addsd   xmm0, QWORD PTR [rsp-64]
        addsd   xmm0, QWORD PTR [rsp-56]
        addsd   xmm0, QWORD PTR [rsp-48]
        addsd   xmm0, QWORD PTR [rsp-40]
        addsd   xmm0, QWORD PTR [rsp-32]
        addsd   xmm0, QWORD PTR [rsp-24]
        addsd   xmm0, QWORD PTR [rsp-16]
        addsd   xmm0, xmm15
        ret
.L25:
        pxor    xmm0, xmm0
        ret
kern32(int):
        test    edi, edi
        jle     .L30
        pxor    xmm15, xmm15
        sub     rsp, 24
        mov     ecx, edi
        xor     eax, eax
        movsd   QWORD PTR [rsp], xmm15
        movapd  xmm2, xmm15
        movapd  xmm3, xmm15
        movapd  xmm4, xmm15
        movsd   QWORD PTR [rsp+8], xmm15
        movapd  xmm5, xmm15
        movapd  xmm6, xmm15
        movapd  xmm7, xmm15
        movsd   QWORD PTR [rsp-8], xmm15
        movapd  xmm8, xmm15
        movapd  xmm9, xmm15
        movapd  xmm10, xmm15
        movsd   QWORD PTR [rsp-16], xmm15
        movapd  xmm11, xmm15
        movapd  xmm12, xmm15
        movapd  xmm13, xmm15
        movsd   QWORD PTR [rsp-24], xmm15
        movapd  xmm14, xmm15
        movsd   QWORD PTR [rsp-32], xmm15
        movsd   QWORD PTR [rsp-40], xmm15
        movsd   QWORD PTR [rsp-48], xmm15
        movsd   QWORD PTR [rsp-56], xmm15
        movsd   QWORD PTR [rsp-64], xmm15
        movsd   QWORD PTR [rsp-72], xmm15
        movsd   QWORD PTR [rsp-80], xmm15
        movsd   QWORD PTR [rsp-88], xmm15
        movsd   QWORD PTR [rsp-96], xmm15
        movsd   QWORD PTR [rsp-104], xmm15
        movsd   QWORD PTR [rsp-112], xmm15
        movsd   QWORD PTR [rsp-120], xmm15
        movsd   QWORD PTR [rsp+16], xmm15
.L29:
        movsd   xmm1, QWORD PTR [rsp+16]
        pxor    xmm0, xmm0
        mulsd   xmm1, QWORD PTR .LC1[rip]
        cvtsi2sd        xmm0, eax
        add     eax, 1
        mulsd   xmm14, QWORD PTR .LC2[rip]
        mulsd   xmm13, QWORD PTR .LC3[rip]
        mulsd   xmm12, QWORD PTR .LC4[rip]
        mulsd   xmm11, QWORD PTR .LC5[rip]
        addsd   xmm1, xmm0
        mulsd   xmm10, QWORD PTR .LC6[rip]
        mulsd   xmm9, QWORD PTR .LC7[rip]
        addsd   xmm14, xmm0
        mulsd   xmm8, QWORD PTR .LC8[rip]
        addsd   xmm13, xmm0
        movsd   QWORD PTR [rsp+16], xmm1
        movsd   xmm1, QWORD PTR .LC15[rip]
        mulsd   xmm1, QWORD PTR [rsp-120]
        addsd   xmm12, xmm0
        mulsd   xmm7, QWORD PTR .LC9[rip]
        addsd   xmm11, xmm0
        mulsd   xmm6, QWORD PTR .LC10[rip]
        addsd   xmm10, xmm0
        mulsd   xmm5, QWORD PTR .LC11[rip]
        addsd   xmm9, xmm0
        mulsd   xmm4, QWORD PTR .LC12[rip]
        addsd   xmm8, xmm0
        addsd   xmm1, xmm0
        mulsd   xmm3, QWORD PTR .LC13[rip]
        mulsd   xmm2, QWORD PTR .LC14[rip]
        addsd   xmm7, xmm0
        addsd   xmm6, xmm0
        movsd   QWORD PTR [rsp-120], xmm1
        movsd   xmm1, QWORD PTR .LC16[rip]
        mulsd   xmm1, QWORD PTR [rsp-112]
        addsd   xmm5, xmm0
        addsd   xmm4, xmm0
        addsd   xmm3, xmm0
        addsd   xmm2, xmm0
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-112], xmm1
        movsd   xmm1, QWORD PTR .LC17[rip]
        mulsd   xmm1, QWORD PTR [rsp-104]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-104], xmm1
        movsd   xmm1, QWORD PTR .LC18[rip]
        mulsd   xmm1, QWORD PTR [rsp-96]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-96], xmm1
        movsd   xmm1, QWORD PTR .LC19[rip]
        mulsd   xmm1, QWORD PTR [rsp-88]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-88], xmm1
        movsd   xmm1, QWORD PTR .LC20[rip]
        mulsd   xmm1, QWORD PTR [rsp-80]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-80], xmm1
        movsd   xmm1, QWORD PTR .LC21[rip]
        mulsd   xmm1, QWORD PTR [rsp-72]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-72], xmm1
        movsd   xmm1, QWORD PTR .LC22[rip]
        mulsd   xmm1, QWORD PTR [rsp-64]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-64], xmm1
        movsd   xmm1, QWORD PTR .LC23[rip]
        mulsd   xmm1, QWORD PTR [rsp-56]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-56], xmm1
        movsd   xmm1, QWORD PTR .LC24[rip]
        mulsd   xmm1, QWORD PTR [rsp-48]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-48], xmm1
        movsd   xmm1, QWORD PTR .LC25[rip]
        mulsd   xmm1, QWORD PTR [rsp-40]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-40], xmm1
        movsd   xmm1, QWORD PTR .LC26[rip]
        mulsd   xmm1, QWORD PTR [rsp-32]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-32], xmm1
        movsd   xmm1, QWORD PTR .LC27[rip]
        mulsd   xmm1, QWORD PTR [rsp-24]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-24], xmm1
        movsd   xmm1, QWORD PTR .LC28[rip]
        mulsd   xmm1, QWORD PTR [rsp-16]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-16], xmm1
        movsd   xmm1, QWORD PTR .LC29[rip]
        mulsd   xmm1, QWORD PTR [rsp-8]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp-8], xmm1
        movsd   xmm1, QWORD PTR .LC30[rip]
        mulsd   xmm1, QWORD PTR [rsp]
        addsd   xmm1, xmm0
        movsd   QWORD PTR [rsp], xmm1
        movsd   xmm1, QWORD PTR .LC31[rip]
        mulsd   xmm1, QWORD PTR [rsp+8]
        mulsd   xmm15, QWORD PTR .LC32[rip]
        addsd   xmm1, xmm0
        addsd   xmm15, xmm0
        movsd   QWORD PTR [rsp+8], xmm1
        cmp     ecx, eax
        jne     .L29
        movsd   xmm1, QWORD PTR [rsp+16]
        movsd   xmm0, QWORD PTR [rsp-96]
        addsd   xmm1, xmm14
        addsd   xmm1, xmm13
        addsd   xmm1, xmm12
        addsd   xmm1, xmm11
        addsd   xmm1, xmm10
        addsd   xmm1, xmm9
        addsd   xmm1, xmm8
        addsd   xmm1, xmm7
        addsd   xmm1, xmm6
        addsd   xmm1, xmm5
        addsd   xmm1, xmm4
        addsd   xmm1, xmm3
        addsd   xmm1, xmm2
        addsd   xmm1, QWORD PTR [rsp-120]
        addsd   xmm1, QWORD PTR [rsp-112]
        addsd   xmm1, QWORD PTR [rsp-104]
        addsd   xmm0, xmm1
        addsd   xmm0, QWORD PTR [rsp-88]
        addsd   xmm0, QWORD PTR [rsp-80]
        addsd   xmm0, QWORD PTR [rsp-72]
        addsd   xmm0, QWORD PTR [rsp-64]
        addsd   xmm0, QWORD PTR [rsp-56]
        addsd   xmm0, QWORD PTR [rsp-48]
        addsd   xmm0, QWORD PTR [rsp-40]
        addsd   xmm0, QWORD PTR [rsp-32]
        addsd   xmm0, QWORD PTR [rsp-24]
        addsd   xmm0, QWORD PTR [rsp-16]
        addsd   xmm0, QWORD PTR [rsp-8]
        addsd   xmm0, QWORD PTR [rsp]
        addsd   xmm0, QWORD PTR [rsp+8]
        add     rsp, 24
        addsd   xmm0, xmm15
        ret
.L30:
        pxor    xmm0, xmm0
        ret
.LC1:
        .long   0
        .long   1071644672
.LC2:
        .long   -2061584302
        .long   1071665643
.LC3:
        .long   171798692
        .long   1071686615
.LC4:
        .long   -1889785610
        .long   1071707586
.LC5:
        .long   343597384
        .long   1071728558
.LC6:
        .long   -1717986918
        .long   1071749529
.LC7:
        .long   515396076
        .long   1071770501
.LC8:
        .long   -1546188227
        .long   1071791472
.LC9:
        .long   687194767
        .long   1071812444
.LC10:
        .long   -1374389535
        .long   1071833415
.LC11:
        .long   858993459
        .long   1071854387
.LC12:
        .long   -1202590843
        .long   1071875358
.LC13:
        .long   1030792151
        .long   1071896330
.LC14:
        .long   -1030792151
        .long   1071917301
.LC15:
        .long   1202590843
        .long   1071938273
.LC16:
        .long   -858993459
        .long   1071959244
.LC17:
        .long   1374389535
        .long   1071980216
.LC18:
        .long   -687194767
        .long   1072001187
.LC19:
        .long   1546188227
        .long   1072022159
.LC20:
        .long   -515396076
        .long   1072043130
.LC21:
        .long   1717986918
        .long   1072064102
.LC22:
        .long   -343597384
        .long   1072085073
.LC23:
        .long   1889785610
        .long   1072106045
.LC24:
        .long   -171798692
        .long   1072127016
.LC25:
        .long   2061584302
        .long   1072147988
.LC26:
        .long   0
        .long   1072168960
.LC27:
        .long   -2061584302
        .long   1072189931
.LC28:
        .long   171798692
        .long   1072210903
.LC29:
        .long   -1889785610
        .long   1072231874
.LC30:
        .long   343597384
        .long   1072252846
.LC31:
        .long   -1717986918
        .long   1072273817
.LC32:
        .long   515396076
        .long   1072294789
