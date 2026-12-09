# Compilation provided by Compiler Explorer at https://godbolt.org/
"?kern4@@YANH@Z":
        sub     rsp, 88
        movapd  xmmword ptr [rsp + 64], xmm10
        movapd  xmmword ptr [rsp + 48], xmm9
        movapd  xmmword ptr [rsp + 32], xmm8
        movapd  xmmword ptr [rsp + 16], xmm7
        movapd  xmmword ptr [rsp], xmm6
        test    ecx, ecx
        jle     .LBB0_1
        cmp     ecx, 1
        jne     .LBB0_9
        xorpd   xmm4, xmm4
        xorpd   xmm5, xmm5
        xorpd   xmm8, xmm8
        xorpd   xmm7, xmm7
        xorpd   xmm6, xmm6
        test    cl, 1
        jne     .LBB0_6
        jmp     .LBB0_7
.LBB0_1:
        xorpd   xmm0, xmm0
        jmp     .LBB0_8
.LBB0_9:
        mov     eax, ecx
        and     eax, -2
        xor     edx, edx
        xorpd   xmm0, xmm0
        movsd   xmm4, qword ptr [rip + __real@3fe0000000000000]
        movsd   xmm5, qword ptr [rip + __real@3fe051eb851eb852]
        movsd   xmm6, qword ptr [rip + __real@3fe0a3d70a3d70a4]
        movsd   xmm7, qword ptr [rip + __real@3fe0f5c28f5c28f6]
        movsd   xmm8, qword ptr [rip + __real@4000000000000000]
        xorpd   xmm9, xmm9
        xorpd   xmm1, xmm1
        xorpd   xmm2, xmm2
        xorpd   xmm3, xmm3
.LBB0_10:
        mulsd   xmm0, xmm4
        addsd   xmm0, xmm9
        mulsd   xmm3, xmm5
        addsd   xmm3, xmm9
        mulsd   xmm2, xmm6
        addsd   xmm2, xmm9
        mulsd   xmm1, xmm7
        lea     r8d, [rdx + 1]
        xorps   xmm10, xmm10
        cvtsi2sd        xmm10, r8d
        addsd   xmm1, xmm9
        mulsd   xmm0, xmm4
        addsd   xmm0, xmm10
        mulsd   xmm3, xmm5
        addsd   xmm3, xmm10
        mulsd   xmm2, xmm6
        addsd   xmm2, xmm10
        mulsd   xmm1, xmm7
        addsd   xmm1, xmm10
        addsd   xmm9, xmm8
        add     edx, 2
        cmp     eax, edx
        jne     .LBB0_10
        xorps   xmm5, xmm5
        cvtsi2sd        xmm5, edx
        movsd   xmm4, qword ptr [rip + __real@3fe0000000000000]
        mulsd   xmm4, xmm0
        movsd   xmm6, qword ptr [rip + __real@3fe051eb851eb852]
        mulsd   xmm6, xmm3
        movsd   xmm7, qword ptr [rip + __real@3fe0a3d70a3d70a4]
        mulsd   xmm7, xmm2
        movsd   xmm8, qword ptr [rip + __real@3fe0f5c28f5c28f6]
        mulsd   xmm8, xmm1
        test    cl, 1
        je      .LBB0_7
.LBB0_6:
        addsd   xmm4, xmm5
        addsd   xmm6, xmm5
        addsd   xmm7, xmm5
        addsd   xmm8, xmm5
        movapd  xmm0, xmm4
        movapd  xmm3, xmm6
        movapd  xmm2, xmm7
        movapd  xmm1, xmm8
.LBB0_7:
        addsd   xmm0, xmm3
        addsd   xmm0, xmm2
        addsd   xmm0, xmm1
.LBB0_8:
        movaps  xmm6, xmmword ptr [rsp]
        movaps  xmm7, xmmword ptr [rsp + 16]
        movaps  xmm8, xmmword ptr [rsp + 32]
        movaps  xmm9, xmmword ptr [rsp + 48]
        movaps  xmm10, xmmword ptr [rsp + 64]
        add     rsp, 88
        ret

"?kern8@@YANH@Z":
        sub     rsp, 168
        movapd  xmmword ptr [rsp + 144], xmm15
        movapd  xmmword ptr [rsp + 128], xmm14
        movapd  xmmword ptr [rsp + 112], xmm13
        movapd  xmmword ptr [rsp + 96], xmm12
        movapd  xmmword ptr [rsp + 80], xmm11
        movapd  xmmword ptr [rsp + 64], xmm10
        movapd  xmmword ptr [rsp + 48], xmm9
        movapd  xmmword ptr [rsp + 32], xmm8
        movapd  xmmword ptr [rsp + 16], xmm7
        movapd  xmmword ptr [rsp], xmm6
        test    ecx, ecx
        jle     .LBB1_1
        xorpd   xmm1, xmm1
        movsd   xmm6, qword ptr [rip + __real@3fe0a3d70a3d70a4]
        movsd   xmm7, qword ptr [rip + __real@3fe0f5c28f5c28f6]
        movsd   xmm8, qword ptr [rip + __real@3fe147ae147ae148]
        movsd   xmm10, qword ptr [rip + __real@3fe199999999999a]
        movsd   xmm11, qword ptr [rip + __real@3fe1eb851eb851ec]
        movsd   xmm12, qword ptr [rip + __real@3fe23d70a3d70a3d]
        movsd   xmm14, qword ptr [rip + __real@3ff0000000000000]
        xorpd   xmm3, xmm3
        xorpd   xmm0, xmm0
        xorpd   xmm2, xmm2
        xorpd   xmm5, xmm5
        xorpd   xmm9, xmm9
        xorpd   xmm13, xmm13
        xorpd   xmm15, xmm15
        xorpd   xmm4, xmm4
.LBB1_5:
        mulsd   xmm1, qword ptr [rip + __real@3fe0000000000000]
        addsd   xmm1, xmm3
        mulsd   xmm4, qword ptr [rip + __real@3fe051eb851eb852]
        addsd   xmm4, xmm3
        mulsd   xmm15, xmm6
        addsd   xmm15, xmm3
        mulsd   xmm13, xmm7
        addsd   xmm13, xmm3
        mulsd   xmm9, xmm8
        addsd   xmm9, xmm3
        mulsd   xmm5, xmm10
        addsd   xmm5, xmm3
        mulsd   xmm2, xmm11
        addsd   xmm2, xmm3
        mulsd   xmm0, xmm12
        addsd   xmm0, xmm3
        addsd   xmm3, xmm14
        dec     ecx
        jne     .LBB1_5
        addsd   xmm4, xmm1
        addsd   xmm15, xmm4
        addsd   xmm13, xmm15
        addsd   xmm9, xmm13
        addsd   xmm5, xmm9
        addsd   xmm2, xmm5
        addsd   xmm0, xmm2
        jmp     .LBB1_3
.LBB1_1:
        xorpd   xmm0, xmm0
.LBB1_3:
        movaps  xmm6, xmmword ptr [rsp]
        movaps  xmm7, xmmword ptr [rsp + 16]
        movaps  xmm8, xmmword ptr [rsp + 32]
        movaps  xmm9, xmmword ptr [rsp + 48]
        movaps  xmm10, xmmword ptr [rsp + 64]
        movaps  xmm11, xmmword ptr [rsp + 80]
        movaps  xmm12, xmmword ptr [rsp + 96]
        movaps  xmm13, xmmword ptr [rsp + 112]
        movaps  xmm14, xmmword ptr [rsp + 128]
        movaps  xmm15, xmmword ptr [rsp + 144]
        add     rsp, 168
        ret

"?kern12@@YANH@Z":
        sub     rsp, 168
        movapd  xmmword ptr [rsp + 144], xmm15
        movapd  xmmword ptr [rsp + 128], xmm14
        movapd  xmmword ptr [rsp + 112], xmm13
        movapd  xmmword ptr [rsp + 96], xmm12
        movapd  xmmword ptr [rsp + 80], xmm11
        movapd  xmmword ptr [rsp + 64], xmm10
        movapd  xmmword ptr [rsp + 48], xmm9
        movapd  xmmword ptr [rsp + 32], xmm8
        movapd  xmmword ptr [rsp + 16], xmm7
        movapd  xmmword ptr [rsp], xmm6
        test    ecx, ecx
        jle     .LBB2_1
        xorpd   xmm2, xmm2
        movsd   xmm7, qword ptr [rip + __real@3fe3333333333333]
        movsd   xmm8, qword ptr [rip + __real@3fe3851eb851eb85]
        movsd   xmm10, qword ptr [rip + __real@3ff0000000000000]
        xorpd   xmm12, xmm12
        xorpd   xmm0, xmm0
        xorpd   xmm1, xmm1
        xorpd   xmm3, xmm3
        xorpd   xmm5, xmm5
        xorpd   xmm9, xmm9
        xorpd   xmm13, xmm13
        xorpd   xmm6, xmm6
        xorpd   xmm11, xmm11
        xorpd   xmm14, xmm14
        xorpd   xmm15, xmm15
        xorpd   xmm4, xmm4
.LBB2_5:
        mulsd   xmm2, qword ptr [rip + __real@3fe0000000000000]
        addsd   xmm2, xmm12
        mulsd   xmm4, qword ptr [rip + __real@3fe051eb851eb852]
        addsd   xmm4, xmm12
        mulsd   xmm15, qword ptr [rip + __real@3fe0a3d70a3d70a4]
        addsd   xmm15, xmm12
        mulsd   xmm14, qword ptr [rip + __real@3fe0f5c28f5c28f6]
        addsd   xmm14, xmm12
        mulsd   xmm11, qword ptr [rip + __real@3fe147ae147ae148]
        addsd   xmm11, xmm12
        mulsd   xmm6, qword ptr [rip + __real@3fe199999999999a]
        addsd   xmm6, xmm12
        mulsd   xmm13, qword ptr [rip + __real@3fe1eb851eb851ec]
        addsd   xmm13, xmm12
        mulsd   xmm9, qword ptr [rip + __real@3fe23d70a3d70a3d]
        addsd   xmm9, xmm12
        mulsd   xmm5, qword ptr [rip + __real@3fe28f5c28f5c28f]
        addsd   xmm5, xmm12
        mulsd   xmm3, qword ptr [rip + __real@3fe2e147ae147ae1]
        addsd   xmm3, xmm12
        mulsd   xmm1, xmm7
        addsd   xmm1, xmm12
        mulsd   xmm0, xmm8
        addsd   xmm0, xmm12
        addsd   xmm12, xmm10
        dec     ecx
        jne     .LBB2_5
        addsd   xmm4, xmm2
        addsd   xmm15, xmm4
        addsd   xmm14, xmm15
        addsd   xmm11, xmm14
        addsd   xmm6, xmm11
        addsd   xmm13, xmm6
        addsd   xmm9, xmm13
        addsd   xmm5, xmm9
        addsd   xmm3, xmm5
        addsd   xmm1, xmm3
        addsd   xmm0, xmm1
        jmp     .LBB2_3
.LBB2_1:
        xorpd   xmm0, xmm0
.LBB2_3:
        movaps  xmm6, xmmword ptr [rsp]
        movaps  xmm7, xmmword ptr [rsp + 16]
        movaps  xmm8, xmmword ptr [rsp + 32]
        movaps  xmm9, xmmword ptr [rsp + 48]
        movaps  xmm10, xmmword ptr [rsp + 64]
        movaps  xmm11, xmmword ptr [rsp + 80]
        movaps  xmm12, xmmword ptr [rsp + 96]
        movaps  xmm13, xmmword ptr [rsp + 112]
        movaps  xmm14, xmmword ptr [rsp + 128]
        movaps  xmm15, xmmword ptr [rsp + 144]
        add     rsp, 168
        ret

"?kern16@@YANH@Z":
        sub     rsp, 184
        movapd  xmmword ptr [rsp + 160], xmm15
        movapd  xmmword ptr [rsp + 144], xmm14
        movapd  xmmword ptr [rsp + 128], xmm13
        movapd  xmmword ptr [rsp + 112], xmm12
        movapd  xmmword ptr [rsp + 96], xmm11
        movapd  xmmword ptr [rsp + 80], xmm10
        movapd  xmmword ptr [rsp + 64], xmm9
        movapd  xmmword ptr [rsp + 48], xmm8
        movapd  xmmword ptr [rsp + 32], xmm7
        movapd  xmmword ptr [rsp + 16], xmm6
        test    ecx, ecx
        jle     .LBB3_1
        xorpd   xmm3, xmm3
        xorpd   xmm15, xmm15
        xorpd   xmm0, xmm0
        movsd   qword ptr [rsp], xmm0
        xorpd   xmm2, xmm2
        xorpd   xmm4, xmm4
        xorpd   xmm5, xmm5
        xorpd   xmm9, xmm9
        xorpd   xmm13, xmm13
        xorpd   xmm7, xmm7
        xorpd   xmm12, xmm12
        xorpd   xmm8, xmm8
        xorpd   xmm14, xmm14
        xorpd   xmm6, xmm6
        xorpd   xmm10, xmm10
        xorpd   xmm11, xmm11
        xorpd   xmm1, xmm1
.LBB3_5:
        mulsd   xmm3, qword ptr [rip + __real@3fe0000000000000]
        addsd   xmm3, xmm15
        mulsd   xmm1, qword ptr [rip + __real@3fe051eb851eb852]
        addsd   xmm1, xmm15
        mulsd   xmm11, qword ptr [rip + __real@3fe0a3d70a3d70a4]
        addsd   xmm11, xmm15
        mulsd   xmm10, qword ptr [rip + __real@3fe0f5c28f5c28f6]
        addsd   xmm10, xmm15
        mulsd   xmm6, qword ptr [rip + __real@3fe147ae147ae148]
        addsd   xmm6, xmm15
        mulsd   xmm14, qword ptr [rip + __real@3fe199999999999a]
        addsd   xmm14, xmm15
        mulsd   xmm8, qword ptr [rip + __real@3fe1eb851eb851ec]
        addsd   xmm8, xmm15
        mulsd   xmm12, qword ptr [rip + __real@3fe23d70a3d70a3d]
        addsd   xmm12, xmm15
        mulsd   xmm7, qword ptr [rip + __real@3fe28f5c28f5c28f]
        addsd   xmm7, xmm15
        mulsd   xmm13, qword ptr [rip + __real@3fe2e147ae147ae1]
        addsd   xmm13, xmm15
        mulsd   xmm9, qword ptr [rip + __real@3fe3333333333333]
        addsd   xmm9, xmm15
        mulsd   xmm5, qword ptr [rip + __real@3fe3851eb851eb85]
        addsd   xmm5, xmm15
        mulsd   xmm4, qword ptr [rip + __real@3fe3d70a3d70a3d7]
        addsd   xmm4, xmm15
        mulsd   xmm2, qword ptr [rip + __real@3fe428f5c28f5c29]
        addsd   xmm2, xmm15
        mulsd   xmm0, qword ptr [rip + __real@3fe47ae147ae147b]
        addsd   xmm0, xmm15
        movsd   qword ptr [rsp + 8], xmm0
        movsd   xmm0, qword ptr [rsp]
        mulsd   xmm0, qword ptr [rip + __real@3fe4cccccccccccd]
        addsd   xmm0, xmm15
        movsd   qword ptr [rsp], xmm0
        movsd   xmm0, qword ptr [rsp + 8]
        addsd   xmm15, qword ptr [rip + __real@3ff0000000000000]
        dec     ecx
        jne     .LBB3_5
        addsd   xmm1, xmm3
        addsd   xmm11, xmm1
        addsd   xmm10, xmm11
        addsd   xmm6, xmm10
        addsd   xmm14, xmm6
        addsd   xmm8, xmm14
        addsd   xmm12, xmm8
        addsd   xmm7, xmm12
        addsd   xmm13, xmm7
        addsd   xmm9, xmm13
        addsd   xmm5, xmm9
        addsd   xmm4, xmm5
        addsd   xmm2, xmm4
        addsd   xmm0, xmm2
        movsd   xmm1, qword ptr [rsp]
        addsd   xmm1, xmm0
        movapd  xmm0, xmm1
        jmp     .LBB3_3
.LBB3_1:
        xorpd   xmm0, xmm0
.LBB3_3:
        movaps  xmm6, xmmword ptr [rsp + 16]
        movaps  xmm7, xmmword ptr [rsp + 32]
        movaps  xmm8, xmmword ptr [rsp + 48]
        movaps  xmm9, xmmword ptr [rsp + 64]
        movaps  xmm10, xmmword ptr [rsp + 80]
        movaps  xmm11, xmmword ptr [rsp + 96]
        movaps  xmm12, xmmword ptr [rsp + 112]
        movaps  xmm13, xmmword ptr [rsp + 128]
        movaps  xmm14, xmmword ptr [rsp + 144]
        movaps  xmm15, xmmword ptr [rsp + 160]
        add     rsp, 184
        ret

"?kern24@@YANH@Z":
        sub     rsp, 296
        movapd  xmmword ptr [rsp + 272], xmm15
        movapd  xmmword ptr [rsp + 256], xmm14
        movapd  xmmword ptr [rsp + 240], xmm13
        movapd  xmmword ptr [rsp + 224], xmm12
        movapd  xmmword ptr [rsp + 208], xmm11
        movapd  xmmword ptr [rsp + 192], xmm10
        movapd  xmmword ptr [rsp + 176], xmm9
        movapd  xmmword ptr [rsp + 160], xmm8
        movapd  xmmword ptr [rsp + 144], xmm7
        movapd  xmmword ptr [rsp + 128], xmm6
        test    ecx, ecx
        jle     .LBB4_1
        xorpd   xmm12, xmm12
        xorpd   xmm0, xmm0
        xorpd   xmm1, xmm1
        movsd   qword ptr [rsp + 72], xmm1
        movsd   qword ptr [rsp + 40], xmm1
        movsd   qword ptr [rsp + 24], xmm1
        movsd   qword ptr [rsp + 8], xmm1
        xorpd   xmm14, xmm14
        xorpd   xmm8, xmm8
        xorpd   xmm11, xmm11
        movsd   qword ptr [rsp + 64], xmm1
        xorpd   xmm2, xmm2
        xorpd   xmm3, xmm3
        xorpd   xmm4, xmm4
        xorpd   xmm5, xmm5
        xorpd   xmm6, xmm6
        movsd   qword ptr [rsp + 56], xmm6
        xorpd   xmm7, xmm7
        xorpd   xmm9, xmm9
        xorpd   xmm13, xmm13
        movsd   qword ptr [rsp + 48], xmm13
        xorpd   xmm10, xmm10
        movsd   qword ptr [rsp + 32], xmm10
        xorpd   xmm15, xmm15
        movsd   qword ptr [rsp + 16], xmm15
.LBB4_5:
        mulsd   xmm12, qword ptr [rip + __real@3fe0000000000000]
        addsd   xmm12, xmm0
        mulsd   xmm15, qword ptr [rip + __real@3fe051eb851eb852]
        addsd   xmm15, xmm0
        movsd   qword ptr [rsp + 80], xmm15
        movsd   xmm15, qword ptr [rsp + 16]
        mulsd   xmm15, qword ptr [rip + __real@3fe0a3d70a3d70a4]
        addsd   xmm15, xmm0
        movsd   qword ptr [rsp + 16], xmm15
        movsd   xmm15, qword ptr [rsp + 80]
        mulsd   xmm10, qword ptr [rip + __real@3fe0f5c28f5c28f6]
        addsd   xmm10, xmm0
        movsd   qword ptr [rsp + 88], xmm10
        movsd   xmm10, qword ptr [rsp + 32]
        mulsd   xmm10, qword ptr [rip + __real@3fe147ae147ae148]
        addsd   xmm10, xmm0
        movsd   qword ptr [rsp + 32], xmm10
        mulsd   xmm13, qword ptr [rip + __real@3fe199999999999a]
        addsd   xmm13, xmm0
        movsd   qword ptr [rsp + 96], xmm13
        movsd   xmm13, qword ptr [rsp + 48]
        mulsd   xmm13, qword ptr [rip + __real@3fe1eb851eb851ec]
        addsd   xmm13, xmm0
        movsd   qword ptr [rsp + 48], xmm13
        mulsd   xmm9, qword ptr [rip + __real@3fe23d70a3d70a3d]
        addsd   xmm9, xmm0
        movsd   qword ptr [rsp + 104], xmm9
        mulsd   xmm7, qword ptr [rip + __real@3fe28f5c28f5c28f]
        addsd   xmm7, xmm0
        mulsd   xmm6, qword ptr [rip + __real@3fe2e147ae147ae1]
        addsd   xmm6, xmm0
        movapd  xmm9, xmm7
        movapd  xmm7, xmm6
        movsd   xmm6, qword ptr [rsp + 56]
        mulsd   xmm6, qword ptr [rip + __real@3fe3333333333333]
        addsd   xmm6, xmm0
        movsd   qword ptr [rsp + 56], xmm6
        movapd  xmm6, xmm7
        movapd  xmm7, xmm9
        movsd   xmm9, qword ptr [rsp + 104]
        mulsd   xmm5, qword ptr [rip + __real@3fe3851eb851eb85]
        addsd   xmm5, xmm0
        movsd   qword ptr [rsp + 112], xmm5
        mulsd   xmm4, qword ptr [rip + __real@3fe3d70a3d70a3d7]
        addsd   xmm4, xmm0
        mulsd   xmm3, qword ptr [rip + __real@3fe428f5c28f5c29]
        addsd   xmm3, xmm0
        mulsd   xmm2, qword ptr [rip + __real@3fe47ae147ae147b]
        addsd   xmm2, xmm0
        mulsd   xmm1, qword ptr [rip + __real@3fe4cccccccccccd]
        addsd   xmm1, xmm0
        movapd  xmm5, xmm4
        movapd  xmm4, xmm3
        movapd  xmm3, xmm2
        movapd  xmm2, xmm1
        movsd   xmm1, qword ptr [rsp + 64]
        mulsd   xmm1, qword ptr [rip + __real@3fe51eb851eb851f]
        addsd   xmm1, xmm0
        movsd   qword ptr [rsp + 64], xmm1
        movapd  xmm1, xmm2
        movapd  xmm2, xmm3
        movapd  xmm3, xmm4
        movapd  xmm4, xmm5
        movsd   xmm5, qword ptr [rsp + 112]
        mulsd   xmm11, qword ptr [rip + __real@3fe570a3d70a3d71]
        addsd   xmm11, xmm0
        movsd   qword ptr [rsp + 120], xmm11
        mulsd   xmm8, qword ptr [rip + __real@3fe5c28f5c28f5c3]
        addsd   xmm8, xmm0
        mulsd   xmm14, qword ptr [rip + __real@3fe6147ae147ae14]
        addsd   xmm14, xmm0
        movsd   xmm10, qword ptr [rsp + 8]
        mulsd   xmm10, qword ptr [rip + __real@3fe6666666666666]
        addsd   xmm10, xmm0
        movsd   qword ptr [rsp + 8], xmm10
        movsd   xmm10, qword ptr [rsp + 24]
        mulsd   xmm10, qword ptr [rip + __real@3fe6b851eb851eb8]
        addsd   xmm10, xmm0
        movsd   qword ptr [rsp + 24], xmm10
        movsd   xmm10, qword ptr [rsp + 88]
        movsd   xmm11, qword ptr [rsp + 40]
        mulsd   xmm11, qword ptr [rip + __real@3fe70a3d70a3d70a]
        addsd   xmm11, xmm0
        movsd   qword ptr [rsp + 40], xmm11
        movapd  xmm11, xmm12
        movapd  xmm12, xmm8
        movapd  xmm8, xmm14
        movsd   xmm13, qword ptr [rsp + 72]
        mulsd   xmm13, qword ptr [rip + __real@3fe75c28f5c28f5c]
        addsd   xmm13, xmm0
        movsd   qword ptr [rsp + 72], xmm13
        movsd   xmm13, qword ptr [rsp + 96]
        movapd  xmm8, xmm12
        movapd  xmm12, xmm11
        movsd   xmm11, qword ptr [rsp + 120]
        addsd   xmm0, qword ptr [rip + __real@3ff0000000000000]
        dec     ecx
        jne     .LBB4_5
        addsd   xmm15, xmm12
        movsd   xmm0, qword ptr [rsp + 16]
        addsd   xmm0, xmm15
        addsd   xmm10, xmm0
        movsd   xmm0, qword ptr [rsp + 32]
        addsd   xmm0, xmm10
        addsd   xmm13, xmm0
        movsd   xmm0, qword ptr [rsp + 48]
        addsd   xmm0, xmm13
        addsd   xmm9, xmm0
        addsd   xmm7, xmm9
        addsd   xmm6, xmm7
        movsd   xmm0, qword ptr [rsp + 56]
        addsd   xmm0, xmm6
        addsd   xmm5, xmm0
        addsd   xmm4, xmm5
        addsd   xmm3, xmm4
        addsd   xmm2, xmm3
        addsd   xmm1, xmm2
        movsd   xmm0, qword ptr [rsp + 64]
        addsd   xmm0, xmm1
        addsd   xmm11, xmm0
        addsd   xmm8, xmm11
        addsd   xmm14, xmm8
        movsd   xmm1, qword ptr [rsp + 8]
        addsd   xmm1, xmm14
        movsd   xmm0, qword ptr [rsp + 24]
        addsd   xmm0, xmm1
        movsd   xmm1, qword ptr [rsp + 40]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp + 72]
        addsd   xmm0, xmm1
        jmp     .LBB4_3
.LBB4_1:
        xorpd   xmm0, xmm0
.LBB4_3:
        movaps  xmm6, xmmword ptr [rsp + 128]
        movaps  xmm7, xmmword ptr [rsp + 144]
        movaps  xmm8, xmmword ptr [rsp + 160]
        movaps  xmm9, xmmword ptr [rsp + 176]
        movaps  xmm10, xmmword ptr [rsp + 192]
        movaps  xmm11, xmmword ptr [rsp + 208]
        movaps  xmm12, xmmword ptr [rsp + 224]
        movaps  xmm13, xmmword ptr [rsp + 240]
        movaps  xmm14, xmmword ptr [rsp + 256]
        movaps  xmm15, xmmword ptr [rsp + 272]
        add     rsp, 296
        ret

"?kern32@@YANH@Z":
        sub     rsp, 344
        movapd  xmmword ptr [rsp + 320], xmm15
        movapd  xmmword ptr [rsp + 304], xmm14
        movapd  xmmword ptr [rsp + 288], xmm13
        movapd  xmmword ptr [rsp + 272], xmm12
        movapd  xmmword ptr [rsp + 256], xmm11
        movapd  xmmword ptr [rsp + 240], xmm10
        movapd  xmmword ptr [rsp + 224], xmm9
        movapd  xmmword ptr [rsp + 208], xmm8
        movapd  xmmword ptr [rsp + 192], xmm7
        movapd  xmmword ptr [rsp + 176], xmm6
        xorpd   xmm0, xmm0
        test    ecx, ecx
        jle     .LBB5_4
        movsd   qword ptr [rsp + 48], xmm0
        xorpd   xmm7, xmm7
        movsd   qword ptr [rsp + 144], xmm0
        movsd   qword ptr [rsp + 128], xmm0
        movsd   qword ptr [rsp + 112], xmm0
        movsd   qword ptr [rsp + 104], xmm0
        movsd   qword ptr [rsp + 96], xmm0
        movsd   qword ptr [rsp + 88], xmm0
        movsd   qword ptr [rsp + 80], xmm0
        movsd   qword ptr [rsp + 72], xmm0
        movsd   qword ptr [rsp + 64], xmm0
        xorpd   xmm13, xmm13
        xorpd   xmm12, xmm12
        xorpd   xmm14, xmm14
        xorpd   xmm1, xmm1
        movsd   qword ptr [rsp + 136], xmm1
        xorpd   xmm11, xmm11
        xorpd   xmm15, xmm15
        movsd   qword ptr [rsp + 120], xmm1
        xorpd   xmm2, xmm2
        xorpd   xmm3, xmm3
        xorpd   xmm4, xmm4
        xorpd   xmm5, xmm5
        xorpd   xmm6, xmm6
        xorpd   xmm9, xmm9
        xorpd   xmm8, xmm8
        xorpd   xmm10, xmm10
        movsd   qword ptr [rsp + 56], xmm10
        movsd   qword ptr [rsp + 40], xmm10
        movsd   qword ptr [rsp + 32], xmm10
        movsd   qword ptr [rsp + 24], xmm10
        movsd   qword ptr [rsp + 16], xmm10
        movsd   qword ptr [rsp + 8], xmm10
.LBB5_2:
        movsd   xmm10, qword ptr [rsp + 48]
        mulsd   xmm10, qword ptr [rip + __real@3fe0000000000000]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp + 48], xmm10
        movsd   xmm10, qword ptr [rsp + 8]
        mulsd   xmm10, qword ptr [rip + __real@3fe051eb851eb852]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp + 8], xmm10
        movsd   xmm10, qword ptr [rsp + 16]
        mulsd   xmm10, qword ptr [rip + __real@3fe0a3d70a3d70a4]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp + 16], xmm10
        movsd   xmm10, qword ptr [rsp + 24]
        mulsd   xmm10, qword ptr [rip + __real@3fe0f5c28f5c28f6]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp + 24], xmm10
        movsd   xmm10, qword ptr [rsp + 32]
        mulsd   xmm10, qword ptr [rip + __real@3fe147ae147ae148]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp + 32], xmm10
        movsd   xmm10, qword ptr [rsp + 40]
        mulsd   xmm10, qword ptr [rip + __real@3fe199999999999a]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp + 40], xmm10
        movsd   xmm10, qword ptr [rsp + 56]
        mulsd   xmm10, qword ptr [rip + __real@3fe1eb851eb851ec]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp + 56], xmm10
        mulsd   xmm8, qword ptr [rip + __real@3fe23d70a3d70a3d]
        addsd   xmm8, xmm7
        movsd   qword ptr [rsp + 152], xmm8
        mulsd   xmm9, qword ptr [rip + __real@3fe28f5c28f5c28f]
        addsd   xmm9, xmm7
        mulsd   xmm6, qword ptr [rip + __real@3fe2e147ae147ae1]
        addsd   xmm6, xmm7
        mulsd   xmm5, qword ptr [rip + __real@3fe3333333333333]
        addsd   xmm5, xmm7
        mulsd   xmm4, qword ptr [rip + __real@3fe3851eb851eb85]
        addsd   xmm4, xmm7
        mulsd   xmm3, qword ptr [rip + __real@3fe3d70a3d70a3d7]
        addsd   xmm3, xmm7
        mulsd   xmm2, qword ptr [rip + __real@3fe428f5c28f5c29]
        addsd   xmm2, xmm7
        mulsd   xmm1, qword ptr [rip + __real@3fe47ae147ae147b]
        addsd   xmm1, xmm7
        movapd  xmm8, xmm9
        movapd  xmm9, xmm6
        movapd  xmm6, xmm5
        movapd  xmm5, xmm4
        movapd  xmm4, xmm3
        movapd  xmm3, xmm2
        movapd  xmm2, xmm1
        movsd   xmm1, qword ptr [rsp + 120]
        mulsd   xmm1, qword ptr [rip + __real@3fe4cccccccccccd]
        addsd   xmm1, xmm7
        movsd   qword ptr [rsp + 120], xmm1
        movapd  xmm1, xmm2
        movapd  xmm2, xmm3
        movapd  xmm3, xmm4
        movapd  xmm4, xmm5
        movapd  xmm5, xmm6
        movapd  xmm6, xmm9
        movapd  xmm9, xmm8
        movsd   xmm8, qword ptr [rsp + 152]
        mulsd   xmm0, qword ptr [rip + __real@3fe51eb851eb851f]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 160], xmm0
        mulsd   xmm15, qword ptr [rip + __real@3fe570a3d70a3d71]
        addsd   xmm15, xmm7
        mulsd   xmm11, qword ptr [rip + __real@3fe5c28f5c28f5c3]
        addsd   xmm11, xmm7
        movapd  xmm0, xmm15
        movapd  xmm15, xmm11
        movsd   xmm11, qword ptr [rsp + 136]
        mulsd   xmm11, qword ptr [rip + __real@3fe6147ae147ae14]
        addsd   xmm11, xmm7
        movsd   qword ptr [rsp + 136], xmm11
        movapd  xmm11, xmm15
        movapd  xmm15, xmm0
        mulsd   xmm14, qword ptr [rip + __real@3fe6666666666666]
        addsd   xmm14, xmm7
        movsd   qword ptr [rsp + 168], xmm14
        mulsd   xmm12, qword ptr [rip + __real@3fe6b851eb851eb8]
        addsd   xmm12, xmm7
        mulsd   xmm13, qword ptr [rip + __real@3fe70a3d70a3d70a]
        addsd   xmm13, xmm7
        movsd   xmm0, qword ptr [rsp + 64]
        mulsd   xmm0, qword ptr [rip + __real@3fe75c28f5c28f5c]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 64], xmm0
        movsd   xmm0, qword ptr [rsp + 72]
        mulsd   xmm0, qword ptr [rip + __real@3fe7ae147ae147ae]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 72], xmm0
        movsd   xmm0, qword ptr [rsp + 80]
        mulsd   xmm0, qword ptr [rip + __real@3fe8000000000000]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 80], xmm0
        movsd   xmm0, qword ptr [rsp + 88]
        mulsd   xmm0, qword ptr [rip + __real@3fe851eb851eb852]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 88], xmm0
        movsd   xmm0, qword ptr [rsp + 96]
        mulsd   xmm0, qword ptr [rip + __real@3fe8a3d70a3d70a4]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 96], xmm0
        movsd   xmm0, qword ptr [rsp + 104]
        mulsd   xmm0, qword ptr [rip + __real@3fe8f5c28f5c28f6]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 104], xmm0
        movsd   xmm0, qword ptr [rsp + 112]
        mulsd   xmm0, qword ptr [rip + __real@3fe947ae147ae148]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 112], xmm0
        movsd   xmm0, qword ptr [rsp + 128]
        mulsd   xmm0, qword ptr [rip + __real@3fe999999999999a]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 128], xmm0
        movapd  xmm14, xmm12
        movapd  xmm12, xmm13
        movsd   xmm0, qword ptr [rsp + 144]
        mulsd   xmm0, qword ptr [rip + __real@3fe9eb851eb851ec]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 144], xmm0
        movsd   xmm0, qword ptr [rsp + 160]
        movapd  xmm12, xmm14
        movsd   xmm14, qword ptr [rsp + 168]
        addsd   xmm7, qword ptr [rip + __real@3ff0000000000000]
        dec     ecx
        jne     .LBB5_2
        movsd   xmm10, qword ptr [rsp + 8]
        addsd   xmm10, qword ptr [rsp + 48]
        movsd   xmm7, qword ptr [rsp + 16]
        addsd   xmm7, xmm10
        movsd   xmm10, qword ptr [rsp + 24]
        addsd   xmm10, xmm7
        movsd   xmm7, qword ptr [rsp + 32]
        addsd   xmm7, xmm10
        movsd   xmm10, qword ptr [rsp + 40]
        addsd   xmm10, xmm7
        movsd   xmm7, qword ptr [rsp + 56]
        addsd   xmm7, xmm10
        addsd   xmm8, xmm7
        addsd   xmm9, xmm8
        addsd   xmm6, xmm9
        addsd   xmm5, xmm6
        addsd   xmm4, xmm5
        addsd   xmm3, xmm4
        addsd   xmm2, xmm3
        addsd   xmm1, xmm2
        movapd  xmm2, xmm1
        movsd   xmm1, qword ptr [rsp + 120]
        addsd   xmm1, xmm2
        addsd   xmm0, xmm1
        addsd   xmm15, xmm0
        addsd   xmm11, xmm15
        movsd   xmm1, qword ptr [rsp + 136]
        addsd   xmm1, xmm11
        addsd   xmm14, xmm1
        addsd   xmm12, xmm14
        addsd   xmm13, xmm12
        movsd   xmm0, qword ptr [rsp + 64]
        addsd   xmm0, xmm13
        movsd   xmm1, qword ptr [rsp + 72]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp + 80]
        addsd   xmm0, xmm1
        movsd   xmm1, qword ptr [rsp + 88]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp + 96]
        addsd   xmm0, xmm1
        movsd   xmm1, qword ptr [rsp + 104]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp + 112]
        addsd   xmm0, xmm1
        movsd   xmm1, qword ptr [rsp + 128]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp + 144]
        addsd   xmm0, xmm1
.LBB5_4:
        movaps  xmm6, xmmword ptr [rsp + 176]
        movaps  xmm7, xmmword ptr [rsp + 192]
        movaps  xmm8, xmmword ptr [rsp + 208]
        movaps  xmm9, xmmword ptr [rsp + 224]
        movaps  xmm10, xmmword ptr [rsp + 240]
        movaps  xmm11, xmmword ptr [rsp + 256]
        movaps  xmm12, xmmword ptr [rsp + 272]
        movaps  xmm13, xmmword ptr [rsp + 288]
        movaps  xmm14, xmmword ptr [rsp + 304]
        movaps  xmm15, xmmword ptr [rsp + 320]
        add     rsp, 344
        ret

Standard error:
clang++: [0;1;35mwarning: [0m[1margument unused during compilation: '--gcc-toolchain=/opt/compiler-explorer/gcc-13.2.0' [-Wunused-command-line-argument][0m
