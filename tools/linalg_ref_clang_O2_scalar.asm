# Compilation provided by Compiler Explorer at https://godbolt.org/
.LCPI0_0:
        .quad   0x3fe0000000000000
.LCPI0_1:
        .quad   0x3fe051eb851eb852
.LCPI0_2:
        .quad   0x3fe0a3d70a3d70a4
.LCPI0_3:
        .quad   0x3fe0f5c28f5c28f6
.LCPI0_4:
        .quad   0x4000000000000000
kern4(int):
        test    edi, edi
        jle     .LBB0_1
        cmp     edi, 1
        jne     .LBB0_9
        xorpd   xmm4, xmm4
        xorpd   xmm5, xmm5
        xorpd   xmm8, xmm8
        xorpd   xmm7, xmm7
        xorpd   xmm6, xmm6
        test    dil, 1
        jne     .LBB0_6
        jmp     .LBB0_7
.LBB0_1:
        xorps   xmm0, xmm0
        ret
.LBB0_9:
        mov     eax, edi
        and     eax, -2
        xor     ecx, ecx
        xorpd   xmm0, xmm0
        movsd   xmm4, qword ptr [rip + .LCPI0_0]
        movsd   xmm5, qword ptr [rip + .LCPI0_1]
        movsd   xmm6, qword ptr [rip + .LCPI0_2]
        movsd   xmm7, qword ptr [rip + .LCPI0_3]
        movsd   xmm8, qword ptr [rip + .LCPI0_4]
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
        lea     edx, [rcx + 1]
        xorps   xmm10, xmm10
        cvtsi2sd        xmm10, edx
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
        add     ecx, 2
        cmp     eax, ecx
        jne     .LBB0_10
        xorps   xmm5, xmm5
        cvtsi2sd        xmm5, ecx
        movsd   xmm4, qword ptr [rip + .LCPI0_0]
        mulsd   xmm4, xmm0
        movsd   xmm6, qword ptr [rip + .LCPI0_1]
        mulsd   xmm6, xmm3
        movsd   xmm7, qword ptr [rip + .LCPI0_2]
        mulsd   xmm7, xmm2
        movsd   xmm8, qword ptr [rip + .LCPI0_3]
        mulsd   xmm8, xmm1
        test    dil, 1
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
        ret

.LCPI1_0:
        .quad   0x3fe0000000000000
.LCPI1_1:
        .quad   0x3fe051eb851eb852
.LCPI1_2:
        .quad   0x3fe0a3d70a3d70a4
.LCPI1_3:
        .quad   0x3fe0f5c28f5c28f6
.LCPI1_4:
        .quad   0x3fe147ae147ae148
.LCPI1_5:
        .quad   0x3fe199999999999a
.LCPI1_6:
        .quad   0x3fe1eb851eb851ec
.LCPI1_7:
        .quad   0x3fe23d70a3d70a3d
.LCPI1_8:
        .quad   0x3ff0000000000000
kern8(int):
        test    edi, edi
        jle     .LBB1_1
        xorpd   xmm1, xmm1
        movsd   xmm6, qword ptr [rip + .LCPI1_2]
        movsd   xmm7, qword ptr [rip + .LCPI1_3]
        movsd   xmm8, qword ptr [rip + .LCPI1_4]
        movsd   xmm10, qword ptr [rip + .LCPI1_5]
        movsd   xmm11, qword ptr [rip + .LCPI1_6]
        movsd   xmm12, qword ptr [rip + .LCPI1_7]
        movsd   xmm14, qword ptr [rip + .LCPI1_8]
        xorpd   xmm3, xmm3
        xorpd   xmm0, xmm0
        xorpd   xmm2, xmm2
        xorpd   xmm5, xmm5
        xorpd   xmm9, xmm9
        xorpd   xmm13, xmm13
        xorpd   xmm15, xmm15
        xorpd   xmm4, xmm4
.LBB1_5:
        mulsd   xmm1, qword ptr [rip + .LCPI1_0]
        addsd   xmm1, xmm3
        mulsd   xmm4, qword ptr [rip + .LCPI1_1]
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
        dec     edi
        jne     .LBB1_5
        addsd   xmm4, xmm1
        addsd   xmm15, xmm4
        addsd   xmm13, xmm15
        addsd   xmm9, xmm13
        addsd   xmm5, xmm9
        addsd   xmm2, xmm5
        addsd   xmm0, xmm2
        ret
.LBB1_1:
        xorps   xmm0, xmm0
        ret

.LCPI2_0:
        .quad   0x3fe0000000000000
.LCPI2_1:
        .quad   0x3fe051eb851eb852
.LCPI2_2:
        .quad   0x3fe0a3d70a3d70a4
.LCPI2_3:
        .quad   0x3fe0f5c28f5c28f6
.LCPI2_4:
        .quad   0x3fe147ae147ae148
.LCPI2_5:
        .quad   0x3fe199999999999a
.LCPI2_6:
        .quad   0x3fe1eb851eb851ec
.LCPI2_7:
        .quad   0x3fe23d70a3d70a3d
.LCPI2_8:
        .quad   0x3fe28f5c28f5c28f
.LCPI2_9:
        .quad   0x3fe2e147ae147ae1
.LCPI2_10:
        .quad   0x3fe3333333333333
.LCPI2_11:
        .quad   0x3fe3851eb851eb85
.LCPI2_12:
        .quad   0x3ff0000000000000
kern12(int):
        test    edi, edi
        jle     .LBB2_1
        xorpd   xmm2, xmm2
        movsd   xmm7, qword ptr [rip + .LCPI2_10]
        movsd   xmm8, qword ptr [rip + .LCPI2_11]
        movsd   xmm10, qword ptr [rip + .LCPI2_12]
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
        mulsd   xmm2, qword ptr [rip + .LCPI2_0]
        addsd   xmm2, xmm12
        mulsd   xmm4, qword ptr [rip + .LCPI2_1]
        addsd   xmm4, xmm12
        mulsd   xmm15, qword ptr [rip + .LCPI2_2]
        addsd   xmm15, xmm12
        mulsd   xmm14, qword ptr [rip + .LCPI2_3]
        addsd   xmm14, xmm12
        mulsd   xmm11, qword ptr [rip + .LCPI2_4]
        addsd   xmm11, xmm12
        mulsd   xmm6, qword ptr [rip + .LCPI2_5]
        addsd   xmm6, xmm12
        mulsd   xmm13, qword ptr [rip + .LCPI2_6]
        addsd   xmm13, xmm12
        mulsd   xmm9, qword ptr [rip + .LCPI2_7]
        addsd   xmm9, xmm12
        mulsd   xmm5, qword ptr [rip + .LCPI2_8]
        addsd   xmm5, xmm12
        mulsd   xmm3, qword ptr [rip + .LCPI2_9]
        addsd   xmm3, xmm12
        mulsd   xmm1, xmm7
        addsd   xmm1, xmm12
        mulsd   xmm0, xmm8
        addsd   xmm0, xmm12
        addsd   xmm12, xmm10
        dec     edi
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
        ret
.LBB2_1:
        xorps   xmm0, xmm0
        ret

.LCPI3_0:
        .quad   0x3fe0000000000000
.LCPI3_1:
        .quad   0x3fe051eb851eb852
.LCPI3_2:
        .quad   0x3fe0a3d70a3d70a4
.LCPI3_3:
        .quad   0x3fe0f5c28f5c28f6
.LCPI3_4:
        .quad   0x3fe147ae147ae148
.LCPI3_5:
        .quad   0x3fe199999999999a
.LCPI3_6:
        .quad   0x3fe1eb851eb851ec
.LCPI3_7:
        .quad   0x3fe23d70a3d70a3d
.LCPI3_8:
        .quad   0x3fe28f5c28f5c28f
.LCPI3_9:
        .quad   0x3fe2e147ae147ae1
.LCPI3_10:
        .quad   0x3fe3333333333333
.LCPI3_11:
        .quad   0x3fe3851eb851eb85
.LCPI3_12:
        .quad   0x3fe3d70a3d70a3d7
.LCPI3_13:
        .quad   0x3fe428f5c28f5c29
.LCPI3_14:
        .quad   0x3fe47ae147ae147b
.LCPI3_15:
        .quad   0x3fe4cccccccccccd
.LCPI3_16:
        .quad   0x3ff0000000000000
kern16(int):
        test    edi, edi
        jle     .LBB3_1
        xorpd   xmm3, xmm3
        xorpd   xmm15, xmm15
        xorpd   xmm0, xmm0
        movsd   qword ptr [rsp - 16], xmm0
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
        mulsd   xmm3, qword ptr [rip + .LCPI3_0]
        addsd   xmm3, xmm15
        mulsd   xmm1, qword ptr [rip + .LCPI3_1]
        addsd   xmm1, xmm15
        mulsd   xmm11, qword ptr [rip + .LCPI3_2]
        addsd   xmm11, xmm15
        mulsd   xmm10, qword ptr [rip + .LCPI3_3]
        addsd   xmm10, xmm15
        mulsd   xmm6, qword ptr [rip + .LCPI3_4]
        addsd   xmm6, xmm15
        mulsd   xmm14, qword ptr [rip + .LCPI3_5]
        addsd   xmm14, xmm15
        mulsd   xmm8, qword ptr [rip + .LCPI3_6]
        addsd   xmm8, xmm15
        mulsd   xmm12, qword ptr [rip + .LCPI3_7]
        addsd   xmm12, xmm15
        mulsd   xmm7, qword ptr [rip + .LCPI3_8]
        addsd   xmm7, xmm15
        mulsd   xmm13, qword ptr [rip + .LCPI3_9]
        addsd   xmm13, xmm15
        mulsd   xmm9, qword ptr [rip + .LCPI3_10]
        addsd   xmm9, xmm15
        mulsd   xmm5, qword ptr [rip + .LCPI3_11]
        addsd   xmm5, xmm15
        mulsd   xmm4, qword ptr [rip + .LCPI3_12]
        addsd   xmm4, xmm15
        mulsd   xmm2, qword ptr [rip + .LCPI3_13]
        addsd   xmm2, xmm15
        mulsd   xmm0, qword ptr [rip + .LCPI3_14]
        addsd   xmm0, xmm15
        movsd   qword ptr [rsp - 8], xmm0
        movsd   xmm0, qword ptr [rsp - 16]
        mulsd   xmm0, qword ptr [rip + .LCPI3_15]
        addsd   xmm0, xmm15
        movsd   qword ptr [rsp - 16], xmm0
        movsd   xmm0, qword ptr [rsp - 8]
        addsd   xmm15, qword ptr [rip + .LCPI3_16]
        dec     edi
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
        movsd   xmm1, qword ptr [rsp - 16]
        addsd   xmm1, xmm0
        movapd  xmm0, xmm1
        ret
.LBB3_1:
        xorps   xmm0, xmm0
        ret

.LCPI4_0:
        .quad   0x3fe0000000000000
.LCPI4_1:
        .quad   0x3fe051eb851eb852
.LCPI4_2:
        .quad   0x3fe0a3d70a3d70a4
.LCPI4_3:
        .quad   0x3fe0f5c28f5c28f6
.LCPI4_4:
        .quad   0x3fe147ae147ae148
.LCPI4_5:
        .quad   0x3fe199999999999a
.LCPI4_6:
        .quad   0x3fe1eb851eb851ec
.LCPI4_7:
        .quad   0x3fe23d70a3d70a3d
.LCPI4_8:
        .quad   0x3fe28f5c28f5c28f
.LCPI4_9:
        .quad   0x3fe2e147ae147ae1
.LCPI4_10:
        .quad   0x3fe3333333333333
.LCPI4_11:
        .quad   0x3fe3851eb851eb85
.LCPI4_12:
        .quad   0x3fe3d70a3d70a3d7
.LCPI4_13:
        .quad   0x3fe428f5c28f5c29
.LCPI4_14:
        .quad   0x3fe47ae147ae147b
.LCPI4_15:
        .quad   0x3fe4cccccccccccd
.LCPI4_16:
        .quad   0x3fe51eb851eb851f
.LCPI4_17:
        .quad   0x3fe570a3d70a3d71
.LCPI4_18:
        .quad   0x3fe5c28f5c28f5c3
.LCPI4_19:
        .quad   0x3fe6147ae147ae14
.LCPI4_20:
        .quad   0x3fe6666666666666
.LCPI4_21:
        .quad   0x3fe6b851eb851eb8
.LCPI4_22:
        .quad   0x3fe70a3d70a3d70a
.LCPI4_23:
        .quad   0x3fe75c28f5c28f5c
.LCPI4_24:
        .quad   0x3ff0000000000000
kern24(int):
        test    edi, edi
        jle     .LBB4_1
        xorpd   xmm12, xmm12
        xorpd   xmm0, xmm0
        xorpd   xmm1, xmm1
        movsd   qword ptr [rsp - 56], xmm1
        movsd   qword ptr [rsp - 88], xmm1
        movsd   qword ptr [rsp - 104], xmm1
        movsd   qword ptr [rsp - 120], xmm1
        xorpd   xmm14, xmm14
        xorpd   xmm8, xmm8
        xorpd   xmm11, xmm11
        movsd   qword ptr [rsp - 64], xmm1
        xorpd   xmm2, xmm2
        xorpd   xmm3, xmm3
        xorpd   xmm4, xmm4
        xorpd   xmm5, xmm5
        xorpd   xmm6, xmm6
        movsd   qword ptr [rsp - 72], xmm6
        xorpd   xmm7, xmm7
        xorpd   xmm9, xmm9
        xorpd   xmm13, xmm13
        movsd   qword ptr [rsp - 80], xmm13
        xorpd   xmm10, xmm10
        movsd   qword ptr [rsp - 96], xmm10
        xorpd   xmm15, xmm15
        movsd   qword ptr [rsp - 112], xmm15
.LBB4_5:
        mulsd   xmm12, qword ptr [rip + .LCPI4_0]
        addsd   xmm12, xmm0
        mulsd   xmm15, qword ptr [rip + .LCPI4_1]
        addsd   xmm15, xmm0
        movsd   qword ptr [rsp - 48], xmm15
        movsd   xmm15, qword ptr [rsp - 112]
        mulsd   xmm15, qword ptr [rip + .LCPI4_2]
        addsd   xmm15, xmm0
        movsd   qword ptr [rsp - 112], xmm15
        movsd   xmm15, qword ptr [rsp - 48]
        mulsd   xmm10, qword ptr [rip + .LCPI4_3]
        addsd   xmm10, xmm0
        movsd   qword ptr [rsp - 40], xmm10
        movsd   xmm10, qword ptr [rsp - 96]
        mulsd   xmm10, qword ptr [rip + .LCPI4_4]
        addsd   xmm10, xmm0
        movsd   qword ptr [rsp - 96], xmm10
        mulsd   xmm13, qword ptr [rip + .LCPI4_5]
        addsd   xmm13, xmm0
        movsd   qword ptr [rsp - 32], xmm13
        movsd   xmm13, qword ptr [rsp - 80]
        mulsd   xmm13, qword ptr [rip + .LCPI4_6]
        addsd   xmm13, xmm0
        movsd   qword ptr [rsp - 80], xmm13
        mulsd   xmm9, qword ptr [rip + .LCPI4_7]
        addsd   xmm9, xmm0
        movsd   qword ptr [rsp - 24], xmm9
        mulsd   xmm7, qword ptr [rip + .LCPI4_8]
        addsd   xmm7, xmm0
        mulsd   xmm6, qword ptr [rip + .LCPI4_9]
        addsd   xmm6, xmm0
        movapd  xmm9, xmm7
        movapd  xmm7, xmm6
        movsd   xmm6, qword ptr [rsp - 72]
        mulsd   xmm6, qword ptr [rip + .LCPI4_10]
        addsd   xmm6, xmm0
        movsd   qword ptr [rsp - 72], xmm6
        movapd  xmm6, xmm7
        movapd  xmm7, xmm9
        movsd   xmm9, qword ptr [rsp - 24]
        mulsd   xmm5, qword ptr [rip + .LCPI4_11]
        addsd   xmm5, xmm0
        movsd   qword ptr [rsp - 16], xmm5
        mulsd   xmm4, qword ptr [rip + .LCPI4_12]
        addsd   xmm4, xmm0
        mulsd   xmm3, qword ptr [rip + .LCPI4_13]
        addsd   xmm3, xmm0
        mulsd   xmm2, qword ptr [rip + .LCPI4_14]
        addsd   xmm2, xmm0
        mulsd   xmm1, qword ptr [rip + .LCPI4_15]
        addsd   xmm1, xmm0
        movapd  xmm5, xmm4
        movapd  xmm4, xmm3
        movapd  xmm3, xmm2
        movapd  xmm2, xmm1
        movsd   xmm1, qword ptr [rsp - 64]
        mulsd   xmm1, qword ptr [rip + .LCPI4_16]
        addsd   xmm1, xmm0
        movsd   qword ptr [rsp - 64], xmm1
        movapd  xmm1, xmm2
        movapd  xmm2, xmm3
        movapd  xmm3, xmm4
        movapd  xmm4, xmm5
        movsd   xmm5, qword ptr [rsp - 16]
        mulsd   xmm11, qword ptr [rip + .LCPI4_17]
        addsd   xmm11, xmm0
        movsd   qword ptr [rsp - 8], xmm11
        mulsd   xmm8, qword ptr [rip + .LCPI4_18]
        addsd   xmm8, xmm0
        mulsd   xmm14, qword ptr [rip + .LCPI4_19]
        addsd   xmm14, xmm0
        movsd   xmm10, qword ptr [rsp - 120]
        mulsd   xmm10, qword ptr [rip + .LCPI4_20]
        addsd   xmm10, xmm0
        movsd   qword ptr [rsp - 120], xmm10
        movsd   xmm10, qword ptr [rsp - 104]
        mulsd   xmm10, qword ptr [rip + .LCPI4_21]
        addsd   xmm10, xmm0
        movsd   qword ptr [rsp - 104], xmm10
        movsd   xmm10, qword ptr [rsp - 40]
        movsd   xmm11, qword ptr [rsp - 88]
        mulsd   xmm11, qword ptr [rip + .LCPI4_22]
        addsd   xmm11, xmm0
        movsd   qword ptr [rsp - 88], xmm11
        movapd  xmm11, xmm12
        movapd  xmm12, xmm8
        movapd  xmm8, xmm14
        movsd   xmm13, qword ptr [rsp - 56]
        mulsd   xmm13, qword ptr [rip + .LCPI4_23]
        addsd   xmm13, xmm0
        movsd   qword ptr [rsp - 56], xmm13
        movsd   xmm13, qword ptr [rsp - 32]
        movapd  xmm8, xmm12
        movapd  xmm12, xmm11
        movsd   xmm11, qword ptr [rsp - 8]
        addsd   xmm0, qword ptr [rip + .LCPI4_24]
        dec     edi
        jne     .LBB4_5
        addsd   xmm15, xmm12
        movsd   xmm0, qword ptr [rsp - 112]
        addsd   xmm0, xmm15
        addsd   xmm10, xmm0
        movsd   xmm0, qword ptr [rsp - 96]
        addsd   xmm0, xmm10
        addsd   xmm13, xmm0
        movsd   xmm0, qword ptr [rsp - 80]
        addsd   xmm0, xmm13
        addsd   xmm9, xmm0
        addsd   xmm7, xmm9
        addsd   xmm6, xmm7
        movsd   xmm0, qword ptr [rsp - 72]
        addsd   xmm0, xmm6
        addsd   xmm5, xmm0
        addsd   xmm4, xmm5
        addsd   xmm3, xmm4
        addsd   xmm2, xmm3
        addsd   xmm1, xmm2
        movsd   xmm0, qword ptr [rsp - 64]
        addsd   xmm0, xmm1
        addsd   xmm11, xmm0
        addsd   xmm8, xmm11
        addsd   xmm14, xmm8
        movsd   xmm1, qword ptr [rsp - 120]
        addsd   xmm1, xmm14
        movsd   xmm0, qword ptr [rsp - 104]
        addsd   xmm0, xmm1
        movsd   xmm1, qword ptr [rsp - 88]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp - 56]
        addsd   xmm0, xmm1
        ret
.LBB4_1:
        xorps   xmm0, xmm0
        ret

.LCPI5_0:
        .quad   0x3fe0000000000000
.LCPI5_1:
        .quad   0x3fe051eb851eb852
.LCPI5_2:
        .quad   0x3fe0a3d70a3d70a4
.LCPI5_3:
        .quad   0x3fe0f5c28f5c28f6
.LCPI5_4:
        .quad   0x3fe147ae147ae148
.LCPI5_5:
        .quad   0x3fe199999999999a
.LCPI5_6:
        .quad   0x3fe1eb851eb851ec
.LCPI5_7:
        .quad   0x3fe23d70a3d70a3d
.LCPI5_8:
        .quad   0x3fe28f5c28f5c28f
.LCPI5_9:
        .quad   0x3fe2e147ae147ae1
.LCPI5_10:
        .quad   0x3fe3333333333333
.LCPI5_11:
        .quad   0x3fe3851eb851eb85
.LCPI5_12:
        .quad   0x3fe3d70a3d70a3d7
.LCPI5_13:
        .quad   0x3fe428f5c28f5c29
.LCPI5_14:
        .quad   0x3fe47ae147ae147b
.LCPI5_15:
        .quad   0x3fe4cccccccccccd
.LCPI5_16:
        .quad   0x3fe51eb851eb851f
.LCPI5_17:
        .quad   0x3fe570a3d70a3d71
.LCPI5_18:
        .quad   0x3fe5c28f5c28f5c3
.LCPI5_19:
        .quad   0x3fe6147ae147ae14
.LCPI5_20:
        .quad   0x3fe6666666666666
.LCPI5_21:
        .quad   0x3fe6b851eb851eb8
.LCPI5_22:
        .quad   0x3fe70a3d70a3d70a
.LCPI5_23:
        .quad   0x3fe75c28f5c28f5c
.LCPI5_24:
        .quad   0x3fe7ae147ae147ae
.LCPI5_25:
        .quad   0x3fe8000000000000
.LCPI5_26:
        .quad   0x3fe851eb851eb852
.LCPI5_27:
        .quad   0x3fe8a3d70a3d70a4
.LCPI5_28:
        .quad   0x3fe8f5c28f5c28f6
.LCPI5_29:
        .quad   0x3fe947ae147ae148
.LCPI5_30:
        .quad   0x3fe999999999999a
.LCPI5_31:
        .quad   0x3fe9eb851eb851ec
.LCPI5_32:
        .quad   0x3ff0000000000000
kern32(int):
        test    edi, edi
        jle     .LBB5_1
        sub     rsp, 40
        xorpd   xmm0, xmm0
        movsd   qword ptr [rsp - 88], xmm0
        xorpd   xmm7, xmm7
        movsd   qword ptr [rsp + 8], xmm0
        movsd   qword ptr [rsp - 8], xmm0
        movsd   qword ptr [rsp - 24], xmm0
        movsd   qword ptr [rsp - 32], xmm0
        movsd   qword ptr [rsp - 40], xmm0
        movsd   qword ptr [rsp - 48], xmm0
        movsd   qword ptr [rsp - 56], xmm0
        movsd   qword ptr [rsp - 64], xmm0
        movsd   qword ptr [rsp - 72], xmm0
        xorpd   xmm13, xmm13
        xorpd   xmm12, xmm12
        xorpd   xmm14, xmm14
        xorpd   xmm1, xmm1
        movsd   qword ptr [rsp], xmm1
        xorpd   xmm11, xmm11
        xorpd   xmm15, xmm15
        movsd   qword ptr [rsp - 16], xmm1
        xorpd   xmm2, xmm2
        xorpd   xmm3, xmm3
        xorpd   xmm4, xmm4
        xorpd   xmm5, xmm5
        xorpd   xmm6, xmm6
        xorpd   xmm9, xmm9
        xorpd   xmm8, xmm8
        xorpd   xmm10, xmm10
        movsd   qword ptr [rsp - 80], xmm10
        movsd   qword ptr [rsp - 96], xmm10
        movsd   qword ptr [rsp - 104], xmm10
        movsd   qword ptr [rsp - 112], xmm10
        movsd   qword ptr [rsp - 120], xmm10
        movsd   qword ptr [rsp - 128], xmm10
.LBB5_5:
        movsd   xmm10, qword ptr [rsp - 88]
        mulsd   xmm10, qword ptr [rip + .LCPI5_0]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp - 88], xmm10
        movsd   xmm10, qword ptr [rsp - 128]
        mulsd   xmm10, qword ptr [rip + .LCPI5_1]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp - 128], xmm10
        movsd   xmm10, qword ptr [rsp - 120]
        mulsd   xmm10, qword ptr [rip + .LCPI5_2]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp - 120], xmm10
        movsd   xmm10, qword ptr [rsp - 112]
        mulsd   xmm10, qword ptr [rip + .LCPI5_3]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp - 112], xmm10
        movsd   xmm10, qword ptr [rsp - 104]
        mulsd   xmm10, qword ptr [rip + .LCPI5_4]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp - 104], xmm10
        movsd   xmm10, qword ptr [rsp - 96]
        mulsd   xmm10, qword ptr [rip + .LCPI5_5]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp - 96], xmm10
        movsd   xmm10, qword ptr [rsp - 80]
        mulsd   xmm10, qword ptr [rip + .LCPI5_6]
        addsd   xmm10, xmm7
        movsd   qword ptr [rsp - 80], xmm10
        mulsd   xmm8, qword ptr [rip + .LCPI5_7]
        addsd   xmm8, xmm7
        movsd   qword ptr [rsp + 16], xmm8
        mulsd   xmm9, qword ptr [rip + .LCPI5_8]
        addsd   xmm9, xmm7
        mulsd   xmm6, qword ptr [rip + .LCPI5_9]
        addsd   xmm6, xmm7
        mulsd   xmm5, qword ptr [rip + .LCPI5_10]
        addsd   xmm5, xmm7
        mulsd   xmm4, qword ptr [rip + .LCPI5_11]
        addsd   xmm4, xmm7
        mulsd   xmm3, qword ptr [rip + .LCPI5_12]
        addsd   xmm3, xmm7
        mulsd   xmm2, qword ptr [rip + .LCPI5_13]
        addsd   xmm2, xmm7
        mulsd   xmm1, qword ptr [rip + .LCPI5_14]
        addsd   xmm1, xmm7
        movapd  xmm8, xmm9
        movapd  xmm9, xmm6
        movapd  xmm6, xmm5
        movapd  xmm5, xmm4
        movapd  xmm4, xmm3
        movapd  xmm3, xmm2
        movapd  xmm2, xmm1
        movsd   xmm1, qword ptr [rsp - 16]
        mulsd   xmm1, qword ptr [rip + .LCPI5_15]
        addsd   xmm1, xmm7
        movsd   qword ptr [rsp - 16], xmm1
        movapd  xmm1, xmm2
        movapd  xmm2, xmm3
        movapd  xmm3, xmm4
        movapd  xmm4, xmm5
        movapd  xmm5, xmm6
        movapd  xmm6, xmm9
        movapd  xmm9, xmm8
        movsd   xmm8, qword ptr [rsp + 16]
        mulsd   xmm0, qword ptr [rip + .LCPI5_16]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 24], xmm0
        mulsd   xmm15, qword ptr [rip + .LCPI5_17]
        addsd   xmm15, xmm7
        mulsd   xmm11, qword ptr [rip + .LCPI5_18]
        addsd   xmm11, xmm7
        movapd  xmm0, xmm15
        movapd  xmm15, xmm11
        movsd   xmm11, qword ptr [rsp]
        mulsd   xmm11, qword ptr [rip + .LCPI5_19]
        addsd   xmm11, xmm7
        movsd   qword ptr [rsp], xmm11
        movapd  xmm11, xmm15
        movapd  xmm15, xmm0
        mulsd   xmm14, qword ptr [rip + .LCPI5_20]
        addsd   xmm14, xmm7
        movsd   qword ptr [rsp + 32], xmm14
        mulsd   xmm12, qword ptr [rip + .LCPI5_21]
        addsd   xmm12, xmm7
        mulsd   xmm13, qword ptr [rip + .LCPI5_22]
        addsd   xmm13, xmm7
        movsd   xmm0, qword ptr [rsp - 72]
        mulsd   xmm0, qword ptr [rip + .LCPI5_23]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp - 72], xmm0
        movsd   xmm0, qword ptr [rsp - 64]
        mulsd   xmm0, qword ptr [rip + .LCPI5_24]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp - 64], xmm0
        movsd   xmm0, qword ptr [rsp - 56]
        mulsd   xmm0, qword ptr [rip + .LCPI5_25]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp - 56], xmm0
        movsd   xmm0, qword ptr [rsp - 48]
        mulsd   xmm0, qword ptr [rip + .LCPI5_26]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp - 48], xmm0
        movsd   xmm0, qword ptr [rsp - 40]
        mulsd   xmm0, qword ptr [rip + .LCPI5_27]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp - 40], xmm0
        movsd   xmm0, qword ptr [rsp - 32]
        mulsd   xmm0, qword ptr [rip + .LCPI5_28]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp - 32], xmm0
        movsd   xmm0, qword ptr [rsp - 24]
        mulsd   xmm0, qword ptr [rip + .LCPI5_29]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp - 24], xmm0
        movsd   xmm0, qword ptr [rsp - 8]
        mulsd   xmm0, qword ptr [rip + .LCPI5_30]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp - 8], xmm0
        movapd  xmm14, xmm12
        movapd  xmm12, xmm13
        movsd   xmm0, qword ptr [rsp + 8]
        mulsd   xmm0, qword ptr [rip + .LCPI5_31]
        addsd   xmm0, xmm7
        movsd   qword ptr [rsp + 8], xmm0
        movsd   xmm0, qword ptr [rsp + 24]
        movapd  xmm12, xmm14
        movsd   xmm14, qword ptr [rsp + 32]
        addsd   xmm7, qword ptr [rip + .LCPI5_32]
        dec     edi
        jne     .LBB5_5
        movsd   xmm10, qword ptr [rsp - 128]
        addsd   xmm10, qword ptr [rsp - 88]
        movsd   xmm7, qword ptr [rsp - 120]
        addsd   xmm7, xmm10
        movsd   xmm10, qword ptr [rsp - 112]
        addsd   xmm10, xmm7
        movsd   xmm7, qword ptr [rsp - 104]
        addsd   xmm7, xmm10
        movsd   xmm10, qword ptr [rsp - 96]
        addsd   xmm10, xmm7
        movsd   xmm7, qword ptr [rsp - 80]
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
        movsd   xmm1, qword ptr [rsp - 16]
        addsd   xmm1, xmm2
        addsd   xmm0, xmm1
        addsd   xmm15, xmm0
        addsd   xmm11, xmm15
        movsd   xmm1, qword ptr [rsp]
        addsd   xmm1, xmm11
        addsd   xmm14, xmm1
        addsd   xmm12, xmm14
        addsd   xmm13, xmm12
        movsd   xmm0, qword ptr [rsp - 72]
        addsd   xmm0, xmm13
        movsd   xmm1, qword ptr [rsp - 64]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp - 56]
        addsd   xmm0, xmm1
        movsd   xmm1, qword ptr [rsp - 48]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp - 40]
        addsd   xmm0, xmm1
        movsd   xmm1, qword ptr [rsp - 32]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp - 24]
        addsd   xmm0, xmm1
        movsd   xmm1, qword ptr [rsp - 8]
        addsd   xmm1, xmm0
        movsd   xmm0, qword ptr [rsp + 8]
        addsd   xmm0, xmm1
        add     rsp, 40
        ret
.LBB5_1:
        xorps   xmm0, xmm0
        ret

