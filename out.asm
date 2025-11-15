Iterations:        100
Instructions:      7900
Total Cycles:      3812
Total uOps:        8200

Dispatch Width:    6
uOps Per Cycle:    2.15
IPC:               2.07
Block RThroughput: 16.0


Instruction Info:
[1]: #uOps
[2]: Latency
[3]: RThroughput
[4]: MayLoad
[5]: MayStore
[6]: HasSideEffects (U)

[1]    [2]    [3]    [4]    [5]    [6]    Instructions:
 0      1     0.00                        subq	$88, %rsp
 2      12    0.50           *            vmovaps	%xmm10, 64(%rsp)
 2      12    0.50           *            vmovaps	%xmm9, 48(%rsp)
 2      12    0.50           *            vmovaps	%xmm8, 32(%rsp)
 2      12    0.50           *            vmovaps	%xmm7, 16(%rsp)
 2      12    0.50           *            vmovaps	%xmm6, (%rsp)
 1      3     1.00                        vmovd	%r9d, %xmm0
 1      3     1.00                        vpbroadcastd	%xmm0, %ymm0
 1      8     0.33    *                   vmovdqa	224(%rcx), %ymm1
 1      8     0.33    *                   vmovdqa	__ymm@801d801c801980188015801480118010800d800c800980088005800480018000(%rip), %ymm3
 1      1     0.50                        vpshufb	%ymm3, %ymm1, %ymm1
 1      1     0.50                        shll	$16, %r8d
 1      2     0.20                        orl	%r8d, %edx
 1      3     1.00                        vmovd	%edx, %xmm2
 1      3     1.00                        vpbroadcastd	%xmm2, %ymm4
 1      1     0.33                        vpsubw	%ymm4, %ymm1, %ymm1
 1      5     0.50                        vpmaddwd	%ymm1, %ymm1, %ymm1
 1      8     0.33    *                   vmovdqa	192(%rcx), %ymm2
 1      1     0.50                        vpshufb	%ymm3, %ymm2, %ymm2
 1      1     0.33                        vpsubw	%ymm4, %ymm2, %ymm2
 1      5     0.50                        vpmaddwd	%ymm2, %ymm2, %ymm2
 1      8     0.33    *                   vmovdqa	160(%rcx), %ymm5
 1      1     0.50                        vpshufb	%ymm3, %ymm5, %ymm5
 1      1     0.33                        vpsubw	%ymm4, %ymm5, %ymm5
 1      5     0.50                        vpmaddwd	%ymm5, %ymm5, %ymm5
 1      8     0.33    *                   vmovdqa	128(%rcx), %ymm6
 1      1     0.50                        vpshufb	%ymm3, %ymm6, %ymm6
 1      1     0.33                        vpsubw	%ymm4, %ymm6, %ymm6
 1      5     0.50                        vpmaddwd	%ymm6, %ymm6, %ymm6
 1      8     0.33    *                   vmovdqa	(%rcx), %ymm7
 1      8     0.33    *                   vmovdqa	32(%rcx), %ymm8
 1      8     0.33    *                   vmovdqa	64(%rcx), %ymm9
 1      8     0.33    *                   vmovdqa	96(%rcx), %ymm10
 1      1     0.50                        vpshufb	%ymm3, %ymm10, %ymm10
 1      1     0.33                        vpsubw	%ymm4, %ymm10, %ymm10
 1      5     0.50                        vpmaddwd	%ymm10, %ymm10, %ymm10
 1      1     0.50                        vpshufb	%ymm3, %ymm9, %ymm9
 1      1     0.33                        vpsubw	%ymm4, %ymm9, %ymm9
 1      5     0.50                        vpmaddwd	%ymm9, %ymm9, %ymm9
 1      1     0.50                        vpshufb	%ymm3, %ymm8, %ymm8
 1      1     0.33                        vpsubw	%ymm4, %ymm8, %ymm8
 1      5     0.50                        vpmaddwd	%ymm8, %ymm8, %ymm8
 1      1     0.50                        vpshufb	%ymm3, %ymm7, %ymm3
 1      1     0.33                        vpsubw	%ymm4, %ymm3, %ymm3
 1      5     0.50                        vpmaddwd	%ymm3, %ymm3, %ymm3
 1      1     0.50                        vpcmpgtd	%ymm0, %ymm3, %ymm3
 1      1     0.50                        vpcmpgtd	%ymm0, %ymm8, %ymm4
 1      3     1.00                        vpackssdw	%ymm4, %ymm3, %ymm3
 1      1     0.50                        vpcmpgtd	%ymm0, %ymm9, %ymm4
 1      1     0.50                        vpcmpgtd	%ymm0, %ymm10, %ymm7
 1      3     1.00                        vpackssdw	%ymm7, %ymm4, %ymm4
 1      3     1.00                        vpermq	$216, %ymm4, %ymm4
 1      3     1.00                        vpermq	$216, %ymm3, %ymm3
 1      3     1.00                        vpacksswb	%ymm4, %ymm3, %ymm3
 1      3     1.00                        vpermq	$216, %ymm3, %ymm3
 1      1     0.50                        vpcmpgtd	%ymm0, %ymm6, %ymm4
 1      1     0.50                        vpcmpgtd	%ymm0, %ymm5, %ymm5
 1      3     1.00                        vpackssdw	%ymm5, %ymm4, %ymm4
 1      1     0.50                        vpcmpgtd	%ymm0, %ymm2, %ymm2
 1      1     0.50                        vpcmpgtd	%ymm0, %ymm1, %ymm0
 1      3     1.00                        vpackssdw	%ymm0, %ymm2, %ymm0
 1      3     1.00                        vpermq	$216, %ymm0, %ymm0
 1      1     0.33                        vxorps	%xmm1, %xmm1, %xmm1
 1      3     1.00                        vpermq	$216, %ymm4, %ymm1
 1      3     1.00                        vpacksswb	%ymm0, %ymm1, %ymm0
 1      3     1.00                        vpermq	$216, %ymm0, %ymm0
 1      4     1.00                        vpmovmskb	%ymm3, %ecx
 1      4     1.00                        vpmovmskb	%ymm0, %eax
 1      1     0.50                        shlq	$32, %rax
 1      2     0.20                        orq	%rcx, %rax
 1      1     0.20                        notq	%rax
 1      7     0.33    *                   vmovaps	(%rsp), %xmm6
 1      7     0.33    *                   vmovaps	16(%rsp), %xmm7
 1      7     0.33    *                   vmovaps	32(%rsp), %xmm8
 1      7     0.33    *                   vmovaps	48(%rsp), %xmm9
 1      7     0.33    *                   vmovaps	64(%rsp), %xmm10
 0      1     0.00                        addq	$88, %rsp
 0      0     0.00                  U     vzeroupper
 2      7     0.50                  U     retq


Resources:
[0]   - ADLPPort00
[1]   - ADLPPort01
[2]   - ADLPPort02
[3]   - ADLPPort03
[4]   - ADLPPort04
[5]   - ADLPPort05
[6]   - ADLPPort06
[7]   - ADLPPort07
[8]   - ADLPPort08
[9]   - ADLPPort09
[10]  - ADLPPort10
[11]  - ADLPPort11
[12]  - ADLPPortInvalid


Resource pressure per iteration:
[0]    [1]    [2]    [3]    [4]    [5]    [6]    [7]    [8]    [9]    [10]   [11]   [12]   
13.98  13.97  5.00   5.00   2.50   24.03  3.00   2.50   2.50   2.50   5.00   2.02    -     

Resource pressure by instruction:
[0]    [1]    [2]    [3]    [4]    [5]    [6]    [7]    [8]    [9]    [10]   [11]   [12]   Instructions:
 -      -      -      -      -      -      -      -      -      -      -      -      -     subq	$88, %rsp
 -      -      -      -     0.50    -      -     0.50   0.50   0.50    -      -      -     vmovaps	%xmm10, 64(%rsp)
 -      -      -      -     0.50    -      -     0.50   0.50   0.50    -      -      -     vmovaps	%xmm9, 48(%rsp)
 -      -      -      -     0.50    -      -     0.50   0.50   0.50    -      -      -     vmovaps	%xmm8, 32(%rsp)
 -      -      -      -     0.50    -      -     0.50   0.50   0.50    -      -      -     vmovaps	%xmm7, 16(%rsp)
 -      -      -      -     0.50    -      -     0.50   0.50   0.50    -      -      -     vmovaps	%xmm6, (%rsp)
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vmovd	%r9d, %xmm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpbroadcastd	%xmm0, %ymm0
 -      -     0.01   0.01    -      -      -      -      -      -     0.98    -      -     vmovdqa	224(%rcx), %ymm1
 -      -     0.96   0.03    -      -      -      -      -      -     0.01    -      -     vmovdqa	__ymm@801d801c801980188015801480118010800d800c800980088005800480018000(%rip), %ymm3
 -     1.00    -      -      -      -      -      -      -      -      -      -      -     vpshufb	%ymm3, %ymm1, %ymm1
 -      -      -      -      -      -     1.00    -      -      -      -      -      -     shll	$16, %r8d
 -      -      -      -      -      -      -      -      -      -      -     1.00    -     orl	%r8d, %edx
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vmovd	%edx, %xmm2
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpbroadcastd	%xmm2, %ymm4
0.97   0.03    -      -      -      -      -      -      -      -      -      -      -     vpsubw	%ymm4, %ymm1, %ymm1
0.97   0.03    -      -      -      -      -      -      -      -      -      -      -     vpmaddwd	%ymm1, %ymm1, %ymm1
 -      -     0.02   0.97    -      -      -      -      -      -     0.01    -      -     vmovdqa	192(%rcx), %ymm2
 -     0.01    -      -      -     0.99    -      -      -      -      -      -      -     vpshufb	%ymm3, %ymm2, %ymm2
0.03   0.96    -      -      -     0.01    -      -      -      -      -      -      -     vpsubw	%ymm4, %ymm2, %ymm2
0.04   0.96    -      -      -      -      -      -      -      -      -      -      -     vpmaddwd	%ymm2, %ymm2, %ymm2
 -      -     0.97   0.01    -      -      -      -      -      -     0.02    -      -     vmovdqa	160(%rcx), %ymm5
 -     0.01    -      -      -     0.99    -      -      -      -      -      -      -     vpshufb	%ymm3, %ymm5, %ymm5
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpsubw	%ymm4, %ymm5, %ymm5
0.97   0.03    -      -      -      -      -      -      -      -      -      -      -     vpmaddwd	%ymm5, %ymm5, %ymm5
 -      -     0.01   0.02    -      -      -      -      -      -     0.97    -      -     vmovdqa	128(%rcx), %ymm6
 -     0.97    -      -      -     0.03    -      -      -      -      -      -      -     vpshufb	%ymm3, %ymm6, %ymm6
0.03   0.96    -      -      -     0.01    -      -      -      -      -      -      -     vpsubw	%ymm4, %ymm6, %ymm6
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmaddwd	%ymm6, %ymm6, %ymm6
 -      -     0.02   0.97    -      -      -      -      -      -     0.01    -      -     vmovdqa	(%rcx), %ymm7
 -      -     0.97   0.01    -      -      -      -      -      -     0.02    -      -     vmovdqa	32(%rcx), %ymm8
 -      -     0.01   0.02    -      -      -      -      -      -     0.97    -      -     vmovdqa	64(%rcx), %ymm9
 -      -     0.02   0.97    -      -      -      -      -      -     0.01    -      -     vmovdqa	96(%rcx), %ymm10
 -     0.04    -      -      -     0.96    -      -      -      -      -      -      -     vpshufb	%ymm3, %ymm10, %ymm10
0.96   0.03    -      -      -     0.01    -      -      -      -      -      -      -     vpsubw	%ymm4, %ymm10, %ymm10
0.04   0.96    -      -      -      -      -      -      -      -      -      -      -     vpmaddwd	%ymm10, %ymm10, %ymm10
 -     0.01    -      -      -     0.99    -      -      -      -      -      -      -     vpshufb	%ymm3, %ymm9, %ymm9
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpsubw	%ymm4, %ymm9, %ymm9
0.97   0.03    -      -      -      -      -      -      -      -      -      -      -     vpmaddwd	%ymm9, %ymm9, %ymm9
 -     0.97    -      -      -     0.03    -      -      -      -      -      -      -     vpshufb	%ymm3, %ymm8, %ymm8
 -     0.99    -      -      -     0.01    -      -      -      -      -      -      -     vpsubw	%ymm4, %ymm8, %ymm8
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmaddwd	%ymm8, %ymm8, %ymm8
 -     0.01    -      -      -     0.99    -      -      -      -      -      -      -     vpshufb	%ymm3, %ymm7, %ymm3
0.96   0.03    -      -      -     0.01    -      -      -      -      -      -      -     vpsubw	%ymm4, %ymm3, %ymm3
0.04   0.96    -      -      -      -      -      -      -      -      -      -      -     vpmaddwd	%ymm3, %ymm3, %ymm3
0.96   0.04    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtd	%ymm0, %ymm3, %ymm3
0.04   0.96    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtd	%ymm0, %ymm8, %ymm4
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpackssdw	%ymm4, %ymm3, %ymm3
0.99   0.01    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtd	%ymm0, %ymm9, %ymm4
0.97   0.03    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtd	%ymm0, %ymm10, %ymm7
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpackssdw	%ymm7, %ymm4, %ymm4
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm4, %ymm4
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm3, %ymm3
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpacksswb	%ymm4, %ymm3, %ymm3
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm3, %ymm3
0.04   0.96    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtd	%ymm0, %ymm6, %ymm4
0.96   0.04    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtd	%ymm0, %ymm5, %ymm5
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpackssdw	%ymm5, %ymm4, %ymm4
0.03   0.97    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtd	%ymm0, %ymm2, %ymm2
 -     1.00    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtd	%ymm0, %ymm1, %ymm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpackssdw	%ymm0, %ymm2, %ymm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm0, %ymm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vxorps	%xmm1, %xmm1, %xmm1
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm4, %ymm1
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpacksswb	%ymm0, %ymm1, %ymm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm0, %ymm0
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmovmskb	%ymm3, %ecx
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmovmskb	%ymm0, %eax
 -      -      -      -      -      -     1.00    -      -      -      -      -      -     shlq	$32, %rax
 -      -      -      -      -      -      -      -      -      -      -     1.00    -     orq	%rcx, %rax
 -     0.97    -      -      -      -     0.01    -      -      -      -     0.02    -     notq	%rax
 -      -     0.98   0.01    -      -      -      -      -      -     0.01    -      -     vmovaps	(%rsp), %xmm6
 -      -     0.01   0.01    -      -      -      -      -      -     0.98    -      -     vmovaps	16(%rsp), %xmm7
 -      -     0.01   0.98    -      -      -      -      -      -     0.01    -      -     vmovaps	32(%rsp), %xmm8
 -      -     0.98   0.01    -      -      -      -      -      -     0.01    -      -     vmovaps	48(%rsp), %xmm9
 -      -     0.02   0.01    -      -      -      -      -      -     0.97    -      -     vmovaps	64(%rsp), %xmm10
 -      -      -      -      -      -      -      -      -      -      -      -      -     addq	$88, %rsp
 -      -      -      -      -      -      -      -      -      -      -      -      -     vzeroupper
0.01    -     0.01   0.97    -      -     0.99    -      -      -     0.02    -      -     retq
