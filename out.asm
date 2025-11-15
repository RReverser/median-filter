Iterations:        100
Instructions:      8200
Total Cycles:      4212
Total uOps:        9500

Dispatch Width:    6
uOps Per Cycle:    2.26
IPC:               1.95
Block RThroughput: 19.0


Instruction Info:
[1]: #uOps
[2]: Latency
[3]: RThroughput
[4]: MayLoad
[5]: MayStore
[6]: HasSideEffects (U)

[1]    [2]    [3]    [4]    [5]    [6]    Instructions:
 0      1     0.00                        subq	$104, %rsp
 2      12    0.50           *            vmovaps	%xmm11, 80(%rsp)
 2      12    0.50           *            vmovaps	%xmm10, 64(%rsp)
 2      12    0.50           *            vmovaps	%xmm9, 48(%rsp)
 2      12    0.50           *            vmovaps	%xmm8, 32(%rsp)
 2      12    0.50           *            vmovaps	%xmm7, 16(%rsp)
 2      12    0.50           *            vmovaps	%xmm6, (%rsp)
 1      1     0.33                        vpxor	%xmm0, %xmm0, %xmm0
 2      9     0.50    *                   vpblendw	$85, 32(%rcx), %ymm0, %ymm1
 2      9     0.50    *                   vpblendw	$85, (%rcx), %ymm0, %ymm2
 1      3     1.00                        vpackusdw	%ymm1, %ymm2, %ymm1
 2      9     0.50    *                   vpblendw	$85, 96(%rcx), %ymm0, %ymm2
 1      3     1.00                        vpermq	$216, %ymm1, %ymm1
 2      9     0.50    *                   vpblendw	$85, 64(%rcx), %ymm0, %ymm3
 1      3     1.00                        vpackusdw	%ymm2, %ymm3, %ymm2
 2      9     0.50    *                   vpblendw	$85, 160(%rcx), %ymm0, %ymm3
 1      3     1.00                        vpermq	$216, %ymm2, %ymm2
 2      9     0.50    *                   vpblendw	$85, 128(%rcx), %ymm0, %ymm4
 1      3     1.00                        vpackusdw	%ymm3, %ymm4, %ymm3
 2      9     0.50    *                   vpblendw	$85, 224(%rcx), %ymm0, %ymm4
 1      3     1.00                        vpermq	$216, %ymm3, %ymm3
 2      9     0.50    *                   vpblendw	$85, 192(%rcx), %ymm0, %ymm0
 1      3     1.00                        vpackusdw	%ymm4, %ymm0, %ymm0
 1      1     0.33                        vxorps	%xmm4, %xmm4, %xmm4
 1      3     1.00                        vpermq	$216, %ymm0, %ymm4
 1      3     1.00                        vmovd	%r9d, %xmm0
 1      3     1.00                        vpbroadcastw	%xmm0, %ymm0
 1      3     1.00                        vmovd	%r8d, %xmm5
 1      3     1.00                        vpbroadcastw	%xmm5, %ymm5
 1      3     1.00                        vmovd	%edx, %xmm6
 1      3     1.00                        vpbroadcastw	%xmm6, %ymm6
 1      1     0.50                        vpsrlw	$8, %ymm1, %ymm7
 1      1     0.50                        vpsrlw	$8, %ymm2, %ymm8
 1      1     0.50                        vpsrlw	$8, %ymm3, %ymm9
 1      1     0.50                        vpsrlw	$8, %ymm4, %ymm10
 2      9     1.00    *                   vpbroadcastw	.LCPI49_0(%rip), %ymm11
 1      1     0.33                        vpand	%ymm1, %ymm11, %ymm1
 1      1     0.33                        vpand	%ymm2, %ymm11, %ymm2
 1      1     0.33                        vpand	%ymm3, %ymm11, %ymm3
 1      1     0.33                        vpand	%ymm4, %ymm11, %ymm4
 1      1     0.33                        vpsubw	%ymm6, %ymm1, %ymm1
 1      1     0.33                        vpsubw	%ymm6, %ymm2, %ymm2
 1      1     0.33                        vpsubw	%ymm6, %ymm3, %ymm3
 1      1     0.33                        vpsubw	%ymm6, %ymm4, %ymm4
 1      1     0.33                        vpsubw	%ymm5, %ymm7, %ymm6
 1      1     0.33                        vpsubw	%ymm5, %ymm8, %ymm7
 1      1     0.33                        vpsubw	%ymm5, %ymm9, %ymm8
 1      1     0.33                        vpsubw	%ymm5, %ymm10, %ymm5
 1      5     0.50                        vpmullw	%ymm1, %ymm1, %ymm1
 1      5     0.50                        vpmullw	%ymm2, %ymm2, %ymm2
 1      5     0.50                        vpmullw	%ymm3, %ymm3, %ymm3
 1      5     0.50                        vpmullw	%ymm4, %ymm4, %ymm4
 1      5     0.50                        vpmullw	%ymm6, %ymm6, %ymm6
 1      1     0.33                        vpaddw	%ymm1, %ymm6, %ymm1
 1      5     0.50                        vpmullw	%ymm7, %ymm7, %ymm6
 1      1     0.33                        vpaddw	%ymm2, %ymm6, %ymm2
 1      5     0.50                        vpmullw	%ymm8, %ymm8, %ymm6
 1      1     0.33                        vpaddw	%ymm3, %ymm6, %ymm3
 1      5     0.50                        vpmullw	%ymm5, %ymm5, %ymm5
 1      1     0.33                        vpaddw	%ymm4, %ymm5, %ymm4
 1      1     0.50                        vpcmpgtw	%ymm0, %ymm1, %ymm1
 1      1     0.50                        vpcmpgtw	%ymm0, %ymm2, %ymm2
 1      3     1.00                        vpacksswb	%ymm2, %ymm1, %ymm1
 1      1     0.50                        vpcmpgtw	%ymm0, %ymm3, %ymm2
 1      1     0.50                        vpcmpgtw	%ymm0, %ymm4, %ymm0
 1      3     1.00                        vpacksswb	%ymm0, %ymm2, %ymm0
 1      3     1.00                        vpermq	$216, %ymm1, %ymm1
 1      3     1.00                        vpermq	$216, %ymm0, %ymm0
 1      4     1.00                        vpmovmskb	%ymm1, %ecx
 1      4     1.00                        vpmovmskb	%ymm0, %eax
 1      1     0.50                        shlq	$32, %rax
 1      2     0.20                        orq	%rcx, %rax
 1      1     0.20                        notq	%rax
 1      7     0.33    *                   vmovaps	(%rsp), %xmm6
 1      7     0.33    *                   vmovaps	16(%rsp), %xmm7
 1      7     0.33    *                   vmovaps	32(%rsp), %xmm8
 1      7     0.33    *                   vmovaps	48(%rsp), %xmm9
 1      7     0.33    *                   vmovaps	64(%rsp), %xmm10
 1      7     0.33    *                   vmovaps	80(%rsp), %xmm11
 0      1     0.00                        addq	$104, %rsp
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
17.94  18.93  5.33   5.33   3.00   26.13  2.01   3.00   3.00   3.00   5.34   1.99    -     

Resource pressure by instruction:
[0]    [1]    [2]    [3]    [4]    [5]    [6]    [7]    [8]    [9]    [10]   [11]   [12]   Instructions:
 -      -      -      -      -      -      -      -      -      -      -      -      -     subq	$104, %rsp
 -      -      -      -      -      -      -      -     1.00   1.00    -      -      -     vmovaps	%xmm11, 80(%rsp)
 -      -      -      -     1.00    -      -     1.00    -      -      -      -      -     vmovaps	%xmm10, 64(%rsp)
 -      -      -      -      -      -      -      -     1.00   1.00    -      -      -     vmovaps	%xmm9, 48(%rsp)
 -      -      -      -     1.00    -      -     1.00    -      -      -      -      -     vmovaps	%xmm8, 32(%rsp)
 -      -      -      -      -      -      -      -     1.00   1.00    -      -      -     vmovaps	%xmm7, 16(%rsp)
 -      -      -      -     1.00    -      -     1.00    -      -      -      -      -     vmovaps	%xmm6, (%rsp)
0.97   0.01    -      -      -     0.02    -      -      -      -      -      -      -     vpxor	%xmm0, %xmm0, %xmm0
 -     1.00   0.34   0.33    -      -      -      -      -      -     0.33    -      -     vpblendw	$85, 32(%rcx), %ymm0, %ymm1
 -      -     0.33   0.33    -     1.00    -      -      -      -     0.34    -      -     vpblendw	$85, (%rcx), %ymm0, %ymm2
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpackusdw	%ymm1, %ymm2, %ymm1
 -     1.00   0.33   0.34    -      -      -      -      -      -     0.33    -      -     vpblendw	$85, 96(%rcx), %ymm0, %ymm2
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm1, %ymm1
 -      -     0.34   0.33    -     1.00    -      -      -      -     0.33    -      -     vpblendw	$85, 64(%rcx), %ymm0, %ymm3
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpackusdw	%ymm2, %ymm3, %ymm2
 -     1.00   0.33   0.33    -      -      -      -      -      -     0.34    -      -     vpblendw	$85, 160(%rcx), %ymm0, %ymm3
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm2, %ymm2
 -      -     0.33   0.34    -     1.00    -      -      -      -     0.33    -      -     vpblendw	$85, 128(%rcx), %ymm0, %ymm4
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpackusdw	%ymm3, %ymm4, %ymm3
 -     1.00   0.34   0.33    -      -      -      -      -      -     0.33    -      -     vpblendw	$85, 224(%rcx), %ymm0, %ymm4
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm3, %ymm3
 -      -     0.33   0.33    -     1.00    -      -      -      -     0.34    -      -     vpblendw	$85, 192(%rcx), %ymm0, %ymm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpackusdw	%ymm4, %ymm0, %ymm0
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vxorps	%xmm4, %xmm4, %xmm4
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm0, %ymm4
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vmovd	%r9d, %xmm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpbroadcastw	%xmm0, %ymm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vmovd	%r8d, %xmm5
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpbroadcastw	%xmm5, %ymm5
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vmovd	%edx, %xmm6
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpbroadcastw	%xmm6, %ymm6
0.03   0.97    -      -      -      -      -      -      -      -      -      -      -     vpsrlw	$8, %ymm1, %ymm7
0.03   0.97    -      -      -      -      -      -      -      -      -      -      -     vpsrlw	$8, %ymm2, %ymm8
0.03   0.97    -      -      -      -      -      -      -      -      -      -      -     vpsrlw	$8, %ymm3, %ymm9
0.03   0.97    -      -      -      -      -      -      -      -      -      -      -     vpsrlw	$8, %ymm4, %ymm10
 -      -     0.32   0.34    -     1.00    -      -      -      -     0.34    -      -     vpbroadcastw	.LCPI49_0(%rip), %ymm11
0.97   0.03    -      -      -      -      -      -      -      -      -      -      -     vpand	%ymm1, %ymm11, %ymm1
0.98    -      -      -      -     0.02    -      -      -      -      -      -      -     vpand	%ymm2, %ymm11, %ymm2
0.97    -      -      -      -     0.03    -      -      -      -      -      -      -     vpand	%ymm3, %ymm11, %ymm3
0.97   0.01    -      -      -     0.02    -      -      -      -      -      -      -     vpand	%ymm4, %ymm11, %ymm4
0.01   0.02    -      -      -     0.97    -      -      -      -      -      -      -     vpsubw	%ymm6, %ymm1, %ymm1
 -     0.02    -      -      -     0.98    -      -      -      -      -      -      -     vpsubw	%ymm6, %ymm2, %ymm2
0.02   0.98    -      -      -      -      -      -      -      -      -      -      -     vpsubw	%ymm6, %ymm3, %ymm3
0.01   0.97    -      -      -     0.02    -      -      -      -      -      -      -     vpsubw	%ymm6, %ymm4, %ymm4
0.97   0.03    -      -      -      -      -      -      -      -      -      -      -     vpsubw	%ymm5, %ymm7, %ymm6
0.02   0.98    -      -      -      -      -      -      -      -      -      -      -     vpsubw	%ymm5, %ymm8, %ymm7
0.98    -      -      -      -     0.02    -      -      -      -      -      -      -     vpsubw	%ymm5, %ymm9, %ymm8
0.99   0.01    -      -      -      -      -      -      -      -      -      -      -     vpsubw	%ymm5, %ymm10, %ymm5
 -     1.00    -      -      -      -      -      -      -      -      -      -      -     vpmullw	%ymm1, %ymm1, %ymm1
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmullw	%ymm2, %ymm2, %ymm2
 -     1.00    -      -      -      -      -      -      -      -      -      -      -     vpmullw	%ymm3, %ymm3, %ymm3
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmullw	%ymm4, %ymm4, %ymm4
 -     1.00    -      -      -      -      -      -      -      -      -      -      -     vpmullw	%ymm6, %ymm6, %ymm6
 -     0.97    -      -      -     0.03    -      -      -      -      -      -      -     vpaddw	%ymm1, %ymm6, %ymm1
0.98   0.02    -      -      -      -      -      -      -      -      -      -      -     vpmullw	%ymm7, %ymm7, %ymm6
0.97   0.01    -      -      -     0.02    -      -      -      -      -      -      -     vpaddw	%ymm2, %ymm6, %ymm2
 -     1.00    -      -      -      -      -      -      -      -      -      -      -     vpmullw	%ymm8, %ymm8, %ymm6
0.03    -      -      -      -     0.97    -      -      -      -      -      -      -     vpaddw	%ymm3, %ymm6, %ymm3
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmullw	%ymm5, %ymm5, %ymm5
 -     0.97    -      -      -     0.03    -      -      -      -      -      -      -     vpaddw	%ymm4, %ymm5, %ymm4
0.97   0.03    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtw	%ymm0, %ymm1, %ymm1
0.01   0.99    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtw	%ymm0, %ymm2, %ymm2
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpacksswb	%ymm2, %ymm1, %ymm1
0.99   0.01    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtw	%ymm0, %ymm3, %ymm2
0.01   0.99    -      -      -      -      -      -      -      -      -      -      -     vpcmpgtw	%ymm0, %ymm4, %ymm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpacksswb	%ymm0, %ymm2, %ymm0
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm1, %ymm1
 -      -      -      -      -     1.00    -      -      -      -      -      -      -     vpermq	$216, %ymm0, %ymm0
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmovmskb	%ymm1, %ecx
1.00    -      -      -      -      -      -      -      -      -      -      -      -     vpmovmskb	%ymm0, %eax
 -      -      -      -      -      -     1.00    -      -      -      -      -      -     shlq	$32, %rax
 -      -      -      -      -      -      -      -      -      -      -     1.00    -     orq	%rcx, %rax
 -      -      -      -      -      -     0.01    -      -      -      -     0.99    -     notq	%rax
 -      -     0.34   0.33    -      -      -      -      -      -     0.33    -      -     vmovaps	(%rsp), %xmm6
 -      -     0.33   0.33    -      -      -      -      -      -     0.34    -      -     vmovaps	16(%rsp), %xmm7
 -      -     0.33   0.34    -      -      -      -      -      -     0.33    -      -     vmovaps	32(%rsp), %xmm8
 -      -     0.34   0.33    -      -      -      -      -      -     0.33    -      -     vmovaps	48(%rsp), %xmm9
 -      -     0.33   0.33    -      -      -      -      -      -     0.34    -      -     vmovaps	64(%rsp), %xmm10
 -      -     0.33   0.34    -      -      -      -      -      -     0.33    -      -     vmovaps	80(%rsp), %xmm11
 -      -      -      -      -      -      -      -      -      -      -      -      -     addq	$104, %rsp
 -      -      -      -      -      -      -      -      -      -      -      -      -     vzeroupper
 -      -     0.34   0.33    -      -     1.00    -      -      -     0.33    -      -     retq
