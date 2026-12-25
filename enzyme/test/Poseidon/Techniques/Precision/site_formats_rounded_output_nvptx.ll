; RUN: rm -rf %t && split-file %s %t
; DEFINE: %{opt} = %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; DEFINE:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -poseidon-error-sum=relative \
; DEFINE:   -poseidon-print -S
; RUN: %{opt} -poseidon-cache=%t/c -poseidon-tau=3e-8 2>&1 | FileCheck --check-prefixes=PRICED,CHECK %s
; RUN: %{opt} -poseidon-cache=%t/d -poseidon-tau=1e-7 2>&1 | FileCheck --check-prefix=LOOSE %s
; RUN: %{opt} -poseidon-cache=%t/d -poseidon-tau=3e-8 2>&1 | FileCheck %s

; Where the site returns an FP32 sum rounded to FP32, the clean-up computes the
; sum in FP32 and folds the output of the subgraph away. The price of a split
; follows the conversion that takes the sum over, so that the split is proposed,
; and one that keeps the sum in FP64 costs what all of FP32 does, at a smaller
; error.

; PRICED: precision candidate 'All FP64(0%) + FP32(100%)': initial=5.632000e+03 cand=2.670000e+02
; PRICED: precision candidate 'All FP64(10%) + FP32(90%)': initial=5.632000e+03 cand=2.670000e+02
; CHECK: [poseidon] site formats: 8 operation(s) in FP32, cost
; CHECK: [poseidon] pin: k:P0=All FP64(30%) + FP32(70%)
; LOOSE: [poseidon] pin: k:P0=All FP64(10%) + FP32(90%)

;--- prof/k.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 4 1 1
LaunchCount = 1
CanonicalHash = 3bd46d069c48a6fc
0
	MinRes = 1.000000e+00
	MaxRes = 1.100000e+00
	SumSens = 1.132714e+03
	SumGrad = 1.080000e+03
	SumAbsGrad = 1.080000e+03
	SumSqGrad = 1.139062e+03
	SumSqSens = 1.252969e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.000000e+00, 1.100000e+00, 1.000000e+00]
	Operand[1] = [1.000000e+00, 1.100000e+00, 1.000000e+00]
1
	MinRes = 1.496250e+00
	MaxRes = 1.653750e+00
	SumSens = 1.132582e+03
	SumGrad = 7.200000e+02
	SumAbsGrad = 7.200000e+02
	SumSqGrad = 5.062500e+02
	SumSqSens = 1.252677e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [9.975000e-01, 1.102500e+00, 9.975000e-01]
	Operand[1] = [1.500000e+00, 1.500000e+00, 1.500000e+00]
2
	MinRes = 1.122188e+00
	MaxRes = 1.240313e+00
	SumSens = 1.132582e+03
	SumGrad = 9.600000e+02
	SumAbsGrad = 9.600000e+02
	SumSqGrad = 9.000000e+02
	SumSqSens = 1.252677e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.496250e+00, 1.653750e+00, 1.496250e+00]
	Operand[1] = [7.500000e-01, 7.500000e-01, 7.500000e-01]
3
	MinRes = 1.683281e+00
	MaxRes = 1.860469e+00
	SumSens = 1.132582e+03
	SumGrad = 6.400000e+02
	SumAbsGrad = 6.400000e+02
	SumSqGrad = 4.000000e+02
	SumSqSens = 1.252677e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.122188e+00, 1.240313e+00, 1.122188e+00]
	Operand[1] = [1.500000e+00, 1.500000e+00, 1.500000e+00]
4
	MinRes = 1.052051e+00
	MaxRes = 1.162793e+00
	SumSens = 1.132582e+03
	SumGrad = 1.024000e+03
	SumAbsGrad = 1.024000e+03
	SumSqGrad = 1.024000e+03
	SumSqSens = 1.252677e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.683281e+00, 1.860469e+00, 1.683281e+00]
	Operand[1] = [6.250000e-01, 6.250000e-01, 6.250000e-01]
5
	MinRes = 1.000000e+00
	MaxRes = 1.100000e+00
	SumSens = 1.132714e+03
	SumGrad = 1.080000e+03
	SumAbsGrad = 1.080000e+03
	SumSqGrad = 1.139062e+03
	SumSqSens = 1.252969e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.000000e+00, 1.100000e+00, 1.000000e+00]
	Operand[1] = [1.000000e+00, 1.100000e+00, 1.000000e+00]
6
	MinRes = 1.496250e+00
	MaxRes = 1.653750e+00
	SumSens = 1.132582e+03
	SumGrad = 7.200000e+02
	SumAbsGrad = 7.200000e+02
	SumSqGrad = 5.062500e+02
	SumSqSens = 1.252677e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [9.975000e-01, 1.102500e+00, 9.975000e-01]
	Operand[1] = [1.500000e+00, 1.500000e+00, 1.500000e+00]
7
	MinRes = 1.122188e+00
	MaxRes = 1.240313e+00
	SumSens = 1.132582e+03
	SumGrad = 9.600000e+02
	SumAbsGrad = 9.600000e+02
	SumSqGrad = 9.000000e+02
	SumSqSens = 1.252677e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.496250e+00, 1.653750e+00, 1.496250e+00]
	Operand[1] = [7.500000e-01, 7.500000e-01, 7.500000e-01]
8
	MinRes = 1.683281e+00
	MaxRes = 1.860469e+00
	SumSens = 1.132582e+03
	SumGrad = 6.400000e+02
	SumAbsGrad = 6.400000e+02
	SumSqGrad = 4.000000e+02
	SumSqSens = 1.252677e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.122188e+00, 1.240313e+00, 1.122188e+00]
	Operand[1] = [1.500000e+00, 1.500000e+00, 1.500000e+00]
9
	MinRes = 1.052051e+00
	MaxRes = 1.162793e+00
	SumSens = 1.132582e+03
	SumGrad = 1.024000e+03
	SumAbsGrad = 1.024000e+03
	SumSqGrad = 1.024000e+03
	SumSqSens = 1.252677e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.683281e+00, 1.860469e+00, 1.683281e+00]
	Operand[1] = [6.250000e-01, 6.250000e-01, 6.250000e-01]
10
	MinRes = 2.104102e+00
	MaxRes = 2.325586e+00
	SumSens = 2.265163e+03
	SumGrad = 1.024000e+03
	SumAbsGrad = 1.024000e+03
	SumSqGrad = 1.024000e+03
	SumSqSens = 5.010707e+03
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.052051e+00, 1.162793e+00, 1.052051e+00]
	Operand[1] = [1.052051e+00, 1.162793e+00, 1.052051e+00]

;--- kernel.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @k(ptr noundef readonly captures(none) %in, ptr noundef writeonly captures(none) %out) #0 {
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %pc = getelementptr inbounds nuw [32 x i8], ptr %in, i64 %i
  %pd = getelementptr inbounds nuw i8, ptr %pc, i64 8
  %pe = getelementptr inbounds nuw i8, ptr %pc, i64 16
  %pf = getelementptr inbounds nuw i8, ptr %pc, i64 24
  %c = load double, ptr %pc, align 8
  %d = load double, ptr %pd, align 8
  %e = load double, ptr %pe, align 8
  %f = load double, ptr %pf, align 8
  %x0 = fmul double %c, %d
  %x1 = fmul double %x0, 1.500000e+00
  %x2 = fmul double %x1, 7.500000e-01
  %x3 = fmul double %x2, 1.500000e+00
  %x4 = fmul double %x3, 6.250000e-01
  %y0 = fmul double %e, %f
  %y1 = fmul double %y0, 1.500000e+00
  %y2 = fmul double %y1, 7.500000e-01
  %y3 = fmul double %y2, 1.500000e+00
  %y4 = fmul double %y3, 6.250000e-01
  %r = fadd double %x4, %y4
  %t = fptrunc double %r to float
  %po = getelementptr inbounds nuw [4 x i8], ptr %out, i64 %i
  store float %t, ptr %po, align 4
  ret void
}

declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
